"""Coverage: did the run end up with geometry, regardless of which provider gave it?

The second of the two signals, and a different question from provider health.
Pelias can reject every call while Nominatim quietly covers for it -- health
bad, coverage fine. The 2026-12-04 run was bad on both: 88 of 821 mentions had
geometry, about 11%.

Measured from the database rather than the stored payload. On run 65aa2997 no
place entry in the item payload carried a ``geocoding`` key at all, including
the ones that did end up with geometry, so the payload cannot answer this.
"""

from __future__ import annotations

import json
import os
from uuid import uuid4

import pytest
from backfield_db import (
    AgateGraph,
    AgateProcessedItem,
    AgateRun,
    BackfieldOrganization,
    BackfieldProject,
    SubstrateArticle,
    SubstrateLocation,
    SubstrateLocationMention,
)
from backfield_entities.geo.geometry_bind import assign_geojson_geometry
from sqlmodel import Session, create_engine
from worker.geocoder_health import (
    collect_run_geometry_coverage,
    coverage_failure_reason,
)

from tests.project_helpers import project_ownership_fields

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_POINT = {"type": "Point", "coordinates": [-76.61, 39.29]}


def _run_with_coverage(session: Session, suffix: str, *, total: int, geocoded: int) -> str:
    org = BackfieldOrganization(name=f"Cov {suffix}", slug=f"cov-{suffix}")
    session.add(org)
    session.commit()
    session.refresh(org)
    oid = int(org.id)  # type: ignore[arg-type]
    project = BackfieldProject(
        **project_ownership_fields(session, oid),
        organization_id=oid,
        name=f"Cov {suffix}",
        slug=f"cov-{suffix}",
    )
    session.add(project)
    session.commit()
    session.refresh(project)
    project_id = int(project.id)  # type: ignore[arg-type]

    graph_id = f"graph-cov-{suffix}"
    session.add(
        AgateGraph(id=graph_id, name="Cov", spec_json="{}", project_id=project_id)
    )
    run = AgateRun(id=f"run-cov-{suffix}", graph_id=graph_id, status="running")
    session.add(run)
    session.commit()

    article = SubstrateArticle(
        project_id=project_id, headline="Cov", text="Cov story."
    )
    session.add(article)
    session.commit()
    session.refresh(article)
    article_id = int(article.id)  # type: ignore[arg-type]

    for index in range(total):
        location = SubstrateLocation(
            project_id=project_id,
            name=f"Cov {index} {suffix}",
            normalized_name=f"cov {index} {suffix}",
            location_type="city",
        )
        if index < geocoded:
            assign_geojson_geometry(session, location, _POINT)
        session.add(location)
        session.commit()
        session.refresh(location)
        session.add(
            SubstrateLocationMention(
                article_id=article_id,
                location_id=int(location.id),  # type: ignore[arg-type]
                source_kind="agate_geocode",
                deleted=False,
            )
        )
    session.add(
        AgateProcessedItem(
            run_id=str(run.id),
            source_file="cov.json",
            input_json=json.dumps({"text": "Cov story."}),
            result_json=json.dumps({}),
            status="succeeded",
            substrate_article_id=article_id,
        )
    )
    session.commit()
    return str(run.id)


@requires_postgres
def test_the_2026_12_04_coverage_shape_is_reported_as_a_failure() -> None:
    """88 of 821 is about 11%. Scaled down, the same ratio."""
    suffix = uuid4().hex[:12]
    with _session() as session:
        run_id = _run_with_coverage(session, suffix, total=80, geocoded=9)
        coverage = collect_run_geometry_coverage(session, run_id)
        assert coverage["mentions"] == 80
        assert coverage["with_geometry"] == 9
        reason = coverage_failure_reason(coverage)
        assert reason is not None
        assert "9 of 80" in reason


@requires_postgres
def test_a_fully_covered_run_is_clean() -> None:
    suffix = uuid4().hex[:12]
    with _session() as session:
        run_id = _run_with_coverage(session, suffix, total=40, geocoded=40)
        coverage = collect_run_geometry_coverage(session, run_id)
        assert coverage_failure_reason(coverage) is None


@requires_postgres
def test_a_fallback_provider_covering_for_a_dead_one_is_clean_on_coverage() -> None:
    """The case that makes the two signals genuinely separate.

    This is 2026-12-09: Pelias rejected every call and Nominatim answered, so
    the geometry is there. Provider health is what fails that run; coverage
    must not, or the two signals would be the same signal.
    """
    suffix = uuid4().hex[:12]
    with _session() as session:
        run_id = _run_with_coverage(session, suffix, total=40, geocoded=38)
        coverage = collect_run_geometry_coverage(session, run_id)
        assert coverage_failure_reason(coverage) is None


@requires_postgres
def test_a_run_too_small_to_judge_is_clean() -> None:
    """One ungeocodable place in a tiny run is not an outage."""
    suffix = uuid4().hex[:12]
    with _session() as session:
        run_id = _run_with_coverage(session, suffix, total=4, geocoded=0)
        coverage = collect_run_geometry_coverage(session, run_id)
        assert coverage["mentions"] == 4
        assert coverage_failure_reason(coverage) is None


@requires_postgres
def test_a_run_that_touched_no_article_reports_nothing() -> None:
    suffix = uuid4().hex[:12]
    with _session() as session:
        run_id = _run_with_coverage(session, suffix, total=0, geocoded=0)
        assert collect_run_geometry_coverage(session, run_id) == {
            "articles": 1,
            "mentions": 0,
            "with_geometry": 0,
            "shapeless_by_decision": 0,
        }


def _session() -> Session:
    return Session(create_engine(_DATABASE_URL))


@requires_postgres
def test_a_run_that_called_no_geocoder_is_not_judged_on_coverage() -> None:
    """A graph with no geocode node must not be failed for having no geometry.

    Measured on the restored pilot: a healthy run sits at 72-93% coverage, not
    near 100%, so the margin above the 50% floor is real but not large. A graph
    that never geocodes at all has no business being measured against it.
    """
    suffix = uuid4().hex[:12]
    with _session() as session:
        run_id = _run_with_coverage(session, suffix, total=80, geocoded=0)
        coverage = collect_run_geometry_coverage(session, run_id)
        assert coverage["with_geometry"] == 0
        # No geocoder ran, so no verdict.
        assert coverage_failure_reason(coverage, health={}) is None
        # A geocoder did run, so the same numbers are a failure.
        assert (
            coverage_failure_reason(
                coverage, health={"pelias": {"attempted": 80, "failed_call": 80}}
            )
            is not None
        )


@requires_postgres
def test_the_healthy_baseline_ratio_clears_the_floor() -> None:
    """Pins the measured headroom, so a later floor change has to face it.

    Run fec56aea (2026-09-14, 100 articles) sits at 310/428, about 72%. That is
    what "healthy" looks like here, and the floor must stay below it.
    """
    suffix = uuid4().hex[:12]
    with _session() as session:
        run_id = _run_with_coverage(session, suffix, total=428, geocoded=310)
        coverage = collect_run_geometry_coverage(session, run_id)
        assert coverage_failure_reason(coverage, health={"pelias": {}}) is None
