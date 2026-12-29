"""A place that the geocode cache answers is the place that was saved from the first answer."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from agate_nodes.geocode_agent.nodes.consolidate import consolidate_node
from agate_utils.geocoding.geocoding_types import (
    GeocodingResult,
    GeocodingResultData,
    GeometryLine,
    GeometryPoint,
    cache_match_to_geocoding_result,
)
from backfield_db import (
    AgateRun,
    BackfieldOrganization,
    BackfieldProject,
    StylebookLocationCanonical,
    SubstrateLocation,
    SubstrateLocationCache,
    SubstrateLocationMention,
)
from backfield_entities.catalog.bootstrap import ensure_default_stylebook_for_organization
from backfield_entities.ingest.geocode_cache.resolve import try_resolve_geocode_cache
from sqlmodel import Session, SQLModel, col, create_engine, select
from worker.substrate import persist_from_consolidated

from tests.project_helpers import project_ownership_fields

_STREET = "2600 Main St, Springfield, IL"


class _Stories:
    """Stories that name one place, in a project of their own."""

    def __init__(self, session: Session) -> None:
        self.session = session
        organization = BackfieldOrganization(name="Cached", slug="cached")
        session.add(organization)
        session.commit()
        organization_id = int(organization.id)  # type: ignore[arg-type]
        stylebook = ensure_default_stylebook_for_organization(session, organization_id)
        self.stylebook_id = int(stylebook.id)  # type: ignore[arg-type]
        project = BackfieldProject(
            **project_ownership_fields(session, organization_id),
            organization_id=organization_id,
            name="Cached",
            slug="cached",
        )
        session.add(project)
        session.commit()
        self.project_id = int(project.id)  # type: ignore[arg-type]
        session.add(AgateRun(id="run", graph_id="graph", status="running"))
        session.commit()

    def save(self, url: str, answer: GeocodingResult, *, name: str, kind: str) -> None:
        """Take the answer through the agent's last step and the real persist."""
        state: dict[str, Any] = {
            "location_text": name,
            "location_type": kind,
            "location_components": {},
            "original_text": name,
            "extra_fields": {},
            "geocoding_result": answer,
        }
        asyncio.run(consolidate_node(state))  # type: ignore[arg-type]
        persist_from_consolidated(
            self.session,
            project_id=self.project_id,
            graph_id="graph",
            run_id="run",
            consolidated={"text": f"{name}. {url}", "url": url, **state["final_output"]},
            db_output_params={
                "reconciliation_policy": "smart_merge",
                # No new Stylebook record, because it would answer before the cache does.
                "auto_apply_canonicalization": False,
            },
        )
        self.session.commit()

    def cached(self, *, name: str, kind: str) -> GeocodingResult | None:
        match = try_resolve_geocode_cache(
            self.session,
            project_id=self.project_id,
            stylebook_id=self.stylebook_id,
            location_text=name,
            location_type=kind,
        )
        return None if match is None else cache_match_to_geocoding_result(match, name)

    def places(self) -> list[SubstrateLocation]:
        self.session.expire_all()
        return list(self.session.exec(select(SubstrateLocation)).all())


@pytest.fixture
def stories() -> Iterator[_Stories]:
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        yield _Stories(session)


def _answer(
    answer_id: str, *, address: str = f"{_STREET}, USA", **confidence: Any
) -> GeocodingResult:
    return GeocodingResult(
        geocoder="pelias_structured",
        input_str=_STREET,
        result=GeocodingResultData(
            id=answer_id,
            processed_str=address,
            geometry=GeometryPoint(coordinates=[-89.65, 39.8]),
            confidence=confidence,
        ),
    )


def _row(row: SubstrateLocation | SubstrateLocationCache) -> tuple[Any, ...]:
    return (row.external_source, row.external_id, row.geocode_type, row.formatted_address)


@pytest.mark.parametrize(
    ("name", "kind", "answer_id"),
    [
        # The ingest adds the name to an id of this kind, and must not add it again.
        (_STREET, "address", "mixed:address:polyline:15914670"),
        ("Springfield, IL", "city", "wof:85940429"),
        ("Main St, Springfield, IL", "street_road", "street_line:Main_St"),
    ],
)
def test_cached_answers_find_the_saved_place(
    stories: _Stories, name: str, kind: str, answer_id: str
) -> None:
    answer = _answer(answer_id, address=f"{name}, USA")
    if kind == "street_road":
        answer.result.geometry = GeometryLine(coordinates=[[-89.65, 39.8], [-89.64, 39.8]])
    stories.save("https://e.test/1", answer, name=name, kind=kind)
    [place] = stories.places()
    [cache_row] = stories.session.exec(select(SubstrateLocationCache)).all()
    saved = _row(place), _row(cache_row), place.identity_fingerprint
    assert answer_id in str(place.external_id)

    # Two times, because the first one could change what the cache answers next.
    for number in (2, 3):
        answer = stories.cached(name=name, kind=kind)
        assert answer is not None
        stories.save(f"https://e.test/{number}", answer, name=name, kind=kind)

    [place] = stories.places()
    stories.session.refresh(cache_row)
    assert (_row(place), _row(cache_row), place.identity_fingerprint) == saved
    assert len(stories.session.exec(select(SubstrateLocationMention)).all()) == 3


def test_a_rerun_keeps_one_copy_of_a_place_that_staff_edited(stories: _Stories) -> None:
    url = "https://e.test/1"
    stories.save(url, _answer("mixed:address:polyline:1"), name=_STREET, kind="address")
    mention = stories.session.exec(select(SubstrateLocationMention)).one()
    mention.edited = True
    mention.role_in_story = "Written by staff"
    stories.session.add(mention)
    stories.session.commit()

    answer = stories.cached(name=_STREET, kind="address")
    assert answer is not None
    stories.save(url, answer, name=_STREET, kind="address")

    active = stories.session.exec(
        select(SubstrateLocationMention).where(col(SubstrateLocationMention.deleted).is_(False))
    ).all()
    assert [(m.id, m.edited, m.role_in_story) for m in active] == [
        (mention.id, True, "Written by staff")
    ]


@pytest.mark.parametrize("status", ["active", "archived"])
def test_a_cached_stylebook_answer_needs_an_active_record(stories: _Stories, status: str) -> None:
    record = StylebookLocationCanonical(
        stylebook_id=stories.stylebook_id,
        # Another name, so that only the cache row can answer.
        label="The Old Mill",
        slug="the-old-mill",
        location_type="address",
        status="active",
    )
    stories.session.add(record)
    stories.session.commit()
    answer = _answer(f"stylebook:{record.id}", canonical_id=record.id)
    stories.save("https://e.test/1", answer, name=_STREET, kind="address")
    record.status = status
    stories.session.add(record)
    stories.session.commit()

    cached = stories.cached(name=_STREET, kind="address")
    if status == "archived":
        assert cached is None
        return
    assert cached is not None and cached.result.id == f"stylebook:{record.id}"
    stories.save("https://e.test/2", cached, name=_STREET, kind="address")
    assert len(stories.places()) == 1


def test_a_place_that_was_removed_comes_back_with_its_id(stories: _Stories) -> None:
    stories.save("https://e.test/1", _answer("one"), name=_STREET, kind="address")
    [place] = stories.places()
    external_id = place.external_id
    cache_row = stories.session.exec(select(SubstrateLocationCache)).one()
    cached = _row(cache_row)
    # Its last story does not name it any more.
    other = _answer("two", address="1 Elm St, Springfield, IL, USA")
    stories.save("https://e.test/1", other, name="1 Elm St, Springfield, IL", kind="address")
    assert external_id not in [p.external_id for p in stories.places()]

    answer = stories.cached(name=_STREET, kind="address")
    assert answer is not None
    stories.save("https://e.test/2", answer, name=_STREET, kind="address")
    assert external_id in [p.external_id for p in stories.places()]
    stories.session.refresh(cache_row)
    assert _row(cache_row) == cached


def test_a_cached_answer_does_not_replace_a_newer_shape(stories: _Stories) -> None:
    stories.save("https://e.test/1", _answer("one"), name=_STREET, kind="address")
    [place] = stories.places()
    newer = {"type": "Point", "coordinates": [-89.7, 39.9]}
    place.geometry_json = newer
    stories.session.add(place)
    stories.session.commit()

    answer = stories.cached(name=_STREET, kind="address")
    assert answer is not None
    stories.save("https://e.test/2", answer, name=_STREET, kind="address")
    [place] = stories.places()
    assert place.geometry_json == newer


def test_a_row_with_its_own_number_as_id_keeps_its_place(stories: _Stories) -> None:
    """Older versions wrote the number of the row over the id, and saved a place with it."""
    stories.save("https://e.test/1", _answer("first"), name=_STREET, kind="address")
    [place] = stories.places()
    cache_row = stories.session.exec(select(SubstrateLocationCache)).one()
    number = cache_row.id
    damaged_id = str(place.external_id).replace("first", str(number))
    for row in (place, cache_row):
        row.external_id = damaged_id
        row.geocode_type = "cache"
        stories.session.add(row)
    cache_row.response_payload_json = {"geocode_result": {"id": number}}
    stories.session.commit()

    answer = stories.cached(name=_STREET, kind="address")
    assert answer is not None
    stories.save("https://e.test/2", answer, name=_STREET, kind="address")
    assert [p.external_id for p in stories.places()] == [damaged_id]


def test_a_newer_answer_does_not_get_the_id_of_an_older_one(stories: _Stories) -> None:
    """An answer with no id leaves the older id on the row."""
    stories.save("https://e.test/1", _answer("first"), name=_STREET, kind="address")
    cache_row = stories.session.exec(select(SubstrateLocationCache)).one()
    cache_row.external_source = "stylebook_location"
    cache_row.external_id = "stylebook:old-record:main-st"
    stories.session.add(cache_row)
    stories.session.commit()
    answer = stories.cached(name=_STREET, kind="address")
    assert answer is not None and answer.result.id == cache_row.id
