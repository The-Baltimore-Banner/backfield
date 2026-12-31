"""Save the places whose state, country, or county came from a model's answer.

A story here goes through the extraction step and the save, with fixed answers of a model and a
fixed geocoder. These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with
PostGIS, migrated to head. They commit, because they are about transactions, and the cleanup
deletes the organization of each test.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from agate_nodes.place_extract import answer_runner
from agate_nodes.place_extract.article_context import ArticleContext
from agate_nodes.place_extract.components_build import build_components
from agate_nodes.place_extract.llm_location_parse import place_from_llm_location_entry
from agate_nodes.place_extract.name_fallback import fill_missing_parts
from agate_runtime.context import AgateEnvContext
from agate_runtime.run_execution import run_execution_context
from backfield_db import (
    AgateGraph,
    AgateRun,
    BackfieldBoundary,
    BackfieldBoundaryLayer,
    BackfieldBoundaryLicense,
    BackfieldOrganization,
    BackfieldProject,
    BackfieldUser,
)
from backfield_entities.catalog.project_teardown import delete_project
from backfield_entities.entities.location import notice_settings
from backfield_entities.entities.location.place_name_answers import FALLBACK_ORGANIZATION_ENV
from backfield_entities.geo.boundary_overlap import record_layer_overlaps
from backfield_entities.geo.place_write_lock import hold_place_writes
from backfield_entities.ingest.article_external_identity import (
    resolve_article_identity,
    story_keys,
)
from fastapi.testclient import TestClient
from sqlalchemy import func, text
from sqlalchemy.engine import Engine
from sqlmodel import Session, select
from worker.substrate.entities.location import handler as location_handler
from worker.substrate.orchestration import persist_from_consolidated

from tests.project_helpers import (
    dispose_test_engines,  # noqa: F401 (autouse fixture)
    make_test_engine,
    project_ownership_fields,
)

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

pytestmark = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_LA = [-118.24, 34.05]
_CALIF = {"Los Angeles, Calif.": ("US-CA", "Calif.")}
_CALIF_CHECK = {"Calif.": "US-CA"}


def _box(west: float, south: float, east: float, north: float) -> str:
    return (
        f"MULTIPOLYGON((({west} {south},{east} {south},{east} {north},"
        f"{west} {north},{west} {south})))"
    )


def _body(url: str) -> str:
    """Two stories with one text are one story when neither has an id, so each has its own."""
    return f"The story of {url}."


class _Model:
    def __init__(self, story: dict[str, Any], spellings: dict[str, Any] | None = None) -> None:
        self.story, self.spellings, self.calls = story, spellings or {}, 0

    def __call__(self, prompt: str, _system: str) -> str:
        self.calls += 1
        if "Place name: " in prompt:
            answer = self.story[prompt.split("Place name: ")[1].split("\n")[0]]
        else:
            answer = self.spellings[prompt.split("Term as written: ")[1].split("\n")[0]]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, tuple):
            return json.dumps({"code": answer[0], "spelling": answer[1], "reason": "r"})
        return json.dumps({"code": answer})


class _Newsroom:
    """One organization with a project, and Maryland with two counties in its boundary data."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        suffix = uuid4().hex[:10]
        self.slug = f"answers-{suffix}"
        with Session(engine) as session:
            organization = BackfieldOrganization(name=suffix, slug=self.slug)
            session.add(organization)
            session.flush()
            self.organization_id = int(organization.id or 0)
            project = BackfieldProject(
                **project_ownership_fields(session, self.organization_id),
                organization_id=self.organization_id,
                name=suffix,
                slug=self.slug,
            )
            session.add(project)
            session.flush()
            self.project_id = int(project.id or 0)
            license_id = session.exec(select(BackfieldBoundaryLicense.id)).first()
            if license_id is None:
                license_row = BackfieldBoundaryLicense(key=suffix, name="Test")
                session.add(license_row)
                session.flush()
                license_id = license_row.id
            self.boundaries: dict[str, int] = {}
            for units in (
                [("state", "Maryland", "24", _box(-77, 39, -76, 40))],
                [
                    ("county", "Baltimore County", "24005", _box(-77, 39, -76.5, 40)),
                    ("county", "Baltimore city", "24510", _box(-76.4, 39.2, -76.2, 39.4)),
                ],
            ):
                layer = BackfieldBoundaryLayer(
                    organization_id=self.organization_id,
                    key=uuid4().hex,
                    name="Test",
                    source=suffix,
                    vintage_year=2026,
                    license_id=license_id,
                )
                session.add(layer)
                session.flush()
                for unit_type, name, external_id, shape in units:
                    row = BackfieldBoundary(
                        layer_id=layer.id,
                        unit_type=unit_type,
                        external_id=external_id,
                        name=name,
                        geometry=func.ST_GeomFromText(shape, 4326),
                    )
                    session.add(row)
                    session.flush()
                    self.boundaries[external_id] = int(row.id or 0)
                record_layer_overlaps(session, int(layer.id or 0))
            graph = AgateGraph(name="g", spec_json="{}", project_id=self.project_id)
            session.add(graph)
            session.flush()
            run = AgateRun(graph_id=graph.id, project_id=self.project_id)
            session.add(run)
            session.flush()
            self.run_id = str(run.id)
            session.commit()

    def sql(self, statement: str, **values: Any) -> list[Any]:
        with Session(self.engine) as session:
            result = session.execute(
                text(statement), {"o": self.organization_id, "p": self.project_id, **values}
            )
            rows = list(result.all()) if result.returns_rows else []
            session.commit()
        return [row[0] if len(row) == 1 else tuple(row) for row in rows]

    def extract(
        self,
        model: _Model,
        *names: tuple[str, str],
        url: str = "https://x.test/1",
        body: str | None = None,
    ) -> list[dict[str, Any]]:
        """The extraction step, with the saved answers that a worker attaches."""
        body = body or _body(url)
        places = [
            place_from_llm_location_entry(
                {
                    "location": name,
                    "type": kind,
                    "components": build_components(name, kind, ArticleContext()),
                    "original_text": body,
                    "description": "",
                    "mentions": [{"text": body}],
                }
            ).model_dump()
            for name, kind in names
        ]
        with run_execution_context(
            project_id=self.project_id,
            organization_id=self.organization_id,
            graph_id="g",
            run_id=self.run_id,
        ):
            answers = answer_runner.place_name_answers_for_run(
                AgateEnvContext(), payload={"url": url}, text=body, model="test-model"
            )
        return asyncio.run(
            fill_missing_parts(
                places, text=body, answers=answers, ask=model, deadline=time.monotonic() + 60
            )
        )

    def entry(
        self,
        place: dict[str, Any],
        *,
        point: list[float] | None = None,
        admin: dict[str, str] | None = None,
        county: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """What the geocoding gives the save."""
        info = place["location"]
        fallback = place.get("place_name_fallback") or {}
        entry = {
            "id": uuid4().hex,
            **place,
            "location": info["full"],
            "type": info["type"],
            "components": info["components"],
        }
        if fallback.get("review_reason"):
            return "needs_review", {**entry, "geocoded": False, "reason": "x"}
        result: dict[str, Any] = {"id": f"test:{info['full']}", "formatted_address": info["full"]}
        if point is not None:
            result["geometry"] = {"type": "Point", "coordinates": point}
            if admin is not None:
                result["admin"] = {**admin, "point": point}
        if county is not None:
            result |= {"id": f"boundary:{county}", "boundary_id": self.boundaries[county]}
        if point is None and county is None:
            return "areas", {**entry, "geocode_disposition": "abstained_no_boundary"}
        return "points" if point else "areas", {
            **entry,
            "geocode": {"geocode_type": "test", "result": result},
        }

    def save(
        self,
        *entries: tuple[str, dict[str, Any]],
        url: str = "https://x.test/1",
        body: str | None = None,
        policy: str = "smart_merge",
        **params: Any,
    ) -> Any:
        body = body or _body(url)
        places: dict[str, Any] = {"areas": {"other": []}, "points": [], "needs_review": []}
        for bucket, entry in entries:
            (places["areas"]["other"] if bucket == "areas" else places[bucket]).append(entry)
        with Session(self.engine) as session:
            result = persist_from_consolidated(
                session,
                project_id=self.project_id,
                graph_id="g",
                run_id=self.run_id,
                consolidated={"url": url, "text": body, "places": places},
                db_output_params={
                    "canonicalization_mode": "rules",
                    "reconciliation_policy": policy,
                    **params,
                },
            )
            session.commit()
        return result

    def run(
        self,
        model: _Model,
        *names: tuple[str, str],
        url: str = "https://x.test/1",
        body: str | None = None,
        policy: str = "smart_merge",
    ) -> Any:
        places = self.extract(model, *names, url=url, body=body)
        return self.save(
            *(self.entry(place) for place in places), url=url, body=body, policy=policy
        )

    def undo(self, name_key: str) -> None:
        self.sql(
            "UPDATE stylebook_place_name_answer SET status = 'undone' "
            "WHERE organization_id = :o AND name_key = :key RETURNING id",
            key=name_key,
        )

    def places(self, url: str = "https://x.test/1") -> list[tuple[Any, ...]]:
        """Name, status, state, and review flag of each live mention of a story."""
        return self.sql(
            "SELECT l.name, l.status, "
            "l.source_details_json->'place_extract_components'->'state'->>'abbr', m.needs_review "
            "FROM substrate_location_mention m JOIN substrate_location l ON l.id = m.location_id "
            "JOIN substrate_article a ON a.id = m.article_id "
            "WHERE a.project_id = :p AND a.url = :url AND NOT m.deleted ORDER BY l.id",
            url=url,
        )

    def reasons(self) -> list[str | None]:
        return self.sql(
            "SELECT review_reason FROM substrate_place_name_answer_use "
            "WHERE project_id = :p ORDER BY id"
        )

    def sources(self) -> list[tuple[str, bool]]:
        return self.sql(
            "SELECT s.original_name, s.use_id IS NOT NULL FROM substrate_location_mention_source s "
            "JOIN substrate_location_mention m ON m.id = s.mention_id "
            "JOIN substrate_article a ON a.id = m.article_id WHERE a.project_id = :p "
            "ORDER BY s.original_name"
        )


@pytest.fixture
def newsroom(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Newsroom]:
    engine = make_test_engine(_DATABASE_URL, pool_size=25)
    room = _Newsroom(engine)
    monkeypatch.setattr("backfield_db.session.get_engine", lambda: engine)
    monkeypatch.setenv(FALLBACK_ORGANIZATION_ENV, room.slug)
    # The fallback is on only when both destinations of the notices are set.
    monkeypatch.setenv(notice_settings.ORGANIZATION_ENV, room.slug)
    monkeypatch.setenv(notice_settings.SNS_TOPIC_ENV, "arn:aws:sns:us-east-1:123456789012:test")
    monkeypatch.setenv(
        notice_settings.SLACK_WEBHOOK_ENV, "https://hooks.slack.com/services/T0/B0/not-a-secret"
    )
    yield room
    with Session(engine) as session:
        delete_project(session, room.project_id)
        session.commit()
    leftovers = room.sql("SELECT id FROM substrate_place_name_answer_use WHERE project_id = :p")
    room.sql("DELETE FROM backfield_workspace WHERE organization_id = :o")
    room.sql(
        "DELETE FROM stylebook_activity WHERE stylebook_id IN "
        "(SELECT id FROM stylebook WHERE organization_id = :o)"
    )
    room.sql("DELETE FROM stylebook WHERE organization_id = :o")
    room.sql("DELETE FROM backfield_organization WHERE id = :o")
    assert leftovers == []


_CITY = ("Los Angeles, Calif.", "city")


def test_an_answered_place_adds_marked_rows_and_a_use_record(newsroom: _Newsroom) -> None:
    newsroom.run(_Model(_CALIF, _CALIF_CHECK), _CITY)

    assert newsroom.places() == [("Los Angeles, CA", "provisional", "CA", False)]
    [use] = newsroom.sql(
        "SELECT u.original_name, u.added_mention, u.added_location, u.answer_id = s.id, "
        "u.story_code, u.spelling_code, u.sentence, l.added_by_place_answer, "
        "m.added_by_place_answer FROM substrate_place_name_answer_use u "
        "JOIN stylebook_place_name_answer s ON s.organization_id = :o "
        "JOIN substrate_location l ON l.id = u.location_id "
        "JOIN substrate_location_mention m ON m.id = u.mention_id WHERE u.project_id = :p"
    )
    assert use == (
        "Los Angeles, Calif.",
        True,
        True,
        True,
        "US-CA",
        "US-CA",
        _body("https://x.test/1"),
        True,
        True,
    )
    assert newsroom.sources() == [("Los Angeles, Calif.", True)]
    assert newsroom.sql("SELECT id FROM substrate_location_cache WHERE project_id = :p") == []


def test_an_answer_lists_every_row_that_it_added(newsroom: _Newsroom) -> None:
    [place] = newsroom.extract(
        _Model({"Zoo, Los Angeles, Calif.": ("US-CA", "Calif.")}, _CALIF_CHECK),
        ("Zoo, Los Angeles, Calif.", "place"),
    )
    newsroom.save(newsroom.entry(place, point=_LA, admin={"country": "US", "state": "CA"}))

    [(location, mention, record)] = newsroom.sql(
        "SELECT u.location_id, u.mention_id, u.canonical_id "
        "FROM substrate_place_name_answer_use u JOIN stylebook_place_name_answer a "
        "ON a.id = u.answer_id WHERE a.organization_id = :o AND a.name_key = 'calif' "
        "AND u.added_location AND u.added_mention AND u.added_canonical"
    )
    assert newsroom.sql("SELECT id FROM substrate_location WHERE project_id = :p") == [location]
    assert newsroom.sql(
        "SELECT added_by_place_answer FROM stylebook_location_canonical WHERE id = :id", id=record
    ) == [True]
    assert mention


def test_two_names_of_one_place_give_one_mention_with_two_sources(newsroom: _Newsroom) -> None:
    newsroom.run(_Model(_CALIF, _CALIF_CHECK), ("Los Angeles, CA", "city"), _CITY)

    assert newsroom.places() == [("Los Angeles, CA", "provisional", "CA", False)]
    assert newsroom.sources() == [("Los Angeles, CA", False), ("Los Angeles, Calif.", True)]

    newsroom.run(_Model({}), ("Los Angeles, CA", "city"))
    assert newsroom.sources() == [("Los Angeles, CA", False)], "a new run replaces the sources"
    assert len(newsroom.reasons()) == 1, "the use record stays"


def test_a_new_run_with_the_same_result_keeps_its_use_record(newsroom: _Newsroom) -> None:
    model = _Model(_CALIF, _CALIF_CHECK)
    newsroom.run(model, _CITY)
    newsroom.run(model, _CITY)

    assert newsroom.reasons() == [None]
    assert model.calls == 2


@pytest.mark.parametrize("policy", ["smart_merge", "add_only", "replace"])
def test_a_new_run_replaces_the_sources_with_each_policy(newsroom: _Newsroom, policy: str) -> None:
    newsroom.run(_Model({}), ("Los Angeles, CA", "city"))

    newsroom.run(_Model(_CALIF, _CALIF_CHECK), _CITY, policy=policy)

    assert newsroom.sources() == [("Los Angeles, Calif.", True)]


def test_a_mention_that_only_an_editor_keeps_has_no_source(newsroom: _Newsroom) -> None:
    newsroom.run(_Model(_CALIF, _CALIF_CHECK), _CITY)
    newsroom.sql(
        "UPDATE substrate_location_mention SET edited = true WHERE article_id IN "
        "(SELECT id FROM substrate_article WHERE project_id = :p) RETURNING id"
    )

    newsroom.run(_Model({}), ("Boston, MA", "city"))

    assert [name for name, *_ in newsroom.places()] == ["Los Angeles, CA", "Boston, MA"]
    assert newsroom.sources() == [("Boston, MA", False)]


def test_a_review_says_the_reason_of_the_last_run_and_keeps_both_results(
    newsroom: _Newsroom,
) -> None:
    newsroom.run(_Model(_CALIF, {"Calif.": "US-CO"}), _CITY)
    newsroom.run(_Model(_CALIF, {"Calif.": "US-NV"}), _CITY)
    newsroom.run(_Model({_CITY[0]: TimeoutError()}), _CITY)

    assert newsroom.sql(
        "SELECT review_reason, spelling_code FROM substrate_place_name_answer_use "
        "WHERE project_id = :p ORDER BY id"
    ) == [
        ("spelling_not_confirmed", "US-CO"),
        ("spelling_not_confirmed", "US-NV"),
        ("model_call_failed", None),
    ]
    assert newsroom.sql(
        "SELECT canonical_review_reasons_json->0->>'reason' FROM substrate_location "
        "WHERE project_id = :p"
    ) == ["model_call_failed"]


def test_an_answer_is_found_again_after_the_url_changed(newsroom: _Newsroom) -> None:
    """The first run stopped before it saved the article, so only the id joins the two."""
    keys = [
        story_keys(
            session,
            project_id=newsroom.project_id,
            identity=resolve_article_identity(
                session,
                project_id=newsroom.project_id,
                payload={"url": url, "publication": "P", "entry_id": "7"},
                text="t",
                processed_item_id=None,
            ),
        )
        for url in ("https://x.test/a", "https://x.test/b")
        for session in [Session(newsroom.engine)]
    ]

    assert keys[0][0] == keys[1][0]


def test_an_undone_answer_is_found_after_the_story_changed_its_id_and_its_url(
    newsroom: _Newsroom,
) -> None:
    """The article row has neither of the old names any more. The use records do."""
    newsroom.run(_Model({"Columbia": ("US-MD", "none")}), ("Columbia", "city"))
    newsroom.undo("columbia")
    newsroom.sql(
        "UPDATE substrate_article SET url = 'https://x.test/new', external_source = 'P', "
        "external_id = '7' WHERE project_id = :p RETURNING id"
    )

    [place] = newsroom.extract(_Model({}), ("Columbia", "city"), url="https://x.test/new")

    assert place["place_name_fallback"]["review_reason"] == "answer_undone"


def test_a_row_that_is_linked_to_a_record_of_another_state_is_not_used(
    newsroom: _Newsroom,
) -> None:
    [ruled] = newsroom.extract(_Model({}), ("Zoo, Los Angeles, CA", "place"))
    newsroom.save(
        newsroom.entry(ruled, point=_LA, admin={"country": "US", "state": "CA"}),
        url="https://x.test/0",
    )
    newsroom.sql(
        "UPDATE stylebook_location_canonical SET subdivision_code = 'TX' WHERE stylebook_id IN "
        "(SELECT id FROM stylebook WHERE organization_id = :o) RETURNING id"
    )
    name = "Zoo, Los Angeles, Calif."
    [place] = newsroom.extract(_Model({name: ("US-CA", "Calif.")}, _CALIF_CHECK), (name, "place"))

    newsroom.save(newsroom.entry(place, point=_LA, admin={"country": "US", "state": "CA"}))

    [(added, state)] = newsroom.sql(
        "SELECT u.added_location, c.subdivision_code FROM substrate_place_name_answer_use u "
        "LEFT JOIN stylebook_location_canonical c ON c.id = u.canonical_id "
        "WHERE u.project_id = :p"
    )
    assert added is True
    assert state != "TX"


@dataclass(frozen=True)
class _Prepared:
    location: Any = None
    model: str = "m"
    model_config_id: str | None = None
    prompt: str = "p"


def test_the_text_of_an_old_run_goes_when_a_rule_waits_for_a_model(
    newsroom: _Newsroom, monkeypatch: pytest.MonkeyPatch
) -> None:
    newsroom.run(_Model({}), ("Los Angeles, CA", "city"), body="The old text.")
    asked: list[int] = []

    def answers(session: Session, questions: list[Any]) -> list[None]:
        session.commit()
        asked.append(len(questions))
        return [None for _ in questions]

    monkeypatch.setattr(
        location_handler, "plan_requires_llm_canonical_adjudication", lambda *_: True
    )
    monkeypatch.setattr(
        location_handler, "prepare_location_adjudication", lambda *_a, **_k: _Prepared()
    )
    monkeypatch.setattr(
        location_handler, "resolve_location_adjudication_plan", lambda plan, **_k: plan
    )
    monkeypatch.setattr(location_handler, "answers_from_model", answers)
    body = "The new text."
    places = newsroom.extract(
        _Model(_CALIF, _CALIF_CHECK), ("Los Angeles, CA", "city"), _CITY, body=body
    )

    newsroom.save(
        *(newsroom.entry(place) for place in places),
        body=body,
        canonicalization_mode="ai_assisted",
        adjudication_model="m",
    )

    texts = newsroom.sql(
        "SELECT DISTINCT o.mention_text FROM substrate_location_mention_occurrence o "
        "JOIN substrate_location_mention m ON m.id = o.location_mention_id "
        "JOIN substrate_article a ON a.id = m.article_id "
        "WHERE a.project_id = :p AND NOT o.suppressed"
    )
    assert asked == [1], "the rule entry must wait for a model"
    assert texts == [body]
    assert newsroom.sources() == [("Los Angeles, CA", False), ("Los Angeles, Calif.", True)]


def test_a_run_with_no_places_keeps_the_old_ones_and_their_sources(newsroom: _Newsroom) -> None:
    newsroom.run(_Model(_CALIF, _CALIF_CHECK), _CITY)

    newsroom.save()

    assert [name for name, *_ in newsroom.places()] == ["Los Angeles, CA"]
    assert newsroom.sources() == [("Los Angeles, Calif.", True)]


@pytest.mark.parametrize(
    ("names", "params"),
    [
        ([("Los Angeles, CA", "city"), _CITY], {"stylebook_matching_enabled": False}),
        ([_CITY, ("Los Angeles, Cali", "city")], {"policy": "add_only"}),
    ],
)
def test_each_name_of_a_place_keeps_its_own_text(
    newsroom: _Newsroom, names: list[tuple[str, str]], params: dict[str, Any]
) -> None:
    model = _Model(
        {**_CALIF, "Los Angeles, Cali": ("US-CA", "Cali")}, {**_CALIF_CHECK, "Cali": "US-CA"}
    )
    entries = []
    for number, place in enumerate(newsroom.extract(model, *names)):
        bucket, entry = newsroom.entry(place)
        entries.append((bucket, {**entry, "mentions": [{"text": f"Text {number}."}]}))

    newsroom.save(*entries, **params)

    assert sorted(
        newsroom.sql(
            "SELECT o.mention_text FROM substrate_location_mention_occurrence o "
            "JOIN substrate_location_mention m ON m.id = o.location_mention_id "
            "JOIN substrate_article a ON a.id = m.article_id "
            "WHERE a.project_id = :p AND NOT o.suppressed"
        )
    ) == ["Text 0.", "Text 1."]


def test_a_save_with_the_same_name_solves_nothing(newsroom: _Newsroom, editor: TestClient) -> None:
    newsroom.run(_Model({"Columbia": ("not sure", "none")}), ("Columbia", "city"))
    [place] = newsroom.sql("SELECT id FROM substrate_location WHERE project_id = :p")

    response = editor.patch(
        f"/v1/locations/{place}?project_slug={newsroom.slug}", json={"name": "Columbia"}
    )

    assert response.status_code == 200, response.text
    assert newsroom.places() == [("Columbia", "needs_review", None, True)]


def test_an_existing_place_row_keeps_every_value(newsroom: _Newsroom) -> None:
    newsroom.run(_Model({}), ("Los Angeles, CA", "city"), url="https://x.test/0")
    every = "SELECT to_jsonb(l)::text FROM substrate_location l WHERE project_id = :p"
    aliases = (
        "SELECT to_jsonb(a)::text FROM stylebook_location_alias a "
        "JOIN stylebook_location_canonical c ON c.id = a.location_canonical_id "
        "JOIN stylebook s ON s.id = c.stylebook_id WHERE s.organization_id = :o ORDER BY a.id"
    )
    before, aliases_before = newsroom.sql(every), newsroom.sql(aliases)

    newsroom.run(_Model(_CALIF, _CALIF_CHECK), _CITY)

    assert newsroom.sql(every) == before
    assert newsroom.sql(aliases) == aliases_before
    [added] = newsroom.sql(
        "SELECT added_location FROM substrate_place_name_answer_use WHERE project_id = :p"
    )
    assert added is False


def test_a_row_with_the_same_name_in_another_city_is_not_used(newsroom: _Newsroom) -> None:
    newsroom.run(_Model({}), ("Los Angeles, CA", "city"), url="https://x.test/0")
    newsroom.sql(
        "UPDATE substrate_location SET source_details_json = jsonb_set("
        "source_details_json::jsonb, '{place_extract_components,city}', '\"Elsewhere\"')::json "
        "WHERE project_id = :p RETURNING id"
    )

    newsroom.run(_Model(_CALIF, _CALIF_CHECK), _CITY)

    assert len(newsroom.sql("SELECT id FROM substrate_location WHERE project_id = :p")) == 2


def test_a_cache_row_with_another_state_has_no_effect(newsroom: _Newsroom) -> None:
    newsroom.sql(
        "INSERT INTO substrate_location_cache (project_id, query_text, normalized_query, "
        "query_fingerprint, location_name, location_type, geometry_json) VALUES (:p, "
        "'Los Angeles, CA', 'los angeles, ca', 'f', 'Los Angeles, TX', 'city', '{}') RETURNING id"
    )
    every = "SELECT to_jsonb(c)::text FROM substrate_location_cache c WHERE project_id = :p"
    before = newsroom.sql(every)

    newsroom.run(_Model(_CALIF, _CALIF_CHECK), _CITY)

    assert newsroom.places()[0][2] == "CA"
    assert newsroom.sql(every) == before


def test_a_county_is_linked_to_its_outline(newsroom: _Newsroom) -> None:
    model = _Model({"Balto. Co., MD": ("24005", "Balto. Co.")}, {"Balto. Co.": "24005"})
    [place] = newsroom.extract(model, ("Balto. Co., MD", "county"))

    newsroom.save(newsroom.entry(place, county="24005"))

    assert newsroom.sql(
        "SELECT b.external_id FROM substrate_location l JOIN backfield_boundary b "
        "ON b.id = l.boundary_id WHERE l.project_id = :p"
    ) == ["24005"]


def test_a_county_with_the_name_and_another_outline_goes_to_review(newsroom: _Newsroom) -> None:
    model = _Model({"Balto. Co., MD": ("24005", "Balto. Co.")}, {"Balto. Co.": "24005"})
    [ruled] = newsroom.extract(_Model({}), ("Baltimore County, MD", "county"))
    newsroom.save(newsroom.entry(ruled, county="24510"), url="https://x.test/0")
    [place] = newsroom.extract(model, ("Balto. Co., MD", "county"))

    newsroom.save(newsroom.entry(place, county="24005"))

    assert newsroom.reasons() == ["same_name_with_another_boundary"]


@pytest.mark.parametrize(
    ("admin", "reason"),
    [
        ({"country": "US", "state": "CA"}, None),
        ({"country": "US", "state": "NV"}, "point_in_another_state_or_country"),
        ({"country": "MX", "state": ""}, "point_in_another_state_or_country"),
        (None, "point_state_or_country_unknown"),
    ],
)
def test_a_point_must_be_in_the_state_of_the_answer(
    newsroom: _Newsroom, admin: dict[str, str] | None, reason: str | None
) -> None:
    name = "Zoo, Los Angeles, Calif."
    [place] = newsroom.extract(_Model({name: ("US-CA", "Calif.")}, _CALIF_CHECK), (name, "place"))

    newsroom.save(newsroom.entry(place, point=_LA, admin=admin))

    assert newsroom.reasons() == [reason]
    [(saved_name, _status, state, in_review)] = newsroom.places()
    assert (state, in_review) == (("CA", False) if reason is None else (None, True))
    if reason:
        assert saved_name == name
        assert newsroom.sql(
            "SELECT status FROM stylebook_place_name_answer WHERE organization_id = :o"
        ) == ["active"], "the learned spelling stays"


def test_the_point_of_an_existing_row_is_checked_too(newsroom: _Newsroom) -> None:
    """The mention would use the point of that row, and nobody knows its state."""
    [ruled] = newsroom.extract(_Model({}), ("Zoo, Los Angeles, CA", "place"))
    newsroom.save(newsroom.entry(ruled, point=[-100.0, 40.0]), url="https://x.test/0")
    name = "Zoo, Los Angeles, Calif."
    [place] = newsroom.extract(_Model({name: ("US-CA", "Calif.")}, _CALIF_CHECK), (name, "place"))

    newsroom.save(newsroom.entry(place, point=_LA, admin={"country": "US", "state": "CA"}))

    assert newsroom.reasons() == ["point_state_or_country_unknown"]


@pytest.mark.parametrize("policy", ["smart_merge", "replace"])
def test_a_failed_model_sends_the_place_to_review_and_the_run_succeeds(
    newsroom: _Newsroom, policy: str
) -> None:
    """Also when the story had a shape for the place before, and a replace would lose it."""
    [ruled] = newsroom.extract(_Model({}), ("Zoo, Los Angeles, CA", "place"))
    newsroom.save(newsroom.entry(ruled, point=_LA))

    newsroom.run(_Model({_CITY[0]: TimeoutError()}), _CITY, policy=policy)

    assert newsroom.places() == [(_CITY[0], "needs_review", None, True)]
    assert newsroom.reasons() == ["model_call_failed"]


def test_two_stories_with_one_unresolved_name_have_two_places(newsroom: _Newsroom) -> None:
    model = _Model({"Columbia": ("not sure", "none")})
    newsroom.run(model, ("Columbia", "city"))
    newsroom.run(model, ("Columbia", "city"), url="https://x.test/2")
    newsroom.run(model, ("Columbia", "city"), url="https://x.test/2")

    assert len(newsroom.sql("SELECT id FROM substrate_location WHERE project_id = :p")) == 2


def test_the_rules_never_find_a_place_that_waits_for_review(newsroom: _Newsroom) -> None:
    newsroom.run(_Model({"Columbia": ("not sure", "none")}), ("Columbia", "city"))
    os.environ[FALLBACK_ORGANIZATION_ENV] = ""

    newsroom.run(_Model({}), ("Columbia", "city"), url="https://x.test/2")

    assert len(newsroom.sql("SELECT id FROM substrate_location WHERE project_id = :p")) == 2


def _rename(client: TestClient, place_id: int, slug: str) -> Any:
    return client.patch(
        f"/v1/locations/{place_id}?project_slug={slug}", json={"name": "Columbia, MD"}
    )


def _draw(client: TestClient, place_id: int, slug: str) -> Any:
    return client.patch(
        f"/v1/locations/{place_id}/geometry?project_slug={slug}",
        json={"geometry_json": {"type": "Point", "coordinates": [-76.86, 39.2]}},
    )


def _create_a_record(client: TestClient, place_id: int, slug: str) -> Any:
    return client.post(
        f"/v1/candidates/{place_id}/accept?project_slug={slug}",
        json={"create_new": True, "name": "Columbia, MD"},
    )


@pytest.fixture
def editor(newsroom: _Newsroom, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    from stylebook_api.deps import get_auth, get_session
    from stylebook_api.entities.location import locations
    from stylebook_api.main import app

    monkeypatch.setattr(locations, "enqueue_semantic_reindex_for_entity", lambda *_a, **_k: None)

    def one_session() -> Iterator[Session]:
        with Session(newsroom.engine) as session:
            yield session

    app.dependency_overrides[get_session] = one_session
    app.dependency_overrides[get_auth] = lambda: {
        "type": "session",
        "user": BackfieldUser(id=1, email="e@example.com", password_hash="x"),
        "token_data": {},
        "organization_id": newsroom.organization_id,
        "org_role": "org_admin",
        "is_admin": True,
    }
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_session, None)
        app.dependency_overrides.pop(get_auth, None)


@pytest.mark.parametrize("policy", ["smart_merge", "replace"])
@pytest.mark.parametrize("solve", [_rename, _draw, _create_a_record])
def test_a_solved_review_stays_and_a_later_one_makes_a_new_place(
    newsroom: _Newsroom, editor: TestClient, solve: Callable[..., Any], policy: str
) -> None:
    model = _Model({"Columbia": ("not sure", "none")})
    newsroom.run(model, ("Columbia", "city"))
    [solved] = newsroom.sql("SELECT id FROM substrate_location WHERE project_id = :p")

    response = solve(editor, solved, newsroom.slug)
    assert response.status_code == 200, response.text
    newsroom.run(model, ("Columbia", "city"), policy=policy)

    live = newsroom.sql(
        "SELECT m.location_id = :solved, m.needs_review, u.kept_mention_id = m.id "
        "FROM substrate_location_mention m JOIN substrate_place_name_answer_use u "
        "ON u.mention_id = m.id WHERE u.project_id = :p AND NOT m.deleted ORDER BY u.id",
        solved=solved,
    )
    assert live == [(True, False, True), (False, True, None)]


def test_an_answer_that_is_undone_before_the_save_is_not_used(
    newsroom: _Newsroom, monkeypatch: pytest.MonkeyPatch
) -> None:
    [place] = newsroom.extract(_Model(_CALIF, _CALIF_CHECK), _CITY)
    newsroom.undo("calif")
    monkeypatch.setenv(FALLBACK_ORGANIZATION_ENV, "")

    newsroom.save(newsroom.entry(place))

    assert newsroom.reasons() == ["answer_undone"]
    assert newsroom.places() == [("Los Angeles, Calif.", "needs_review", None, True)]


def test_an_undone_older_answer_counts_against_a_newer_one(newsroom: _Newsroom) -> None:
    """The undo waits for its lock while the story, with a new text, is being saved."""
    newsroom.run(_Model({"Columbia": ("US-MD", "none")}), ("Columbia", "city"))
    [place] = newsroom.extract(
        _Model({"Columbia": ("US-SC", "none")}), ("Columbia", "city"), body="A new text."
    )
    held, started = threading.Event(), threading.Event()

    def undo() -> None:
        with Session(newsroom.engine) as session:
            hold_place_writes(session, organization_id=newsroom.organization_id)
            held.set()
            started.wait(10)
            time.sleep(0.3)
            session.execute(
                text(
                    "UPDATE stylebook_place_name_answer SET status = 'undone' "
                    "WHERE organization_id = :o AND code = 'US-MD'"
                ),
                {"o": newsroom.organization_id},
            )
            session.commit()

    with ThreadPoolExecutor(1) as pool:
        undone = pool.submit(undo)
        assert held.wait(10)
        started.set()
        newsroom.save(newsroom.entry(place), body="A new text.")
        undone.result(10)

    assert newsroom.reasons()[-1] == "answer_undone"
    assert newsroom.places() == [("Columbia", "needs_review", None, True)]


def _at_the_same_time(count: int, work: Callable[[int], None]) -> None:
    barrier = threading.Barrier(count)

    def one(index: int) -> None:
        barrier.wait(30)
        work(index)

    with ThreadPoolExecutor(count) as pool:
        for done in [pool.submit(one, index) for index in range(count)]:
            done.result(60)


def test_twenty_stories_at_the_same_time_learn_one_spelling(newsroom: _Newsroom) -> None:
    model = _Model(_CALIF, _CALIF_CHECK)

    _at_the_same_time(20, lambda i: newsroom.run(model, _CITY, url=f"https://x.test/{i}"))

    [answer] = newsroom.sql("SELECT id FROM stylebook_place_name_answer WHERE organization_id = :o")
    uses = newsroom.sql(
        "SELECT answer_id FROM substrate_place_name_answer_use WHERE project_id = :p"
    )
    assert uses == [answer] * 20
    assert len(newsroom.sql("SELECT id FROM substrate_location WHERE project_id = :p")) == 1


def test_two_stories_with_different_codes_save_one(newsroom: _Newsroom) -> None:
    names = ["Macon, Geo.", "Tbilisi, Geo."]
    codes = ["US-GA", "GE"]
    both_asked = threading.Barrier(2)

    def run(index: int) -> None:
        inner = _Model({names[index]: (codes[index], "Geo.")}, {"Geo.": codes[index]})

        def model(prompt: str, system: str) -> str:
            if "Term as written" in prompt:
                both_asked.wait(20)
            return inner(prompt, system)

        newsroom.run(model, (names[index], "city"), url=f"https://x.test/{index}")  # type: ignore[arg-type]

    _at_the_same_time(2, run)

    assert (
        len(newsroom.sql("SELECT id FROM stylebook_place_name_answer WHERE organization_id = :o"))
        == 1
    )
    assert sorted(newsroom.reasons(), key=str) == [None, "spelling_has_another_meaning"]


class _Stopped(Exception):
    pass


def test_a_worker_that_stops_after_its_first_transaction_leaves_complete_places(
    newsroom: _Newsroom, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question to a model about another place commits the first part of the story."""

    def stop(session: Session, _questions: Any) -> Any:
        session.commit()
        raise _Stopped

    monkeypatch.setattr(
        location_handler, "plan_requires_llm_canonical_adjudication", lambda *_: True
    )
    monkeypatch.setattr(
        location_handler,
        "prepare_location_adjudication",
        lambda *_a, **_k: SimpleNamespace(model="m", model_config_id=None, prompt="p"),
    )
    monkeypatch.setattr(location_handler, "answers_from_model", stop)
    places = newsroom.extract(_Model(_CALIF, _CALIF_CHECK), ("Boston, MA", "city"), _CITY)

    with pytest.raises(_Stopped):
        newsroom.save(
            *(newsroom.entry(place) for place in places),
            canonicalization_mode="ai_assisted",
            adjudication_model="m",
        )

    marked = newsroom.sql(
        "SELECT id FROM substrate_location WHERE project_id = :p AND added_by_place_answer"
    )
    assert len(marked) == 1
    assert (
        newsroom.sql(
            "SELECT location_id FROM substrate_place_name_answer_use "
            "WHERE project_id = :p AND added_location"
        )
        == marked
    )
    assert newsroom.sources() == [("Los Angeles, Calif.", True)]


def test_an_answer_is_kept_when_the_run_fails_later(newsroom: _Newsroom) -> None:
    newsroom.extract(_Model(_CALIF, _CALIF_CHECK), _CITY)

    assert newsroom.sql(
        "SELECT code FROM stylebook_place_name_answer WHERE organization_id = :o"
    ) == ["US-CA"]


@pytest.mark.parametrize("slug", ["", "another-newsroom"])
def test_the_setting_names_one_organization(
    newsroom: _Newsroom, monkeypatch: pytest.MonkeyPatch, slug: str
) -> None:
    monkeypatch.setenv(FALLBACK_ORGANIZATION_ENV, slug)
    model = _Model({})

    [place] = newsroom.extract(model, _CITY)

    assert model.calls == 0
    assert "place_name_fallback" not in place
