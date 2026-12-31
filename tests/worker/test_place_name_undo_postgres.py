"""Undo a saved place name answer, and the page that lists the answers.

The stories go through the extraction step and the save, as in
``test_place_name_fallback_postgres``, and an editor undoes the answers with the routes of the
Stylebook. These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with PostGIS,
migrated to head.
"""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from backfield_db import StylebookActivity, SubstrateLocationSemanticDocument
from backfield_entities.entities.location import place_name_undo
from backfield_entities.entities.location.place_name_undo import undo_answer
from backfield_entities.geo.place_write_lock import hold_place_writes
from backfield_entities.ingest.article_external_identity import same_story
from backfield_entities.ingest.semantic_indexing.sync import sync_semantic_documents_for_article
from fastapi.testclient import TestClient
from sqlmodel import Session, select
from stylebook_api.deps import get_auth
from stylebook_api.main import app
from stylebook_api.routers import stylebook_place_names
from worker.semantic_indexing import embed
from worker.semantic_indexing.reindex import run_waiting_rebuilds
from worker.substrate.entities.location import handler as location_handler

from tests.project_helpers import dispose_test_engines  # noqa: F401 (autouse fixture)
from tests.worker.test_place_name_fallback_postgres import (
    _CALIF,
    _CALIF_CHECK,
    _CITY,
    _DATABASE_URL,
    _LA,
    _body,
    _Model,
    _Newsroom,
    _Prepared,
    editor,  # noqa: F401 (fixture)
    newsroom,  # noqa: F401 (fixture)
)

pytestmark = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_ONE, _TWO, _THREE = ("https://x.test/1", "https://x.test/2", "https://x.test/3")
_RULE_LA = ("Los Angeles, CA", "city")
_COLUMBIA = ("Columbia", "city")
_MARYLAND = _Model({"Columbia": ("US-MD", "none")})


def _learn() -> _Model:
    return _Model(_CALIF, _CALIF_CHECK)


class _Desk:
    """An editor at the page."""

    def __init__(
        self, room: _Newsroom, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.room, self.client = room, client
        [self.book] = room.sql("SELECT slug FROM stylebook WHERE organization_id = :o LIMIT 1")
        self.base = f"/v1/stylebooks/{self.book}/place-names"
        self.jobs: list[dict[str, Any]] = []
        monkeypatch.setattr(
            stylebook_place_names,
            "enqueue_semantic_reindex",
            lambda **values: self.jobs.append(values),
        )
        room.sql(
            "INSERT INTO backfield_user (id, email, password_hash) "
            "VALUES (1, 'e@example.com', 'x') ON CONFLICT DO NOTHING RETURNING id"
        )
        room.sql(
            "SELECT setval(pg_get_serial_sequence('backfield_user', 'id'), "
            "(SELECT max(id) FROM backfield_user))"
        )

    def answer(self, name_key: str) -> int:
        [found] = self.room.sql(
            "SELECT id FROM stylebook_place_name_answer WHERE organization_id = :o "
            "AND name_key = :key AND status = 'active' ORDER BY id DESC LIMIT 1",
            key=name_key,
        )
        return int(found)

    def preview(self, answer_id: int) -> dict[str, Any]:
        response = self.client.post(f"{self.base}/answers/{answer_id}/undo-preview")
        assert response.status_code == 200, response.text
        return response.json()

    def undo(self, name_key: str) -> dict[str, Any]:
        """Undo as the page does it: the preview says what the undo then does."""
        answer_id = self.answer(name_key)
        before = self.preview(answer_id)
        assert self.room.sql(
            "SELECT status FROM stylebook_place_name_answer WHERE id = :id", id=answer_id
        ) == ["active"], "a preview changes nothing"
        response = self.client.post(f"{self.base}/answers/{answer_id}/undo")
        assert response.status_code == 200, response.text
        result = response.json()
        assert _shape(result) == _shape(before)
        return result


def _shape(result: dict[str, Any]) -> dict[str, Any]:
    """Without the ids of new rows: a preview takes numbers that the undo does not get again."""
    return {
        **result,
        "for_review": [
            {k: v for k, v in item.items() if k != "id"} for item in result["for_review"]
        ],
    }


def _names(items: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return sorted((item["kind"], item["name"]) for item in items)


def _why(result: dict[str, Any]) -> list[tuple[str, str]]:
    return sorted((item["kind"], item["why"]) for item in result["kept"])


@pytest.fixture
def desk(
    newsroom: _Newsroom,  # noqa: F811
    editor: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> _Desk:
    return _Desk(newsroom, editor, monkeypatch)


def _live(room: _Newsroom, url: str = _ONE) -> list[tuple[str, bool]]:
    return sorted((name, review) for name, _status, _state, review in room.places(url))


def _marked(room: _Newsroom) -> list[str]:
    return room.sql(
        "SELECT name FROM substrate_location WHERE project_id = :p AND added_by_place_answer "
        "ORDER BY name"
    )


_COMPARED = {
    "places": "SELECT id, name, normalized_name, location_type, status, "
    "stylebook_location_canonical_id, canonical_link_status, geometry_json::text, boundary_id, "
    "source_kind, identity_fingerprint, external_id FROM substrate_location "
    "WHERE project_id = :p ORDER BY id",
    "mentions": "SELECT m.id, m.location_id, m.nature, m.extent, m.needs_review, m.edited, "
    "m.added FROM substrate_location_mention m JOIN substrate_location l ON l.id = m.location_id "
    "WHERE l.project_id = :p AND NOT m.deleted ORDER BY m.id",
    "records": "SELECT c.id, c.label, c.boundary_id, c.geometry_json::text, c.status "
    "FROM stylebook_location_canonical c JOIN stylebook s ON s.id = c.stylebook_id "
    "WHERE s.organization_id = :o ORDER BY c.id",
    "aliases": "SELECT a.location_canonical_id, a.alias_text, a.provenance, a.suppressed "
    "FROM stylebook_location_alias a JOIN stylebook_location_canonical c "
    "ON c.id = a.location_canonical_id JOIN stylebook s ON s.id = c.stylebook_id "
    "WHERE s.organization_id = :o ORDER BY a.id",
    "cache": "SELECT id, normalized_query FROM substrate_location_cache WHERE project_id = :p "
    "ORDER BY id",
    "search": "SELECT location_id, location_mention_id, search_text "
    "FROM substrate_location_semantic_document WHERE project_id = :p AND active "
    "ORDER BY location_mention_id, search_text",
}


def _snapshot(room: _Newsroom) -> dict[str, list[Any]]:
    return {name: room.sql(statement) for name, statement in _COMPARED.items()}


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """An embedding provider. ``before_answer`` runs while it works."""
    state = SimpleNamespace(before_answer=None, fail_next=False, texts=[])

    def answer(_session: Session, *, texts: list[str], **_kwargs: object) -> object:
        state.texts.append(list(texts))
        step, state.before_answer = state.before_answer, None
        if step is not None:
            step()
        vector, error = ([0.1, 0.2], None) if not state.fail_next else (None, "Broken")
        state.fail_next = False
        return SimpleNamespace(
            items=[SimpleNamespace(vector=vector, error_class=error) for _ in texts],
            litellm_model="test",
            dimensions=2,
            batch_error=None,
            batch_error_class=None,
        )

    monkeypatch.setattr(embed, "embed_texts_for_model_config", answer)
    monkeypatch.setattr(
        embed, "resolve_semantic_embedding_model_config_id", lambda *_args: "config"
    )
    return state


def _index(room: _Newsroom, url: str = _ONE) -> int:
    [article_id] = room.sql(
        "SELECT id FROM substrate_article WHERE project_id = :p AND url = :url", url=url
    )
    with Session(room.engine) as session:
        sync_semantic_documents_for_article(
            session, project_id=room.project_id, article_id=article_id, entity_types=("location",)
        )
        session.commit()
    return int(article_id)


def _rebuild(room: _Newsroom) -> int:
    with Session(room.engine) as session:
        return run_waiting_rebuilds(session, room.project_id)


# --- the list ---------------------------------------------------------------------------------


def test_the_page_lists_a_spelling_with_its_story_and_its_uses(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY)
    desk.room.run(_Model({}), _CITY, url=_TWO)

    page = desk.client.get(f"{desk.base}/answers").json()

    [item] = page["items"]
    assert (page["total"], page["learning"]) == (1, True)
    assert (item["name"], item["full_name"]) == ("Calif.", "Los Angeles, Calif.")
    assert (item["part"], item["meaning"], item["story_count"]) == ("state", "California", 2)
    assert item["known_spellings"] == ["CA", "California"]
    assert item["story"]["url"] == _ONE
    assert item["sentence"] == "The story of https://x.test/1."
    assert item["created_at"] and not item["undone"]
    one = desk.client.get(f"{desk.base}/answers/{item['id']}").json()
    assert one == {"item": item, "learning": True, "off_reason": None}

    desk.undo("calif")

    [item] = desk.client.get(f"{desk.base}/answers").json()["items"]
    assert (item["undone"], item["undone_by"], item["story_count"]) == (True, "e@example.com", 2)
    assert item["undone_at"]


def test_the_page_lists_one_story_answers_and_counties(desk: _Desk) -> None:
    model = _Model(
        {"Columbia": ("US-MD", "none"), "Balto. Co., MD": ("24005", "Balto. Co.")},
        {"Balto. Co.": "24005"},
    )
    places = desk.room.extract(model, _COLUMBIA, ("Balto. Co., MD", "county"))
    desk.room.save(desk.room.entry(places[0]), desk.room.entry(places[1], county="24005"))

    [story] = desk.client.get(f"{desk.base}/answers?kind=story").json()["items"]
    [spelling] = desk.client.get(f"{desk.base}/answers?kind=spelling").json()["items"]

    assert (story["name"], story["meaning"], story["kind"]) == ("Columbia", "Maryland", "story")
    assert spelling["part"] == "county"
    assert (spelling["meaning"], spelling["within"]) == ("Baltimore County, Maryland", "Maryland")


def test_an_unresolved_place_stays_in_the_list_with_its_present_state(desk: _Desk) -> None:
    unsure = _Model({"Columbia": ("not sure", "none")})
    for url in (_ONE, _TWO, _THREE):
        desk.room.run(unsure, _COLUMBIA, url=url)
    [place] = desk.room.sql(
        "SELECT m.location_id FROM substrate_location_mention m JOIN substrate_article a "
        "ON a.id = m.article_id WHERE a.project_id = :p AND a.url = :url",
        url=_ONE,
    )
    response = desk.client.patch(
        f"/v1/locations/{place}?project_slug={desk.room.slug}", json={"name": "Columbia, MD"}
    )
    assert response.status_code == 200
    desk.room.run(_Model({}), _RULE_LA, url=_TWO)  # the story no longer names it

    page = desk.client.get(f"{desk.base}/unresolved").json()

    assert page["total"] == 3
    states = {item["story"]["url"]: item["state"] for item in page["items"]}
    assert states == {_ONE: "solved", _TWO: "gone", _THREE: "waiting"}
    waiting = page["items"][0]
    assert waiting["reason"] == "The AI was not sure which place the story means."
    assert waiting["project_slug"] == desk.room.slug
    assert waiting["stylebook_slug"] == desk.book
    assert desk.client.get(f"{desk.base}/uses/{waiting['id']}").json()["item"] == waiting


def test_two_readings_that_do_not_agree_are_both_shown(desk: _Desk) -> None:
    desk.room.run(_Model(_CALIF, {"Calif.": "US-MD"}), _CITY)

    [item] = desk.client.get(f"{desk.base}/unresolved").json()["items"]

    assert (item["story_meaning"], item["spelling_meaning"]) == ("California", "Maryland")
    assert item["answer_id"] is None


# --- the undo ---------------------------------------------------------------------------------


def test_the_next_story_with_an_undone_spelling_goes_to_review(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY)
    desk.undo("calif")

    model = _learn()
    desk.room.run(model, _CITY, url=_TWO)
    desk.room.run(model, _RULE_LA, url=_THREE)

    assert model.calls == 0
    assert _live(desk.room, _TWO) == [("Los Angeles, Calif.", True)]
    assert _live(desk.room, _THREE) == [("Los Angeles, CA", False)]


def test_a_new_run_after_the_undo_of_a_one_story_answer_goes_to_review(desk: _Desk) -> None:
    desk.room.run(_MARYLAND, _COLUMBIA)
    result = desk.undo("columbia")
    assert _names(result["for_review"]) == [("mention", "Columbia")]
    [waiting] = desk.room.places()

    desk.room.run(_MARYLAND, _COLUMBIA)
    assert desk.room.places() == [waiting], "the same place for review, and not a second one"
    count = "SELECT count(*) FROM substrate_location WHERE project_id = :p"
    assert desk.room.sql(count) == [1]

    desk.room.run(_MARYLAND, _COLUMBIA, url=_TWO)
    assert _live(desk.room, _TWO) == [("Columbia, MD", False)], "another story is not changed"


def test_an_undo_leaves_only_the_place_for_review(
    desk: _Desk, provider: SimpleNamespace
) -> None:
    """Also what the answered place did to another mention: Maryland contained it."""
    room = desk.room
    maryland = ("Maryland", "state")
    county = ("Balto. Co., MD", "county")
    model = _Model({county[0]: ("24005", "Balto. Co.")}, {"Balto. Co.": "24005"})

    def save(*names: tuple[str, str]) -> None:
        entries = []
        for place in room.extract(model, *names):
            unit = "24" if place["location"]["type"] == "state" else "24005"
            bucket, entry = room.entry(place, county=unit)
            entries.append((bucket, {**entry, "nature": "primary", "extent": "coextensive"}))
        room.save(*entries)
        _index(room)

    save(maryland)
    before = _snapshot(room)
    save(maryland, county)
    during = _snapshot(room)
    extents = [row[3] for row in during["mentions"]]
    assert sorted(extents) == ["coextensive", "within_place"], "the county changed Maryland"
    assert len(during["records"]) == len(before["records"]) + 1

    desk.undo("balto co")
    assert _rebuild(room) == 1
    after = _snapshot(room)

    [review] = [row for row in after["places"] if row not in before["places"]]
    assert (review[1], review[9]) == ("Balto. Co., MD", "place_name_review")
    assert [row for row in after["places"] if row != review] == before["places"]
    [mention] = [row for row in after["mentions"] if row not in before["mentions"]]
    assert (mention[1], mention[4]) == (review[0], True)
    assert [row for row in after["mentions"] if row != mention] == before["mentions"]
    for table in ("records", "aliases", "cache"):
        assert after[table] == before[table], table
    entries = [row for row in after["search"] if row not in before["search"]]
    assert [row[0] for row in entries] == [review[0]]
    assert len(after["search"]) == len(before["search"]) + 1
    history = room.sql(
        "SELECT a.status, a.undo_id = u.id, u.user_name FROM stylebook_place_name_answer a "
        "JOIN stylebook_place_name_undo u ON u.answer_id = a.id WHERE a.organization_id = :o"
    )
    assert history == [("undone", True, "e@example.com")]
    assert room.reasons() == [None, "answer_undone"]


def test_two_stories_that_share_a_new_place(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY)
    desk.room.run(_Model({}), _CITY, url=_TWO)
    assert _marked(desk.room) == ["Los Angeles, CA"]

    result = desk.undo("calif")

    assert result["stories"] == 2
    assert _marked(desk.room) == []
    assert ("place", "Los Angeles, CA") in _names(result["removed"])
    for url in (_ONE, _TWO):
        assert _live(desk.room, url) == [("Los Angeles, Calif.", True)]


def test_a_place_that_two_answers_use_goes_with_the_second_undo(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY)
    other = _Model({"Los Angeles, Cali": ("US-CA", "Cali")}, {"Cali": "US-CA"})
    desk.room.run(other, ("Los Angeles, Cali", "city"), url=_TWO)
    assert _marked(desk.room) == ["Los Angeles, CA"]

    first = desk.undo("calif")
    assert _marked(desk.room) == ["Los Angeles, CA"]
    assert ("place", "Another story uses it.") in _why(first)
    assert _live(desk.room, _TWO) == [("Los Angeles, CA", False)]

    desk.undo("cali")
    assert _marked(desk.room) == []


def test_a_place_that_the_rules_use_in_another_story_stays(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY)
    desk.room.run(_Model({}), _RULE_LA, url=_TWO)

    result = desk.undo("calif")

    assert ("place", "Another story uses it.") in _why(result)
    assert _live(desk.room, _TWO) == [("Los Angeles, CA", False)]
    assert _live(desk.room) == [("Los Angeles, Calif.", True)]


def _zoo(desk: _Desk, url: str = _ONE) -> None:
    """A place with a point gets a record of its own in the Stylebook."""
    name = "Zoo, Los Angeles, Calif."
    [place] = desk.room.extract(
        _Model({name: ("US-CA", "Calif.")}, _CALIF_CHECK), (name, "place"), url=url
    )
    entry = desk.room.entry(place, point=_LA, admin={"country": "US", "state": "CA"})
    desk.room.save(entry, url=url)


def _records(room: _Newsroom) -> list[str]:
    return room.sql(
        "SELECT c.id FROM stylebook_location_canonical c JOIN stylebook s "
        "ON s.id = c.stylebook_id WHERE s.organization_id = :o ORDER BY c.id"
    )


def _rename_record(desk: _Desk, record: str) -> Any:
    return desk.client.patch(
        f"/v1/stylebooks/{desk.book}/canonical-locations/{record}",
        json={"formatted_address": "5333 Zoo Drive"},
    )


def _add_alias(desk: _Desk, record: str) -> None:
    desk.room.sql(
        "INSERT INTO stylebook_location_alias "
        "(location_canonical_id, alias_text, normalized_alias, provenance) "
        "VALUES (:id, 'The Zoo', 'the zoo', 'stylebook_cleanup_merge') RETURNING id",
        id=record,
    )


def _add_meta(desk: _Desk, record: str) -> None:
    desk.room.sql(
        "INSERT INTO stylebook_location_meta "
        "(project_id, stylebook_location_canonical_id, meta_type, value_type, value_text) "
        "VALUES (:p, :id, 'note', 'text', 'x') RETURNING id",
        id=record,
    )


def _connect(source: str) -> Callable[[_Desk, str], None]:
    def add(desk: _Desk, record: str) -> None:
        [edge] = desk.room.sql(
            "INSERT INTO stylebook_connections (project_id, from_entity_type, from_entity_id, "
            "to_entity_type, to_entity_id) VALUES (:p, 'location', :id, 'person', 'x') "
            "RETURNING id",
            id=record,
        )
        desk.room.sql(
            "INSERT INTO stylebook_connection_evidence (connection_id, article_id, source) "
            "SELECT :edge, CASE WHEN :source = 'manual' THEN NULL ELSE min(id) END, :source "
            "FROM substrate_article WHERE project_id = :p RETURNING id",
            edge=edge,
            source=source,
        )

    return add


def test_a_record_that_only_the_answer_needs_goes(desk: _Desk) -> None:
    _zoo(desk)
    [record] = _records(desk.room)
    _connect("auto")(desk, record)

    result = desk.undo("calif")

    assert "record" in dict(_names(result["removed"]))
    assert _records(desk.room) == _marked(desk.room) == []
    closed = "SELECT closed_at IS NOT NULL FROM stylebook_connections WHERE project_id = :p"
    assert desk.room.sql(closed) == [True]


@pytest.mark.parametrize("change", [_rename_record, _add_alias, _add_meta, _connect("manual")])
def test_a_record_that_a_person_changed_stays(
    desk: _Desk, change: Callable[[_Desk, str], Any]
) -> None:
    _zoo(desk)
    [record] = _records(desk.room)
    response = change(desk, record)
    assert response is None or response.status_code == 200, response.text
    aliases = desk.room.sql(_COMPARED["aliases"])

    result = desk.undo("calif")

    assert _records(desk.room) == [record]
    assert [item["kind"] for item in result["kept"]] == ["record"]
    assert desk.room.sql(_COMPARED["aliases"]) == aliases, "a record that stays keeps its names"
    assert _marked(desk.room) == []


def test_an_older_record_keeps_its_only_alias(desk: _Desk) -> None:
    """The place of the answer was linked to a record that the answer did not add."""
    _zoo(desk)
    desk.room.sql(
        "UPDATE stylebook_location_canonical SET added_by_place_answer = false "
        "WHERE stylebook_id IN (SELECT id FROM stylebook WHERE organization_id = :o) RETURNING id"
    )
    before = desk.room.sql(_COMPARED["records"]), desk.room.sql(_COMPARED["aliases"])
    assert before[1]

    result = desk.undo("calif")

    assert _marked(desk.room) == []
    assert (desk.room.sql(_COMPARED["records"]), desk.room.sql(_COMPARED["aliases"])) == before
    assert result["kept"] == []


@pytest.mark.parametrize("edit", ["name", "clear the shape", "unlink"])
def test_a_place_that_a_person_changed_stays_and_is_listed(desk: _Desk, edit: str) -> None:
    _zoo(desk)
    [place] = desk.room.sql("SELECT id FROM substrate_location WHERE project_id = :p")
    slug = desk.room.slug
    if edit == "name":
        response = desk.client.patch(
            f"/v1/locations/{place}?project_slug={slug}", json={"formatted_address": "x"}
        )
    elif edit == "unlink":
        response = desk.client.post(f"/v1/locations/{place}/unlink-canonical?project_slug={slug}")
    else:
        response = desk.client.patch(
            f"/v1/locations/{place}/geometry?project_slug={slug}", json={"geometry_json": None}
        )
    assert response.status_code == 200, response.text

    result = desk.undo("calif")

    assert ("place", "A person changed it.") in _why(result)
    assert desk.room.sql("SELECT id FROM substrate_location WHERE id = :id", id=place) == [place]


@pytest.mark.parametrize("flag", ["edited", "added"])
def test_a_mention_that_a_person_changed_stays_and_is_listed(desk: _Desk, flag: str) -> None:
    desk.room.run(_learn(), _CITY)
    desk.room.sql(
        f"UPDATE substrate_location_mention SET {flag} = true WHERE article_id IN "
        "(SELECT id FROM substrate_article WHERE project_id = :p) RETURNING id"
    )

    result = desk.undo("calif")

    assert ("mention", "A person changed it in this story.") in _why(result)
    assert _live(desk.room) == [("Los Angeles, CA", False), ("Los Angeles, Calif.", True)]
    assert desk.room.sources() == [("Los Angeles, Calif.", True)], "only the one for review"


@pytest.mark.parametrize(
    ("second", "left"),
    [(_CITY, [("Los Angeles, Calif.", True)]), (_RULE_LA, [("Los Angeles, CA", False)])],
)
def test_the_source_of_the_new_run_decides(
    desk: _Desk, second: tuple[str, str], left: list[tuple[str, bool]]
) -> None:
    desk.room.run(_learn(), _CITY)
    desk.room.run(_Model({}), second)

    desk.undo("calif")

    assert _live(desk.room) == left


def test_the_unused_rows_of_an_old_use_go(desk: _Desk) -> None:
    """The new run names another place, and an editor's hand kept the row of the old one."""
    desk.room.run(_learn(), _CITY)
    desk.room.sql(
        "UPDATE substrate_location_mention SET deleted = true WHERE article_id IN "
        "(SELECT id FROM substrate_article WHERE project_id = :p) RETURNING id"
    )
    desk.room.run(_Model({}), ("Baltimore, MD", "city"))
    assert _marked(desk.room) == ["Los Angeles, CA"]

    result = desk.undo("calif")

    assert _marked(desk.room) == []
    assert result["for_review"] == [], "the story did not have the place any more"
    assert _live(desk.room) == [("Baltimore, MD", False)]


def test_two_names_of_one_place_keep_the_mention(desk: _Desk) -> None:
    places = desk.room.extract(_learn(), _RULE_LA, _CITY)
    entries = []
    for text, place in zip(("In Los Angeles.", "In L.A., Calif."), places, strict=True):
        bucket, entry = desk.room.entry(place)
        entries.append((bucket, {**entry, "mentions": [{"text": text}]}))
    desk.room.save(*entries)

    result = desk.undo("calif")

    assert ("mention", "The story also names this place in another way.") in _why(result)
    assert _live(desk.room) == [("Los Angeles, CA", False), ("Los Angeles, Calif.", True)]
    assert desk.room.sql(
        "SELECT l.name, o.mention_text FROM substrate_location_mention_occurrence o "
        "JOIN substrate_location_mention m ON m.id = o.location_mention_id "
        "JOIN substrate_location l ON l.id = m.location_id "
        "WHERE l.project_id = :p AND NOT o.suppressed ORDER BY l.id"
    ) == [("Los Angeles, CA", "In Los Angeles."), ("Los Angeles, Calif.", "In L.A., Calif.")]


def test_a_newer_answer_for_the_same_name_in_the_story_is_undone_too(desk: _Desk) -> None:
    desk.room.run(_MARYLAND, _COLUMBIA, body="The old text.")
    older = desk.answer("columbia")
    desk.room.run(
        _Model({"Columbia": ("US-SC", "none")}), _COLUMBIA, body="The new text."
    )
    assert _live(desk.room) == [("Columbia, SC", False)]

    response = desk.client.post(f"{desk.base}/answers/{older}/undo")

    assert response.status_code == 200, response.text
    assert len(response.json()["answer_ids"]) == 2
    assert _live(desk.room) == [("Columbia", True)]
    assert _marked(desk.room) == []
    statuses = "SELECT status FROM stylebook_place_name_answer WHERE organization_id = :o"
    assert desk.room.sql(statuses) == ["undone", "undone"]


def _run_with_a_wait(
    desk: _Desk,
    monkeypatch: pytest.MonkeyPatch,
    names: list[tuple[str, str]],
    while_waiting: Callable[[], None],
    *,
    model: _Model | None = None,
    waits_for: str = "Baltimore, MD",
) -> None:
    """A story save that commits its first part and then waits for a model about one place."""

    def answers(session: Session, questions: list[Any]) -> list[None]:
        session.commit()
        while_waiting()
        return [None for _ in questions]

    monkeypatch.setattr(
        location_handler,
        "plan_requires_llm_canonical_adjudication",
        lambda _plan, location: location.name == waits_for,
    )
    monkeypatch.setattr(
        location_handler, "prepare_location_adjudication", lambda *_a, **_k: _Prepared()
    )
    monkeypatch.setattr(
        location_handler, "resolve_location_adjudication_plan", lambda plan, **_k: plan
    )
    monkeypatch.setattr(location_handler, "answers_from_model", answers)
    places = desk.room.extract(model or _learn(), *names)
    desk.room.save(
        *(desk.room.entry(place) for place in places),
        canonicalization_mode="ai_assisted",
        adjudication_model="m",
    )


def test_a_run_that_stops_in_the_middle_keeps_no_undone_mention(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.room.run(_learn(), _CITY)

    def stop() -> None:
        raise RuntimeError("the worker died")

    with pytest.raises(RuntimeError, match="the worker died"):
        _run_with_a_wait(desk, monkeypatch, [("Baltimore, MD", "city")], stop)
    assert ("Los Angeles, CA", False) in _live(desk.room), "the mention of the old run"

    desk.undo("calif")

    assert ("Los Angeles, CA", False) not in _live(desk.room)
    assert _marked(desk.room) == []


def test_an_undo_while_the_save_waits_for_a_model(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_with_a_wait(
        desk,
        monkeypatch,
        [_CITY, ("Baltimore, MD", "city")],
        lambda: desk.undo("calif") and None,
    )

    assert _live(desk.room) == [("Baltimore, MD", False), ("Los Angeles, Calif.", True)]
    assert _marked(desk.room) == []
    assert ("Los Angeles, Calif.", True) in desk.room.sources()


@pytest.mark.parametrize("stops", [True, False])
def test_a_mention_that_stays_has_its_text_after_an_undo_in_the_middle(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, stops: bool
) -> None:
    """The rule name waits for a model, and only the text of the answered name is saved."""

    def undo() -> None:
        desk.undo("calif")
        if stops:
            raise RuntimeError("the worker died")

    with contextlib.suppress(RuntimeError):
        _run_with_a_wait(
            desk, monkeypatch, [_RULE_LA, _CITY], undo, waits_for="Los Angeles, CA"
        )

    texts = desk.room.sql(
        "SELECT l.name, o.mention_text FROM substrate_location_mention_occurrence o "
        "JOIN substrate_location_mention m ON m.id = o.location_mention_id "
        "JOIN substrate_location l ON l.id = m.location_id "
        "WHERE l.project_id = :p AND NOT m.deleted AND NOT o.suppressed ORDER BY l.id"
    )
    assert [name for name, _text in texts] == ["Los Angeles, CA", "Los Angeles, Calif."]
    assert texts[0][1] == ("Los Angeles, CA" if stops else _body(_ONE))


def test_a_place_that_an_undo_removes_while_another_story_waits_for_it(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rules of the second story found the row, and it has no mention there yet."""
    desk.room.run(_learn(), _CITY, url=_TWO)
    desk.room.sql(
        "UPDATE substrate_location SET stylebook_location_canonical_id = NULL, "
        "canonical_link_status = 'pending' WHERE project_id = :p RETURNING id"
    )

    _run_with_a_wait(
        desk,
        monkeypatch,
        [_RULE_LA],
        lambda: desk.undo("calif") and None,
        waits_for="Los Angeles, CA",
    )

    assert _live(desk.room) == [("Los Angeles, CA", False)]
    assert _marked(desk.room) == []
    assert _live(desk.room, _TWO) == [("Los Angeles, Calif.", True)]


def test_the_undo_of_a_one_story_answer_keeps_a_learned_spelling(desk: _Desk) -> None:
    """The first run found an answer for the story, and the second one a spelling."""
    desk.room.run(_Model({"Los Angeles, Calif.": ("US-CA", "none")}), _CITY)
    desk.room.run(_learn(), _CITY, url=_TWO, body="Other text.")
    desk.room.run(_Model({}), _CITY, body="A new text of the first story.")
    [first] = desk.room.sql(
        "SELECT id FROM stylebook_place_name_answer "
        "WHERE organization_id = :o AND story_key <> ''"
    )
    used = "SELECT answer_id FROM substrate_place_name_answer_use WHERE project_id = :p"
    assert len(set(desk.room.sql(used))) == 2
    desk.room.sql(
        "UPDATE substrate_location_mention m SET deleted = true FROM substrate_article a "
        "WHERE a.id = m.article_id AND a.project_id = :p AND a.url = :url RETURNING m.id",
        url=_TWO,
    )  # the row is used by the first story alone

    response = desk.client.post(f"{desk.base}/answers/{first}/undo")

    assert response.status_code == 200, response.text
    assert _live(desk.room) == [("Los Angeles, Calif.", True)]
    assert _marked(desk.room) == []
    active = "SELECT name_key, status FROM stylebook_place_name_answer WHERE organization_id = :o"
    assert sorted(desk.room.sql(active)) == [
        ("calif", "active"),
        ("los angeles, calif", "undone"),
    ]


def test_undos_and_saves_at_the_same_time(desk: _Desk) -> None:
    room = desk.room
    urls = [f"https://x.test/{number}" for number in range(12)]
    room.run(_learn(), _CITY, url=urls[0])
    entries = {
        url: [room.entry(place) for place in room.extract(_Model({}), _CITY, _RULE_LA, url=url)]
        for url in urls
    }
    answer_id = desk.answer("calif")
    barrier = threading.Barrier(len(urls) + 1)
    errors: list[BaseException] = []

    def work(step: Callable[[], Any]) -> None:
        try:
            barrier.wait(30)
            step()
        except BaseException as exc:
            errors.append(exc)

    def undo() -> None:
        with Session(room.engine) as session:
            undo_answer(
                session,
                organization_id=room.organization_id,
                answer_id=answer_id,
                user_id=None,
                user_name="e",
            )
            session.commit()

    steps = [undo, *(lambda url=url: room.save(*entries[url], url=url) for url in urls)]
    threads = [threading.Thread(target=work, args=(step,)) for step in steps]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(90)

    assert errors == []
    for url in urls:
        assert _live(room, url) == [("Los Angeles, CA", False), ("Los Angeles, Calif.", True)]
    left = room.sql(
        "SELECT count(*) FROM substrate_location_mention_source s "
        "JOIN substrate_place_name_answer_use u ON u.id = s.use_id "
        "WHERE u.project_id = :p AND u.review_reason IS NULL"
    )
    assert left == [0], "no live mention comes from the undone answer"


def test_an_answer_of_a_run_that_stopped_finds_the_story_by_every_name(desk: _Desk) -> None:
    """The run knew the story by another id, saved its answer, and stopped before the save."""
    desk.room.run(_MARYLAND, _COLUMBIA, body="The old text.")
    desk.room.sql(
        "INSERT INTO stylebook_place_name_answer (organization_id, story_key, story_keys, "
        "text_hash, location_type, kind, name_key, name_text, code, first_story_key, "
        "first_full_name, model) SELECT organization_id, :key, "
        "json_build_array(CAST(:key AS text), story_key), 'h', location_type, kind, name_key, "
        "name_text, 'US-SC', :key, first_full_name, model FROM stylebook_place_name_answer "
        "WHERE organization_id = :o RETURNING id",
        key=f'[{desk.room.project_id}, "id", "x.test", "43"]',
    )

    result = desk.undo("columbia")

    assert len(result["answer_ids"]) == 2
    assert _live(desk.room) == [("Columbia", True)]


def test_the_undo_of_an_old_answer_takes_a_newer_one_without_a_use(desk: _Desk) -> None:
    desk.room.run(_MARYLAND, _COLUMBIA, body="The old text.")
    old = desk.answer("columbia")
    desk.room.sql(
        "INSERT INTO stylebook_place_name_answer (organization_id, story_key, story_keys, "
        "text_hash, location_type, kind, name_key, name_text, code, first_story_key, "
        "first_full_name, model) SELECT organization_id, :key, "
        "json_build_array(CAST(:key AS text), story_key), 'h', location_type, kind, name_key, "
        "name_text, 'US-SC', :key, first_full_name, model "
        "FROM stylebook_place_name_answer WHERE id = :id RETURNING id",
        id=old,
        key=f'[{desk.room.project_id}, "id", "x.test", "43"]',
    )

    response = desk.client.post(f"{desk.base}/answers/{old}/undo")

    assert len(response.json()["answer_ids"]) == 2


def test_an_answer_without_any_use_finds_the_story_of_its_url(desk: _Desk) -> None:
    """A later run of the story used a learned spelling for the name, under another key."""
    desk.room.extract(_Model({"Los Angeles, Calif.": ("US-CA", "none")}), _CITY, body="Old.")
    desk.room.run(_learn(), _CITY, url=_TWO)
    desk.room.run(_Model({}), _CITY, body="New.")
    desk.room.sql(
        "UPDATE substrate_place_name_answer_use SET story_key = 'other' "
        "WHERE project_id = :p RETURNING id"
    )

    result = desk.undo("los angeles, calif")

    assert result["stories"] == 1
    assert _live(desk.room) == [("Los Angeles, Calif.", True)]


def test_an_undo_takes_nothing_of_a_story_that_shares_a_url(desk: _Desk) -> None:
    """A payload can come with the id of one story and the URL of another."""
    desk.room.run(_MARYLAND, _COLUMBIA, url=_ONE)
    desk.room.run(_MARYLAND, _COLUMBIA, url=_TWO)
    first, second = desk.room.sql(
        "SELECT id FROM stylebook_place_name_answer WHERE organization_id = :o ORDER BY id"
    )
    keys = "SELECT story_key FROM stylebook_place_name_answer WHERE id = :id"
    [other] = desk.room.sql(keys, id=second)
    desk.room.sql(
        "UPDATE stylebook_place_name_answer SET story_keys = json_build_array(story_key, "
        "CAST(:other AS text)) WHERE id = :id RETURNING id",
        id=first,
        other=other,
    )

    response = desk.client.post(f"{desk.base}/answers/{first}/undo")

    assert response.json()["answer_ids"] == [first]
    assert _live(desk.room, _ONE) == [("Columbia", True)]
    assert _live(desk.room, _TWO) == [("Columbia, MD", False)]


def test_an_unused_answer_of_another_story_with_the_url_is_not_taken(desk: _Desk) -> None:
    """The names of the unused answer have the same URL and another id of the source."""
    desk.room.run(_MARYLAND, _COLUMBIA)
    desk.room.sql(
        "UPDATE substrate_article SET external_source = 'x.test', external_id = '1' "
        "WHERE project_id = :p RETURNING id"
    )
    first = desk.answer("columbia")
    project = desk.room.project_id
    url_key, other_id = f'[{project}, "url", "{_ONE}"]', f'[{project}, "id", "x.test", "2"]'
    [unused] = desk.room.sql(
        "INSERT INTO stylebook_place_name_answer (organization_id, story_key, story_keys, "
        "text_hash, location_type, kind, name_key, name_text, code, first_story_key, "
        "first_full_name, model) SELECT organization_id, :key, CAST(:keys AS json), 'h', "
        "location_type, kind, name_key, name_text, code, :key, first_full_name, model "
        "FROM stylebook_place_name_answer WHERE id = :id RETURNING id",
        id=first,
        key=other_id,
        keys=json.dumps([other_id, url_key]),
    )

    alone = desk.preview(unused)
    assert (alone["answer_ids"], alone["stories"]) == ([unused], 0)
    response = desk.client.post(f"{desk.base}/answers/{first}/undo")
    assert response.json()["answer_ids"] == [first]
    status = "SELECT status FROM stylebook_place_name_answer WHERE id = :id"
    assert desk.room.sql(status, id=unused) == ["active"]


def test_an_undone_answer_counts_when_the_story_comes_back_with_another_name() -> None:
    """The first run knew an id and a URL, and stopped. The next one knows only the URL."""
    url, one, two = '[1, "url", "u"]', '[1, "id", "s", "1"]', '[1, "id", "s", "2"]'
    assert same_story([one, url], [url])
    assert same_story([one, url], [one])
    assert not same_story([one, url], [two, url]), "two stories with one URL"
    assert not same_story([one], [url])
    by_text = f'[1, "id", "s", "{"a" * 64}"]'
    assert same_story([one, url], [by_text, url]), "a text fingerprint is no id"


def test_the_next_run_finds_the_undone_answer_by_the_url(desk: _Desk) -> None:
    desk.room.extract(_MARYLAND, _COLUMBIA)
    desk.room.sql(
        "UPDATE stylebook_place_name_answer SET story_keys = json_build_array("
        "CAST(:key AS text), story_key), story_key = :key WHERE organization_id = :o RETURNING id",
        key=f'[{desk.room.project_id}, "id", "x.test", "7"]',
    )
    desk.undo("columbia")

    model = _Model({"Columbia": ("US-MD", "none")})
    desk.room.run(model, _COLUMBIA)

    assert model.calls == 0
    assert _live(desk.room) == [("Columbia", True)]


def test_a_review_that_a_person_changed_and_did_not_solve_is_left_alone(desk: _Desk) -> None:
    places = desk.room.extract(_learn(), _CITY)
    far = desk.room.entry(places[0], point=[-76.6, 39.3], admin={"country": "US", "state": "MD"})
    desk.room.save(far)
    desk.room.sql(
        "UPDATE substrate_location_mention SET edited = true WHERE article_id IN "
        "(SELECT id FROM substrate_article WHERE project_id = :p) RETURNING id"
    )
    state = (
        "SELECT l.id, l.status, l.source_kind, l.identity_fingerprint, m.needs_review "
        "FROM substrate_location l JOIN substrate_location_mention m ON m.location_id = l.id "
        "WHERE l.project_id = :p ORDER BY l.id"
    )
    [edited] = desk.room.sql(state)

    desk.undo("calif")
    assert desk.room.sql(state)[0] == edited
    assert _live(desk.room) == [("Los Angeles, Calif.", True)] * 2

    desk.room.run(_Model({}), _CITY)
    assert len(_live(desk.room)) == 2, "the next run uses the second one again"

    response = desk.client.patch(
        f"/v1/locations/{edited[0]}?project_slug={desk.room.slug}", json={"name": "L.A."}
    )
    assert response.status_code == 200
    desk.room.run(_Model({}), _CITY)
    assert _live(desk.room) == [("L.A.", False), ("Los Angeles, Calif.", True)]


def test_the_text_of_the_review_is_found_in_the_present_story(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY, body="In Los Angeles, Calif., today.")
    desk.room.sql(
        "UPDATE substrate_location_mention_occurrence o SET mention_text = 'Los Angeles, Calif.', "
        "start_char = 3, end_char = 22 FROM substrate_location_mention m, substrate_article a "
        "WHERE m.id = o.location_mention_id AND a.id = m.article_id AND a.project_id = :p "
        "RETURNING o.id"
    )
    desk.room.sql(
        "UPDATE substrate_article SET text = 'A new start. In Los Angeles, Calif., today.' "
        "WHERE project_id = :p RETURNING id"
    )

    desk.undo("calif")

    [(start, end)] = desk.room.sql(
        "SELECT o.start_char, o.end_char FROM substrate_location_mention_occurrence o "
        "JOIN substrate_location_mention m ON m.id = o.location_mention_id "
        "JOIN substrate_article a ON a.id = m.article_id "
        "WHERE a.project_id = :p AND NOT o.suppressed"
    )
    assert (start, end) == (16, 35)


def test_the_sentence_is_shown_with_its_own_story(desk: _Desk) -> None:
    desk.room.extract(_learn(), _CITY)  # this run stops before the save
    desk.room.run(_Model({}), _CITY, url=_TWO)

    [item] = desk.client.get(f"{desk.base}/answers").json()["items"]

    assert (item["story"]["url"], item["sentence"]) == (_ONE, _body(_ONE))
    assert item["story_count"] == 1


# --- search -----------------------------------------------------------------------------------


def test_an_old_index_job_brings_nothing_back(desk: _Desk, provider: SimpleNamespace) -> None:
    room = desk.room
    room.run(_learn(), _RULE_LA, _CITY)
    article_id = _index(room)
    provider.before_answer = lambda: desk.undo("calif") and None

    with Session(room.engine) as session:
        embed.embed_pending_semantic_documents(
            session,
            project_id=room.project_id,
            article_id=article_id,
            entity_types=("location",),
            may_commit=True,
        )
        session.commit()
    assert [job["article_id"] for job in desk.jobs] == [article_id]
    assert _rebuild(room) == 1
    assert _rebuild(room) == 0, "the request is done"

    rows = room.sql(
        "SELECT l.name, d.embedding_status, d.active FROM substrate_location_semantic_document d "
        "JOIN substrate_location l ON l.id = d.location_id WHERE d.project_id = :p ORDER BY l.name"
    )
    assert rows == [("Los Angeles, CA", "ready", True), ("Los Angeles, Calif.", "ready", True)]


def test_a_vector_of_an_old_text_is_not_saved(
    desk: _Desk, provider: SimpleNamespace
) -> None:
    room = desk.room
    room.run(_learn(), _CITY)
    article_id = _index(room)

    def change_the_text() -> None:
        with Session(room.engine) as session:
            hold_place_writes(session, organization_id=room.organization_id)
            row = session.exec(
                select(SubstrateLocationSemanticDocument).where(
                    SubstrateLocationSemanticDocument.project_id == room.project_id
                )
            ).one()
            row.search_text = "new text"
            session.add(row)
            session.commit()

    def job(may_commit: bool) -> Any:
        provider.before_answer = change_the_text
        with Session(room.engine) as session:
            summary = embed.embed_pending_semantic_documents(
                session,
                project_id=room.project_id,
                article_id=article_id,
                entity_types=("location",),
                may_commit=may_commit,
            )
            session.commit()
        return summary

    status = "SELECT embedding_status FROM substrate_location_semantic_document WHERE project_id=:p"
    summary = job(False)
    assert (summary.status, room.sql(status)) == ("skipped", ["pending"])

    room.sql(
        "UPDATE substrate_location_semantic_document SET search_text = 'old' "
        "WHERE project_id = :p RETURNING id"
    )
    summary = job(True)
    assert (summary.status, room.sql(status)) == ("succeeded", ["ready"])
    assert provider.texts[-2:] == [["old"], ["new text"]], "the job starts again"


def test_a_job_builds_every_story_that_waits_also_after_one_that_fails(
    desk: _Desk, provider: SimpleNamespace
) -> None:
    urls = [f"https://x.test/{number}" for number in range(4)]
    desk.room.run(_learn(), _CITY, url=urls[0])
    for url in urls[1:]:
        desk.room.run(_Model({}), _CITY, url=url)
    article_ids = [_index(desk.room, url) for url in urls]
    desk.undo("calif")
    waiting = (
        "SELECT article_id FROM substrate_location_search_rebuild WHERE project_id = :p "
        "ORDER BY article_id"
    )
    assert desk.room.sql(waiting) == sorted(article_ids)
    assert len(desk.jobs) == 1, "one job for the project"

    provider.fail_next = True
    assert _rebuild(desk.room) == 3
    assert desk.room.sql(waiting) == [min(article_ids)]
    assert _rebuild(desk.room) == 1


def _job(room: _Newsroom, article_id: int) -> Any:
    with Session(room.engine) as session:
        summary = embed.embed_pending_semantic_documents(
            session,
            project_id=room.project_id,
            article_id=article_id,
            entity_types=("location",),
            may_commit=True,
        )
        session.commit()
    return summary


def test_a_late_failure_does_not_replace_a_vector(
    desk: _Desk, provider: SimpleNamespace
) -> None:
    desk.room.run(_learn(), _CITY)
    article_id = _index(desk.room)

    def other_job() -> None:
        provider.fail_next = False
        _job(desk.room, article_id)
        provider.fail_next = True

    provider.before_answer = other_job
    _job(desk.room, article_id)

    assert desk.room.sql(
        "SELECT embedding_status FROM substrate_location_semantic_document WHERE project_id = :p"
    ) == ["ready"]


def test_a_text_that_changes_there_and_back_is_embedded(
    desk: _Desk, provider: SimpleNamespace
) -> None:
    desk.room.run(_learn(), _CITY)
    article_id = _index(desk.room)
    document = "substrate_location_semantic_document"
    [first] = desk.room.sql(f"SELECT search_text FROM {document} WHERE project_id = :p")

    def set_text(value: str) -> None:
        desk.room.sql(
            f"UPDATE {document} SET search_text = :value WHERE project_id = :p RETURNING id",
            value=value,
        )

    def there() -> None:
        set_text("B")
        provider.before_answer = lambda: set_text(first)

    provider.before_answer = there
    assert _job(desk.room, article_id).status == "succeeded"
    assert provider.texts == [[first], ["B"], [first]]


def test_a_job_takes_the_new_entry_of_a_story_whose_entries_were_deleted(
    desk: _Desk, provider: SimpleNamespace
) -> None:
    desk.room.run(_learn(), _RULE_LA, _CITY)
    article_id = _index(desk.room)

    def undo_and_write_again() -> None:
        desk.undo("calif")
        _index(desk.room)

    provider.before_answer = undo_and_write_again
    assert _job(desk.room, article_id).status == "succeeded"
    assert set(
        desk.room.sql(
            "SELECT embedding_status FROM substrate_location_semantic_document "
            "WHERE project_id = :p"
        )
    ) == {"ready"}


def test_a_request_waits_until_there_is_a_model(
    desk: _Desk, provider: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.room.run(_learn(), _CITY)
    _index(desk.room)
    desk.undo("calif")

    def missing(*_args: Any) -> str:
        raise embed.EmbeddingConfigurationError("no model")

    with monkeypatch.context() as patch:
        patch.setattr(embed, "resolve_semantic_embedding_model_config_id", missing)
        assert _rebuild(desk.room) == 0
    assert _rebuild(desk.room) == 1


def test_a_project_without_search_entries_gets_none(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY)

    desk.undo("calif")

    assert desk.jobs == []
    assert desk.room.sql(
        "SELECT id FROM substrate_location_search_rebuild WHERE project_id = :p"
    ) == []


def test_a_queue_that_does_not_answer_loses_no_rebuild(
    desk: _Desk, provider: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.room.run(_learn(), _CITY)
    article_id = _index(desk.room)

    def fail(**_values: Any) -> None:
        raise ConnectionError("no queue")

    works = stylebook_place_names.enqueue_semantic_reindex
    monkeypatch.setattr(stylebook_place_names, "enqueue_semantic_reindex", fail)
    desk.undo("calif")
    monkeypatch.setattr(stylebook_place_names, "enqueue_semantic_reindex", works)

    desk.client.get(f"{desk.base}/answers")
    assert desk.jobs == [], "a new request has its own job"
    desk.room.sql(
        "UPDATE substrate_location_search_rebuild SET created_at = now() - interval '1 hour' "
        "WHERE project_id = :p RETURNING id"
    )
    desk.client.get(f"{desk.base}/answers")
    assert [job["article_id"] for job in desk.jobs] == [article_id]


# --- failure and permission -------------------------------------------------------------------


@pytest.mark.parametrize(
    "step", ["review_place", "dispose_orphan_substrate_without_requeue", "request_rebuild"]
)
def test_an_undo_that_fails_changes_nothing(
    desk: _Desk, step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.room.run(_learn(), _CITY)
    _index(desk.room)
    before = _snapshot(desk.room), desk.room.sources(), desk.room.reasons()
    answer_id = desk.answer("calif")

    def fail(*_args: Any, **_values: Any) -> None:
        raise RuntimeError("stopped")

    monkeypatch.setattr(place_name_undo, step, fail)
    with pytest.raises(RuntimeError, match="stopped"):
        desk.client.post(f"{desk.base}/answers/{answer_id}/undo")

    assert (_snapshot(desk.room), desk.room.sources(), desk.room.reasons()) == before
    assert desk.answer("calif") == answer_id


def test_a_second_undo_says_that_it_was_done(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY)
    answer_id = desk.answer("calif")
    desk.undo("calif")

    for route in ("undo", "undo-preview"):
        response = desk.client.post(f"{desk.base}/answers/{answer_id}/{route}")
        assert response.status_code == 409
        assert response.json()["detail"] == "This answer was undone already."


def _paths(desk: _Desk) -> list[tuple[str, str]]:
    answer_id = desk.answer("calif")
    [use_id] = desk.room.sql(
        "SELECT id FROM substrate_place_name_answer_use WHERE project_id = :p"
    )
    return [
        ("GET", f"{desk.base}/answers"),
        ("GET", f"{desk.base}/answers?kind=story"),
        ("GET", f"{desk.base}/unresolved"),
        ("GET", f"{desk.base}/answers/{answer_id}"),
        ("GET", f"{desk.base}/uses/{use_id}"),
        ("POST", f"{desk.base}/answers/{answer_id}/undo-preview"),
        ("POST", f"{desk.base}/answers/{answer_id}/undo"),
    ]


def _member(desk: _Desk, *, user_id: int, organization_id: int | None = None) -> None:
    from backfield_db import BackfieldUser

    app.dependency_overrides[get_auth] = lambda: {
        "type": "session",
        "user": BackfieldUser(id=user_id, email="m@example.com", password_hash="x"),
        "token_data": {},
        "organization_id": organization_id or desk.room.organization_id,
        "org_role": "member",
        "is_admin": False,
    }


def test_only_an_editor_or_an_administrator_can_see_and_undo(desk: _Desk) -> None:
    desk.room.run(_learn(), _CITY)
    paths = _paths(desk)
    [user_id] = desk.room.sql(
        "INSERT INTO backfield_user (email, password_hash) VALUES (:mail, 'x') RETURNING id",
        mail=f"{desk.room.slug}@example.com",
    )

    _member(desk, user_id=user_id)
    assert [desk.client.request(*path).status_code for path in paths] == [403] * len(paths)
    app.dependency_overrides[get_auth] = lambda: {
        "type": "api_key",
        "organization_id": desk.room.organization_id,
    }
    assert [desk.client.request(*path).status_code for path in paths] == [403] * len(paths)
    assert desk.answer("calif"), "nobody undid it"

    desk.room.sql(
        "INSERT INTO stylebook_membership (stylebook_id, user_id, role) "
        "SELECT id, :user, 'editor' FROM stylebook WHERE organization_id = :o RETURNING id",
        user=user_id,
    )
    _member(desk, user_id=user_id)
    assert [desk.client.request(*path).status_code for path in paths] == [200] * len(paths)
    [second] = desk.room.sql(
        "INSERT INTO stylebook (organization_id, name, slug) VALUES (:o, 'Second', 'second') "
        "RETURNING id"
    )
    desk.room.sql(
        "UPDATE stylebook_membership SET stylebook_id = :book WHERE user_id = :user RETURNING id",
        book=second,
        user=user_id,
    )
    assert desk.client.get(f"{desk.base}/answers").status_code == 200, (
        "a link works for an editor of another Stylebook of the organization"
    )
    desk.room.sql("DELETE FROM stylebook_membership WHERE user_id = :user", user=user_id)
    desk.room.sql("DELETE FROM backfield_user WHERE id = :user", user=user_id)


def test_an_editor_of_another_organization_finds_nothing(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also with the ids of this organization in the routes of the own Stylebook."""
    desk.room.run(_learn(), _CITY)
    paths = _paths(desk)
    other = _Newsroom(desk.room.engine)
    [book] = other.sql("SELECT slug FROM stylebook WHERE organization_id = :o LIMIT 1")
    [user_id] = other.sql(
        "INSERT INTO backfield_user (email, password_hash) VALUES (:mail, 'x') RETURNING id",
        mail=f"{other.slug}@example.com",
    )
    other.sql(
        "INSERT INTO stylebook_membership (stylebook_id, user_id, role) "
        "SELECT id, :user, 'editor' FROM stylebook WHERE organization_id = :o RETURNING id",
        user=user_id,
    )
    _member(desk, user_id=user_id, organization_id=other.organization_id)
    try:
        for method, path in paths:
            own = path.replace(f"/stylebooks/{desk.book}/", f"/stylebooks/{book}/")
            response = desk.client.request(method, own)
            if response.status_code == 200:
                assert response.json()["items"] == []
            else:
                assert response.status_code == 404
        assert desk.answer("calif"), "nobody undid it"
    finally:
        other.sql("DELETE FROM stylebook_membership WHERE user_id = :user", user=user_id)
        other.sql("DELETE FROM backfield_user WHERE id = :user", user=user_id)
        with Session(other.engine) as session:
            from backfield_entities.catalog.project_teardown import delete_project

            delete_project(session, other.project_id)
            session.commit()
        other.sql("DELETE FROM backfield_workspace WHERE organization_id = :o")
        other.sql("DELETE FROM stylebook WHERE organization_id = :o")
        other.sql("DELETE FROM backfield_organization WHERE id = :o")


def test_the_page_works_while_the_ai_is_off(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.room.run(_learn(), _CITY)
    monkeypatch.setenv("BACKFIELD_PLACE_NAME_FALLBACK_ORGANIZATION", "")

    page = desk.client.get(f"{desk.base}/answers").json()
    assert (page["total"], page["learning"]) == (1, False)
    desk.undo("calif")

    desk.room.run(_Model({}), _CITY, url=_TWO)
    assert _live(desk.room, _TWO) == [("Los Angeles, Calif.", True)]


def test_a_person_wrote_the_activity_that_keeps_a_record(desk: _Desk) -> None:
    """The save itself writes activity too, and that is no reason to keep a record."""
    _zoo(desk)
    with Session(desk.room.engine) as session:
        kinds = set(session.exec(select(StylebookActivity.actor_type)).all())
    assert "system" in kinds
    desk.undo("calif")
    assert _records(desk.room) == []
