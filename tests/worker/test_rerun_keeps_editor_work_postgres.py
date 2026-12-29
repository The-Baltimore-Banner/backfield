"""A story that runs again keeps the shapes that editors drew and the places that they changed.

The stories go through the real persist, and the shapes through the Stylebook API, because the two
must agree on the mark that protects a shape.

These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with PostGIS, migrated
to head.
"""

# ruff: noqa: F811

from __future__ import annotations

from collections.abc import Callable, Iterator
from threading import Thread
from time import sleep
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import BackfieldProject, BackfieldUser
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlmodel import Session
from stylebook_api.deps import get_auth, get_session
from stylebook_api.entities.location import locations
from stylebook_api.main import app
from worker.substrate.content.geography_guard import (
    DestructiveGeographyReplaceBlocked,
    assert_geography_retained,
)

from tests.worker.test_replace_is_all_or_nothing_postgres import (
    _place,
    _Story,
    engine,  # noqa: F401 (fixture)
    pytestmark,  # noqa: F401 (needs Postgres)
)

_DRAWN = {
    "type": "Polygon",
    "coordinates": [[[-76.6, 39.2], [-76.5, 39.2], [-76.55, 39.3], [-76.6, 39.2]]],
}
_HILL = _place("Hill", (-76.51, 39.21))
_DALE = _place("Dale", (-76.52, 39.22))
_LAKE = _place("Lake", (-76.53, 39.23))
_PORT = _place("Port", (-76.54, 39.24))


class _Desk:
    """An editor and the stories of one project."""

    def __init__(self, engine: Engine, client: TestClient, story: _Story, slug: str) -> None:
        self.engine, self.client, self.story, self.slug = engine, client, story, slug
        self.other_url = f"{story.url}/other"

    def sql(self, statement: str, **values: Any) -> Any:
        with self.engine.begin() as connection:
            return connection.execute(text(statement), {"p": self.story.project_id, **values})

    def place(self, name: str) -> tuple[Any, ...] | None:
        """The id and every column that describes the shape, or None when the place is gone."""
        found = self.sql(
            "SELECT id, ST_AsText(geometry), geometry_json::text, geometry_type, geometry_kind, "
            "h3_cell, stylebook_location_canonical_id, canonical_link_status, "
            "source_details_json->>'geometry_editorial_override' "
            "FROM substrate_location WHERE project_id = :p AND name = :name",
            name=name,
        ).one_or_none()
        return tuple(found) if found is not None else None

    def link(self, name: str) -> None:
        """Link the place to a Stylebook record, as an editor does."""
        record_id = str(uuid4())
        self.sql(
            "INSERT INTO stylebook_location_canonical "
            "(id, stylebook_id, label, slug, location_type, status, created_at, updated_at) "
            "VALUES (:id, :book, :name, :id, 'city', 'active', now(), now())",
            id=record_id,
            book=self.story.stylebook_id,
            name=name,
        )
        linked = self.sql(
            "UPDATE substrate_location SET stylebook_location_canonical_id = :id, "
            "canonical_link_status = 'linked' WHERE project_id = :p AND name = :name",
            id=record_id,
            name=name,
        )
        assert linked.rowcount == 1

    def names(self) -> list[str]:
        return list(
            self.sql(
                "SELECT name FROM substrate_location WHERE project_id = :p ORDER BY 1"
            ).scalars()
        )

    def draw(self, name: str, shape: dict[str, Any] | None = _DRAWN) -> tuple[Any, ...]:
        place = self.place(name)
        assert place is not None
        response = self.client.patch(
            f"/v1/locations/{place[0]}/geometry?project_slug={self.slug}",
            json={"geometry_json": shape},
        )
        assert response.status_code == 200, response.text
        drawn = self.place(name)
        assert drawn is not None
        assert drawn[-1] == ("true" if shape else None)
        return drawn

    def mark(self, name: str, change: str) -> None:
        """Change the association of the first story with the place, as an editor's save does."""
        changed = self.sql(
            f"UPDATE substrate_location_mention m SET {change} FROM substrate_location l, "
            "substrate_article a WHERE l.id = m.location_id AND a.id = m.article_id "
            "AND l.project_id = :p AND l.name = :name AND a.url = :url",
            name=name,
            url=self.story.url,
        )
        assert changed.rowcount == 1

    def association(self, name: str) -> tuple[Any, ...]:
        """The role, the nature, and the marks of an editor, in the first story."""
        return tuple(
            self.sql(
                "SELECT m.role_in_story, m.nature, m.edited, m.added "
                "FROM substrate_location_mention m JOIN substrate_location l "
                "ON l.id = m.location_id JOIN substrate_article a ON a.id = m.article_id "
                "WHERE l.project_id = :p AND l.name = :name AND a.url = :url AND NOT m.deleted",
                name=name,
                url=self.story.url,
            ).one()
        )

    def run(self, *places: dict[str, Any], policy: str = "replace", url: str | None = None) -> Any:
        result = self.story.save(policy=policy, url=url, places=list(places))
        return next(row for row in result.domain_summaries if row.domain == "places")


@pytest.fixture
def desk(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Desk]:
    monkeypatch.setattr(locations, "enqueue_semantic_reindex", lambda **_: None)
    story = _Story(engine)
    with Session(engine, expire_on_commit=False) as session:
        project = session.get(BackfieldProject, story.project_id)
        assert project is not None
        user = BackfieldUser(email=f"{uuid4().hex}@example.com", password_hash="x")
        session.add(user)
        session.commit()

    def one_session() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = one_session
    app.dependency_overrides[get_auth] = lambda: {
        "type": "session",
        "user": user,
        "token_data": {},
        "organization_id": project.organization_id,
        "org_role": "org_admin",
        "is_admin": True,
    }
    try:
        yield _Desk(engine, TestClient(app), story, project.slug)
    finally:
        app.dependency_overrides.pop(get_session, None)
        app.dependency_overrides.pop(get_auth, None)


@pytest.mark.parametrize("policy", ["replace", "smart_merge"])
@pytest.mark.parametrize("named_again", [True, False])
def test_a_drawn_shape_survives_a_rerun(desk: _Desk, policy: str, named_again: bool) -> None:
    desk.run(_HILL, _DALE, policy="smart_merge")
    desk.link("Hill")
    drawn = desk.draw("Hill")
    assert "linked" in drawn
    again = [_HILL, _LAKE] if named_again else [_LAKE]
    evidence = (
        "SELECT o.id FROM substrate_location_mention_occurrence o "
        "JOIN substrate_location_mention m ON m.id = o.location_mention_id "
        "WHERE m.location_id = :id AND o.source_kind = 'system_extraction' AND NOT o.suppressed"
    )
    old = set(desk.sql(evidence, id=drawn[0]).scalars())
    assert old
    # Twice, because a replace also looks at the places that the story had before.
    for _ in range(2):
        desk.run(*again, policy=policy)
        assert desk.place("Hill") == drawn
        assert desk.story.live() == [place["id"] for place in again]
        assert desk.place("Dale") is None
        new = set(desk.sql(evidence, id=drawn[0]).scalars())
        assert len(new) == (1 if named_again else 0)
        assert not new & old
        old = new
    # The next story that names the place finds it, with the shape.
    desk.run(_HILL, policy="smart_merge", url=desk.other_url)
    assert desk.place("Hill") == drawn
    assert desk.story.live(url=desk.other_url) == ["Hill"]


@pytest.mark.parametrize("policy", ["replace", "smart_merge"])
def test_a_shape_that_the_editor_cleared_does_not_keep_the_place(desk: _Desk, policy: str) -> None:
    desk.run(_HILL, policy="smart_merge")
    desk.draw("Hill")
    desk.draw("Hill", None)
    desk.run(_LAKE, policy=policy)
    assert desk.names() == ["Lake"]


def test_a_replace_clears_only_its_own_story(desk: _Desk) -> None:
    desk.run(_HILL, _DALE, policy="smart_merge")
    desk.run(_HILL, _DALE, policy="smart_merge", url=desk.other_url)
    drawn = desk.draw("Hill")
    desk.run(_LAKE)
    assert desk.story.live() == ["Lake"]
    assert desk.story.live(url=desk.other_url) == ["Dale", "Hill"]
    assert desk.place("Hill") == drawn


def test_an_editor_can_still_remove_a_place_with_a_drawn_shape(desk: _Desk) -> None:
    desk.run(_HILL, _DALE, policy="smart_merge")
    drawn = desk.draw("Hill")
    article_id = desk.sql(
        "SELECT id FROM substrate_article WHERE url = :url", url=desk.story.url
    ).scalar_one()
    response = desk.client.delete(
        f"/v1/locations/{drawn[0]}?project_slug={desk.slug}&article_id={article_id}"
    )
    assert response.status_code == 200, response.text
    assert desk.names() == ["Dale"]


@pytest.mark.parametrize("change", ["edited = true", "added = true", "source_kind = 'manual_add'"])
def test_a_replace_keeps_the_places_that_an_editor_changed_in_the_story(
    desk: _Desk, change: str
) -> None:
    desk.run(_HILL, _DALE, _PORT, policy="smart_merge")
    desk.mark("Hill", change)
    before = desk.place("Hill")
    for removed in (2, 1):
        summary = desk.run(_LAKE)
        assert desk.story.live() == ["Hill", "Lake"]
        assert desk.names() == ["Hill", "Lake"]
        assert desk.place("Hill") == before
        assert (summary.removed, summary.disposed, summary.preserved) == (removed, removed, 1)


def test_a_replace_does_not_bring_back_a_place_that_the_editor_removed(desk: _Desk) -> None:
    desk.run(_HILL, _DALE, policy="smart_merge")
    desk.run(_HILL, policy="smart_merge", url=desk.other_url)
    desk.mark("Hill", "edited = true, deleted = true")
    desk.run(_LAKE)
    assert desk.story.live() == ["Lake"]


@pytest.mark.parametrize("policy", ["replace", "smart_merge"])
def test_a_place_that_the_editor_removed_comes_back_as_a_machine_place(
    desk: _Desk, policy: str
) -> None:
    desk.run(_HILL, policy="smart_merge")
    desk.run(_HILL, policy="smart_merge", url=desk.other_url)
    desk.mark("Hill", "added = true, edited = true, deleted = true")
    bare = {key: value for key, value in _HILL.items() if key not in ("role_in_story", "nature")}
    desk.run(bare, policy=policy)
    assert desk.association("Hill") == (None, None, False, False)
    desk.run(_LAKE, policy=policy)
    assert desk.story.live() == ["Lake"]


def test_a_replace_updates_a_kept_place_that_the_new_run_names(desk: _Desk) -> None:
    """As for people and organizations: the association stays, with the values of the new run."""
    desk.run(_HILL, _DALE, policy="smart_merge")
    desk.mark("Hill", "edited = true, role_in_story = 'Old role'")
    summary = desk.run({**_HILL, "role_in_story": "New role"})
    assert desk.story.live() == ["Hill"]
    assert desk.association("Hill") == ("New role", "primary", True, False)
    assert (summary.added, summary.updated, summary.removed, summary.preserved) == (0, 1, 1, 0)


# --- the check for a failed geocoder looks only at what the replace cleared ---


def test_a_run_with_no_places_can_clear_a_story_that_has_a_kept_place(desk: _Desk) -> None:
    desk.run(_HILL, _DALE, _LAKE, _PORT, policy="smart_merge")
    desk.mark("Hill", "edited = true")
    summary = desk.run()
    assert desk.names() == desk.story.live() == ["Hill"]
    assert (summary.removed, summary.preserved) == (3, 1)


def test_kept_places_do_not_hide_a_failed_geocoder(desk: _Desk) -> None:
    desk.run(_HILL, _DALE, _LAKE, _PORT, policy="smart_merge")
    for name in ("Hill", "Dale"):
        desk.mark(name, "edited = true")
    before = desk.story.rows()
    with pytest.raises(DestructiveGeographyReplaceBlocked, match=r"2 geometry.* to 0"):
        desk.run(_place("Lake", None), _place("Port", None))
    assert desk.story.rows() == before


@pytest.mark.parametrize("decided", [True, False])
def test_a_failed_geocoder_is_seen_when_the_run_names_only_a_kept_place(
    desk: _Desk, decided: bool
) -> None:
    """The run is not empty, so the loss of the other shapes is not a decision to clear them."""
    hill = _place("Hill", None)
    if decided:
        hill["geocode_disposition"] = "abstained_no_boundary"
    desk.run(hill, _DALE, _LAKE, policy="smart_merge")
    desk.mark("Hill", "added = true")
    if decided:
        desk.run(hill)
        assert desk.story.live() == ["Hill"]
        return
    before = desk.story.rows()
    with pytest.raises(DestructiveGeographyReplaceBlocked, match=r"2 geometry.* to 0"):
        desk.run(hill)
    assert desk.story.rows() == before


def test_a_replace_that_would_clear_the_shape_of_a_kept_place_is_refused(desk: _Desk) -> None:
    """The boundary of the new result was removed before the save. That does not excuse a loss."""
    # The decision about Lake, which the editor also keeps, does not explain the loss either.
    lake = {**_place("Lake", None), "geocode_disposition": "abstained_no_boundary"}
    desk.run(_HILL, _DALE, lake, policy="smart_merge")
    for name in ("Hill", "Lake"):
        desk.mark(name, "edited = true")
    before = desk.story.rows()
    result = {"id": _HILL["geocode"]["result"]["id"], "boundary_id": 2**31 - 1}
    gone = {**_HILL, "geocode": {"geocode_type": "boundary_store", "result": result}}
    with pytest.raises(DestructiveGeographyReplaceBlocked, match=r"2 geometry.* to 0"):
        desk.run(gone)
    assert desk.story.rows() == before


def test_the_check_ignores_what_an_editor_does_at_the_same_time(desk: _Desk) -> None:
    desk.run(_HILL, _DALE, _PORT, policy="smart_merge")
    hill, dale, port = (int(desk.place(name)[0]) for name in ("Hill", "Dale", "Port"))  # type: ignore[index]
    article_id = desk.sql(
        "SELECT id FROM substrate_article WHERE url = :url", url=desk.story.url
    ).scalar_one()

    def check(before: int, kept: set[int], named: set[int]) -> None:
        with Session(desk.engine) as session:
            assert_geography_retained(
                session,
                article_id=article_id,
                before=before,
                kept_location_ids=kept,
                kept_with_shape=kept,
                named_location_ids=named,
            )

    desk.draw("Hill", None)
    # An editor clears Hill, which stays. The run brings Dale in place of two old places.
    check(2, {hill}, {dale})
    # An editor adds Port. The run brings only Hill, with no shape, in place of two old places.
    with pytest.raises(DestructiveGeographyReplaceBlocked, match=r"2 geometry.* to 0"):
        check(2, set(), {hill})
    # An editor adds Hill, with no shape. The run has no places.
    check(2, {port}, set())


def test_a_smart_merge_with_no_places_removes_nothing(desk: _Desk) -> None:
    desk.run(_HILL, policy="smart_merge")
    desk.run(policy="smart_merge")
    assert desk.story.live() == ["Hill"]


# --- an editor saves while the story runs again ---


_SAVES = {
    "shape": "UPDATE substrate_location SET geometry = ST_GeomFromText('POINT(-76.9 39.9)', 4326), "
    "source_details_json = (source_details_json::jsonb "
    """|| '{"geometry_editorial_override": true}')::json WHERE id = :id""",
    "association": "UPDATE substrate_location_mention SET edited = true WHERE location_id = :id",
}


def _rerun_while_an_editor_saves(desk: _Desk, save: str, run: Callable[[], Any]) -> None:
    """The run starts after the save and before its commit, so that it must wait for the editor."""
    place = desk.place("Hill")
    assert place is not None
    errors: list[BaseException] = []

    def rerun() -> None:
        try:
            run()
        except BaseException as error:
            errors.append(error)

    with desk.engine.connect() as editor:
        editor.execute(text(save), {"id": place[0]})
        thread = Thread(target=rerun)
        thread.start()
        waits = "SELECT :pid = ANY(pg_blocking_pids(pid)) FROM pg_stat_activity"
        pid = editor.execute(text("SELECT pg_backend_pid()")).scalar_one()
        for _ in range(200):
            with desk.engine.connect() as watcher:
                if True in watcher.execute(text(waits), {"pid": pid}).scalars().all():
                    break
            sleep(0.05)
        else:
            pytest.fail("the rerun did not wait for the editor")
        editor.commit()
    thread.join(30)
    assert not thread.is_alive()
    assert errors == []


@pytest.mark.parametrize("policy", ["replace", "smart_merge"])
@pytest.mark.parametrize("work", ["shape", "association"])
def test_a_rerun_sees_what_an_editor_saves_at_the_same_time(
    desk: _Desk, policy: str, work: str
) -> None:
    desk.run(_HILL, policy="smart_merge")
    _rerun_while_an_editor_saves(desk, _SAVES[work], lambda: desk.run(_LAKE, policy=policy))
    assert desk.names() == ["Hill", "Lake"]
    place = desk.place("Hill")
    assert place is not None
    shape = ("POINT(-76.9 39.9)", "true") if work == "shape" else ("POINT(-76.51 39.21)", None)
    assert (place[1], place[-1]) == shape
    assert desk.story.live() == (["Lake"] if work == "shape" else ["Hill", "Lake"])


def test_a_smart_merge_keeps_what_an_editor_saves_on_a_place_that_it_names(desk: _Desk) -> None:
    desk.run(_HILL, policy="smart_merge")
    save = (
        "UPDATE substrate_location_mention SET edited = true, role_in_story = 'Scene' "
        "WHERE location_id = :id"
    )
    hill = {**_HILL, "role_in_story": "Machine role"}
    _rerun_while_an_editor_saves(desk, save, lambda: desk.run(hill, policy="smart_merge"))
    assert desk.association("Hill") == ("Scene", "primary", True, False)
