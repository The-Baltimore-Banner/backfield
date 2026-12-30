"""One organization writes its places one transaction at a time, and others do not wait.

The tests use real saves, edits, and boundary loads on PostgreSQL.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from threading import Barrier, Thread

import pytest
from backfield_db import (
    BackfieldProject,
    StylebookLocationCanonical,
    SubstrateLocation,
    SubstrateLocationMention,
)
from backfield_entities.entities.linking.substrate_actions import (
    link_substrate_to_canonical_atomic,
    unlink_substrate_from_canonical,
)
from backfield_entities.entities.location.persist import create_standalone_canonical
from backfield_entities.geo.boundary_lock import hold_boundary_shapes, lock_shapes
from backfield_entities.geo.place_write_lock import (
    hold_place_writes,
    hold_place_writes_for_project,
    place_writes_are_held,
)
from sqlalchemy import text
from sqlmodel import Session, select
from worker.semantic_indexing import embed

from tests.project_helpers import dispose_test_engines  # noqa: F401 (autouse fixture)
from tests.worker.test_linked_place_shape_postgres import (  # noqa: F401 (shared is a fixture)
    _NEW_TOWN,
    _OLD_TOWN,
    _Shared,
    shared,
)

pytestmark = pytest.mark.skipif(
    not os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "").startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)


def _rename(state: _Shared, name: str) -> Callable[[Session], None]:
    def work(session: Session) -> None:
        hold_place_writes(session, organization_id=state.organization_id)
        place = session.exec(
            select(SubstrateLocation).where(SubstrateLocation.project_id == state.project_id)
        ).one()
        place.name = f"{place.name} {name}"
        session.add(place)

    return work


def test_two_transactions_of_one_organization_take_turns(shared: _Shared) -> None:  # noqa: F811
    with Session(shared.engine) as session:
        shared.persist(session)
        session.commit()
    with Session(shared.engine) as first:
        _rename(shared, "first")(first)
        first.flush()
        thread, pid, errors = shared.start(_rename(shared, "second"))
        assert shared.wait_until_blocked(thread, pid)
        first.commit()
    thread.join(30)
    assert errors == []
    with Session(shared.engine) as session:
        # The second one read the name after the first one had saved it.
        names = session.exec(
            select(SubstrateLocation.name).where(
                SubstrateLocation.project_id == shared.project_id
            )
        ).all()
    assert names == ["Town first second"]


def test_a_story_save_waits_before_it_reads_or_locks_a_row(shared: _Shared) -> None:  # noqa: F811
    with Session(shared.engine) as session:
        shared.persist(session)
        session.commit()
    with Session(shared.engine) as holder:
        hold_place_writes(holder, organization_id=shared.organization_id)
        thread, pid, errors = shared.start(shared.persist)
        assert shared.wait_until_blocked(thread, pid)
        for table in ("substrate_location", "substrate_article"):
            holder.execute(
                text(f"SELECT id FROM {table} WHERE project_id = :id FOR UPDATE NOWAIT"),
                {"id": shared.project_id},
            ).one()
        holder.commit()
    thread.join(30)
    assert errors == []


def test_another_organization_does_not_wait(shared: _Shared) -> None:  # noqa: F811
    with Session(shared.engine) as holder, Session(shared.engine) as other:
        hold_place_writes(holder, organization_id=shared.organization_id)
        other.execute(text("SET LOCAL lock_timeout = '2s'"))
        hold_place_writes(other, organization_id=shared.organization_id + 1)
        assert place_writes_are_held(other, shared.organization_id + 1)


def test_a_rollback_to_a_savepoint_releases_the_lock_and_the_next_call_takes_it(
    shared: _Shared,  # noqa: F811
) -> None:
    def try_lock(session: Session) -> None:
        session.execute(text("SET LOCAL lock_timeout = '300ms'"))
        hold_place_writes(session, organization_id=shared.organization_id)

    with Session(shared.engine) as session:
        savepoint = session.begin_nested()
        hold_place_writes(session, organization_id=shared.organization_id)
        savepoint.rollback()
        thread, _, errors = shared.start(try_lock)
        thread.join(30)
        assert errors == []  # PostgreSQL released it, so another transaction got it

        hold_place_writes(session, organization_id=shared.organization_id)
        thread, _, errors = shared.start(try_lock)
        thread.join(30)
        assert len(errors) == 1  # and now this one really holds it


def test_a_lock_from_a_savepoint_that_ended_well_still_counts(
    shared: _Shared,  # noqa: F811
) -> None:
    with Session(shared.engine) as session:
        with session.begin_nested():
            hold_place_writes(session, organization_id=shared.organization_id)
        hold_boundary_shapes(session)

        hold_place_writes(session, organization_id=shared.organization_id)


def test_saves_edits_and_loads_at_the_same_time_do_not_deadlock(
    shared: _Shared,  # noqa: F811
) -> None:
    with Session(shared.engine) as session:
        shared.persist(session)
        project = session.get(BackfieldProject, shared.project_id)
        assert project is not None
        book_id = int(project.stylebook_id)  # type: ignore[arg-type]
        hold_place_writes_for_project(session, shared.project_id)
        record_ids = [
            str(create_standalone_canonical(session, stylebook_id=book_id, label=label).id)
            for label in ("Town A", "Town B")
        ]
        session.commit()

    def link(record_id: str) -> Callable[[Session], None]:
        def work(session: Session) -> None:
            hold_place_writes(session, organization_id=shared.organization_id)
            place = session.exec(
                select(SubstrateLocation).where(SubstrateLocation.project_id == shared.project_id)
            ).one()
            if place.stylebook_location_canonical_id is not None:
                unlink_substrate_from_canonical(session, stylebook_id=book_id, location=place)
                session.flush()
            if session.get(StylebookLocationCanonical, record_id) is not None:
                link_substrate_to_canonical_atomic(
                    session, stylebook_id=book_id, location=place, target_canonical_id=record_id
                )

        return work

    def lock_the_shape(session: Session) -> None:
        hold_place_writes(session, organization_id=shared.organization_id)
        place = session.exec(
            select(SubstrateLocation).where(SubstrateLocation.project_id == shared.project_id)
        ).one()
        lock_shapes(session, places=[place])

    work = [
        shared.persist,
        shared.persist,
        link(record_ids[0]),
        link(record_ids[1]),
        lock_the_shape,
        lambda session: shared.load(session, _NEW_TOWN),
        lambda session: shared.load(session, _OLD_TOWN),
    ]
    barrier = Barrier(len(work))
    errors: list[BaseException] = []

    def repeat(step: Callable[[Session], None]) -> None:
        barrier.wait(30)
        for _ in range(8):
            try:
                with Session(shared.engine) as session:
                    session.execute(text("SET LOCAL lock_timeout = '60s'"))
                    step(session)
                    session.commit()
            except BaseException as exc:
                errors.append(exc)
                return

    threads = [Thread(target=repeat, args=(step,)) for step in work]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    assert errors == []
    assert not any(thread.is_alive() for thread in threads)


def test_no_lock_is_held_while_the_provider_makes_embeddings(
    shared: _Shared,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from backfield_entities.ingest.semantic_indexing.sync import (
        sync_semantic_documents_for_article,
    )

    with Session(shared.engine) as session:
        shared.persist(session)
        session.commit()
        article_id = session.exec(
            select(SubstrateLocationMention.article_id)
            .join(SubstrateLocation)
            .where(SubstrateLocation.project_id == shared.project_id)
        ).one()
        sync_semantic_documents_for_article(
            session,
            project_id=shared.project_id,
            article_id=article_id,
            entity_types=("location",),
        )
        session.commit()

        held: list[bool] = []

        def provider(_session: Session, *, texts: list[str], **_kwargs: object) -> object:
            held.append(place_writes_are_held(session))
            return SimpleNamespace(
                items=[SimpleNamespace(vector=[0.1, 0.2], error_class=None) for _ in texts],
                litellm_model="test",
                dimensions=2,
                batch_error=None,
                batch_error_class=None,
            )

        monkeypatch.setattr(embed, "embed_texts_for_model_config", provider)
        monkeypatch.setattr(
            embed, "resolve_semantic_embedding_model_config_id", lambda *_args: "config"
        )
        summary = embed.embed_pending_semantic_documents(
            session,
            project_id=shared.project_id,
            article_id=article_id,
            entity_types=("location",),
        )
        assert place_writes_are_held(session, shared.organization_id)
        session.commit()
        session.execute(
            text("DELETE FROM substrate_location_semantic_document WHERE article_id = :id"),
            {"id": article_id},
        )
        session.commit()
    assert summary.indexed >= 1
    assert held and not any(held)


def test_the_boundary_lock_is_taken_after_the_place_lock_in_a_save(
    shared: _Shared,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from worker.substrate import orchestration

    seen: list[bool] = []

    def hold(session: Session) -> None:
        seen.append(place_writes_are_held(session, shared.organization_id))
        hold_boundary_shapes(session)

    monkeypatch.setattr(orchestration, "hold_boundary_shapes", hold)
    with Session(shared.engine) as session:
        shared.persist(session)
    assert seen == [True]
