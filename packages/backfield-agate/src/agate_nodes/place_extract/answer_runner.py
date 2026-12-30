"""Give an extraction run the saved place name answers of its organization."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from backfield_entities.entities.location import place_name_answers as store
from backfield_entities.geo.boundary_lookup import CountyUnit, county_is_listed
from sqlmodel import Session

from agate_nodes.place_extract.name_fallback import ANSWERS_METADATA_KEY, PlaceNameAnswers

if TYPE_CHECKING:
    # ``agate_runtime`` imports the nodes, so a real import here is a circle.
    from agate_runtime.context import AgateEnvContext


class StoredPlaceNameAnswers:
    """``PlaceNameAnswers`` on the database. Each call has a short session of its own.

    A worker process has a small connection pool that other nodes use too, so one run holds one
    connection at a time.
    """

    def __init__(
        self,
        *,
        project_id: int,
        organization_id: int,
        may_ask: bool,
        story_keys: tuple[str, ...],
        text_hash: str,
        model: str,
    ) -> None:
        self.project_id = project_id
        self.organization_id = organization_id
        self.may_ask = may_ask
        self.story_keys = story_keys
        self.text_hash = text_hash
        self.model = model
        self._slot = threading.Lock()
        self._counties = lru_cache(maxsize=None)(self._read_counties)

    def _session(self) -> Session:
        from backfield_db.session import get_engine

        return Session(get_engine())

    def _read_counties(self, state_code: str) -> tuple[CountyUnit, ...]:
        with self._slot, self._session() as session:
            return store.county_list(
                session, organization_id=self.organization_id, state_code=state_code
            )

    def counties(self, state_code: str) -> tuple[store.Unit, ...]:
        return tuple(store.Unit(c.code, c.name) for c in self._counties(state_code))

    def county_is_listed(self, state_code: str, name: str) -> bool:
        return county_is_listed(self._counties(state_code), name)

    def is_undone(self, scope: store.AnswerScope, term: str) -> bool:
        with self._slot, self._session() as session:
            return store.has_undone_answer(session, scope, term=term)

    def active(self, scope: store.AnswerScope, term: str) -> list[store.SavedAnswer]:
        with self._slot, self._session() as session:
            return store.find_active_answers(session, scope, term=term)

    def save(
        self, scope: store.AnswerScope, new: store.NewAnswer, unread_part: str, learn: bool
    ) -> store.SaveResult:
        """In a transaction of its own, so that the answer stays when the run fails later."""
        with self._slot, self._session() as session:
            result = store.save_answer(session, scope, new, unread_part=unread_part, learn=learn)
            session.commit()
            return result


def place_name_answers_for_run(
    ctx: AgateEnvContext, *, payload: Mapping[str, Any], text: str, model: str
) -> PlaceNameAnswers | None:
    """The saved answers for one story, or None when no name can change.

    That is the case when the run has no project, and when the fallback is off and the organization
    has no undone answer. ``ctx.metadata`` can bring other answers, for a test.
    """
    given: PlaceNameAnswers | None = ctx.metadata.get(ANSWERS_METADATA_KEY)
    if given is not None:
        return given
    from agate_runtime.run_execution import current_processed_item_id, current_project_id

    project_id = current_project_id()
    if project_id is None:
        return None

    from backfield_db import BackfieldProject
    from backfield_db.session import get_engine
    from backfield_entities.ingest.article_external_identity import (
        resolve_article_identity,
        story_keys,
    )

    with Session(get_engine()) as session:
        project = session.get(BackfieldProject, project_id)
        if project is None:
            return None
        organization_id = int(project.organization_id)
        may_ask = store.fallback_is_on(session, organization_id)
        if not may_ask and not store.organization_has_undone_answers(session, organization_id):
            return None
        identity = resolve_article_identity(
            session,
            project_id=project_id,
            payload=payload,
            text=text,
            processed_item_id=current_processed_item_id(),
        )
        keys = story_keys(session, project_id=project_id, identity=identity)
    return StoredPlaceNameAnswers(
        project_id=project_id,
        organization_id=organization_id,
        may_ask=may_ask,
        story_keys=keys,
        text_hash=store.text_hash(text),
        model=model,
    )
