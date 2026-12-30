"""Fail a test when application code writes a place without the lock of its organization.

``backfield_entities.geo.place_write_lock`` says who must hold the lock. This guard listens to
every ORM session of the test process. It looks at each flush, bulk write, and ``FOR UPDATE`` that
touches one of the tables, and at the call stack. Only a write that comes from application code
counts, so a test can seed its rows freely.

Some functions say that their caller takes the lock. A test can call such a function directly, and
then the test is the caller. ``CALLER_TAKES_THE_LOCK`` names them. The entry counts only when the
function is the outermost application function on the stack, and in production it never is. So a
route, a job, or a command that reaches one of them without the lock is still found.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any

from backfield_db import (
    StylebookLocationAlias,
    StylebookLocationCanonical,
    StylebookLocationMeta,
    SubstrateLocation,
    SubstrateLocationMention,
    SubstrateLocationMentionOccurrence,
    SubstrateLocationSemanticDocument,
)
from backfield_entities.geo.place_write_lock import place_writes_are_held
from sqlalchemy import event
from sqlalchemy.orm import ORMExecuteState, Session

GUARDED_MODELS = (
    SubstrateLocation,
    SubstrateLocationMention,
    SubstrateLocationMentionOccurrence,
    SubstrateLocationSemanticDocument,
    StylebookLocationCanonical,
    StylebookLocationAlias,
    StylebookLocationMeta,
)
_TABLES = "|".join(model.__tablename__ for model in GUARDED_MODELS)
_WRITE_SQL = re.compile(
    rf"\b(?:insert\s+into|update|delete\s+from)\s+(?:only\s+)?\"?({_TABLES})\b", re.IGNORECASE
)
_LOCK_SQL = re.compile(r"\bfor\s+(?:no\s+key\s+)?update\b", re.IGNORECASE)
_READ_SQL = re.compile(rf"\b(?:from|join)\s+\"?({_TABLES})\b", re.IGNORECASE)
_APPLICATION_FILE = re.compile(r"/(?:apps|packages)/[^/]+/src/")
_TESTS = str(Path(__file__).parent) + "/"


#: Functions that write in the transaction of their caller. They do not take the lock.
CALLER_TAKES_THE_LOCK = frozenset(
    {
        "_before_state",
        "_delete_pruned_location_canonical",
        "_guarded_update",
        "_lock_substrate_location_row",
        "_reset_substrate_links_for_stylebook_delete",
        "_upsert_location",
        "_upsert_mention_and_occurrence",
        "adopt_saved_place_geometry",
        "apply_canonical_geometry_to_substrates",
        "assign_geojson_geometry",
        "capture_merge_before_state",
        "create_standalone_canonical",
        "delete_canonical",
        "demote_container_mentions_for_article",
        "dispose_orphan_substrate_without_requeue",
        "link_substrate_to_canonical_atomic",
        "mark_geometry_editorial_override",
        "materialize_new_canonical_and_link",
        "open_run",
        "replace_machine_geography_for_article",
        "replace_mention_occurrences_for_article",
        "retire_canonical",
        "seed_aliases_for_canonical_label",
        "unlink_substrate_from_canonical",
    }
)
_violations: list[str] = []


def _application_frames() -> list[str]:
    """The application functions on the stack, the innermost first.

    There are none when a test writes, also when application code called the test's function.
    """
    frames: list[str] = []
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        file = frame.f_code.co_filename
        found = _APPLICATION_FILE.search(file)
        if not found and not frames and file.startswith(_TESTS) and file != __file__:
            return []
        if found:
            frames.append(f"{file[found.start() + 1 :]}:{frame.f_lineno} {frame.f_code.co_name}")
        frame = frame.f_back
    return frames


def _check(session: Session, what: str) -> None:
    if place_writes_are_held(session):  # type: ignore[arg-type]
        return
    frames = _application_frames()
    if frames and frames[-1].split()[-1] not in CALLER_TAKES_THE_LOCK:
        # Recorded and not raised, because the application catches some errors and goes on.
        _violations.append("\n    ".join([what, *frames]))


def _before_flush(session: Session, _context: Any, _instances: Any) -> None:
    for row in (*session.new, *session.deleted, *session.dirty):
        if isinstance(row, GUARDED_MODELS):
            if row in session.dirty and not session.is_modified(row):
                continue
            _check(session, f"flush of {type(row).__name__}")
            return


def _do_orm_execute(state: ORMExecuteState) -> None:
    if state.is_select and getattr(state.statement, "_for_update_arg", None) is None:
        return
    sql = str(state.statement)
    found = _WRITE_SQL.search(sql) or (_LOCK_SQL.search(sql) and _READ_SQL.search(sql))
    if found:
        _check(state.session, f"statement on {found.group(1)}")


@contextmanager
def place_writes_need_the_lock() -> Iterator[list[str]]:
    """Listen during the body, and give the list of the writes that did not hold the lock."""
    _violations.clear()
    event.listen(Session, "before_flush", _before_flush)
    event.listen(Session, "do_orm_execute", _do_orm_execute)
    try:
        yield _violations
    finally:
        event.remove(Session, "before_flush", _before_flush)
        event.remove(Session, "do_orm_execute", _do_orm_execute)
