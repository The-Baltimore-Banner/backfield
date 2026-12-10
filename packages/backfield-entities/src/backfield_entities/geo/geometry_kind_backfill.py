"""Label stored geometries that have no kind yet.

Run it after the ``banner_003_geometry_kind`` migration:

    BACKFIELD_DATABASE_URL_DIRECT=... python -m backfield_entities.geo.geometry_kind_backfill

Rules:

- Only rows whose ``geometry_kind`` is NULL are candidates. A rerun never changes a
  label that is already set. A wrong label is corrected by a reviewed, targeted change,
  not by rerunning this job. The write path and the editor set labels too, and a
  rerun must not overwrite them.
- The shape comes from ``geometry_json`` only. ``geometry_type`` is not trusted, because
  it can be stale. A row whose JSON is missing, JSON null, or a point keeps NULL.
- A saved place or cache row takes its geocoder from its stored ``geocode_type``.
- A stylebook canonical has no geocoder column. It copies the kind of its primary saved
  place only when the two geometries are equal. Otherwise its kind comes from its shape.
- Each write is a guarded UPDATE. It applies only while ``geometry_kind`` is still NULL
  and ``geometry_json`` still matches what was read. A concurrent write wins, and the
  row is counted as ``raced``.

Limit: a rectangle that a person drew in the editor before the write path existed has
no stored record of who drew it. The backfill labels it ``viewport_box``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from backfield_db import StylebookLocationCanonical, SubstrateLocation, SubstrateLocationCache
from backfield_db.session import create_direct_engine
from backfield_entities.geo.geometry_kind import resolve_stored_kind
from sqlalchemy import Text, cast, update
from sqlmodel import Session, select

logger = logging.getLogger(__name__)

BACKFILL_BATCH_SIZE = 500


@dataclass(frozen=True)
class BackfillScope:
    """Limit a run to one project (saved places and cache) or one stylebook (canonicals)."""

    project_id: int | None = None
    stylebook_id: int | None = None


@dataclass
class TableBackfillCount:
    labeled: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    skipped_no_kind: int = 0
    raced: int = 0


@dataclass
class GeometryKindBackfillReport:
    tables: dict[str, TableBackfillCount] = field(default_factory=dict)

    @property
    def labeled_total(self) -> int:
        return sum(count.labeled for count in self.tables.values())


def _parse_json(text: str | None) -> Any:
    if text is None:
        return None
    return json.loads(text)


def _guarded_update(
    session: Session, table: Any, row_id: Any, expected_text: str | None, kind: str
) -> int:
    """Set the kind only while the row is still unlabeled and its JSON is unchanged."""
    guard = table.c.geometry_kind.is_(None)
    if expected_text is None:
        guard = guard & table.c.geometry_json.is_(None)
    else:
        guard = guard & (cast(table.c.geometry_json, Text) == expected_text)
    result = session.execute(
        update(table).where(table.c.id == row_id).where(guard).values(geometry_kind=kind)
    )
    return int(result.rowcount or 0)


def _record(count: TableBackfillCount, kind: str | None, rowcount: int) -> None:
    if kind is None:
        count.skipped_no_kind += 1
        return
    if rowcount == 0:
        count.raced += 1
        return
    count.labeled += rowcount
    count.by_kind[kind] = count.by_kind.get(kind, 0) + rowcount


def _saved_candidates(
    session: Session, table: Any, scope_value: int | None, after_id: Any
) -> list[Any]:
    """Next batch of unlabeled saved-place or cache rows, filtered before the limit."""
    statement = select(table.c.id, cast(table.c.geometry_json, Text), table.c.geocode_type).where(
        table.c.geometry_kind.is_(None)
    )
    if scope_value is not None:
        statement = statement.where(table.c.project_id == scope_value)
    if after_id is not None:
        statement = statement.where(table.c.id > after_id)
    return list(session.execute(statement.order_by(table.c.id).limit(BACKFILL_BATCH_SIZE)).all())


def _backfill_saved_table(
    session: Session,
    model: Any,
    *,
    name: str,
    scope_value: int | None,
) -> TableBackfillCount:
    """Label a table whose rows carry their own ``geocode_type`` (saved places and cache)."""
    table = model.__table__
    count = TableBackfillCount()
    after_id: Any = None
    while True:
        rows = _saved_candidates(session, table, scope_value, after_id)
        if not rows:
            break
        for row_id, text, geocode_type in rows:
            kind = resolve_stored_kind(geocode_type, _parse_json(text))
            rowcount = _guarded_update(session, table, row_id, text, kind) if kind else 0
            _record(count, kind, rowcount)
        session.commit()
        after_id = rows[-1][0]
    logger.info("geometry_kind backfill %s: %s", name, count)
    return count


def _load_primaries(
    session: Session, primary_ids: set[int]
) -> dict[int, tuple[str | None, Any, str | None, str | None]]:
    """Return primary id -> (geometry text, parsed geometry, stored kind, geocoder)."""
    if not primary_ids:
        return {}
    table = SubstrateLocation.__table__
    rows = session.execute(
        select(
            table.c.id,
            cast(table.c.geometry_json, Text),
            table.c.geometry_kind,
            table.c.geocode_type,
        ).where(table.c.id.in_(primary_ids))
    ).all()
    return {int(r[0]): (r[1], _parse_json(r[1]), r[2], r[3]) for r in rows}


def _kind_for_canonical(
    canonical_json: Any,
    primary: tuple[str | None, Any, str | None, str | None] | None,
) -> str | None:
    """A canonical copies its primary's kind only when its geometry is the same shape."""
    if primary is not None and primary[1] is not None and primary[1] == canonical_json:
        primary_kind = primary[2]
        if primary_kind is None:
            primary_kind = resolve_stored_kind(primary[3], primary[1])
        return primary_kind
    return resolve_stored_kind(None, canonical_json)


def _backfill_canonicals(
    session: Session,
    *,
    project_id: int | None,
    stylebook_id: int | None,
) -> TableBackfillCount:
    """Label canonicals in scope.

    A canonical has no project column. It belongs to a project through its primary saved
    place. So a project-scoped run touches only canonicals whose primary place is in that
    project, and a project-only run never reaches another stylebook.
    """
    table = StylebookLocationCanonical.__table__
    count = TableBackfillCount()
    after_id: Any = None
    while True:
        statement = select(
            table.c.id, cast(table.c.geometry_json, Text), table.c.primary_substrate_location_id
        ).where(table.c.geometry_kind.is_(None))
        if project_id is not None:
            in_project = select(SubstrateLocation.__table__.c.id).where(
                SubstrateLocation.__table__.c.project_id == project_id
            )
            statement = statement.where(table.c.primary_substrate_location_id.in_(in_project))
        if stylebook_id is not None:
            statement = statement.where(table.c.stylebook_id == stylebook_id)
        if after_id is not None:
            statement = statement.where(table.c.id > after_id)
        rows = session.execute(statement.order_by(table.c.id).limit(BACKFILL_BATCH_SIZE)).all()
        if not rows:
            break
        primaries = _load_primaries(session, {int(r[2]) for r in rows if r[2] is not None})
        for row_id, text, primary_id in rows:
            primary = primaries.get(int(primary_id)) if primary_id is not None else None
            kind = _kind_for_canonical(_parse_json(text), primary)
            rowcount = _guarded_update(session, table, row_id, text, kind) if kind else 0
            _record(count, kind, rowcount)
        session.commit()
        after_id = rows[-1][0]
    logger.info("geometry_kind backfill stylebook_location_canonical: %s", count)
    return count


def backfill_geometry_kind(
    session: Session,
    scope: BackfillScope | None = None,
) -> GeometryKindBackfillReport:
    """Label unlabeled geometries in the three geometry tables, optionally within a scope."""
    scope = scope or BackfillScope()
    report = GeometryKindBackfillReport()
    report.tables["substrate_location"] = _backfill_saved_table(
        session, SubstrateLocation, name="substrate_location", scope_value=scope.project_id
    )
    report.tables["substrate_location_cache"] = _backfill_saved_table(
        session,
        SubstrateLocationCache,
        name="substrate_location_cache",
        scope_value=scope.project_id,
    )
    report.tables["stylebook_location_canonical"] = _backfill_canonicals(
        session, project_id=scope.project_id, stylebook_id=scope.stylebook_id
    )
    return report


def main() -> int:
    engine = create_direct_engine()
    with Session(engine) as session:
        report = backfill_geometry_kind(session)
    for name, count in report.tables.items():
        print(
            f"{name}: labeled={count.labeled} by_kind={count.by_kind} "
            f"skipped_no_kind={count.skipped_no_kind} raced={count.raced}"
        )
    print(f"total labeled={report.labeled_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
