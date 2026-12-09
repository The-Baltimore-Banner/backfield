"""Label every stored geometry that has no kind yet.

Run it after the ``banner_003_geometry_kind`` migration:

    BACKFIELD_DATABASE_URL_DIRECT=... python -m backfield_entities.geo.geometry_kind_backfill

It is re-runnable. It only writes rows whose ``geometry_kind`` is NULL and whose
geometry is not a point. A second run finds no such row, so it writes nothing.
Point rows keep NULL, because a point is neither a box nor a boundary. A row whose
geometry is JSON null also keeps NULL. The report counts both as ``skipped_no_kind``.

The kind comes from the same rules the write path uses (``geometry_kind_for_stored``).
The geocoder is the stored ``geocode_type``. A stylebook canonical takes its geocoder
from its primary saved place.

Limit: a rectangle that a person drew in the editor before this change has no stored
record of who drew it. The backfill labels it ``viewport_box``. Only writes made after
this change carry ``caller_box``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from backfield_db import StylebookLocationCanonical, SubstrateLocation, SubstrateLocationCache
from backfield_db.session import create_direct_engine
from backfield_entities.geo.geometry_kind import geometry_kind_for_stored
from sqlalchemy import func
from sqlmodel import Session, col, select

logger = logging.getLogger(__name__)

BACKFILL_BATCH_SIZE = 500
_POINT_TYPES = ("point", "multipoint")


@dataclass
class TableBackfillCount:
    labeled: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    skipped_no_kind: int = 0


@dataclass
class GeometryKindBackfillReport:
    tables: dict[str, TableBackfillCount] = field(default_factory=dict)

    @property
    def labeled_total(self) -> int:
        return sum(count.labeled for count in self.tables.values())


def _pending_rows_statement(model: type[Any], after_id: Any) -> Any:
    """Rows with a geometry, no kind, and a shape that is not a point, after ``after_id``."""
    statement = (
        select(model)
        .where(col(model.geometry_json).is_not(None))
        .where(col(model.geometry_kind).is_(None))
        .where(
            col(model.geometry_type).is_(None)
            | func.lower(col(model.geometry_type)).not_in(_POINT_TYPES)
        )
        .order_by(col(model.id))
        .limit(BACKFILL_BATCH_SIZE)
    )
    if after_id is not None:
        statement = statement.where(col(model.id) > after_id)
    return statement


def _geocoder_for_canonicals(
    session: Session,
    canonicals: list[StylebookLocationCanonical],
) -> dict[str, str | None]:
    """Map each canonical id to its primary saved place's geocoder, when it has one."""
    primary_ids = {
        int(canon.primary_substrate_location_id)
        for canon in canonicals
        if canon.primary_substrate_location_id is not None
    }
    if not primary_ids:
        return {}
    primaries = session.exec(
        select(SubstrateLocation).where(col(SubstrateLocation.id).in_(primary_ids))
    ).all()
    geocoder_by_primary = {int(loc.id): loc.geocode_type for loc in primaries if loc.id is not None}
    return {
        str(canon.id): geocoder_by_primary.get(int(canon.primary_substrate_location_id))
        for canon in canonicals
        if canon.primary_substrate_location_id is not None
    }


def _label_batch(
    session: Session,
    rows: list[Any],
    geocoder_for: Any,
    count: TableBackfillCount,
) -> None:
    for row in rows:
        kind = geometry_kind_for_stored(geocoder_for(row), row.geometry_json)
        if kind is None:
            count.skipped_no_kind += 1
            continue
        row.geometry_kind = kind
        session.add(row)
        count.labeled += 1
        count.by_kind[kind] = count.by_kind.get(kind, 0) + 1


def _backfill_table(
    session: Session,
    model: type[Any],
    geocoder_for: Any,
    *,
    name: str,
    batch_prepare: Any = None,
) -> TableBackfillCount:
    """Label one table in keyset batches.

    Keyset paging ends the loop even when a point row stays NULL.
    """
    count = TableBackfillCount()
    after_id: Any = None
    while True:
        rows = list(session.exec(_pending_rows_statement(model, after_id)).all())
        if not rows:
            break
        if batch_prepare is not None:
            batch_prepare(rows)
        _label_batch(session, rows, geocoder_for, count)
        session.commit()
        after_id = rows[-1].id
    logger.info(
        "geometry_kind backfill %s: labeled=%d skipped_no_kind=%d",
        name,
        count.labeled,
        count.skipped_no_kind,
    )
    return count


def backfill_geometry_kind(session: Session) -> GeometryKindBackfillReport:
    """Label every unlabeled, non-point geometry in the three geometry tables."""
    report = GeometryKindBackfillReport()
    report.tables["substrate_location"] = _backfill_table(
        session,
        SubstrateLocation,
        lambda row: row.geocode_type,
        name="substrate_location",
    )
    report.tables["substrate_location_cache"] = _backfill_table(
        session,
        SubstrateLocationCache,
        lambda row: row.geocode_type,
        name="substrate_location_cache",
    )
    geocoder_by_canonical: dict[str, str | None] = {}

    def prepare_canonicals(rows: list[Any]) -> None:
        geocoder_by_canonical.update(_geocoder_for_canonicals(session, rows))

    report.tables["stylebook_location_canonical"] = _backfill_table(
        session,
        StylebookLocationCanonical,
        lambda row: geocoder_by_canonical.get(str(row.id)),
        name="stylebook_location_canonical",
        batch_prepare=prepare_canonicals,
    )
    return report


def main() -> int:
    engine = create_direct_engine()
    with Session(engine) as session:
        report = backfill_geometry_kind(session)
    for name, count in report.tables.items():
        print(
            f"{name}: labeled={count.labeled} by_kind={count.by_kind} "
            f"skipped_no_kind={count.skipped_no_kind}"
        )
    print(f"total labeled={report.labeled_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
