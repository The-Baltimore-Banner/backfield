"""The catalog record of a place whose name was completed by an answer.

The place can use a record that is the same in name, type, city, county, state, and country. It
changes no existing record and writes no alias on one. Otherwise it adds a record, by the same
rules as any other new place.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backfield_db import StylebookLocationCanonical, SubstrateLocation
from backfield_events import record_canonical_evidence_changed
from sqlmodel import Session, col, select

from backfield_entities.canonical.jurisdiction import jurisdiction_from_components
from backfield_entities.canonical.link import CANONICAL_LINK_LINKED
from backfield_entities.canonical.plan_types import CanonicalPersistDecision, CanonicalPersistPlan
from backfield_entities.entities.location.persist import (
    apply_canonical_persist_plan,
    apply_canonical_persist_plan_review_only,
)
from backfield_entities.entities.location.policy import (
    canonical_ids_by_normalized_label,
    defer_create_of_a_likely_duplicate,
    is_private_place_or_residence,
)
from backfield_entities.entities.location.recall import canonical_ids_from_location_name_keys


class CatalogConflict(Exception):
    """A record with the same name has another stored outline."""


def _part(components: Mapping[str, Any], key: str) -> str:
    value = components.get(key)
    if isinstance(value, Mapping):
        value = value.get("abbr") or value.get("name")
    return " ".join(str(value or "").casefold().split())


def same_components(left: object, right: object) -> bool:
    """True when both have the same city, county, state, and country. An empty part counts."""
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False
    return all(
        _part(left, key) == _part(right, key) for key in ("city", "county", "state", "country")
    )


def jurisdictions_agree(record: StylebookLocationCanonical, components: object) -> bool:
    """False when both name a country, a state, or a city, and the two differ."""
    if not isinstance(components, Mapping):
        return True
    return all(
        not left or not right or left.casefold() == right.casefold()
        for left, right in zip(
            (record.country_code, record.subdivision_code, record.city_name),
            jurisdiction_from_components(dict(components)),
            strict=True,
        )
    )


def _record_components(session: Session, record: StylebookLocationCanonical) -> list[object]:
    """The parts of the saved places of a record. The record itself does not have its county."""
    rows = session.exec(
        select(SubstrateLocation.source_details_json).where(
            col(SubstrateLocation.stylebook_location_canonical_id) == record.id
        )
    ).all()
    return [(details or {}).get("place_extract_components") for details in rows]


def _is_same_place(
    session: Session, record: StylebookLocationCanonical, components: Mapping[str, Any]
) -> bool:
    country, state, city = jurisdiction_from_components(dict(components))
    if (record.country_code or "") != (country or "") or (record.subdivision_code or "") != (
        state or ""
    ):
        return False
    if " ".join((record.city_name or "").casefold().split()) != (city or "").casefold():
        return False
    if not _part(components, "county"):
        known = _record_components(session, record)
        return not known or any(same_components(found, components) for found in known)
    return any(same_components(found, components) for found in _record_components(session, record))


def find_catalog_record(
    session: Session,
    *,
    stylebook_id: int,
    name: str,
    location_type: str,
    components: object,
    boundary_id: int | None,
) -> StylebookLocationCanonical | None:
    """The one record that is this place, or None. Raises ``CatalogConflict``."""
    if not isinstance(components, Mapping):
        return None
    probe = SubstrateLocation(project_id=0, name=name, normalized_name=name.casefold())
    ids = {
        *canonical_ids_by_normalized_label(session, stylebook_id=stylebook_id, location=probe),
        *canonical_ids_from_location_name_keys(
            session, stylebook_id=stylebook_id, name_or_norm=name, trusted_alias_only=True
        ),
    }
    if not ids:
        return None
    rows = session.exec(
        select(StylebookLocationCanonical)
        .where(
            col(StylebookLocationCanonical.id).in_(ids),
            col(StylebookLocationCanonical.status) == "active",
            col(StylebookLocationCanonical.location_type) == location_type,
        )
        .execution_options(populate_existing=True)
    ).all()
    if location_type == "county" and boundary_id is not None:
        # The outline is the identity of a county, so the other parts are not needed.
        country, state, _city = jurisdiction_from_components(dict(components))
        rows = [r for r in rows if (r.country_code, r.subdivision_code) == (country, state)]
        if any(row.boundary_id not in (None, boundary_id) for row in rows):
            raise CatalogConflict(name)
        same = [row for row in rows if row.boundary_id == boundary_id]
    else:
        same = [row for row in rows if _is_same_place(session, row, components)]
    return same[0] if len(same) == 1 else None


def link_or_create_record(
    session: Session,
    *,
    stylebook_id: int,
    location: SubstrateLocation,
    entry: dict[str, Any],
    bucket: str,
    record: StylebookLocationCanonical | None,
    auto_apply: bool,
) -> bool:
    """Give a new place its record. Returns True when a record was added.

    ``location`` must be a row that this transaction added.
    """
    if record is not None and auto_apply:
        location.stylebook_location_canonical_id = str(record.id)
        location.canonical_link_status = CANONICAL_LINK_LINKED
        location.canonical_review_reasons_json = [
            {"code": "linked_answered_place_name", "canonical_id": str(record.id)}
        ]
        session.add(location)
        session.flush()
        record_canonical_evidence_changed(
            session,
            stylebook_id=stylebook_id,
            entity_type="location",
            canonical_id=str(record.id),
            label=str(record.label),
            change="substrate_linked",
        )
        return False
    if record is not None:
        plan = CanonicalPersistPlan(
            decision=CanonicalPersistDecision.LINK_EXISTING,
            existing_canonical_id=str(record.id),
            resolution_reasons=({"code": "linked_answered_place_name"},),
        )
    elif is_private_place_or_residence(location, entry):
        plan = CanonicalPersistPlan(
            decision=CanonicalPersistDecision.DEFER,
            resolution_reasons=(
                {"code": "private_place_or_residence", "message": "Private place or residence"},
            ),
        )
    else:
        plan = defer_create_of_a_likely_duplicate(
            session,
            stylebook_id=stylebook_id,
            location=location,
            entry=entry,
            plan=CanonicalPersistPlan(
                decision=CanonicalPersistDecision.MATERIALIZE_NEW,
                resolution_reasons=({"code": "created_for_answered_place_name"},),
            ),
        )
    if auto_apply:
        apply_canonical_persist_plan(
            session,
            stylebook_id=stylebook_id,
            location=location,
            plan=plan,
            places_bucket=bucket,
            auto_apply_canonicalization=True,
        )
    else:
        apply_canonical_persist_plan_review_only(
            session,
            stylebook_id=stylebook_id,
            location=location,
            plan=plan,
            places_bucket=bucket,
        )
    created = location.stylebook_location_canonical_id
    if created is None:
        return False
    new_record = session.get(StylebookLocationCanonical, created)
    if new_record is not None:
        new_record.added_by_place_answer = True
        session.add(new_record)
        session.flush()
    return True
