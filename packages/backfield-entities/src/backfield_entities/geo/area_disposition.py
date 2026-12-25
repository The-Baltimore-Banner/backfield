"""What the geocode agent decided about the shape of an area or a street.

The agent writes one of these values on a place entry as ``geocode_disposition``, and the worker
keeps it in ``substrate_location.source_details_json``. Without it, a place that has no shape on
purpose looks the same as a place whose geocoder failed.
"""

from __future__ import annotations

from backfield_db import SubstrateLocation
from sqlalchemy import ColumnElement, and_
from sqlmodel import col

DISPOSITION_KEY = "geocode_disposition"

LINKED_BOUNDARY = "linked_boundary"
ABSTAINED_NO_BOUNDARY = "abstained_no_boundary"
ABSTAINED_AMBIGUOUS_BOUNDARY = "abstained_ambiguous_boundary"
#: No database was attached to the run, so nobody looked. This is not a decision.
ABSTAINED_NO_LOOKUP = "abstained_no_boundary_lookup"
#: A country is known by its ISO code. No boundary layer has countries yet.
COUNTRY_IDENTITY = "accepted_authoritative_identity"

#: The street service answered, and it has no line for the street.
ABSTAINED_NO_LINE = "abstained_no_line"
#: Several different streets have the name, and nothing says which one the story means.
ABSTAINED_AMBIGUOUS_LINE = "abstained_ambiguous_line"
#: The street has more pieces than one lookup reads. Part of it would look like all of it.
ABSTAINED_INCOMPLETE_LINE = "abstained_incomplete_line"

STREET_ABSTENTIONS: frozenset[str] = frozenset(
    {ABSTAINED_NO_LINE, ABSTAINED_AMBIGUOUS_LINE, ABSTAINED_INCOMPLETE_LINE}
)

SHAPELESS_BY_DECISION: frozenset[str] = (
    frozenset({ABSTAINED_NO_BOUNDARY, ABSTAINED_AMBIGUOUS_BOUNDARY, COUNTRY_IDENTITY})
    | STREET_ABSTENTIONS
)


def shapeless_by_decision() -> ColumnElement[bool]:
    """A filter on ``substrate_location``: no geometry, and the agent chose that."""
    disposition = col(SubstrateLocation.source_details_json)[DISPOSITION_KEY].as_string()
    return and_(
        col(SubstrateLocation.geometry).is_(None),
        disposition.in_(sorted(SHAPELESS_BY_DECISION)),
    )
