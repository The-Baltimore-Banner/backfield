"""One entry point to the shared matcher for any substrate row."""

from __future__ import annotations

from backfield_db import SubstrateLocation, SubstrateOrganization, SubstratePerson
from sqlmodel import Session

from backfield_entities.entities.location.policy import location_match_shortlist
from backfield_entities.entities.organization.recall import organization_match_shortlist
from backfield_entities.entities.person.recall import person_match_shortlist
from backfield_entities.matching.contract import MatchShortlist

SubstrateMatchRow = SubstrateLocation | SubstratePerson | SubstrateOrganization


def substrate_match_shortlist(
    session: Session,
    *,
    stylebook_id: int,
    row: SubstrateMatchRow,
    limit: int,
    semantic_embedding_model: str | None = None,
) -> MatchShortlist:
    """Ranked canonical candidates for one mention, identical for ingest, UI, and review.

    The semantic channel runs only when ``semantic_embedding_model`` names the LiteLLM route of
    the project's current semantic embedding model; it then compares only vectors from that
    model.
    """
    if isinstance(row, SubstrateLocation):
        return location_match_shortlist(
            session,
            stylebook_id=stylebook_id,
            location=row,
            limit=limit,
            semantic_embedding_model=semantic_embedding_model,
        )
    if isinstance(row, SubstratePerson):
        return person_match_shortlist(
            session,
            stylebook_id=stylebook_id,
            person=row,
            limit=limit,
            semantic_embedding_model=semantic_embedding_model,
        )
    return organization_match_shortlist(
        session,
        stylebook_id=stylebook_id,
        organization=row,
        limit=limit,
        semantic_embedding_model=semantic_embedding_model,
    )
