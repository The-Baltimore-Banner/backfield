"""Which boundary layers an organization can see.

A layer with no ``organization_id`` is shared reference data, such as TIGER counties, and every
organization sees it. A layer with an ``organization_id`` belongs to that organization only.
Every read of the boundary store on behalf of an organization (search by boundary, containment
search, place lists) filters layers through ``layer_visible_to``.
"""

from __future__ import annotations

from backfield_db.boundary_models import BackfieldBoundaryLayer
from sqlalchemy import ColumnElement, or_
from sqlmodel import Session, col, select


def layer_visible_to(organization_id: int) -> ColumnElement[bool]:
    """A filter on ``backfield_boundary_layer``: shared layers plus the organization's own."""
    owner = col(BackfieldBoundaryLayer.organization_id)
    return or_(owner.is_(None), owner == organization_id)


def visible_layers(session: Session, organization_id: int) -> list[BackfieldBoundaryLayer]:
    """The layers that ``organization_id`` can see, shared layers first, then by key."""
    statement = (
        select(BackfieldBoundaryLayer)
        .where(layer_visible_to(organization_id))
        .order_by(
            col(BackfieldBoundaryLayer.organization_id).is_not(None),
            col(BackfieldBoundaryLayer.key),
            col(BackfieldBoundaryLayer.id),
        )
    )
    return list(session.exec(statement).all())
