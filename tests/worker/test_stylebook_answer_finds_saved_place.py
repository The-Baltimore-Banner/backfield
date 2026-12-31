"""A place that was saved from a map answer is found again when the Stylebook answers for it."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from agate_nodes.geocode_agent.nodes.consolidate import consolidate_node
from agate_utils.geocoding.geocoding_types import (
    GeocodingResult,
    GeocodingResultData,
    GeometryPoint,
    stylebook_match_to_geocoding_result,
)
from backfield_db import (
    AgateRun,
    BackfieldOrganization,
    BackfieldProject,
    StylebookLocationCanonical,
    SubstrateLocation,
    SubstrateLocationCache,
    SubstrateLocationMention,
)
from backfield_entities.catalog.bootstrap import ensure_default_stylebook_for_organization
from backfield_entities.entities.location.geometry_apply import mark_geometry_editorial_override
from backfield_entities.entities.location.place_name_reviews import PLACE_NAME_REVIEW_SOURCE
from backfield_entities.ingest.geocode_cache.resolve import try_resolve_geocode_cache
from sqlmodel import Session, SQLModel, col, create_engine, select
from worker.substrate import persist_from_consolidated

from tests.project_helpers import project_ownership_fields

_CITY = ("Springfield, IL", "city", "wof:85940429")
_VENUE = ("The Old Mill, Springfield, IL", "place", "mixed:venue:1")
_POINT = [-89.65, 39.8]


class _Stories:
    """Stories of one project, which makes a Stylebook record for each new place."""

    def __init__(self, session: Session) -> None:
        self.session = session
        organization = BackfieldOrganization(name="Records", slug="records")
        session.add(organization)
        session.commit()
        organization_id = int(organization.id)  # type: ignore[arg-type]
        stylebook = ensure_default_stylebook_for_organization(session, organization_id)
        self.stylebook_id = int(stylebook.id)  # type: ignore[arg-type]
        project = BackfieldProject(
            **project_ownership_fields(session, organization_id),
            organization_id=organization_id,
            name="Records",
            slug="records",
        )
        session.add(project)
        session.commit()
        self.project_id = int(project.id)  # type: ignore[arg-type]
        session.add(AgateRun(id="run", graph_id="graph", status="running"))
        session.commit()

    def save(self, url: str, answer: GeocodingResult, *, name: str, kind: str) -> None:
        """Take the answer through the agent's last step and the real persist."""
        state: dict[str, Any] = {
            "location_text": name,
            "location_type": kind,
            "location_components": {},
            "original_text": name,
            "extra_fields": {},
            "geocoding_result": answer,
        }
        asyncio.run(consolidate_node(state))  # type: ignore[arg-type]
        persist_from_consolidated(
            self.session,
            project_id=self.project_id,
            graph_id="graph",
            run_id="run",
            consolidated={"text": f"{name}. {url}", "url": url, **state["final_output"]},
            db_output_params={
                "reconciliation_policy": "smart_merge",
                "auto_apply_canonicalization": True,
            },
        )
        self.session.commit()

    def from_stylebook(self, *, name: str, kind: str) -> GeocodingResult:
        match = try_resolve_geocode_cache(
            self.session,
            project_id=self.project_id,
            stylebook_id=self.stylebook_id,
            location_text=name,
            location_type=kind,
        )
        assert match is not None and match["confidence"]["source"] == "canonical_db"
        return stylebook_match_to_geocoding_result(match, name)

    def places(self) -> list[SubstrateLocation]:
        self.session.expire_all()
        query = select(SubstrateLocation).order_by(col(SubstrateLocation.id))
        return list(self.session.exec(query).all())

    def copy_of(self, place: SubstrateLocation, **changes: Any) -> SubstrateLocation:
        """Another place with the same name, type and record."""
        self.session.refresh(place)
        values = place.model_dump(exclude={"id", "created_at", "updated_at", "geometry"})
        copy = SubstrateLocation(**{**values, "identity_fingerprint": None, **changes})
        self.session.add(copy)
        self.session.commit()
        return copy


@pytest.fixture
def stories() -> Iterator[_Stories]:
    engine = create_engine("sqlite://", echo=False)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        yield _Stories(session)


def _map_answer(name: str, answer_id: str) -> GeocodingResult:
    return GeocodingResult(
        geocoder="pelias_structured",
        input_str=name,
        result=GeocodingResultData(
            id=answer_id,
            processed_str=f"{name}, USA",
            geometry=GeometryPoint(coordinates=_POINT),
            confidence={},
        ),
    )


def _identity(place: SubstrateLocation) -> tuple[Any, ...]:
    return (
        place.id,
        place.external_source,
        place.external_id,
        place.identity_fingerprint,
        place.formatted_address,
        place.geocode_type,
    )


@pytest.mark.parametrize(
    ("name", "kind", "answer_id"),
    # The last one has an id that is no identity, so the place is saved without an id.
    [_CITY, _VENUE, ("City Hall, Springfield, IL", "place", "h3:8926406acd7ffff")],
)
def test_map_and_stylebook_answers_find_one_place(
    stories: _Stories, name: str, kind: str, answer_id: str
) -> None:
    from_map = _map_answer(name, answer_id)
    stories.save("https://e.test/1", from_map, name=name, kind=kind)
    [place] = stories.places()
    saved = _identity(place)
    record_id = place.stylebook_location_canonical_id
    assert record_id is not None
    [cache_row] = stories.session.exec(select(SubstrateLocationCache)).all()
    cached = cache_row.model_dump(exclude={"geometry", "updated_at"})

    stories.save(
        "https://e.test/2", stories.from_stylebook(name=name, kind=kind), name=name, kind=kind
    )
    [place] = stories.places()
    assert _identity(place) == saved
    assert saved[4] == f"{name}, USA"
    if not answer_id.startswith("h3:"):
        assert answer_id in str(place.external_id)

    stories.save("https://e.test/3", from_map, name=name, kind=kind)
    stories.save(
        "https://e.test/4", stories.from_stylebook(name=name, kind=kind), name=name, kind=kind
    )
    [place] = stories.places()
    assert _identity(place) == saved
    assert place.stylebook_location_canonical_id == record_id
    assert len(stories.session.exec(select(StylebookLocationCanonical)).all()) == 1
    assert len(stories.session.exec(select(SubstrateLocationMention)).all()) == 4
    stories.session.refresh(cache_row)
    assert cache_row.model_dump(exclude={"geometry", "updated_at"}) == cached


def test_a_rerun_keeps_one_copy_of_a_place_that_staff_edited(stories: _Stories) -> None:
    name, kind, answer_id = _VENUE
    url = "https://e.test/1"
    stories.save(url, _map_answer(name, answer_id), name=name, kind=kind)
    [place] = stories.places()
    mention = stories.session.exec(select(SubstrateLocationMention)).one()
    mention.edited = True
    mention.role_in_story = "Written by staff"
    drawn = {"type": "Point", "coordinates": [-89.7, 39.9]}
    place.geometry_json = drawn
    mark_geometry_editorial_override(place)
    stories.session.add_all([mention, place])
    stories.session.commit()

    stories.save(url, stories.from_stylebook(name=name, kind=kind), name=name, kind=kind)

    active = stories.session.exec(
        select(SubstrateLocationMention).where(col(SubstrateLocationMention.deleted).is_(False))
    ).all()
    assert [(m.id, m.edited, m.role_in_story) for m in active] == [
        (mention.id, True, "Written by staff")
    ]
    [place] = stories.places()
    assert place.geometry_json == drawn and place.edited_by_person


@pytest.mark.parametrize(
    "other",
    [
        {"name": "Shop B, Springfield, IL", "normalized_name": "shop b, springfield, il"},
        {"location_type": "address"},
        {"source_kind": PLACE_NAME_REVIEW_SOURCE},
    ],
    ids=["another name", "another type", "a name that waits for review"],
)
def test_another_place_of_the_record_is_not_used(stories: _Stories, other: dict[str, Any]) -> None:
    name, kind, answer_id = _VENUE
    stories.save("https://e.test/1", _map_answer(name, answer_id), name=name, kind=kind)
    [place] = stories.places()
    for field, value in other.items():
        setattr(place, field, value)
    stories.session.add(place)
    stories.session.commit()
    stories.session.refresh(place)
    before = place.model_dump(exclude={"geometry"})

    answer = stories.from_stylebook(name=name, kind=kind)
    stories.save("https://e.test/2", answer, name=name, kind=kind)

    first, second = stories.places()
    stories.session.refresh(first)
    assert first.model_dump(exclude={"geometry"}) == before
    assert str(second.external_id).startswith("stylebook:")
    assert second.stylebook_location_canonical_id == first.stylebook_location_canonical_id


def test_the_choice_between_two_places_is_always_the_same(stories: _Stories) -> None:
    """The one with the id of the answer, then the one that a person edited, then the oldest."""
    name, kind, answer_id = _VENUE
    stories.save("https://e.test/1", _map_answer(name, answer_id), name=name, kind=kind)
    [oldest] = stories.places()
    middle = stories.copy_of(oldest, external_source="geocoder", external_id="b")
    edited = stories.copy_of(oldest, external_source="geocoder", external_id="c")
    answer = stories.from_stylebook(name=name, kind=kind)

    def used_for(url: str) -> int:
        stories.save(url, answer, name=name, kind=kind)
        newest = select(SubstrateLocationMention).order_by(col(SubstrateLocationMention.id).desc())
        return int(stories.session.exec(newest).first().location_id)  # type: ignore[union-attr]

    assert used_for("https://e.test/2") == oldest.id
    edited.edited_by_person = True
    stories.session.add(edited)
    stories.session.commit()
    assert used_for("https://e.test/3") == edited.id
    record_id = oldest.stylebook_location_canonical_id
    middle.external_source = "stylebook_location"
    middle.external_id = f"stylebook:{record_id}:the-old-mill-springfield-il"
    stories.session.add(middle)
    stories.session.commit()
    assert used_for("https://e.test/4") == middle.id
    assert len(stories.places()) == 3
