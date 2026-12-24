"""A street's line in the saved place, in the location cache, and in each search.

Each test runs inside one outer transaction that is rolled back. These tests need
``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with PostGIS, migrated to head.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldBoundary,
    BackfieldBoundaryLayer,
    BackfieldBoundaryLicense,
    BackfieldOrganization,
    BackfieldProject,
    SubstrateArticle,
    SubstrateLocation,
    SubstrateLocationCache,
    SubstrateLocationMention,
)
from backfield_entities.entities.location.geometry_apply import mark_geometry_editorial_override
from backfield_entities.geo.geometry_bind import assign_geojson_geometry
from backfield_entities.geo.h3_index import derive_h3_index
from backfield_entities.public.article_geo_search import (
    ArticleBoundaryParams,
    PublicArticleGeoSearchMode,
    PublicArticleGeoSearchParams,
    match_articles_in_boundary,
    search_public_articles_by_geo,
)
from backfield_entities.public.article_hub import location_mentions_out_by_ids
from sqlalchemy import func
from sqlmodel import Session, col, select
from worker.substrate.content.geography_guard import (
    DestructiveGeographyReplaceBlocked,
    assert_geography_retained,
)
from worker.substrate.entities.location.upsert import _upsert_location, replaced_street_names

from tests.project_helpers import (
    dispose_test_engines,  # noqa: F401 (autouse fixture)
    make_test_engine,
    project_ownership_fields,
)

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

pytestmark = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

_NAME = "Long Road, Testville, TL"
#: A road that runs diagonally, so two corners of its box are far from it.
_LINE = {"type": "LineString", "coordinates": [[-76.60, 39.00], [-76.50, 39.10]]}
_TWO_LINES = {
    "type": "MultiLineString",
    "coordinates": [_LINE["coordinates"], [[-76.50, 39.11], [-76.45, 39.16]]],
}
_BOX = {
    "type": "Polygon",
    "coordinates": [[[-76.6, 39.0], [-76.5, 39.0], [-76.5, 39.1], [-76.6, 39.1], [-76.6, 39.0]]],
}


def _entry(
    result: dict[str, Any] | None, *, name: str = _NAME, geocoder: str = "x", **fields: Any
) -> dict[str, Any]:
    entry = {"id": uuid4().hex, "location": name, "original_text": name, "type": "street_road"}
    if result is not None:
        entry["geocode"] = {"geocode_type": geocoder, "result": result}
    return {**entry, **fields}


def _line_entry(shape: dict[str, Any] = _LINE, **fields: Any) -> dict[str, Any]:
    result = {
        "id": "street_line:Long_Road",
        "formatted_address": _NAME,
        "geometry": shape,
        "geometry_kind": "line",
    }
    return _entry(result, geocoder="nominatim_street_line", **fields)


def _box_entry(source: str, **fields: Any) -> dict[str, Any]:
    """What the agent wrote before: a box with an id from the way it was made."""
    result = {"id": f"{source}:Long_Road", "formatted_address": f"{_NAME} (old)", "geometry": _BOX}
    return _entry(result, geocoder=source, **fields)


def _abstention(**fields: Any) -> dict[str, Any]:
    return _entry(None, geocode_disposition="abstained_no_line", **fields)


def _outage() -> dict[str, Any]:
    return _entry(None, geocoded=False, reason="Geocoding produced no result for street_road")


@dataclass
class _World:
    session: Session
    organization_id: int
    project_id: int

    def save(
        self, entry: dict[str, Any], bucket: str = "areas.other", *, update_existing: bool = True
    ) -> SubstrateLocation:
        saved = _upsert_location(
            self.session,
            project_id=self.project_id,
            bucket=bucket,
            entry=entry,
            run_id="run",
            graph_id="graph",
            update_existing=update_existing,
        )
        assert saved is not None
        self.session.flush()
        self.session.expire_all()
        return saved.location

    def shapes(self) -> list[str | None]:
        """The real PostGIS type of each location, oldest first."""
        kinds = select(func.GeometryType(SubstrateLocation.geometry)).where(
            SubstrateLocation.project_id == self.project_id
        )
        return list(self.session.exec(kinds.order_by(col(SubstrateLocation.id))).all())

    def cached(self) -> list[str | None]:
        types = select(SubstrateLocationCache.geometry_type).where(
            SubstrateLocationCache.project_id == self.project_id
        )
        return list(self.session.exec(types).all())

    def article(self, location: SubstrateLocation, extent: str | None = None) -> int:
        article = SubstrateArticle(
            project_id=self.project_id, headline="T", text="T", pub_date=date(2026, 5, 1)
        )
        self.session.add(article)
        self.session.flush()
        self.session.add(
            SubstrateLocationMention(
                article_id=article.id, location_id=location.id, nature="primary", extent=extent
            )
        )
        self.session.flush()
        return int(article.id)  # type: ignore[arg-type]

    def search(self, **params: Any) -> int:
        found = search_public_articles_by_geo(
            self.session,
            project_id=self.project_id,
            params=PublicArticleGeoSearchParams(**params),
        )
        return int(found[1])


@pytest.fixture
def world() -> Iterator[_World]:
    engine = make_test_engine(_DATABASE_URL)
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            with Session(connection, join_transaction_mode="create_savepoint") as session:
                organization = BackfieldOrganization(name="Test", slug=f"street-{uuid4().hex[:8]}")
                session.add(organization)
                session.flush()
                organization_id = int(organization.id)  # type: ignore[arg-type]
                project = BackfieldProject(
                    **project_ownership_fields(session, organization_id),
                    organization_id=organization_id,
                    name="Test",
                    slug=f"street-{uuid4().hex[:8]}",
                )
                session.add(project)
                session.flush()
                yield _World(session, organization_id, int(project.id))  # type: ignore[arg-type]
        finally:
            transaction.rollback()


# --- the saved place ---------------------------------------------------------


@pytest.mark.parametrize("shape", [_LINE, _TWO_LINES], ids=["one", "several"])
def test_a_street_is_saved_as_a_line(world: _World, shape: dict[str, Any]) -> None:
    row = world.save(_line_entry(shape))
    assert world.shapes() == [shape["type"].upper()]
    assert row.geometry_json == shape
    assert row.geometry_type == shape["type"]
    assert row.geometry_kind == "line"
    assert row.status == "resolved"
    assert row.h3_cell is not None
    assert world.cached() == [shape["type"]]


def test_the_article_output_has_the_line(world: _World) -> None:
    article_id = world.article(world.save(_line_entry()))
    mention = world.session.exec(
        select(SubstrateLocationMention.id).where(
            SubstrateLocationMention.article_id == article_id
        )
    ).one()
    out = location_mentions_out_by_ids(world.session, [int(mention)])  # type: ignore[arg-type]
    assert [o.geometry_json for o in out.values()] == [_LINE]


# --- an old box --------------------------------------------------------------


def test_a_new_line_replaces_the_box_on_every_older_row_of_the_street(world: _World) -> None:
    first = world.save(_box_entry("pelias_street_union"))
    second = world.save(_box_entry("nominatim_llm_raw"))
    assert world.shapes() == ["POLYGON", "POLYGON"]
    assert second.geometry_kind == "llm_box"

    saved = world.save(_line_entry())
    assert saved.id == first.id
    assert world.shapes() == ["LINESTRING", "LINESTRING"]
    assert (second.geometry_kind, second.geocode_type) == ("line", "nominatim_street_line")
    assert second.formatted_address == _NAME
    assert world.cached() == ["LineString"]

    # The next story finds the same row by the identity of the line.
    assert world.save(_line_entry()).id == first.id
    assert len(world.shapes()) == 2


def test_no_line_removes_the_box_from_the_rows_and_from_the_cache(world: _World) -> None:
    first = world.save(_box_entry("pelias_street_union"))
    second = world.save(_box_entry("nominatim_llm_raw"))
    assert world.cached() == ["Polygon"]

    assert world.save(_abstention()).id == first.id
    assert world.shapes() == [None, None]
    assert second.geometry_kind is None
    assert second.h3_cell is None
    assert second.source_details_json["geocode_disposition"] == "abstained_no_line"
    assert world.cached() == []


def test_no_line_does_not_remove_an_earlier_line(world: _World) -> None:
    """The row is found by its Stylebook identity, whatever the new answer is."""
    line = _line_entry()
    line["geocode"]["result"]["canonical_id"] = "canon-1"
    world.save(line)
    known = {"id": "stylebook:canon-1", "canonical_id": "canon-1"}
    world.save(_entry(known, geocoder="stylebook", geocode_disposition="abstained_no_line"))
    assert world.shapes() == ["LINESTRING"]


def test_no_line_removes_the_box_of_a_stylebook_street(world: _World) -> None:
    box = _box_entry("stylebook")
    box["geocode"]["result"]["canonical_id"] = "canon-1"
    world.save(box)
    known = {"id": "stylebook:canon-1", "canonical_id": "canon-1"}
    world.save(_entry(known, geocoder="stylebook", geocode_disposition="abstained_no_line"))
    assert world.shapes() == [None]


def test_an_outage_changes_no_older_row(world: _World) -> None:
    boxed = world.save(_box_entry("pelias_street_union"))
    edited = world.save(_box_entry("nominatim_llm_raw"))
    mark_geometry_editorial_override(edited)
    world.session.flush()

    review = world.save(_outage(), "needs_review")
    assert review.id not in (boxed.id, edited.id)
    assert world.shapes() == ["POLYGON", "POLYGON", None]
    assert edited.source_details_json["geometry_editorial_override"] is True


def test_a_line_in_review_changes_no_older_row(world: _World) -> None:
    world.save(_box_entry("pelias_street_union"))
    world.save(_line_entry(geocode_qa_code="geocode_component_mismatch"), "needs_review")
    assert world.shapes() == ["POLYGON", None]


def test_an_outage_after_a_decision_does_not_remove_an_editor_shape(world: _World) -> None:
    """The decision and the outage give the row the same identity: a name and no shape."""
    edited = world.save(_box_entry("pelias_street_union"))
    mark_geometry_editorial_override(edited)
    world.session.flush()
    world.save(_abstention())
    world.save(_outage(), "needs_review")
    assert edited.geometry_json == _BOX
    assert edited.source_details_json["geometry_editorial_override"] is True


def test_an_outage_does_not_remove_a_shape_drawn_after_a_decision(world: _World) -> None:
    row = world.save(_abstention())
    assign_geojson_geometry(world.session, row, _BOX, geometry_kind="caller_box")
    mark_geometry_editorial_override(row)
    world.session.flush()
    world.save(_outage(), "needs_review")
    assert row.geometry_json == _BOX
    assert row.geometry_kind == "caller_box"


def test_every_row_with_an_editor_shape_keeps_it(world: _World) -> None:
    edited = [world.save(_box_entry(way)) for way in ("pelias_street_union", "nominatim_llm_raw")]
    for row in edited:
        mark_geometry_editorial_override(row)
    world.session.flush()
    world.save(_line_entry())
    assert world.shapes() == ["POLYGON", "POLYGON"]


@pytest.mark.parametrize("answer", [_line_entry, _abstention])
def test_a_shape_that_an_editor_chose_stays(world: _World, answer: Any) -> None:
    boxed = world.save(_box_entry("pelias_street_union"))
    edited = world.save(_box_entry("nominatim_llm_raw"))
    mark_geometry_editorial_override(edited)
    world.session.flush()

    assert world.save(answer()).id == edited.id
    assert edited.geometry_json == _BOX
    assert boxed.geometry_json == (_LINE if answer is _line_entry else None)


def test_a_run_that_only_adds_does_not_change_older_rows(world: _World) -> None:
    world.save(_box_entry("pelias_street_union"))
    world.save(_line_entry(), update_existing=False)
    assert world.shapes() == ["POLYGON", "LINESTRING"]


@pytest.mark.parametrize(
    "other",
    [{"name": "Long Road, Elsewhere, TL"}, {"type": "neighborhood"}],
    ids=["other city", "other type"],
)
def test_a_different_place_keeps_its_box(world: _World, other: dict[str, str]) -> None:
    world.save(_box_entry("pelias_street_union", **other))
    world.save(_line_entry())
    assert world.shapes() == ["POLYGON", "LINESTRING"]


def test_only_an_answer_locks_the_older_rows() -> None:
    names = replaced_street_names(
        [
            ("areas.other", _line_entry()),
            ("areas.other", _abstention(location="Short Road")),
            ("areas.other", _box_entry("stylebook", location="Box Road")),
            ("needs_review", _outage() | {"location": "Down Road"}),
        ]
    )
    assert names == {_NAME.lower(), "short road"}


# --- searches ----------------------------------------------------------------


def _around(lng: float, lat: float, radius_miles: float) -> dict[str, Any]:
    return {
        "mode": PublicArticleGeoSearchMode.point,
        "center_lng": lng,
        "center_lat": lat,
        "radius_miles": radius_miles,
    }


def _within(west: float, south: float, east: float, north: float) -> dict[str, Any]:
    return {
        "mode": PublicArticleGeoSearchMode.bbox,
        "min_lng": west,
        "min_lat": south,
        "max_lng": east,
        "max_lat": north,
    }


def test_a_search_near_the_road_finds_it_and_a_search_in_its_box_does_not(world: _World) -> None:
    world.article(world.save(_line_entry()))
    # The middle of the road is not one of its two vertices.
    assert world.search(**_around(-76.55, 39.05, 0.5)) == 1
    # A corner of its box is more than 4 miles from the road.
    assert world.search(**_around(-76.51, 39.01, 1)) == 0
    assert world.search(**_within(-76.56, 39.04, -76.54, 39.06)) == 1
    assert world.search(**_within(-76.52, 39.00, -76.50, 39.02)) == 0


@pytest.mark.parametrize("shape", [_LINE, _TWO_LINES], ids=["one", "several"])
def test_a_story_about_one_spot_needs_the_whole_road_inside(
    world: _World, shape: dict[str, Any]
) -> None:
    world.article(world.save(_line_entry(shape)), extent="within_place")
    assert world.search(**_around(-76.53, 39.08, 20)) == 1
    assert world.search(**_around(-76.55, 39.05, 0.5)) == 0
    assert world.search(**_within(-76.7, 38.9, -76.4, 39.2)) == 1
    assert world.search(**_within(-76.56, 39.04, -76.54, 39.06)) == 0


def test_a_road_that_leaves_a_boundary_is_a_partial_match_with_its_share(world: _World) -> None:
    license_row = BackfieldBoundaryLicense(key=uuid4().hex, name="Test")
    world.session.add(license_row)
    world.session.flush()
    layer = BackfieldBoundaryLayer(
        key=uuid4().hex,
        name="Test",
        source=uuid4().hex,
        vintage_year=2026,
        license_id=license_row.id,
    )
    world.session.add(layer)
    world.session.flush()
    half = "MULTIPOLYGON(((-76.7 38.9,-76.55 38.9,-76.55 39.2,-76.7 39.2,-76.7 38.9)))"
    boundary = BackfieldBoundary(
        layer_id=layer.id,
        unit_type="city",
        external_id="half",
        name="Half",
        geometry=func.ST_GeomFromText(half, 4326),
    )
    world.session.add(boundary)
    world.session.flush()
    world.article(world.save(_line_entry()))
    [found] = match_articles_in_boundary(
        world.session,
        project_id=world.project_id,
        params=ArticleBoundaryParams(boundary_id=int(boundary.id)),  # type: ignore[arg-type]
    )
    assert found.match.match_class.value == "partial"
    assert found.match.share == pytest.approx(0.5, abs=0.001)


def test_a_line_gets_a_map_cell() -> None:
    for shape in (_LINE, _TWO_LINES):
        cell = derive_h3_index(shape)
        assert cell is not None
        assert cell.h3_resolution == 5


# --- quality checks ----------------------------------------------------------


def test_losing_a_box_by_decision_is_not_a_failed_geocoder(world: _World) -> None:
    row = world.save(_abstention())
    article_id = world.article(row)
    assert_geography_retained(world.session, article_id=article_id, before=1)

    failed = world.article(world.save(_outage(), "needs_review"))
    with pytest.raises(DestructiveGeographyReplaceBlocked):
        assert_geography_retained(world.session, article_id=failed, before=1)
