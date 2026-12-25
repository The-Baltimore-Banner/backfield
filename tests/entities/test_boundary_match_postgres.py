"""PostGIS coverage for a search by stored boundary.

The map is synthetic. West County and East County meet at -76.5. West County has a notch: Notch
City fills it and belongs to neither county, so the county's box contains the city and the
county's polygon does not. Each test runs inside one outer transaction that is rolled back, so
the database keeps no data.

These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with PostGIS,
migrated to head.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldBoundary,
    BackfieldBoundaryLayer,
    BackfieldBoundaryLicense,
    BackfieldOrganization,
    BackfieldProject,
    StylebookLocationCanonical,
    SubstrateArticle,
    SubstrateLocation,
    SubstrateLocationMention,
)
from backfield_entities.geo.boundary_match import (
    BoundaryMatch,
    BoundaryMatchClass,
    BoundarySearchUnsupportedError,
    SearchBoundaryNotFoundError,
    best_boundary_match,
    boundary_match_join,
    require_search_boundary,
)
from backfield_entities.geo.boundary_overlap import record_layer_overlaps
from backfield_entities.public.article_geo_cells import (
    PublicArticleGeoCellsParams,
    aggregate_article_geo_cells,
    aggregate_article_geo_cells_in_boundary,
)
from backfield_entities.public.article_geo_search import (
    ArticleBoundaryParams,
    PublicArticleGeoSearchMode,
    PublicArticleGeoSearchParams,
    match_articles_in_boundary,
    search_public_articles_by_geo,
)
from backfield_entities.public.location_geo_search import (
    PublicLocationGeoSearchMode,
    PublicLocationGeoSearchParams,
    match_locations_in_boundary,
    search_public_locations_by_geo,
)
from backfield_entities.public.locations import PublicLocationSearchParams
from sqlalchemy import func, text
from sqlmodel import Session

from tests.project_helpers import (
    dispose_test_engines,  # noqa: F401 (autouse fixture)
    make_test_engine,
    project_ownership_fields,
)

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

requires_postgres = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)

CONTAINED = BoundaryMatch(BoundaryMatchClass.contained)
APPROXIMATE = BoundaryMatch(BoundaryMatchClass.partial, approximate=True)

# One degree of longitude at 39.05 N, in meters. Good to a few parts in a thousand.
_METERS_PER_DEGREE_LNG = 86_500.0


def _ring(west: float, south: float, east: float, north: float) -> str:
    return f"(({west} {south},{east} {south},{east} {north},{west} {north},{west} {south}))"


def _multi(*rings: str) -> str:
    return f"MULTIPOLYGON({','.join(rings)})"


def _box(west: float, south: float, east: float, north: float) -> str:
    return f"POLYGON{_ring(west, south, east, north)}"


_STATE = _multi(_ring(-77.0, 39.0, -76.0, 40.0))
_NOTCH_CITY = _multi(_ring(-77.0, 39.8, -76.8, 40.0))
# West County's box is (-77.0, 39.0, -76.5, 40.0). Its northwest corner is Notch City.
_WEST = (
    "MULTIPOLYGON(((-77.0 39.0,-76.5 39.0,-76.5 40.0,-76.8 40.0,-76.8 39.8,-77.0 39.8,-77.0 39.0)))"
)
_EAST = _multi(_ring(-76.5, 39.0, -76.0, 40.0))
_CITY = _multi(_ring(-76.8, 39.5, -76.6, 39.6))  # inside West County
_SPANNING_CITY = _multi(_ring(-76.6, 39.4, -76.4, 39.5))  # half in each county
# Drawn on another map: 2% of it crosses the city's east edge, and it is 100% in West County.
_NEIGHBORHOOD = _multi(_ring(-76.649, 39.52, -76.599, 39.54))


@dataclass
class _World:
    session: Session
    organization_id: int
    project_id: int
    stylebook_id: int
    license_id: int
    source: str
    shapes: dict[str, int] = field(default_factory=dict)

    def layer(self, name: str, **values: object) -> BackfieldBoundaryLayer:
        row = BackfieldBoundaryLayer(
            **{
                "key": f"{name}-{uuid4().hex[:8]}",
                "name": name,
                "source": self.source,
                "vintage_year": 2026,
                "license_id": self.license_id,
                **values,
            }
        )
        self.session.add(row)
        self.session.flush()
        return row

    def boundary(self, layer: BackfieldBoundaryLayer, unit_type: str, name: str, wkt: str) -> int:
        row = BackfieldBoundary(
            layer_id=layer.id,
            unit_type=unit_type,
            external_id=name,
            name=name,
            geometry=func.ST_GeomFromText(wkt, 4326),
        )
        self.session.add(row)
        self.session.flush()
        assert row.id is not None
        self.shapes[name] = row.id
        return row.id

    def location(
        self,
        wkt: str | None = None,
        *,
        link: str | None = None,
        kind: str | None = None,
        location_type: str = "place",
    ) -> int:
        """Store a location and return its id. ``link`` names a boundary of this world."""
        name = f"loc-{uuid4().hex[:8]}"
        row = SubstrateLocation(
            project_id=self.project_id,
            name=name,
            normalized_name=name,
            location_type=location_type,
            geometry_kind=kind,
            boundary_id=self.shapes[link] if link else None,
        )
        self.session.add(row)
        self.session.flush()
        assert row.id is not None
        self._store_geometry("substrate_location", row.id, wkt)
        return row.id

    def article(self, *location_ids: int, extent: str | None = None, **values: object) -> int:
        row = SubstrateArticle(
            **{
                "project_id": self.project_id,
                "headline": "Test",
                "text": "Test",
                "pub_date": date(2026, 5, 1),
                **values,
            }
        )
        self.session.add(row)
        self.session.flush()
        assert row.id is not None
        for location_id in location_ids:
            self.session.add(
                SubstrateLocationMention(
                    article_id=row.id, location_id=location_id, nature="primary", extent=extent
                )
            )
        self.session.flush()
        return row.id

    def canonical(
        self,
        label: str,
        wkt: str | None = None,
        *,
        link: str | None = None,
        status: str = "active",
    ) -> str:
        row = StylebookLocationCanonical(
            stylebook_id=self.stylebook_id,
            label=label,
            slug=f"{label.lower()}-{uuid4().hex[:8]}",
            status=status,
            boundary_id=self.shapes[link] if link else None,
        )
        self.session.add(row)
        self.session.flush()
        self._store_geometry("stylebook_location_canonical", row.id, wkt)
        return row.id

    def _store_geometry(self, table: str, row_id: int | str, wkt: str | None) -> None:
        if wkt is not None:
            self.session.exec(  # type: ignore[call-overload]
                text(
                    f"UPDATE {table} SET geometry = ST_GeomFromText(:wkt, 4326) WHERE id = :id"
                ).bindparams(wkt=wkt, id=row_id)
            )

    def search(self, boundary: str, **filters: object) -> dict[int, BoundaryMatch]:
        found = match_articles_in_boundary(
            self.session,
            project_id=self.project_id,
            params=ArticleBoundaryParams(boundary_id=self.shapes[boundary], **filters),  # type: ignore[arg-type]
        )
        return {item.article_id: item.match for item in found}

    def match(self, location_id: int, boundary: str) -> BoundaryMatch | None:
        """The match of an article whose only location is ``location_id``."""
        article_id = self.article(location_id)
        return self.search(boundary).get(article_id)


def _organization(session: Session) -> int:
    row = BackfieldOrganization(name="Test", slug=f"boundary-match-{uuid4().hex[:8]}")
    session.add(row)
    session.flush()
    assert row.id is not None
    return row.id


@pytest.fixture
def world() -> Iterator[_World]:
    engine = make_test_engine(_DATABASE_URL)
    with engine.connect() as connection:
        outer = connection.begin()
        try:
            with Session(bind=connection, join_transaction_mode="create_savepoint") as session:
                yield _build_world(session)
        finally:
            outer.rollback()


def _build_world(session: Session) -> _World:
    organization_id = _organization(session)
    project = BackfieldProject(
        **project_ownership_fields(session, organization_id),
        organization_id=organization_id,
        name="Boundary match",
        slug=f"boundary-match-{uuid4().hex[:8]}",
    )
    license_row = BackfieldBoundaryLicense(key=f"test-{uuid4().hex[:8]}", name="Test")
    session.add(project)
    session.add(license_row)
    session.flush()
    assert project.id is not None and license_row.id is not None
    world = _World(
        session=session,
        organization_id=organization_id,
        project_id=project.id,
        stylebook_id=int(project.stylebook_id),
        license_id=license_row.id,
        source=f"test-tiger-{uuid4().hex[:8]}",
    )
    # The first place layer gets lower ids than the counties and the second gets higher ids, so
    # the tests read the overlap table from both sides of a pair.
    places_before = world.layer("places-before")
    world.boundary(places_before, "city", "spanning", _SPANNING_CITY)
    world.boundary(places_before, "city", "notch", _NOTCH_CITY)
    neighborhoods_before = world.layer(
        "neighborhoods-before", source=f"test-city-gis-{uuid4().hex[:8]}"
    )
    world.boundary(neighborhoods_before, "neighborhood", "neighborhood-before", _NEIGHBORHOOD)
    counties = world.layer("counties")
    world.boundary(counties, "county", "west", _WEST)
    world.boundary(counties, "county", "east", _EAST)
    states = world.layer("states")
    world.boundary(states, "state", "state", _STATE)
    places_after = world.layer("places-after")
    world.boundary(places_after, "city", "city", _CITY)
    world.boundary(places_after, "city", "spanning-after", _SPANNING_CITY)
    neighborhoods = world.layer("neighborhoods", source=f"test-city-gis-{uuid4().hex[:8]}")
    for layer in (neighborhoods_before, neighborhoods):
        layer.declared_parent_boundary_id = world.shapes["city"]
        layer.declared_by = "test reviewer"
        layer.declared_on = date(2026, 12, 17)
    session.flush()
    world.boundary(neighborhoods, "neighborhood", "neighborhood", _NEIGHBORHOOD)
    for layer in (
        places_before,
        counties,
        states,
        places_after,
        neighborhoods_before,
        neighborhoods,
    ):
        assert layer.id is not None
        record_layer_overlaps(session, layer.id)
    return world


def _partial(share: float, *, tolerance: float = 0.01) -> BoundaryMatch:
    return BoundaryMatch(
        BoundaryMatchClass.partial,
        share=pytest.approx(share, abs=tolerance),  # type: ignore[arg-type]
    )


# --- the county polygon against its box -------------------------------------------------------


@requires_postgres
def test_a_city_in_the_countys_box_but_not_its_polygon_is_not_found(world: _World) -> None:
    west_box = (-77.0, 39.0, -76.5, 40.0)
    city_point = world.article(world.location("POINT(-76.9 39.9)"))
    city_link = world.article(world.location(_NOTCH_CITY, link="notch"))
    county_point = world.article(world.location("POINT(-76.9 39.2)"))

    by_box, _total = search_public_articles_by_geo(
        world.session,
        project_id=world.project_id,
        params=PublicArticleGeoSearchParams(
            mode=PublicArticleGeoSearchMode.bbox,
            **dict(zip(("min_lng", "min_lat", "max_lng", "max_lat"), west_box, strict=True)),
        ),
    )
    assert {int(item.id) for item in by_box} == {city_point, city_link, county_point}
    assert world.search("west") == {county_point: CONTAINED}


# --- points -----------------------------------------------------------------------------------


@requires_postgres
@pytest.mark.parametrize(("meters_east", "expected"), [(-35, CONTAINED), (35, None), (1, None)])
def test_a_point_is_tested_exactly(
    world: _World, meters_east: float, expected: BoundaryMatch | None
) -> None:
    lng = -76.6 + meters_east / _METERS_PER_DEGREE_LNG
    location = world.location(f"POINT({lng} 39.55)")
    assert world.match(location, "city") == expected


@requires_postgres
@pytest.mark.parametrize(("meters_west", "expected"), [(-35, CONTAINED), (35, None), (1, None)])
def test_a_point_in_the_notch_of_a_county_is_tested_exactly(
    world: _World, meters_west: float, expected: BoundaryMatch | None
) -> None:
    """These points are inside the county's box, so only the polygon can keep them out."""
    lng = -76.8 - meters_west / _METERS_PER_DEGREE_LNG
    assert world.match(world.location(f"POINT({lng} 39.9)"), "west") == expected


# --- linked boundaries -----------------------------------------------------------------------


@requires_postgres
def test_a_location_linked_to_the_search_boundary_itself_is_contained(world: _World) -> None:
    assert world.match(world.location(link="west"), "west") == CONTAINED


@requires_postgres
@pytest.mark.parametrize("linked", ["city", "west", "notch", "neighborhood"])
def test_a_linked_boundary_inside_the_search_boundary_is_contained(
    world: _World, linked: str
) -> None:
    assert world.match(world.location(link=linked), "state") == CONTAINED


@requires_postgres
@pytest.mark.parametrize("linked", ["neighborhood", "neighborhood-before"])
def test_a_neighborhood_that_reaches_outside_its_city_is_contained(
    world: _World, linked: str
) -> None:
    """The stored decision wins over the shape: 2% of the neighborhood is outside the city.

    ``neighborhood-before`` has a lower id than the city, so it is the other side of its pair.
    """
    location = world.location(_NEIGHBORHOOD, link=linked, kind="boundary")
    assert world.match(location, "city") == CONTAINED


@requires_postgres
@pytest.mark.parametrize("linked", ["spanning", "spanning-after"])
@pytest.mark.parametrize("county", ["west", "east"])
def test_a_city_in_two_counties_is_partial_in_each(world: _World, linked: str, county: str) -> None:
    """``spanning`` has a lower id than the counties and ``spanning-after`` a higher one."""
    assert world.match(world.location(link=linked), county) == _partial(0.5)


@requires_postgres
def test_a_location_larger_than_the_search_boundary_is_partial_with_its_own_share(
    world: _World,
) -> None:
    """A story about the state shows in a city search with a small share: 2% of the state."""
    assert world.match(world.location(link="state"), "city") == _partial(0.02, tolerance=0.001)


@requires_postgres
def test_a_linked_location_never_falls_back_to_its_shape(world: _World) -> None:
    """The table has no row for these two, so a shape that covers half the county is ignored."""
    location = world.location(_box(-77.0, 39.0, -76.5, 39.5), link="neighborhood")
    assert world.match(location, "east") is None
    assert world.match(world.location(_box(-76.4, 39.1, -76.3, 39.2), link="notch"), "east") is None


@requires_postgres
def test_deleting_a_boundary_keeps_the_location_and_clears_its_link(world: _World) -> None:
    location_id = world.location("POINT(-76.7 39.55)", link="notch")
    world.session.exec(  # type: ignore[call-overload]
        text("DELETE FROM backfield_boundary WHERE id = :id").bindparams(id=world.shapes["notch"])
    )
    world.session.expire_all()
    location = world.session.get(SubstrateLocation, location_id)
    assert location is not None and location.boundary_id is None
    assert world.match(location_id, "city") == CONTAINED


# --- boxes ------------------------------------------------------------------------------------


@requires_postgres
@pytest.mark.parametrize("kind", ["viewport_box", "llm_box", "caller_box", None])
def test_a_box_is_contained_or_approximate(world: _World, kind: str | None) -> None:
    inside = world.location(_box(-76.9, 39.1, -76.8, 39.2), kind=kind)
    crossing = world.location(_box(-76.6, 39.1, -76.4, 39.2), kind=kind)
    outside = world.location(_box(-76.4, 39.1, -76.3, 39.2), kind=kind)
    assert world.match(inside, "west") == CONTAINED
    assert world.match(crossing, "west") == APPROXIMATE
    assert world.match(crossing, "east") == APPROXIMATE
    assert world.match(outside, "west") is None


@requires_postgres
def test_a_box_that_only_shares_an_edge_is_outside(world: _World) -> None:
    location = world.location(_box(-76.5, 39.1, -76.4, 39.2), kind="viewport_box")
    assert world.match(location, "west") is None
    assert world.match(location, "east") == CONTAINED


@requires_postgres
def test_a_box_around_the_whole_search_boundary_is_approximate(world: _World) -> None:
    location = world.location(_box(-78.0, 38.0, -75.0, 41.0), kind="viewport_box")
    assert world.match(location, "city") == APPROXIMATE


@requires_postgres
def test_an_invalid_shape_does_not_fail_the_search(world: _World) -> None:
    """A self-crossing polygon that spans the county line, next to a good row."""
    bowtie = "POLYGON((-76.6 39.1,-76.4 39.2,-76.4 39.1,-76.6 39.2,-76.6 39.1))"
    crossing = world.article(world.location(bowtie))
    good = world.article(world.location("POINT(-76.7 39.55)"))
    assert world.search("west") == {crossing: APPROXIMATE, good: CONTAINED}


# --- lines ------------------------------------------------------------------------------------


@requires_postgres
def test_a_street_inside_the_county_is_contained(world: _World) -> None:
    location = world.location("LINESTRING(-76.9 39.1,-76.7 39.2)", kind="line")
    assert world.match(location, "west") == CONTAINED


@requires_postgres
def test_a_street_across_the_county_line_has_its_share_of_length(world: _World) -> None:
    location = world.location("LINESTRING(-76.6 39.1,-76.2 39.1)", kind="line")
    assert world.match(location, "west") == _partial(0.25, tolerance=0.001)
    assert world.match(location, "east") == _partial(0.75, tolerance=0.001)


@requires_postgres
def test_the_share_of_a_street_is_measured_in_meters(world: _World) -> None:
    """Equal degrees east and north are not equal lengths: at 39 N, east is shorter."""
    bend = "LINESTRING(-76.6 39.1,-76.5 39.1,-76.4 39.1,-76.4 39.2)"
    match = world.match(world.location(bend, kind="line"), "west")
    assert match == _partial(0.304, tolerance=0.002)  # 1/3 in degrees


@requires_postgres
def test_a_small_share_of_a_street_is_not_hidden(world: _World) -> None:
    location = world.location("LINESTRING(-76.4999 39.1,-76.5001 39.1,-76.9 39.1)", kind="line")
    match = world.match(location, "east")
    assert match is not None and match.share == pytest.approx(0.00025, rel=0.05)


@requires_postgres
def test_a_street_that_ends_at_the_county_line_is_outside(world: _World) -> None:
    location = world.location("LINESTRING(-76.5 39.1,-76.4 39.1)", kind="line")
    assert world.match(location, "west") is None


# --- who can search what ----------------------------------------------------------------------


@requires_postgres
def test_a_search_refuses_another_organizations_boundary(world: _World) -> None:
    theirs = world.layer("theirs", organization_id=_organization(world.session))
    world.boundary(theirs, "neighborhood", "theirs", _CITY)
    ours = world.layer("ours", organization_id=world.organization_id)
    world.boundary(ours, "neighborhood", "ours", _CITY)
    world.article(world.location("POINT(-76.7 39.55)"))

    assert len(world.search("ours")) == 1
    with pytest.raises(SearchBoundaryNotFoundError):
        world.search("theirs")
    world.shapes["missing"] = 2_000_000_000
    with pytest.raises(SearchBoundaryNotFoundError):
        world.search("missing")


def test_a_search_refuses_a_database_without_polygons() -> None:
    with Session(make_test_engine("sqlite://")) as session:
        with pytest.raises(BoundarySearchUnsupportedError):
            require_search_boundary(session, project_id=1, boundary_id=1)


# --- articles ---------------------------------------------------------------------------------


@requires_postgres
def test_an_article_takes_its_best_match_and_keeps_every_mention(world: _World) -> None:
    article = world.article(
        world.location(link="spanning"),
        world.location("POINT(-76.7 39.2)"),
        world.location("POINT(-76.2 39.2)"),
    )
    (found,) = match_articles_in_boundary(
        world.session,
        project_id=world.project_id,
        params=ArticleBoundaryParams(boundary_id=world.shapes["west"]),
    )
    assert (found.article_id, found.match) == (article, CONTAINED)
    assert [match for _, match in found.mentions] == [_partial(0.5), CONTAINED]


@requires_postgres
@pytest.mark.parametrize("extent", [None, "coextensive", "within_place"])
def test_extent_does_not_hide_a_partial_match(world: _World, extent: str | None) -> None:
    article = world.article(world.location(link="spanning"), extent=extent)
    assert world.search("west") == {article: _partial(0.5)}


@requires_postgres
def test_article_filters_apply(world: _World) -> None:
    point = "POINT(-76.7 39.2)"
    wanted = world.article(world.location(point, location_type="address"))
    world.article(world.location(point, location_type="place"))
    world.article(world.location(point, location_type="address"), pub_date=date(2020, 1, 1))
    world.article(world.location(point, location_type="address"), deleted=True)
    found = world.search(
        "west",
        location_types=("address",),
        natures=("primary",),
        pub_date_from=date(2026, 1, 1),
    )
    assert found == {wanted: CONTAINED}
    assert world.search("west", natures=("mentioned",)) == {}


@requires_postgres
def test_a_deleted_mention_does_not_match(world: _World) -> None:
    article = world.article(world.location("POINT(-76.7 39.2)"))
    assert world.search("west") == {article: CONTAINED}
    world.session.exec(  # type: ignore[call-overload]
        text(
            "UPDATE substrate_location_mention SET deleted = true WHERE article_id = :id"
        ).bindparams(id=article)
    )
    assert world.search("west") == {}


# --- cells -----------------------------------------------------------------------------------


def _with_cell(world: _World, location_id: int, cell: str) -> int:
    world.session.exec(  # type: ignore[call-overload]
        text(
            "UPDATE substrate_location SET h3_cell = :cell, h3_resolution = 4 WHERE id = :id"
        ).bindparams(cell=cell, id=location_id)
    )
    return location_id


@requires_postgres
def test_cells_count_contained_locations_only(world: _World) -> None:
    from h3 import latlng_to_cell

    cell = latlng_to_cell(39.2, -76.7, 4)
    world.article(_with_cell(world, world.location("POINT(-76.7 39.2)"), cell))
    world.article(_with_cell(world, world.location(link="spanning"), cell))
    world.article(_with_cell(world, world.location("POINT(-76.9 39.9)"), cell))
    params = PublicArticleGeoCellsParams(
        min_lng=0.0, min_lat=0.0, max_lng=1.0, max_lat=1.0, resolution=4
    )
    result = aggregate_article_geo_cells_in_boundary(
        world.session,
        project_id=world.project_id,
        boundary_id=world.shapes["west"],
        params=params,
    )
    assert [(row.h3_cell, row.article_count) for row in result.cells] == [(cell, 1)]
    assert result.bbox_extent_km == pytest.approx(69, abs=2)  # West County, not the params box


@requires_postgres
def test_cells_accept_a_location_type_and_a_nature_together(world: _World) -> None:
    from h3 import latlng_to_cell

    cell = latlng_to_cell(39.2, -76.7, 4)
    world.article(_with_cell(world, world.location("POINT(-76.7 39.2)"), cell))
    result = aggregate_article_geo_cells(
        world.session,
        project_id=world.project_id,
        params=PublicArticleGeoCellsParams(
            min_lng=-77.0,
            min_lat=39.0,
            max_lng=-76.5,
            max_lat=39.5,
            resolution=4,
            location_type="place",
            natures=("primary",),
        ),
    )
    assert [row.article_count for row in result.cells] == [1]


# --- canonical locations ----------------------------------------------------------------------


@requires_postgres
def test_canonical_locations_follow_the_same_rules(world: _World) -> None:
    linked = world.canonical("Alpha", link="spanning")
    point = world.canonical("Bravo", "POINT(-76.7 39.2)")
    box = world.canonical("Charlie", _box(-76.6, 39.1, -76.4, 39.2))
    world.canonical("Delta", "POINT(-76.9 39.9)")
    world.canonical("Echo", "POINT(-76.7 39.2)", status="retired")

    def search(q: str | None = None) -> list[tuple[str, BoundaryMatch]]:
        return match_locations_in_boundary(
            world.session,
            stylebook_id=world.stylebook_id,
            project_id=world.project_id,
            boundary_id=world.shapes["west"],
            params=PublicLocationSearchParams(q=q),
        )

    assert search() == [(linked, _partial(0.5)), (point, CONTAINED), (box, APPROXIMATE)]
    assert search("brav") == [(point, CONTAINED)]


# --- pure rules -------------------------------------------------------------------------------


def test_the_best_match_is_contained_then_highest_share_then_approximate() -> None:
    low = BoundaryMatch(BoundaryMatchClass.partial, share=0.01)
    high = BoundaryMatch(BoundaryMatchClass.partial, share=0.6)
    assert best_boundary_match([APPROXIMATE, low, high, CONTAINED]) == CONTAINED
    assert best_boundary_match([APPROXIMATE, low, high]) == high
    assert best_boundary_match([APPROXIMATE, low]) == low


def test_the_predicate_has_no_distance_tolerance() -> None:
    sql = boundary_match_join("sl").lower()
    for function in ("st_dwithin", "st_buffer", "st_expand", "st_distance", "st_snap"):
        assert function not in sql


def test_the_location_alias_must_be_an_identifier() -> None:
    with pytest.raises(ValueError):
        boundary_match_join("sl; DROP TABLE x")


# --- the search by point and radius -----------------------------------------------------------
#
# A linked state, county, or city matches a radius search only when the circle holds all of it.
# Everything else matches by distance.

_CITY_CENTER = (-76.7, 39.55)
# A town of about half a mile by 0.7 miles. The circle around its corner holds a part of it.
_TOWN = _multi(_ring(-76.71, 39.55, -76.70, 39.56))
_TOWN_CORNER = (-76.70, 39.55)


def _articles_near(
    world: _World, center: tuple[float, float], radius_miles: float, **filters: object
) -> set[int]:
    items, _total = search_public_articles_by_geo(
        world.session,
        project_id=world.project_id,
        params=PublicArticleGeoSearchParams(
            mode=PublicArticleGeoSearchMode.point,
            center_lng=center[0],
            center_lat=center[1],
            radius_miles=radius_miles,
            **filters,  # type: ignore[arg-type]
        ),
    )
    return {int(item.id) for item in items}


def _canonicals_near(world: _World, center: tuple[float, float], radius_miles: float) -> list[str]:
    items, _total = search_public_locations_by_geo(
        world.session,
        stylebook_id=world.stylebook_id,
        project_id=world.project_id,
        params=PublicLocationGeoSearchParams(
            mode=PublicLocationGeoSearchMode.point,
            center_lng=center[0],
            center_lat=center[1],
            radius_miles=radius_miles,
        ),
    )
    return [str(item.id) for item in items]


def _small_unit(world: _World, unit_type: str) -> str:
    """Store the town's shape as ``unit_type`` and return its name in the world."""
    name = f"small-{unit_type}"
    world.boundary(world.layer(name, source=f"test-{uuid4().hex[:8]}"), unit_type, name, _TOWN)
    return name


@requires_postgres
@pytest.mark.parametrize("extent", [None, "coextensive", "within_place"])
def test_a_story_about_the_state_does_not_answer_a_small_radius(
    world: _World, extent: str | None
) -> None:
    article_id = world.article(world.location(_STATE, link="state"), extent=extent)
    assert article_id not in _articles_near(world, _CITY_CENTER, 2.0)
    # The control: the same story is found when the circle holds the whole state.
    assert article_id in _articles_near(world, (-76.5, 39.5), 100.0)


@requires_postgres
@pytest.mark.parametrize(
    ("unit_type", "expected"),
    [
        ("state", False),
        ("county", False),
        ("city", False),
        ("cdp", True),
        ("neighborhood", True),
    ],
)
def test_the_stored_unit_type_decides_and_not_the_size(
    world: _World, unit_type: str, expected: bool
) -> None:
    """One small shape, crossed by the circle, under each unit type."""
    name = _small_unit(world, unit_type)
    article_id = world.article(world.location(_TOWN, link=name))
    canonical_id = world.canonical(name, _TOWN, link=name)
    assert (article_id in _articles_near(world, _TOWN_CORNER, 0.4)) is expected
    assert (canonical_id in _canonicals_near(world, _TOWN_CORNER, 0.4)) is expected
    # The control: every unit type matches when the circle holds the whole shape.
    assert article_id in _articles_near(world, _TOWN_CORNER, 1.0)
    assert canonical_id in _canonicals_near(world, _TOWN_CORNER, 1.0)


@requires_postgres
def test_a_neighborhood_near_the_center_still_matches(world: _World) -> None:
    """The center is outside the neighborhood and less than a mile from it."""
    article_id = world.article(world.location(_NEIGHBORHOOD, link="neighborhood"))
    center = (-76.66, 39.53)
    assert article_id in _articles_near(world, center, 1.0)
    assert article_id not in _articles_near(world, center, 0.1)


@requires_postgres
def test_a_location_with_no_link_matches_by_distance(world: _World) -> None:
    """The location type is a label from the text. Only the link says what the shape is."""
    box = world.article(world.location(_STATE, location_type="state"))
    point = world.article(world.location("POINT(-76.70 39.56)"))
    canonical_id = world.canonical("unlinked", _STATE)
    assert {box, point} <= _articles_near(world, _CITY_CENTER, 2.0)
    assert canonical_id in _canonicals_near(world, _CITY_CENTER, 2.0)


@requires_postgres
def test_a_box_search_still_finds_the_state_around_it(world: _World) -> None:
    article_id = world.article(world.location(_STATE, link="state"))
    canonical_id = world.canonical("state", _STATE, link="state")
    box = {"min_lng": -76.71, "min_lat": 39.54, "max_lng": -76.69, "max_lat": 39.56}
    articles, _total = search_public_articles_by_geo(
        world.session,
        project_id=world.project_id,
        params=PublicArticleGeoSearchParams(mode=PublicArticleGeoSearchMode.bbox, **box),
    )
    locations, _total = search_public_locations_by_geo(
        world.session,
        stylebook_id=world.stylebook_id,
        project_id=world.project_id,
        params=PublicLocationGeoSearchParams(mode=PublicLocationGeoSearchMode.bbox, **box),
    )
    assert article_id in {int(item.id) for item in articles}
    assert canonical_id in {str(item.id) for item in locations}


@requires_postgres
def test_an_invalid_shape_does_not_fail_a_radius_search(world: _World) -> None:
    """A stored ring can cross itself. One such row must not fail the whole search."""
    crossed = "POLYGON((-76.71 39.54,-76.69 39.56,-76.69 39.54,-76.71 39.56,-76.71 39.54))"
    article_id = world.article(world.location(crossed), extent="within_place")
    assert article_id not in _articles_near(world, _CITY_CENTER, 0.5)
    assert article_id in _articles_near(world, _CITY_CENTER, 2.0)


@requires_postgres
@pytest.mark.parametrize("radius_miles", [2900.0, 6000.0, 12500.0])
def test_a_very_large_radius_still_finds_the_state(world: _World, radius_miles: float) -> None:
    """PostGIS cannot draw a circle of this size, so the search must not depend on one."""
    article_id = world.article(world.location(_STATE, link="state"), extent="within_place")
    canonical_id = world.canonical("state", _STATE, link="state")
    assert article_id in _articles_near(world, _CITY_CENTER, radius_miles)
    assert canonical_id in _canonicals_near(world, _CITY_CENTER, radius_miles)
