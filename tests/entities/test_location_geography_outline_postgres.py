"""The check for far-away linked places, against real outlines, on both database paths.

Each case runs on SQLite (the Python path) and on PostGIS (the SQL path), through the list and the
count. The PostGIS half needs ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with
PostGIS, migrated to head. It runs in a transaction that is rolled back.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldOrganization,
    BackfieldProject,
    Stylebook,
    StylebookCleanupDismissal,
    StylebookLocationCanonical,
    SubstrateLocation,
)
from backfield_entities.canonical.link import CANONICAL_LINK_LINKED, CANONICAL_LINK_PENDING
from backfield_entities.geo.geometry_bind import assign_geojson_geometry, geojson_to_wkt
from backfield_entities.geo.outline import (
    is_real_outline,
    outline_distance_km,
    real_outline_sql,
)
from backfield_entities.quality.finders.location_geography_issues import (
    count_location_geography_issues,
    list_location_geography_issues,
    substrate_is_distant_from_canonical,
)
from sqlalchemy import text
from sqlmodel import Session, SQLModel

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

Shape = dict[str, Any]


def _point(lon: float, lat: float) -> Shape:
    return {"type": "Point", "coordinates": [lon, lat]}


def _ring(west: float, south: float, east: float, north: float) -> list[list[float]]:
    return [[west, south], [east, south], [east, north], [west, north], [west, south]]


def _polygon(*rings: list[list[float]]) -> Shape:
    return {"type": "Polygon", "coordinates": list(rings)}


def _multi(*rings: list[list[float]]) -> Shape:
    return {"type": "MultiPolygon", "coordinates": [[ring] for ring in rings]}


# A coarse outline of Texas. The rectangle around it also holds eastern New Mexico.
_TEXAS_RING = [
    [-106.6, 31.9], [-103.06, 32.0], [-103.04, 36.5], [-100.0, 36.5], [-100.0, 34.56],
    [-97.2, 33.85], [-94.04, 33.55], [-94.04, 31.99], [-93.53, 31.2], [-93.8, 29.7],
    [-95.0, 29.1], [-97.2, 27.6], [-97.15, 25.95], [-99.1, 26.4], [-99.5, 27.5],
    [-101.4, 29.77], [-103.15, 28.98], [-104.5, 29.6], [-106.6, 31.9],
]  # fmt: skip
_TEXAS = _polygon(_TEXAS_RING)
_TEXAS_LINKED = _multi(_TEXAS_RING)
_TEXAS_BOX = _polygon(_ring(-106.6, 25.95, -93.53, 36.5))

_SANTA_FE = _point(-105.94, 35.69)  # in the rectangle, 262 km from the outline
_ABILENE = _point(-99.73, 32.45)  # inside, and more than 150 km from every edge
_HOBBS = _point(-103.14, 32.70)  # in the rectangle, 8 km outside the outline
_SHREVEPORT = _point(-93.75, 32.52)  # in the rectangle, 27 km outside the outline
_NEW_ORLEANS = _point(-90.07, 29.95)  # outside the rectangle, 350 km from the outline
_BALTIMORE = _point(-76.61, 39.29)
_NEWFOUNDLAND = _point(-55, 49)  # so far away that both paths flagged it before outlines
_AROUND_ABILENE = _polygon(_ring(-106.73, 25.45, -92.73, 39.45))

_WITH_HOLE = _polygon(_ring(-100, 35, -90, 45), _ring(-98, 37, -92, 43))
_TWO_PARTS = _multi(_ring(-100, 40, -99, 41), _ring(-90, 40, -89, 41))
# Both sides of the antimeridian, like Alaska. The center of its box is near longitude 0.
_ALASKA = _multi(_ring(172, 52, 180, 53), _ring(-180, 52, -141, 70))
# A triangle whose box center is 126 km from the square, and whose centroid is 214 km from it.
_SQUARE_LINKED = _multi(_ring(-90, 40.5, -89, 41.5))
_TRIANGLE = _polygon([[-90.3, 38], [-84.7, 38], [-84.7, 44], [-90.3, 38]])

_OUTLINE_CASES = [
    pytest.param(_TEXAS, _SANTA_FE, True, id="in-rectangle-far-from-outline"),
    pytest.param(_TEXAS_LINKED, _SANTA_FE, True, id="multipolygon-in-rectangle-far-from-outline"),
    pytest.param(_TEXAS, _ABILENE, False, id="inside-far-from-every-edge"),
    pytest.param(_TEXAS, _HOBBS, False, id="in-rectangle-near-outline"),
    pytest.param(_TEXAS, _SHREVEPORT, False, id="just-outside-far-from-center"),
    pytest.param(_TEXAS, _NEW_ORLEANS, True, id="outside-rectangle-next-state"),
    pytest.param(_TEXAS, _BALTIMORE, True, id="outside-rectangle-other-region"),
    pytest.param(_TEXAS, _NEWFOUNDLAND, True, id="known-bad"),
    pytest.param(_TEXAS, _AROUND_ABILENE, False, id="linked-area-larger-than-outline"),
    pytest.param(_WITH_HOLE, _point(-95, 40), True, id="in-hole"),
    pytest.param(_WITH_HOLE, _point(-99, 40), False, id="beside-hole"),
    pytest.param(_TWO_PARTS, _point(-94.5, 40.5), True, id="between-parts"),
    pytest.param(_TWO_PARTS, _point(-89.5, 40.5), False, id="in-second-part"),
    pytest.param(_ALASKA, _ALASKA, False, id="same-outline-across-antimeridian"),
    pytest.param(_SQUARE_LINKED, _TRIANGLE, False, id="linked-area-uses-box-center"),
]

# The two paths already differed on rectangles: only the Python path allows for the size of the
# rectangle. These values were read from the code before outlines were used, and must not move.
_LINE = {"type": "LineString", "coordinates": [[-100.0, 31.0], [-94.0, 31.0]]}
_UNCHANGED_CASES = [
    pytest.param(_TEXAS_BOX, _SANTA_FE, False, False, id="rectangle-inside"),
    pytest.param(_TEXAS_BOX, _NEW_ORLEANS, False, True, id="rectangle-next-state"),
    pytest.param(_TEXAS_BOX, _NEWFOUNDLAND, True, True, id="rectangle-known-bad"),
    pytest.param(_TEXAS_BOX, _point(-93.3, 33), False, True, id="rectangle-just-outside"),
    pytest.param(_point(-88.28, 42.04), _point(-97.45, 31.05), True, True, id="point-far"),
    pytest.param(_point(-88.28, 42.04), _point(-88.0, 41.9), False, False, id="point-near"),
    pytest.param(_LINE, _point(-94.0, 31.5), False, True, id="line-near-its-end"),
    pytest.param(_LINE, _BALTIMORE, True, True, id="line-far"),
]


@pytest.fixture(params=["sqlite", pytest.param("postgresql", marks=requires_postgres)])
def session(request: pytest.FixtureRequest) -> Iterator[Session]:
    if request.param == "sqlite":
        engine = make_test_engine("sqlite://")
        SQLModel.metadata.create_all(engine)
    else:
        engine = make_test_engine(_DATABASE_URL)
    with engine.connect() as connection:
        transaction = connection.begin()
        with Session(bind=connection) as session:
            yield session
        transaction.rollback()


def _project(session: Session, organization_id: int | None = None) -> BackfieldProject:
    slug = uuid4().hex[:8]
    if organization_id is None:
        organization = BackfieldOrganization(name=slug, slug=slug)
        session.add(organization)
        session.flush()
        organization_id = int(organization.id or 0)
    project = BackfieldProject(
        **project_ownership_fields(session, organization_id),
        organization_id=organization_id,
        name=slug,
        slug=slug,
    )
    session.add(project)
    session.flush()
    return project


def _canonical(session: Session, stylebook_id: int, shape: Shape) -> str:
    row = StylebookLocationCanonical(
        stylebook_id=stylebook_id, label="Area", slug=uuid4().hex[:8]
    )
    assign_geojson_geometry(session, row, shape)
    session.add(row)
    session.flush()
    return str(row.id)


def _link(
    session: Session,
    project: BackfieldProject,
    canonical_id: str,
    place: Shape,
    status: str = CANONICAL_LINK_LINKED,
) -> None:
    location = SubstrateLocation(
        project_id=int(project.id or 0),
        name="Place",
        normalized_name="place",
        identity_fingerprint=uuid4().hex,
        stylebook_location_canonical_id=canonical_id,
        canonical_link_status=status,
    )
    assign_geojson_geometry(session, location, place)
    session.add(location)
    session.flush()


def _flagged_in(session: Session, project: BackfieldProject) -> int:
    """How many linked places of ``project`` are flagged, after the list and the count agree."""
    scope: dict[str, Any] = {
        "stylebook_id": int(project.stylebook_id),
        "organization_id": int(project.organization_id),
        "project_ids": [int(project.id or 0)],
    }
    rows, total = list_location_geography_issues(session, **scope, limit=10, offset=0)
    assert count_location_geography_issues(session, **scope) == total == len(rows)
    assert all(item.issue == "distant_linked_places" for item in rows)
    return sum(item.distant_linked_count for item in rows)


def _flagged(session: Session, canonical: Shape, *places: Shape) -> int:
    project = _project(session)
    canonical_id = _canonical(session, int(project.stylebook_id), canonical)
    for place in places:
        _link(session, project, canonical_id, place)
    return _flagged_in(session, project)


@pytest.mark.parametrize(("canonical", "place", "flagged"), _OUTLINE_CASES)
def test_outline(session: Session, canonical: Shape, place: Shape, flagged: bool) -> None:
    assert _flagged(session, canonical, place) == int(flagged)


@pytest.mark.parametrize(("canonical", "place", "flagged"), _OUTLINE_CASES)
def test_outline_without_a_database(canonical: Shape, place: Shape, flagged: bool) -> None:
    assert (
        substrate_is_distant_from_canonical(
            substrate_geometry_json=place, canonical_geometry_json=canonical
        )
        is flagged
    )


@pytest.mark.parametrize(("canonical", "place", "on_sqlite", "on_postgres"), _UNCHANGED_CASES)
def test_a_row_with_no_outline_is_unchanged(
    session: Session, canonical: Shape, place: Shape, on_sqlite: bool, on_postgres: bool
) -> None:
    is_sqlite = session.get_bind().dialect.name == "sqlite"
    assert _flagged(session, canonical, place) == int(on_sqlite if is_sqlite else on_postgres)


def test_only_the_far_places_of_an_outline_are_counted(session: Session) -> None:
    places = (_SANTA_FE, _ABILENE, _HOBBS, _SHREVEPORT, _NEW_ORLEANS)
    assert _flagged(session, _TEXAS, *places) == 2


def test_only_the_links_of_the_project_and_stylebook_count_until_dismissed(
    session: Session,
) -> None:
    project = _project(session)
    other_project = _project(session, int(project.organization_id))
    other_stylebook = Stylebook(
        organization_id=int(project.organization_id), name="Other", slug=uuid4().hex[:8]
    )
    session.add(other_stylebook)
    session.flush()
    canonical_id = _canonical(session, int(project.stylebook_id), _TEXAS)
    _link(session, project, canonical_id, _SANTA_FE)
    # None of these counts: a near place of another row, a row in another Stylebook, a link that
    # is not confirmed, and a link in another project.
    near_id = _canonical(session, int(project.stylebook_id), _SANTA_FE)
    _link(session, project, near_id, _SANTA_FE)
    elsewhere_id = _canonical(session, int(other_stylebook.id or 0), _TEXAS)
    _link(session, project, elsewhere_id, _SANTA_FE)
    _link(session, project, canonical_id, _SANTA_FE, CANONICAL_LINK_PENDING)
    _link(session, other_project, canonical_id, _SANTA_FE)
    assert _flagged_in(session, project) == 1

    session.add(
        StylebookCleanupDismissal(
            stylebook_id=int(project.stylebook_id),
            check_id="missing-geometry-locations",
            pair_key=canonical_id,
        )
    )
    session.flush()
    assert _flagged_in(session, project) == 0


def test_the_minimum_distance_applies_to_an_outline() -> None:
    assert not substrate_is_distant_from_canonical(
        substrate_geometry_json=_SANTA_FE, canonical_geometry_json=_TEXAS, min_distance_km=300
    )
    assert substrate_is_distant_from_canonical(
        substrate_geometry_json=_SHREVEPORT, canonical_geometry_json=_TEXAS, min_distance_km=20
    )


_BOX = _ring(-77, 39, -76, 40)


@requires_postgres
@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        pytest.param(_polygon(_BOX), False, id="rectangle"),
        pytest.param(_polygon(_BOX[::-1]), False, id="rectangle-clockwise"),
        pytest.param(_polygon([*_BOX[2:], *_BOX[1:3]]), False, id="rectangle-other-start"),
        # The next five have the area or the extent of a rectangle.
        pytest.param(_multi(_BOX), True, id="one-part-multipolygon"),
        pytest.param(_polygon([[-77, 39], [-76.5, 39], *_BOX[1:]]), True, id="extra-edge-point"),
        pytest.param(
            _polygon([[-77, 39], [-76, 40], [-76, 39], [-77, 40], [-77, 39]]), True, id="bow-tie"
        ),
        pytest.param(
            _polygon([[-77, 39], [-76, 39], [-77, 39], [-77, 40], [-77, 39]]), True, id="retraced"
        ),
        pytest.param(
            _polygon([[-77, 39], [-76, 39], [-76, 40], [-77, 39.9999999], [-77, 39]]),
            True,
            id="almost-rectangle",
        ),
        pytest.param(_polygon(_BOX, _ring(-76.8, 39.2, -76.2, 39.8)), True, id="hole"),
        pytest.param(
            _polygon([[-77, 39.5], [-76.5, 39], [-76, 39.5], [-76.5, 40], [-77, 39.5]]),
            True,
            id="rotated-square",
        ),
        pytest.param(_TEXAS, True, id="outline"),
        pytest.param(_point(-77, 39), False, id="point"),
        pytest.param(_LINE, False, id="line"),
    ],
)
def test_python_and_sql_agree_on_what_an_outline_is(shape: Shape, expected: bool) -> None:
    query = f"SELECT {real_outline_sql('g')} FROM (SELECT ST_GeomFromText(:wkt, 4326) AS g) AS t"
    with make_test_engine(_DATABASE_URL).connect() as connection:
        in_sql = connection.scalar(text(query), {"wkt": geojson_to_wkt(shape)})
    assert is_real_outline(shape) is expected
    assert in_sql is expected


def test_distance_of_santa_fe_from_the_outline_of_texas() -> None:
    assert outline_distance_km(-105.94, 35.69, _TEXAS) == pytest.approx(261.6, abs=0.1)


@requires_postgres
@pytest.mark.parametrize("place", [_SANTA_FE, _ABILENE, _HOBBS, _SHREVEPORT, _NEW_ORLEANS])
def test_python_and_sql_agree_on_the_distance(place: Shape) -> None:
    lon, lat = place["coordinates"]
    query = text(
        "SELECT ST_Distance(ST_GeogFromText(:outline), ST_GeogFromText(:place), false) / 1000"
    )
    with make_test_engine(_DATABASE_URL).connect() as connection:
        in_sql = connection.scalar(
            query, {"outline": geojson_to_wkt(_TEXAS), "place": geojson_to_wkt(place)}
        )
    # Texas here has edges of up to 500 km, which PostGIS draws as great circles.
    assert outline_distance_km(lon, lat, _TEXAS) == pytest.approx(in_sql, abs=0.5)
