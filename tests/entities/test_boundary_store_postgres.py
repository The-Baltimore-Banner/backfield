"""PostGIS coverage for the boundary store and the load-time containment decision.

The shapes are synthetic rectangles, not real boundaries. Each test runs inside one outer
transaction that is rolled back, and uses source names of its own, so the overlap rules only
ever see the test's own rows and the shared database keeps no data.

These tests need ``BACKFIELD_DATABASE_URL_DIRECT`` pointing at PostgreSQL with PostGIS,
migrated to the boundary store revision.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import date
from uuid import uuid4

import pytest
from backfield_db import (
    BackfieldBoundary,
    BackfieldBoundaryLayer,
    BackfieldBoundaryLicense,
    BackfieldBoundaryOverlap,
    BackfieldUnitType,
)
from backfield_entities.geo.boundary_overlap import (
    DeclaredParentShareTooLowError,
    DeclaredParentSourceError,
    record_layer_overlaps,
)
from sqlalchemy import func, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from tests.project_helpers import (
    dispose_test_engines,  # noqa: F401 (autouse fixture)
    make_test_engine,
)

_DATABASE_URL = os.getenv("BACKFIELD_DATABASE_URL_DIRECT", "")

pytestmark = pytest.mark.skipif(
    not _DATABASE_URL.startswith("postgresql"),
    reason="requires BACKFIELD_DATABASE_URL_DIRECT for PostgreSQL",
)


def _box(west: float, south: float, east: float, north: float) -> str:
    return (
        f"MULTIPOLYGON((({west} {south},{east} {south},{east} {north},"
        f"{west} {north},{west} {south})))"
    )


# One state, two counties split at -76.5, and places inside them.
_STATE = _box(-77.0, 39.0, -76.0, 40.0)
_WEST_COUNTY = _box(-77.0, 39.0, -76.5, 40.0)
_EAST_COUNTY = _box(-76.5, 39.0, -76.0, 40.0)
_SPANNING_CITY = _box(-76.6, 39.4, -76.4, 39.5)  # half in each county
_CITY = _box(-76.8, 39.5, -76.6, 39.6)  # inside the west county
_NEIGHBOR_CITY = _box(-76.6, 39.5, -76.55, 39.6)  # shares the city's east edge


@pytest.fixture
def connection() -> Iterator[Connection]:
    engine = make_test_engine(_DATABASE_URL)
    with engine.connect() as conn:
        outer = conn.begin()
        try:
            yield conn
        finally:
            outer.rollback()


@pytest.fixture
def session(connection: Connection) -> Iterator[Session]:
    with Session(bind=connection, join_transaction_mode="create_savepoint") as db:
        yield db


class _Store:
    """Builds layers and boundaries for one test, under a source name of its own."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.source = f"test-tiger-{uuid4().hex[:8]}"
        self.city_source = f"test-city-gis-{uuid4().hex[:8]}"
        license_row = BackfieldBoundaryLicense(
            key=f"test-license-{uuid4().hex[:8]}", name="Test public domain"
        )
        session.add(license_row)
        session.flush()
        assert license_row.id is not None
        self.license_id = license_row.id

    def layer(
        self,
        name: str,
        *,
        source: str | None = None,
        vintage_year: int = 2026,
        declared_parent: BackfieldBoundary | None = None,
    ) -> BackfieldBoundaryLayer:
        layer = BackfieldBoundaryLayer(
            key=f"{name}-{uuid4().hex[:8]}",
            name=name,
            source=source or self.source,
            vintage_year=vintage_year,
            license_id=self.license_id,
        )
        if declared_parent is not None:
            layer.declared_parent_boundary_id = declared_parent.id
            layer.declared_by = "test reviewer"
            layer.declared_on = date(2026, 12, 17)
        self.session.add(layer)
        self.session.flush()
        return layer

    def boundary(
        self, layer: BackfieldBoundaryLayer, unit_type: str, name: str, wkt: str
    ) -> BackfieldBoundary:
        assert layer.id is not None
        boundary = BackfieldBoundary(
            layer_id=layer.id,
            unit_type=unit_type,
            external_id=name.lower().replace(" ", "-"),
            name=name,
            geometry=func.ST_GeomFromText(wkt, 4326),
        )
        self.session.add(boundary)
        self.session.flush()
        self.session.refresh(boundary)
        return boundary


def _overlap(
    session: Session, first: BackfieldBoundary, second: BackfieldBoundary
) -> BackfieldBoundaryOverlap | None:
    a_id, b_id = sorted((first.id, second.id))  # type: ignore[type-var]
    return session.get(BackfieldBoundaryOverlap, (a_id, b_id))


def _inside(session: Session, inner: BackfieldBoundary, outer: BackfieldBoundary) -> bool:
    row = _overlap(session, inner, outer)
    if row is None:
        return False
    return row.a_inside_b if row.boundary_a_id == inner.id else row.b_inside_a


def _share(session: Session, inner: BackfieldBoundary, outer: BackfieldBoundary) -> float:
    row = _overlap(session, inner, outer)
    assert row is not None
    return row.share_a_in_b if row.boundary_a_id == inner.id else row.share_b_in_a


def _parent_id(session: Session, boundary: BackfieldBoundary) -> int | None:
    session.refresh(boundary)
    return boundary.parent_boundary_id


def _tiger_like(store: _Store) -> dict[str, BackfieldBoundary]:
    """Load a state, two counties, and three places from one source and vintage."""
    states = store.layer("states")
    counties = store.layer("counties")
    places = store.layer("places")
    shapes = {
        "state": store.boundary(states, "state", "State", _STATE),
        "west": store.boundary(counties, "county", "West County", _WEST_COUNTY),
        "east": store.boundary(counties, "county", "East County", _EAST_COUNTY),
        "spanning": store.boundary(places, "city", "Spanning City", _SPANNING_CITY),
        "city": store.boundary(places, "city", "City", _CITY),
        "neighbor": store.boundary(places, "city", "Neighbor City", _NEIGHBOR_CITY),
    }
    for layer in (states, counties, places):
        assert layer.id is not None
        record_layer_overlaps(store.session, layer.id)
    return shapes


# --- registry and constraints ---------------------------------------------------------------


def test_unit_type_registry_separates_administrative_units(session: Session) -> None:
    rows = {row.key: row.is_administrative for row in session.exec(select(BackfieldUnitType))}
    assert rows["state"] is True
    assert rows["county"] is True
    assert rows["city"] is True
    assert rows["cdp"] is False
    assert rows["neighborhood"] is False
    assert "csa" not in rows


def test_a_layer_cannot_be_stored_without_a_license(connection: Connection) -> None:
    with pytest.raises(IntegrityError), connection.begin_nested():
        connection.execute(
            text(
                "INSERT INTO backfield_boundary_layer (key, name, source, vintage_year, license_id)"
                " VALUES ('no-license', 'x', 'src', 2026, NULL)"
            )
        )


def test_a_layer_cannot_be_stored_without_a_source(connection: Connection) -> None:
    license_id = connection.execute(
        text("INSERT INTO backfield_boundary_license (key, name) VALUES (:key, 'x') RETURNING id"),
        {"key": f"lic-{uuid4().hex[:8]}"},
    ).scalar_one()
    with pytest.raises(IntegrityError), connection.begin_nested():
        connection.execute(
            text(
                "INSERT INTO backfield_boundary_layer (key, name, source, vintage_year, license_id)"
                " VALUES ('no-source', 'x', NULL, 2026, :license_id)"
            ),
            {"license_id": license_id},
        )


def test_a_boundary_cannot_be_stored_without_a_layer(connection: Connection) -> None:
    with pytest.raises(IntegrityError), connection.begin_nested():
        connection.execute(
            text(
                "INSERT INTO backfield_boundary (layer_id, unit_type, external_id, name, geometry)"
                " VALUES (-1, 'county', 'x', 'x', ST_GeomFromText(:wkt, 4326))"
            ),
            {"wkt": _WEST_COUNTY},
        )


def test_an_invalid_shape_is_refused(session: Session, connection: Connection) -> None:
    store = _Store(session)
    layer = store.layer("bad")
    bowtie = "MULTIPOLYGON(((0 0,1 1,1 0,0 1,0 0)))"
    with pytest.raises(IntegrityError), connection.begin_nested():
        connection.execute(
            text(
                "INSERT INTO backfield_boundary (layer_id, unit_type, external_id, name, geometry)"
                " VALUES (:layer_id, 'county', 'bowtie', 'Bowtie', ST_GeomFromText(:wkt, 4326))"
            ),
            {"layer_id": layer.id, "wkt": bowtie},
        )


def test_a_declared_parent_needs_who_and_when(session: Session, connection: Connection) -> None:
    store = _Store(session)
    shapes = _tiger_like(store)
    with pytest.raises(IntegrityError), connection.begin_nested():
        connection.execute(
            text(
                "INSERT INTO backfield_boundary_layer"
                " (key, name, source, vintage_year, license_id, declared_parent_boundary_id)"
                " VALUES ('half-declared', 'x', 'city-gis', 2021, :license_id, :parent_id)"
            ),
            {"license_id": store.license_id, "parent_id": shapes["city"].id},
        )


def test_a_layer_record_stores_the_declared_parent_who_and_when(session: Session) -> None:
    store = _Store(session)
    shapes = _tiger_like(store)
    layer = store.layer(
        "neighborhoods", source=store.city_source, vintage_year=2021, declared_parent=shapes["city"]
    )
    session.expire(layer)
    assert layer.declared_parent_boundary_id == shapes["city"].id
    assert layer.declared_by == "test reviewer"
    assert layer.declared_on == date(2026, 12, 17)


# --- same source and vintage ----------------------------------------------------------------


def test_state_has_no_parent_and_county_parent_is_the_state(session: Session) -> None:
    shapes = _tiger_like(_Store(session))
    assert _parent_id(session, shapes["state"]) is None
    assert _parent_id(session, shapes["west"]) == shapes["state"].id
    assert _parent_id(session, shapes["east"]) == shapes["state"].id
    assert _parent_id(session, shapes["city"]) == shapes["west"].id


def test_a_city_that_spans_two_counties_is_inside_neither(session: Session) -> None:
    shapes = _tiger_like(_Store(session))
    spanning, west, east = shapes["spanning"], shapes["west"], shapes["east"]

    west_row = _overlap(session, spanning, west)
    east_row = _overlap(session, spanning, east)
    assert west_row is not None and east_row is not None
    assert west_row.method == east_row.method == "same_source"
    assert _share(session, spanning, west) == pytest.approx(0.5, abs=0.01)
    assert _share(session, spanning, east) == pytest.approx(0.5, abs=0.01)
    assert not _inside(session, spanning, west)
    assert not _inside(session, spanning, east)
    assert _inside(session, spanning, shapes["state"])
    assert _parent_id(session, spanning) == shapes["state"].id


def test_touching_boundaries_get_no_overlap_row(session: Session) -> None:
    shapes = _tiger_like(_Store(session))
    assert _overlap(session, shapes["west"], shapes["east"]) is None
    assert _overlap(session, shapes["city"], shapes["neighbor"]) is None


def test_a_city_with_the_same_shape_as_its_county_is_equivalent(session: Session) -> None:
    store = _Store(session)
    states = store.layer("states")
    counties = store.layer("counties")
    places = store.layer("places")
    state = store.boundary(states, "state", "State", _STATE)
    county = store.boundary(counties, "county", "Independent City County", _CITY)
    city = store.boundary(places, "city", "Independent City", _CITY)
    for layer in (states, counties, places):
        assert layer.id is not None
        record_layer_overlaps(session, layer.id)

    assert _inside(session, city, county)
    assert _inside(session, county, city)
    assert _parent_id(session, city) == state.id
    assert _parent_id(session, county) == state.id


def test_a_rerun_removes_rows_that_no_longer_hold(session: Session) -> None:
    store = _Store(session)
    shapes = _tiger_like(store)
    spanning, west, east = shapes["spanning"], shapes["west"], shapes["east"]
    assert _overlap(session, spanning, east) is not None
    # The place is redrawn wholly inside the west county, then its layer runs again.
    session.execute(
        text("UPDATE backfield_boundary SET geometry = ST_GeomFromText(:wkt, 4326) WHERE id = :id"),
        {"wkt": _box(-76.7, 39.4, -76.55, 39.45), "id": spanning.id},
    )
    report = record_layer_overlaps(session, spanning.layer_id)

    assert _overlap(session, spanning, east) is None
    assert _inside(session, spanning, west)
    assert _parent_id(session, spanning) == west.id
    assert report.parents_changed >= 1


def test_same_source_containment_is_transitive(session: Session) -> None:
    store = _Store(session)
    outer = store.boundary(store.layer("outer"), "state", "Outer", _box(-77.0, 39.0, -76.0, 40.0))
    # 0.00005 degrees of 0.90005 stick out of Outer: 99.994% inside, so Middle is inside.
    middle = store.boundary(
        store.layer("middle"), "county", "Middle", _box(-76.9, 39.1, -75.99995, 39.2)
    )
    # Inner fills the east end of Middle, sliver included: 99.975% inside Outer, below the
    # threshold on its own, but Inner is inside Middle and Middle is inside Outer.
    inner = store.boundary(
        store.layer("inner"), "city", "Inner", _box(-76.2, 39.1, -75.99995, 39.2)
    )
    for boundary in (outer, middle, inner):
        record_layer_overlaps(session, boundary.layer_id)

    assert _share(session, inner, outer) < 0.9999
    assert _inside(session, inner, middle)
    assert _inside(session, middle, outer)
    assert _inside(session, inner, outer)
    assert _parent_id(session, inner) == middle.id


def test_a_near_miss_share_is_reported_as_suspect(session: Session) -> None:
    store = _Store(session)
    counties = store.layer("counties")
    places = store.layer("places")
    county = store.boundary(counties, "county", "County", _WEST_COUNTY)
    # 0.0005 degrees of a 0.1-degree-wide place sit over the county edge: 99.5% inside.
    place = store.boundary(places, "city", "Edge Place", _box(-76.6, 39.4, -76.4995, 39.5))
    record_layer_overlaps(session, counties.id)  # type: ignore[arg-type]
    report = record_layer_overlaps(session, places.id)  # type: ignore[arg-type]

    assert not _inside(session, place, county)
    suspects = {(s.boundary_id, s.other_boundary_id) for s in report.same_source.suspect_shares}
    assert (place.id, county.id) in suspects


# --- declared parent ------------------------------------------------------------------------


def test_declared_parent_layer_shapes_are_inside_the_parent_and_its_ancestors(
    session: Session,
) -> None:
    store = _Store(session)
    shapes = _tiger_like(store)
    city, neighbor = shapes["city"], shapes["neighbor"]
    layer = store.layer(
        "neighborhoods", source=store.city_source, vintage_year=2021, declared_parent=city
    )
    inside = store.boundary(layer, "neighborhood", "Inner", _box(-76.75, 39.52, -76.7, 39.55))
    # A drawing sliver: 0.001 of 0.051 degrees lies over the neighboring city.
    edge = store.boundary(layer, "neighborhood", "Edge", _box(-76.65, 39.52, -76.599, 39.55))

    report = record_layer_overlaps(session, layer.id)  # type: ignore[arg-type]

    for shape in (inside, edge):
        for container in (city, shapes["west"], shapes["state"]):
            assert _inside(session, shape, container), (shape.name, container.name)
            row = _overlap(session, shape, container)
            assert row is not None and row.method == "declared_parent"
        assert _parent_id(session, shape) == city.id
    # The sliver makes no row with the neighboring city, so no partial match there.
    assert _overlap(session, edge, neighbor) is None
    assert _overlap(session, edge, shapes["east"]) is None

    assert report.declared_parent is not None
    lowest = report.declared_parent.lowest(1)[0]
    assert lowest.boundary_id == edge.id
    assert lowest.share == pytest.approx(0.05 / 0.051, abs=0.002)
    assert _share(session, edge, city) == pytest.approx(lowest.share)


def test_the_load_stops_when_a_shape_is_mostly_outside_the_declared_parent(
    session: Session,
) -> None:
    store = _Store(session)
    shapes = _tiger_like(store)
    layer = store.layer(
        "neighborhoods", source=store.city_source, vintage_year=2021, declared_parent=shapes["city"]
    )
    store.boundary(layer, "neighborhood", "Inner", _box(-76.75, 39.52, -76.7, 39.55))
    # 0.02 of 0.05 degrees inside the city: 40%.
    outside = store.boundary(layer, "neighborhood", "Outside", _box(-76.62, 39.52, -76.57, 39.55))

    with pytest.raises(DeclaredParentShareTooLowError) as excinfo:
        record_layer_overlaps(session, layer.id)  # type: ignore[arg-type]

    assert [share.boundary_id for share in excinfo.value.shares] == [outside.id]
    assert excinfo.value.shares[0].share == pytest.approx(0.4, abs=0.01)
    written = session.exec(
        select(BackfieldBoundaryOverlap).where(BackfieldBoundaryOverlap.method == "declared_parent")
    ).all()
    layer_ids = {
        row.id
        for row in session.exec(
            select(BackfieldBoundary).where(BackfieldBoundary.layer_id == layer.id)
        )
    }
    assert not [row for row in written if {row.boundary_a_id, row.boundary_b_id} & layer_ids]


def test_a_declared_parent_that_equals_its_county_reaches_both(session: Session) -> None:
    store = _Store(session)
    states = store.layer("states")
    counties = store.layer("counties")
    places = store.layer("places")
    state = store.boundary(states, "state", "State", _STATE)
    county = store.boundary(counties, "county", "Independent City County", _CITY)
    city = store.boundary(places, "city", "Independent City", _CITY)
    for tiger_layer in (states, counties, places):
        record_layer_overlaps(session, tiger_layer.id)  # type: ignore[arg-type]
    layer = store.layer(
        "neighborhoods", source=store.city_source, vintage_year=2021, declared_parent=city
    )
    shape = store.boundary(layer, "neighborhood", "Inner", _box(-76.75, 39.52, -76.7, 39.55))

    report = record_layer_overlaps(session, layer.id)  # type: ignore[arg-type]

    assert report.declared_parent is not None
    assert sorted(report.declared_parent.container_boundary_ids) == sorted(
        [state.id, county.id, city.id]
    )
    for container in (city, county, state):
        assert _inside(session, shape, container), container.name
    assert _parent_id(session, shape) in {city.id, county.id}


def test_rerunning_a_parent_layer_keeps_the_rows_of_a_layer_that_declared_it(
    session: Session,
) -> None:
    store = _Store(session)
    shapes = _tiger_like(store)
    city = shapes["city"]
    districts = store.layer(
        "districts", source=store.city_source, vintage_year=2021, declared_parent=city
    )
    district = store.boundary(districts, "neighborhood", "District", _box(-76.8, 39.5, -76.7, 39.6))
    record_layer_overlaps(session, districts.id)  # type: ignore[arg-type]
    blocks = store.layer(
        "blocks",
        source=f"test-blocks-{uuid4().hex[:8]}",
        vintage_year=2022,
        declared_parent=district,
    )
    block = store.boundary(blocks, "neighborhood", "Block", _box(-76.78, 39.52, -76.75, 39.55))
    record_layer_overlaps(session, blocks.id)  # type: ignore[arg-type]

    record_layer_overlaps(session, districts.id)  # type: ignore[arg-type]

    for container in (district, city, shapes["west"], shapes["state"]):
        assert _inside(session, block, container), container.name
    assert _parent_id(session, block) == district.id


def test_a_declared_parent_from_the_layers_own_source_is_refused(session: Session) -> None:
    store = _Store(session)
    shapes = _tiger_like(store)
    layer = store.layer("neighborhoods", declared_parent=shapes["city"])  # TIGER source
    store.boundary(layer, "neighborhood", "Inner", _box(-76.75, 39.52, -76.7, 39.55))

    with pytest.raises(DeclaredParentSourceError):
        record_layer_overlaps(session, layer.id)  # type: ignore[arg-type]
    assert _overlap(session, shapes["city"], shapes["west"]) is not None


def test_a_share_comparison_never_replaces_a_declared_row(session: Session) -> None:
    store = _Store(session)
    shapes = _tiger_like(store)
    # The city GIS draws its own outline of the city, declared inside the TIGER city.
    outlines = store.layer(
        "outlines", source=store.city_source, vintage_year=2021, declared_parent=shapes["city"]
    )
    outline = store.boundary(outlines, "city", "City Outline", _CITY)
    record_layer_overlaps(session, outlines.id)  # type: ignore[arg-type]
    # A district layer from another source declares the outline's district-sized part...
    districts = store.layer(
        "districts",
        source=f"test-districts-{uuid4().hex[:8]}",
        vintage_year=2021,
        declared_parent=outline,
    )
    district = store.boundary(
        districts, "neighborhood", "East District", _box(-76.7, 39.5, -76.6, 39.6)
    )
    record_layer_overlaps(session, districts.id)  # type: ignore[arg-type]
    # ...and a neighborhood layer from the city GIS declares the district. The neighborhood
    # sticks 2% out of the district and the outline, so a share comparison with the outline,
    # which has the same source and vintage, would say "not inside".
    neighborhoods = store.layer(
        "neighborhoods", source=store.city_source, vintage_year=2021, declared_parent=district
    )
    edge = store.boundary(
        neighborhoods, "neighborhood", "Edge", _box(-76.65, 39.52, -76.599, 39.55)
    )
    record_layer_overlaps(session, neighborhoods.id)  # type: ignore[arg-type]

    row = _overlap(session, edge, outline)
    assert row is not None
    assert row.method == "declared_parent"
    assert _inside(session, edge, outline)
