"""Census TIGER/Line states, counties, and places as boundary layers.

TIGER/Line states, counties, and places come from one Census database and share their
vertices, so the three layers of one release use one ``source``, one vintage, and one owner.
The same-source rule then compares them by share of area. If one of the three differed, the
layers would not be compared, and no county would contain a city. ``tiger_layer_spec`` keeps
the three values together.

The layers are shared reference data (owner ``None``) by default. TIGER/Line files are works
of the U.S. government and are in the public domain.

The functions here map file attributes to a ``BoundaryFeature`` and read the stored overlap
rows for the review report. Reading the shapefiles is the caller's job.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backfield_entities.geo.boundary_load import BoundaryFeature, LayerSpec, LicenseSpec
from backfield_entities.geo.boundary_overlap import SUSPECT_SHARE_BANDS, pair_suspect_share
from pydantic import BaseModel, Field
from sqlalchemy import bindparam, text
from sqlmodel import Session

TIGER_SOURCE = "census-tiger-line"
TIGER_KINDS: tuple[str, ...] = ("state", "county", "place")

CENSUS_PUBLIC_DOMAIN = LicenseSpec(
    key="census-tiger-line-public-domain",
    name="Public domain (U.S. Census Bureau)",
    url="https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html",
    attribution="U.S. Census Bureau, TIGER/Line Shapefiles",
)

#: Stored ``nesting_level`` labels. A place is not on the civil chain, so it has none.
_NESTING_LEVEL = {"state": 0, "county": 1, "place": None}

#: The stored area may differ from ``ALAND + AWATER`` by at most this share. The Census Bureau
#: computes those areas in its own equal-area projection, and the store measures on the
#: spheroid. ``docs/architecture/boundary-containment.md`` gives the measured difference.
AREA_TOLERANCE = 0.001


class TigerRecordError(ValueError):
    """A TIGER/Line record cannot be mapped to a boundary."""


def tiger_file_name(kind: str, vintage_year: int, state_fips: str) -> str:
    """The file name that the Census Bureau publishes for one kind and vintage.

    States and counties come in one national file; places come in one file for each state.
    """
    if kind == "place":
        return f"tl_{vintage_year}_{state_fips}_place.zip"
    if kind in ("state", "county"):
        return f"tl_{vintage_year}_us_{kind}.zip"
    raise TigerRecordError(f"Unknown TIGER/Line kind {kind!r}")


def tiger_file_url(kind: str, vintage_year: int, state_fips: str) -> str:
    folder = kind.upper()
    name = tiger_file_name(kind, vintage_year, state_fips)
    return f"https://www2.census.gov/geo/tiger/TIGER{vintage_year}/{folder}/{name}"


def tiger_layer_spec(
    kind: str,
    vintage_year: int,
    state_fips: str,
    *,
    organization_id: int | None = None,
    source: str = TIGER_SOURCE,
) -> LayerSpec:
    """The layer for one kind, vintage, and state. Each state's rows are a layer of their own.

    Keep the default ``source``. Tests pass another one so that they never compare their
    shapes with a real TIGER/Line load.
    """
    if kind not in TIGER_KINDS:
        raise TigerRecordError(f"Unknown TIGER/Line kind {kind!r}")
    label = {"state": "states", "county": "counties", "place": "places"}[kind]
    return LayerSpec(
        key=f"tiger-{vintage_year}-{kind}-{state_fips}",
        name=f"TIGER/Line {vintage_year} {label}, state FIPS {state_fips}",
        source=source,
        vintage_year=vintage_year,
        license=CENSUS_PUBLIC_DOMAIN,
        source_url=tiger_file_url(kind, vintage_year, state_fips),
        organization_id=organization_id,
    )


def place_unit_type(class_code: str) -> str:
    """Map a place ``CLASSFP`` to a unit type.

    ``C*`` is an incorporated place (``city``). ``U*`` is a Census designated place, and
    ``M*`` is a Census designated place on a military installation (both ``cdp``).
    """
    prefix = (class_code or "")[:1]
    if prefix == "C":
        return "city"
    if prefix in ("U", "M"):
        return "cdp"
    raise TigerRecordError(f"Unknown place class code {class_code!r}")


@dataclass(frozen=True)
class TigerFeature:
    """One mapped record, with the Census area of the shape for the area check."""

    feature: BoundaryFeature
    census_area_m2: float


def tiger_feature(kind: str, record: Mapping[str, Any], geometry: dict[str, Any]) -> TigerFeature:
    """Map one TIGER/Line record and its GeoJSON geometry to a feature.

    The name is ``NAMELSAD`` where the file has it ("Baltimore city", "Baltimore County"),
    because ``NAME`` alone does not tell the two apart.
    """
    if kind == "state":
        unit_type = "state"
    elif kind == "county":
        unit_type = "county"
    elif kind == "place":
        unit_type = place_unit_type(str(record.get("CLASSFP") or ""))
    else:
        raise TigerRecordError(f"Unknown TIGER/Line kind {kind!r}")
    geoid = str(record.get("GEOID") or "").strip()
    if not geoid:
        raise TigerRecordError(f"A {kind} record has no GEOID")
    name = str(record.get("NAMELSAD") or record.get("NAME") or "").strip()
    if not name:
        raise TigerRecordError(f"{kind} {geoid} has no name")
    census_area = float(record.get("ALAND") or 0) + float(record.get("AWATER") or 0)
    return TigerFeature(
        feature=BoundaryFeature(
            external_id=geoid,
            name=name,
            unit_type=unit_type,
            geometry=geometry,
            nesting_level=_NESTING_LEVEL[kind],
        ),
        census_area_m2=census_area,
    )


class AreaCheck(BaseModel):
    external_id: str
    name: str
    stored_area_m2: float
    census_area_m2: float

    @property
    def relative_difference(self) -> float:
        if self.census_area_m2 <= 0:
            return float("inf")
        return abs(self.stored_area_m2 - self.census_area_m2) / self.census_area_m2


class PlaceCounty(BaseModel):
    external_id: str
    name: str
    share: float


class SplitPlace(BaseModel):
    external_id: str
    name: str
    counties: list[PlaceCounty]
    parent_external_id: str | None
    parent_name: str | None


class SuspectRow(BaseModel):
    external_id: str
    name: str
    other_external_id: str
    other_name: str
    share: float


class TigerReview(BaseModel):
    """What the operator checks after a load. Read from the stored rows."""

    places_inside_one_county: int
    places_split: list[SplitPlace] = Field(default_factory=list)
    places_in_no_county: list[str] = Field(default_factory=list)
    suspect_shares: list[SuspectRow] = Field(default_factory=list)
    counties_without_state_parent: list[str] = Field(default_factory=list)
    area_checks: list[AreaCheck] = Field(default_factory=list)
    area_tolerance: float = AREA_TOLERANCE

    @property
    def area_outside_tolerance(self) -> list[AreaCheck]:
        return [c for c in self.area_checks if c.relative_difference > self.area_tolerance]

    @property
    def largest_area_difference(self) -> AreaCheck | None:
        if not self.area_checks:
            return None
        return max(self.area_checks, key=lambda c: c.relative_difference)

    @property
    def needs_attention(self) -> bool:
        return bool(
            self.places_in_no_county
            or self.suspect_shares
            or self.counties_without_state_parent
            or self.area_outside_tolerance
        )


# Each place with each county it shares area with, from the stored rows.
_PLACE_COUNTY_SQL = text(
    """
    SELECT p.id AS place_id, p.external_id AS place_geoid, p.name AS place_name,
           c.external_id AS county_geoid, c.name AS county_name,
           CASE WHEN o.boundary_a_id = p.id THEN o.share_a_in_b ELSE o.share_b_in_a END
               AS share,
           CASE WHEN o.boundary_a_id = p.id THEN o.a_inside_b ELSE o.b_inside_a END
               AS inside,
           parent.external_id AS parent_geoid, parent.name AS parent_name
    FROM backfield_boundary p
    LEFT JOIN backfield_boundary_overlap o
      ON (o.boundary_a_id = p.id OR o.boundary_b_id = p.id)
     AND EXISTS (
         SELECT 1 FROM backfield_boundary other
         WHERE other.layer_id = :county_layer_id
           AND other.id = CASE WHEN o.boundary_a_id = p.id THEN o.boundary_b_id
                               ELSE o.boundary_a_id END
     )
    LEFT JOIN backfield_boundary c
      ON c.id = CASE WHEN o.boundary_a_id = p.id THEN o.boundary_b_id ELSE o.boundary_a_id END
    LEFT JOIN backfield_boundary parent ON parent.id = p.parent_boundary_id
    WHERE p.layer_id = :place_layer_id
    ORDER BY p.external_id, c.external_id
    """
)

# Same-source shares, in either direction, among the listed layers.
_SAME_SOURCE_SHARES_SQL = text(
    """
    SELECT a.external_id AS a_geoid, a.name AS a_name,
           b.external_id AS b_geoid, b.name AS b_name,
           o.share_a_in_b, o.share_b_in_a
    FROM backfield_boundary_overlap o
    JOIN backfield_boundary a ON a.id = o.boundary_a_id
    JOIN backfield_boundary b ON b.id = o.boundary_b_id
    WHERE o.method = 'same_source'
      AND (a.layer_id IN :layer_ids OR b.layer_id IN :layer_ids)
    ORDER BY a.external_id, b.external_id
    """
).bindparams(bindparam("layer_ids", expanding=True))

_COUNTIES_WITHOUT_STATE_PARENT_SQL = text(
    """
    SELECT c.external_id
    FROM backfield_boundary c
    LEFT JOIN backfield_boundary parent ON parent.id = c.parent_boundary_id
    WHERE c.layer_id = :county_layer_id
      AND (parent.id IS NULL OR parent.layer_id <> :state_layer_id)
    ORDER BY c.external_id
    """
)

_STORED_AREAS_SQL = text(
    """
    SELECT external_id, name, ST_Area(geometry::geography) AS area
    FROM backfield_boundary WHERE layer_id = :layer_id
    """
)


def tiger_review(
    session: Session,
    *,
    layer_ids: Mapping[str, int],
    census_areas: Mapping[str, Mapping[str, float]] | None = None,
) -> TigerReview:
    """Build the review from the stored rows of the loaded layers.

    ``layer_ids`` maps a kind (``state``, ``county``, ``place``) to its layer id. A place that
    is inside a county and equivalent to it (Baltimore city) counts as inside one county.
    ``census_areas`` maps a kind to ``{GEOID: ALAND + AWATER}`` for the area check.
    """
    review = TigerReview(places_inside_one_county=0)
    place_layer = layer_ids.get("place")
    county_layer = layer_ids.get("county")
    state_layer = layer_ids.get("state")

    if place_layer is not None and county_layer is not None:
        by_place: dict[str, list[Any]] = {}
        for row in session.execute(
            _PLACE_COUNTY_SQL,
            {"place_layer_id": place_layer, "county_layer_id": county_layer},
        ):
            by_place.setdefault(row.place_geoid, []).append(row)
        for geoid, rows in by_place.items():
            counties = [row for row in rows if row.county_geoid is not None]
            if not counties:
                review.places_in_no_county.append(geoid)
            elif any(row.inside for row in counties):
                review.places_inside_one_county += 1
            else:
                first = rows[0]
                review.places_split.append(
                    SplitPlace(
                        external_id=geoid,
                        name=first.place_name,
                        counties=[
                            PlaceCounty(
                                external_id=row.county_geoid,
                                name=row.county_name,
                                share=float(row.share),
                            )
                            for row in sorted(counties, key=lambda r: -float(r.share))
                        ],
                        parent_external_id=first.parent_geoid,
                        parent_name=first.parent_name,
                    )
                )

    if county_layer is not None and state_layer is not None:
        review.counties_without_state_parent = list(
            session.execute(
                _COUNTIES_WITHOUT_STATE_PARENT_SQL,
                {"county_layer_id": county_layer, "state_layer_id": state_layer},
            ).scalars()
        )

    ids = sorted(set(layer_ids.values()))
    if ids:
        for row in session.execute(_SAME_SOURCE_SHARES_SQL, {"layer_ids": ids}):
            suspect = pair_suspect_share(float(row.share_a_in_b), float(row.share_b_in_a))
            if suspect is None:
                continue
            side, share = suspect
            first = (row.a_geoid, row.a_name) if side == "a" else (row.b_geoid, row.b_name)
            second = (row.b_geoid, row.b_name) if side == "a" else (row.a_geoid, row.a_name)
            review.suspect_shares.append(
                SuspectRow(
                    external_id=first[0],
                    name=first[1],
                    other_external_id=second[0],
                    other_name=second[1],
                    share=share,
                )
            )

    for kind, areas in (census_areas or {}).items():
        layer_id = layer_ids.get(kind)
        if layer_id is None:
            continue
        for row in session.execute(_STORED_AREAS_SQL, {"layer_id": layer_id}):
            if row.external_id in areas:
                review.area_checks.append(
                    AreaCheck(
                        external_id=row.external_id,
                        name=row.name,
                        stored_area_m2=float(row.area),
                        census_area_m2=float(areas[row.external_id]),
                    )
                )
    return review


def suspect_band_text() -> str:
    """The suspect bands as percentages, for the report."""
    return " and ".join(f"{low:.2%} to {high:.2%}" for low, high in SUSPECT_SHARE_BANDS)
