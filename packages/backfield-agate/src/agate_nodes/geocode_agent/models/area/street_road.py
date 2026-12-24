"""Find the line of a street or road in OpenStreetMap.

Nominatim is the only geocoder used here that returns a street's real shape. Pelias has a point
and a box. A box around a street also covers every block beside it, so no box is ever returned.

OpenStreetMap cuts one street into many ways (a new speed limit or a bridge starts a new one), so
the street is all of the ways with its name, put back together.
"""

import asyncio
import logging
import math
import re
from typing import Any

from agate_utils.geocoding.geocoding_types import (
    GeocodingResult,
    GeocodingResultData,
    GeometryLine,
)
from agate_utils.geocoding.nominatim import NominatimGeocoder
from backfield_entities.geo.area_disposition import (
    ABSTAINED_AMBIGUOUS_LINE,
    ABSTAINED_INCOMPLETE_LINE,
    ABSTAINED_NO_LINE,
)
from shapely import affinity
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge

from .area import Area

logger = logging.getLogger(__name__)

#: The most results that Nominatim gives for one request.
_PAGE_SIZE = 40
#: Interstate 70 in Maryland is 418 ways, which is 11 pages.
_MAX_PAGES = 12
#: Without the city, only a name that is unique in the state is useful, so stop early.
_MAX_PAGES_WITHOUT_CITY = 3
_MAX_QUERY_NAMES = 5
#: Pieces of one street that are farther apart than this count as different streets. The widest
#: gap inside one road that we measured was 1.0 km, where a highway has another name on a bridge.
_SAME_STREET_GAP_M = 1500.0
_METERS_PER_DEGREE = 111_320.0
#: About 5 m. It takes Interstate 70 from 3,600 positions to about 850.
_SIMPLIFY_DEGREES = 0.00005

#: The ``highway`` values that are streets. A track or a footpath can carry the name of an old
#: road, and it is not the road that a story means.
_STREET_WAY_TYPES = frozenset(
    {
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "motorway_link",
        "trunk_link",
        "primary_link",
        "secondary_link",
        "tertiary_link",
        "unclassified",
        "residential",
        "living_street",
        "pedestrian",
        "service",
        "road",
    }
)
_NAME_TAGS = frozenset({"name", "alt_name", "official_name", "short_name", "loc_name", "ref"})
_CITY_FIELDS = (
    "city",
    "town",
    "village",
    "hamlet",
    "municipality",
    "borough",
    "suburb",
    "city_district",
    "quarter",
    "neighbourhood",
)

_DIRECTIONAL_TOKENS = frozenset({"n", "s", "e", "w", "ne", "nw", "se", "sw"})
#: OpenStreetMap spells words out, and a story often does not. Both sides use the short form.
#: "st" is both "street" and "saint", so both become "st".
_SHORT_FORMS = {
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
    "northeast": "ne",
    "northwest": "nw",
    "southeast": "se",
    "southwest": "sw",
    "street": "st",
    "saint": "st",
    "avenue": "ave",
    "av": "ave",
    "road": "rd",
    "boulevard": "blvd",
    "drive": "dr",
    "lane": "ln",
    "court": "ct",
    "place": "pl",
    "parkway": "pkwy",
    "highway": "hwy",
    "terrace": "ter",
    "circle": "cir",
    "square": "sq",
    "turnpike": "tpke",
    "expressway": "expy",
    "mount": "mt",
    "fort": "ft",
}
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ROUTE_RE = re.compile(
    r"^(?:(?P<scope>u\.?s\.?|us|united states|missouri|mo|maryland|md|illinois|il|"
    r"iowa|ia|kansas|ks|arkansas|ar|oklahoma|ok|texas|tx|"
    r"county|co|state|boone county|boone)\s+)?"
    r"(?:route|hwy|highway|rt|rte|interstate|i)\s+"
    r"(?P<label>[a-z0-9]+)$",
    flags=re.IGNORECASE,
)
_ROUTE_DASH_RE = re.compile(
    r"^(?P<scope>mo|md|us|il|ia|ks|ar|ok|tx|i|cr)[-\s]+(?P<label>[a-z0-9]+)$",
    flags=re.IGNORECASE,
)
_INTERSTATE_RE = re.compile(
    r"^(?:interstate|i)[-\s]*(?P<label>\d+[a-z]?)$",
    flags=re.IGNORECASE,
)
_COUNTY_ROUTE_RE = re.compile(
    r"^(?:(?P<county>[a-z]+(?:\s+county)?)\s+)?(?:county\s+)?(?:route|rd|road|cr)[-\s]+(?P<label>[a-z0-9]+)$",
    flags=re.IGNORECASE,
)

_TRAILING_PARENTHETICAL_RE = re.compile(r"\s*\([^()]*\)\s*$")


class _StreetSearchFailed(Exception):
    """Nominatim did not answer, so nothing is known about the street."""


########## HELPER FUNCTIONS ##########


def _tokenize(text: str) -> list[str]:
    words = _NON_ALNUM_RE.sub(" ", (text or "").lower()).split()
    return [_SHORT_FORMS.get(word, word) for word in words]


def _route_aliases(name: str) -> set[str]:
    """Normalize route spellings like Missouri Route J / MO-J / Route J."""
    raw = str(name or "").strip()
    aliases = {raw} if raw else set()
    compact = _NON_ALNUM_RE.sub(" ", raw.lower()).strip()
    compact = re.sub(r"\bu\s+s\b", "us", compact)
    compact = re.sub(r"\bunited\s+states\b", "us", compact)
    if not compact:
        return aliases

    interstate = _INTERSTATE_RE.match(compact)
    if interstate is not None:
        label = str(interstate.group("label") or "").strip().upper()
        if label:
            aliases.update(
                {
                    f"Interstate {label}",
                    f"I-{label}",
                    f"I {label}",
                    f"I{label}",
                }
            )
            return {a for a in aliases if a}

    # Prefer state/US highway patterns before the looser county-route matcher.
    match = _ROUTE_RE.match(compact) or _ROUTE_DASH_RE.match(compact)
    if match is not None:
        scope = str(match.groupdict().get("scope") or "").strip().lower()
        label = str(match.group("label") or "").strip().upper()
        if label:
            scope_aliases = {scope} if scope else set()
            if scope in {"missouri", "mo"}:
                scope_aliases.update({"mo", "missouri"})
            elif scope in {"maryland", "md"}:
                scope_aliases.update({"md", "maryland"})
            elif scope in {"u.s.", "us", "united states"}:
                scope_aliases.update({"us", "u.s."})
            elif scope in {"county", "co"} or "county" in scope:
                # Prefer CR-/County Route forms; avoid "CO-" which reads as Colorado.
                aliases.update(
                    {
                        f"Route {label}",
                        f"County Route {label}",
                        f"CR-{label}",
                        f"Co Rd {label}",
                        label,
                    }
                )
                if "county" in scope and not scope.endswith("county"):
                    aliases.add(f"{scope.title()} County Route {label}")
                elif scope.endswith("county"):
                    aliases.add(f"{scope.title()} Route {label}")
                return {a for a in aliases if a}
            elif scope in {"interstate", "i"}:
                aliases.update({f"Interstate {label}", f"I-{label}", f"I{label}"})
                return {a for a in aliases if a}

            for sc in scope_aliases or {""}:
                if sc:
                    aliases.add(f"{sc.upper()}-{label}")
                    aliases.add(f"{sc.title()} Route {label}")
                    aliases.add(f"{sc.upper()} Route {label}")
                    aliases.add(f"Route {label}")
                else:
                    aliases.add(f"Route {label}")
                    aliases.add(label)
            aliases.add(f"Route {label}")
            aliases.add(label)
            return {a for a in aliases if a}

    # County routes only when the string actually looks like one.
    if "county" in compact or compact.startswith("cr ") or compact.startswith("co rd"):
        county_route = _COUNTY_ROUTE_RE.match(compact)
        if county_route is not None:
            label = str(county_route.group("label") or "").strip().upper()
            county = str(county_route.groupdict().get("county") or "").strip()
            if label:
                aliases.update(
                    {
                        f"Route {label}",
                        f"County Route {label}",
                        f"CR-{label}",
                        f"Co Rd {label}",
                    }
                )
                if county:
                    aliases.add(f"{county.title()} Route {label}")
                return {a for a in aliases if a}

    return aliases


def street_name_heads_compatible(requested: str, candidate: str) -> bool:
    """Accept exact street heads or requested name plus a directional suffix only."""
    req_aliases = {tuple(_tokenize(a)) for a in _route_aliases(requested)}
    req_aliases = {tokens for tokens in req_aliases if tokens}
    cand_tokens = tuple(_tokenize(candidate))
    if not req_aliases or not cand_tokens:
        return False

    for req_tokens in req_aliases:
        if cand_tokens == req_tokens:
            return True
        if len(cand_tokens) == len(req_tokens) + 1 and cand_tokens[: len(req_tokens)] == req_tokens:
            if cand_tokens[-1] in _DIRECTIONAL_TOKENS:
                return True
        if len(cand_tokens) == len(req_tokens) + 1 and cand_tokens[1:] == req_tokens:
            if cand_tokens[0] in _DIRECTIONAL_TOKENS:
                return True
    return False


def _way_has_name(way: dict[str, Any], requested: str) -> bool:
    """True when a name or a route number of the way is the requested street."""
    tags = way.get("namedetails") or {"name": way.get("name")}
    for tag, value in tags.items():
        kind = str(tag).split(":")[0]
        if kind not in _NAME_TAGS:
            continue
        for part in str(value or "").split(";"):
            # "Capital Beltway (Local)" is one carriageway of the Capital Beltway.
            candidate = _TRAILING_PARENTHETICAL_RE.sub("", part)
            if kind == "ref" and len(_tokenize(candidate)) < 2:
                continue  # A bare "40" does not say whose route 40 it is.
            if street_name_heads_compatible(requested, candidate):
                return True
    return False


def _join_ways(ways: list[dict[str, Any]]) -> GeometryLine:
    merged = linemerge([shape(way["geojson"]) for way in ways]).simplify(_SIMPLIFY_DEGREES)
    line = mapping(merged)
    if line["type"] == "LineString":
        return GeometryLine("LineString", [list(position) for position in line["coordinates"]])
    return GeometryLine(
        "MultiLineString",
        [[list(position) for position in part] for part in line["coordinates"]],
    )


def _split_streets(ways: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group ways into streets: a way belongs to a street when it is near one of its ways."""
    streets: list[list[tuple[dict[str, Any], BaseGeometry]]] = []
    for way in ways:
        # A degree of longitude is shorter than a degree of latitude, so scale to meters.
        shrink = math.cos(math.radians(float(way["lat"])))
        in_meters = affinity.scale(
            shape(way["geojson"]),
            _METERS_PER_DEGREE * shrink,
            _METERS_PER_DEGREE,
            origin=(0, 0),
        )
        joined = [(way, in_meters)]
        apart = []
        for street in streets:
            if any(in_meters.distance(other) <= _SAME_STREET_GAP_M for _, other in street):
                joined.extend(street)
            else:
                apart.append(street)
        streets = [*apart, joined]
    return [[way for way, _ in street] for street in streets]


########## STREET ROAD MODEL ##########


class StreetRoad(Area):
    """Model for geocoding entire street/road spans."""

    #: Why there is no line, when the search was answered. See ``area_disposition``.
    _abstention: str | None = None
    _search_failed: bool = False

    def __init__(self, name: str, city: str = "", state: str = "", country: str = "US", **kwargs):
        super().__init__(name=name, city=city, state_abbr=state, country=country, **kwargs)

    ########## PRIVATE/HELPER METHODS ##########

    def _stated_city(self) -> str:
        city = str(self.city or "").strip()
        # Extract sometimes copies the street into the city.
        return "" if city.lower() == str(self.name or "").strip().lower() else city

    def _in_stated_state(self, way: dict[str, Any]) -> bool:
        address = way.get("address") or {}
        country = str(self.country or "").strip().upper()
        way_country = str(address.get("country_code") or "").upper()
        if country and way_country and way_country != country:
            return False
        state = str(self.state_abbr or "").strip()
        if not state:
            return True
        codes = {str(v).upper() for k, v in address.items() if k.startswith("ISO3166-2")}
        if codes:
            return f"{way_country}-{state.upper()}" in codes
        return _tokenize(str(address.get("state") or "")) == _tokenize(state)

    def _is_this_street(self, way: dict[str, Any]) -> bool:
        return (
            way.get("osm_type") == "way"
            and way.get("category") == "highway"
            and way.get("type") in _STREET_WAY_TYPES
            and (way.get("geojson") or {}).get("type") in ("LineString", "MultiLineString")
            and self._in_stated_state(way)
            and _way_has_name(way, str(self.name or ""))
        )

    def _read_ways(
        self, searcher: NominatimGeocoder, name: str, city: str, max_pages: int
    ) -> tuple[list[dict[str, Any]], bool]:
        """The ways of the street, and whether these are all of them."""
        query = ", ".join(
            part for part in (name, city, self.state_abbr, self.country or "US") if part
        )
        seen: list[str] = []
        ways: list[dict[str, Any]] = []
        for _ in range(max_pages):
            page = searcher.search_raw(
                query,
                limit=_PAGE_SIZE,
                layer="address",
                dedupe=0,  # By default, Nominatim shows one way for a street and hides the rest.
                polygon_geojson=True,
                exclude_place_ids=seen,
            )
            if searcher.last_search_failed:
                raise _StreetSearchFailed(query)
            found = [way for way in page if self._is_this_street(way)]
            ways.extend(found)
            if len(page) < _PAGE_SIZE or not found:
                return ways, True
            seen.extend(f"{str(row['osm_type'])[:1].upper()}{row['osm_id']}" for row in page)
        return ways, False

    def _read_ways_by_any_name(
        self, searcher: NominatimGeocoder, city: str, max_pages: int
    ) -> tuple[list[dict[str, Any]], bool]:
        # Nominatim finds a route by its number, "I 70", and not by "Interstate 70".
        # "I 70" and "I-70" are one query, and the shortest form is the one on the map.
        spellings = sorted(_route_aliases(self.name), reverse=True)
        aliases = {tuple(_tokenize(alias)): alias for alias in spellings}
        aliases.pop(tuple(_tokenize(self.name)), None)
        shortest_first = sorted(aliases, key=lambda tokens: (len(tokens), len("".join(tokens))))
        numbered = [aliases[tokens] for tokens in shortest_first if len(tokens) > 1]
        for name in [self.name, *numbered][:_MAX_QUERY_NAMES]:
            ways, complete = self._read_ways(searcher, name, city, max_pages)
            if ways:
                return ways, complete
        return [], True

    def _streets_of_city(self, ways: list[dict[str, Any]], city: str) -> list[list[dict[str, Any]]]:
        """The streets that the stated city can mean.

        All pieces in the city are one street, also across a gap. "Baltimore" for a road in
        Baltimore County is common in a story, but a county can have several streets of one name,
        so there each street counts on its own.
        """
        wanted = _tokenize(city)

        def in_city(way: dict[str, Any]) -> bool:
            address = way.get("address") or {}
            return any(_tokenize(str(address.get(field) or "")) == wanted for field in _CITY_FIELDS)

        def in_county(way: dict[str, Any]) -> bool:
            county = _tokenize(str((way.get("address") or {}).get("county") or ""))
            return wanted in (county, [token for token in county if token != "county"])

        streets = _split_streets(ways)
        # A street does not end at the city line, so its connected ways outside it stay.
        of_city = [way for street in streets if any(map(in_city, street)) for way in street]
        if of_city:
            return [of_city]
        return [street for street in streets if any(map(in_county, street))]

    def _find_ways(self) -> list[dict[str, Any]]:
        """All ways of the one street that is meant. When it is empty, ``_abstention`` says why."""
        searcher = NominatimGeocoder(user_agent="agate/1.0")
        city = self._stated_city()
        streets: list[list[dict[str, Any]]] = []
        complete = True
        if city:
            ways, complete = self._read_ways_by_any_name(searcher, city, _MAX_PAGES)
            streets = self._streets_of_city(ways, city)
        if not streets:
            # A story can name a nearby city. Then the street counts only when no other street
            # in the state has its name.
            max_pages = _MAX_PAGES_WITHOUT_CITY if city else _MAX_PAGES
            ways, complete = self._read_ways_by_any_name(searcher, "", max_pages)
            streets = _split_streets(ways)
        if not streets:
            self._abstention = ABSTAINED_NO_LINE
        elif len(streets) > 1 and (complete or city):
            self._abstention = ABSTAINED_AMBIGUOUS_LINE
        elif not complete:
            self._abstention = ABSTAINED_INCOMPLETE_LINE
        else:
            return streets[0]
        return []

    ########## PUBLIC METHODS ##########

    @property
    def abstention(self) -> str | None:
        return self._abstention

    @property
    def search_failed(self) -> bool:
        return self._search_failed

    async def geocode(self, **_: Any) -> GeocodingResult | None:
        """Return the street's line, or None.

        With None, ``search_failed`` tells an outage from an answer, and ``abstention`` is the
        reason that the answer has no line.
        """
        logger.info("Geocoding street/road: %s in %s, %s", self.name, self.city, self.state_abbr)
        try:
            ways = await asyncio.to_thread(self._find_ways)
            if not ways:
                logger.info("No line for street %s: %s", self.name, self._abstention)
                return None
            geometry = _join_ways(ways)
        except _StreetSearchFailed:
            logger.warning("Nominatim did not answer for street %s", self.name)
            self._search_failed = True
            return None
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Error geocoding street/road %s: %s", self.name, exc)
            self._search_failed = True
            return None

        label = ", ".join(
            part for part in (self.name, self._stated_city(), self.state_abbr) if part
        )
        self.geocoding_result = GeocodingResult(
            geocoder="nominatim_street_line",
            input_str=label,
            result=GeocodingResultData(
                id=f"street_line:{self.name.replace(' ', '_')}",
                processed_str=label,
                geometry=geometry,
                confidence={"method": "osm_ways", "way_count": len(ways)},
            ),
        )
        return self.geocoding_result
