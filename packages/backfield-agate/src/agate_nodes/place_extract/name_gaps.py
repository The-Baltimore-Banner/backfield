"""Which part of a place name the rules could not read, and how an answer completes the name.

No database and no model here. ``name_fallback`` asks the questions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from backfield_entities.entities.location.place_name_answers import (
    COUNTRIES_WITH_STATES,
    PLACE_ANSWER_KIND_COUNTY,
    PLACE_ANSWER_KIND_STATE_OR_COUNTRY,
    Unit,
    country_units,
    spelling_key,
    state_units,
)

from agate_nodes.place_extract.article_context import ArticleContext
from agate_nodes.place_extract.components_build import (
    KnownJurisdiction,
    MatchedJurisdiction,
    build_components,
    matched_jurisdiction,
    name_without_country,
)


@dataclass(frozen=True)
class NameGap:
    """A part that is missing, and the codes that are possible for it."""

    name: str
    location_type: str
    kind: str
    matched: MatchedJurisdiction
    #: The part of the name that the rules could not read, or empty ("Los Angeles, USA").
    unread_part: str
    units: tuple[Unit, ...]
    #: ``US-MD`` for a county of Maryland.
    county_state: str = ""


def _abbr(components: dict[str, Any], key: str) -> str:
    value = components.get(key)
    return str(value.get("abbr") or "").strip().upper() if isinstance(value, dict) else ""


def can_have_a_gap(location_type: str) -> bool:
    """Regions and natural places seldom have a state in their name, so none is missing."""
    return bool(location_type) and location_type != "natural" and "region" not in location_type


def find_name_gap(
    name: str, location_type: str, components: dict[str, Any], context: ArticleContext
) -> NameGap | None:
    """The missing state or country of a name, or None when the rules read enough.

    The components count too: a model can give a state that is not in the name.
    """
    if not name.strip() or not can_have_a_gap(location_type):
        return None
    matched = matched_jurisdiction(name, location_type, context)
    if location_type == "country":
        if matched.country_abbr or _abbr(components, "country"):
            return None
        return NameGap(
            name, "country", PLACE_ANSWER_KIND_STATE_OR_COUNTRY, matched, name.strip(),
            country_units(),
        )
    if matched.subdivision_abbr or _abbr(components, "state"):
        return None
    # The components always have a country. The United States can be the default of the parser.
    given = _abbr(components, "country")
    country = matched.country_abbr or (given if given != "US" else "")
    if country and country not in COUNTRIES_WITH_STATES:
        return None
    units = state_units(country) if country else (
        *state_units("US"), *state_units("CA"), *country_units()
    )
    if location_type == "state":
        unread = ", ".join(matched.parts)
    else:
        unread = matched.parts[-1] if len(matched.parts) >= 2 else ""
    return NameGap(
        name, location_type, PLACE_ANSWER_KIND_STATE_OR_COUNTRY, matched, unread, units
    )


def county_gap(
    name: str, components: dict[str, Any], context: ArticleContext, counties: Sequence[Unit]
) -> NameGap:
    """The gap of a county that is not in the list of its state."""
    matched = matched_jurisdiction(name, "county", context)
    return NameGap(
        name=name,
        location_type="county",
        kind=PLACE_ANSWER_KIND_COUNTY,
        matched=matched,
        unread_part=matched.parts[-1] if matched.parts else "",
        units=tuple(counties),
        county_state=f"US-{_abbr(components, 'state')}",
    )


@dataclass(frozen=True)
class CompletedName:
    name: str
    components: dict[str, Any]


def _join(*parts: str) -> str:
    return ", ".join(part for part in parts if part)


def complete_name(
    gap: NameGap, unit: Unit, context: ArticleContext, *, term: str
) -> CompletedName:
    """The name with the missing part. The state or country takes the place of ``term``.

    The words for the state are the short ones ("Los Angeles, CA"), because the extraction writes
    names like that. So both spellings find the same saved place.
    """
    matched = gap.matched
    if gap.kind == PLACE_ANSWER_KIND_COUNTY:
        name = _join(unit.name, gap.county_state.partition("-")[2])
        return CompletedName(name, build_components(name, "county", context))

    country, _, state = unit.code.partition("-")
    known = KnownJurisdiction(country, state)
    if gap.location_type == "country":
        name = unit.name if term else gap.name
        return CompletedName(name, build_components(name, "country", context, known=known))

    canada = matched.country_name if matched.country_abbr == "CA" else ""
    if gap.location_type == "state" and term:
        name = _join(unit.name, canada)
        return CompletedName(name, build_components(unit.name, "state", context, known=known))

    suffix = state or unit.name
    if term:
        base = _join(*matched.parts[:-1])
        with_zip = f"{base} {matched.postal_code}".strip()
        name = _join(base, f"{suffix} {matched.postal_code}".strip(), canada)
    else:
        with_zip = base = name_without_country(gap.name)
        name = _join(base, suffix, canada)
    return CompletedName(
        name, build_components(with_zip, gap.location_type, context, known=known)
    )


def is_the_unread_part(gap: NameGap, spelling: str) -> bool:
    return bool(gap.unread_part) and spelling_key(spelling) == spelling_key(gap.unread_part)
