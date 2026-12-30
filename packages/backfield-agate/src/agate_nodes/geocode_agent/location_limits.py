"""GeocodeAgent location batching helpers."""

from __future__ import annotations

from typing import Any, Literal

from backfield_entities.entities.location.place_name_answers import (
    PLACE_NAME_FALLBACK_KEY,
    REVIEW_MESSAGES,
    fallback_of_entry,
)

NeedsReviewReason = Literal[
    "unsupported_location_type",
    "max_locations_exceeded",
    "celery_timeout",
    "geocoding_timeout",
    "geocoding_error",
    "empty_geocoding_result",
]


def location_needs_review_entry(
    loc: dict[str, Any],
    error: str,
    reason_code: NeedsReviewReason,
) -> dict[str, Any]:
    """Build a ``needs_review`` row for a location that was not geocoded."""
    location_info = loc.get("location", {})
    if not isinstance(location_info, dict):
        location_info = {}
    return {
        **loc,
        "original_text": loc.get("original_text", ""),
        "location": location_info,
        "error": error,
        "reason_code": reason_code,
    }


def split_locations_for_geocoding(
    filtered_locations: list[dict[str, Any]],
    max_locations: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return locations to geocode and overflow rows that exceed ``max_locations``."""
    if len(filtered_locations) <= max_locations:
        return filtered_locations, []
    return filtered_locations[:max_locations], filtered_locations[max_locations:]


def has_place_name_fallback(entry: dict[str, Any]) -> bool:
    """True for a place whose state, country, or county did not come from the rules."""
    return isinstance(entry.get(PLACE_NAME_FALLBACK_KEY), dict)


def place_name_is_unresolved(loc: dict[str, Any]) -> bool:
    fallback = fallback_of_entry(loc)
    return fallback is not None and fallback.review_reason is not None


def unresolved_name_review_entry(loc: dict[str, Any]) -> dict[str, Any]:
    """The ``needs_review`` row of a place whose name could not be completed."""
    fallback = fallback_of_entry(loc)
    if fallback is None or fallback.review_reason is None:
        raise ValueError("the place has no reason for review")
    info = loc["location"]
    return {
        **loc,
        "location": fallback.original_name,
        "type": fallback.location_type,
        "components": info.get("components") or {},
        "geocoded": False,
        "reason": REVIEW_MESSAGES[fallback.review_reason],
        "reason_code": "place_name_unresolved",
    }
