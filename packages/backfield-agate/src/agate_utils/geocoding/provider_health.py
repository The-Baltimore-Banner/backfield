"""Run-scoped geocoder provider health counters.

Two kinds of counter live here, and the difference is the whole point.

``auth_error`` / ``rate_limit`` / ``http_error`` / ``transport_error`` count
ways the provider failed to answer. ``matched`` / ``no_match`` count answers it
gave. ``skipped_no_credential`` counts the times the provider was never asked
because nothing was configured for it.

Before these were separated, all three of "the provider rejected us", "the
provider has no such place" and "the provider was skipped" produced the same
observable thing downstream: a location with no geometry. A run whose geocoder
was returning HTTP 401 for every single call was therefore indistinguishable
from a run about places that genuinely do not geocode, and reported success.
Any health signal built on empty geometry alone is vacuous, because a genuine
no-match is normal and swamps every threshold.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field

#: Per-REQUEST failure counters, for display. One call can add several: a
#: 429 that the retry then satisfied adds a ``rate_limit`` and still succeeds.
#: These must never be the numerator of a health ratio -- retries would push it
#: above 1.0 and fail a run that was merely throttled.
ERROR_FIELDS: tuple[str, ...] = (
    "auth_error",
    "rate_limit",
    "http_error",
    "transport_error",
)

#: Terminal per-CALL outcomes. Exactly one is recorded for every ``attempted``,
#: so ``attempted == matched + no_match + failed_call`` and ``failed_call`` is
#: a ratio that cannot exceed 1.
OUTCOME_FIELDS: tuple[str, ...] = ("matched", "no_match", "failed_call")

#: Every counter name, in the order they are reported.
COUNTER_FIELDS: tuple[str, ...] = (
    "auth_error",
    "rate_limit",
    "http_error",
    "transport_error",
    "attempted",
    "matched",
    "no_match",
    "failed_call",
    "skipped_no_credential",
)


@dataclass
class GeocoderProviderHealthCounters:
    """Mutable per-provider counters for the current geocode run."""

    auth_error: int = 0
    rate_limit: int = 0
    http_error: int = 0
    # A request that never produced an HTTP status: timeout, DNS failure,
    # connection reset. Previously invisible -- a network outage recorded
    # nothing at all, so it looked exactly like a quiet, healthy run.
    transport_error: int = 0
    attempted: int = 0
    matched: int = 0
    no_match: int = 0
    # One per call that ended without an answer, whatever went wrong.
    failed_call: int = 0
    skipped_no_credential: int = 0

    @property
    def errors(self) -> int:
        return sum(getattr(self, name) for name in ERROR_FIELDS)

    def as_dict(self) -> dict[str, int]:
        return {name: int(getattr(self, name)) for name in COUNTER_FIELDS}


@dataclass
class GeocoderHealthState:
    by_provider: dict[str, GeocoderProviderHealthCounters] = field(default_factory=dict)

    def bucket(self, provider: str) -> GeocoderProviderHealthCounters:
        key = (provider or "unknown").strip().lower() or "unknown"
        return self.by_provider.setdefault(key, GeocoderProviderHealthCounters())

    def record(self, provider: str, kind: str) -> None:
        bucket = self.bucket(provider)
        if kind == "auth_error":
            bucket.auth_error += 1
        elif kind == "rate_limit":
            bucket.rate_limit += 1
        elif kind == "transport_error":
            bucket.transport_error += 1
        else:
            bucket.http_error += 1

    def snapshot(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for provider, counters in sorted(self.by_provider.items()):
            # Report a provider as soon as ANY counter moved. The earlier
            # version kept only providers with errors, which would now hide a
            # healthy provider's ``attempted``/``matched`` counts and leave the
            # error ratio with no denominator.
            if any(counters.as_dict().values()):
                out[provider] = counters.as_dict()
        return out


_CTX: ContextVar[GeocoderHealthState | None] = ContextVar(
    "bf_geocoder_health_ctx", default=None
)


def begin_geocoder_health_tracking() -> object:
    """Start a fresh counter bag; return a reset token for ``end_geocoder_health_tracking``."""
    return _CTX.set(GeocoderHealthState())


def end_geocoder_health_tracking(token: object) -> dict[str, dict[str, int]]:
    """Snapshot counters and restore the previous context."""
    state = _CTX.get()
    snapshot = state.snapshot() if state is not None else {}
    _CTX.reset(token)
    return snapshot


def record_geocoder_http_status(provider: str, status_code: int) -> None:
    """Record a non-success HTTP status against the active health context (if any)."""
    state = _CTX.get()
    if state is None:
        return
    if status_code in (401, 403):
        state.record(provider, "auth_error")
    elif status_code == 429:
        state.record(provider, "rate_limit")
    elif status_code >= 400:
        state.record(provider, "http_error")


def record_geocoder_transport_error(provider: str) -> None:
    """Record a request that never produced an HTTP status (timeout, DNS, reset)."""
    state = _CTX.get()
    if state is None:
        return
    state.record(provider, "transport_error")


def record_geocoder_attempt(provider: str) -> None:
    """Record that the provider was called once. The denominator of the error ratio."""
    state = _CTX.get()
    if state is None:
        return
    state.bucket(provider).attempted += 1


def record_geocoder_match(provider: str, matched: bool) -> None:
    """Record an answer from the provider: a result, or a genuine 'no such place'.

    Call this only when the provider actually answered. A failed request is not
    a no-match, and counting it as one is what made the two indistinguishable.
    """
    state = _CTX.get()
    if state is None:
        return
    bucket = state.bucket(provider)
    if matched:
        bucket.matched += 1
    else:
        bucket.no_match += 1


def record_geocoder_failed_call(provider: str) -> None:
    """Record that one call ended with no answer. The numerator of the ratio.

    Exactly one terminal outcome per ``record_geocoder_attempt``. Separate from
    the per-request error counters above, which count retries too.
    """
    state = _CTX.get()
    if state is None:
        return
    state.bucket(provider).failed_call += 1


def record_geocoder_skipped_no_credential(provider: str) -> None:
    """Record that the provider was never asked, because no credential was configured."""
    state = _CTX.get()
    if state is None:
        return
    state.bucket(provider).skipped_no_credential += 1


def snapshot_geocoder_health() -> dict[str, dict[str, int]]:
    state = _CTX.get()
    if state is None:
        return {}
    return state.snapshot()


def merge_health_snapshots(
    into: dict[str, dict[str, int]], extra: object
) -> dict[str, dict[str, int]]:
    """Sum ``extra`` into ``into`` in place, ignoring anything malformed."""
    if not isinstance(extra, dict):
        return into
    for provider, counts in extra.items():
        if not isinstance(provider, str) or not isinstance(counts, dict):
            continue
        bucket = into.setdefault(provider, {name: 0 for name in COUNTER_FIELDS})
        for name in COUNTER_FIELDS:
            try:
                bucket[name] = int(bucket.get(name) or 0) + int(counts.get(name) or 0)
            except (TypeError, ValueError):
                continue
    return into


def failed_call_ratio(counts: dict[str, int]) -> float | None:
    """``failed_call / attempted``, or ``None`` when the provider was never called."""
    attempted = int(counts.get("attempted") or 0)
    if attempted <= 0:
        return None
    return int(counts.get("failed_call") or 0) / attempted


def unhealthy_providers(
    health: dict[str, dict[str, int]], *, error_ratio_threshold: float
) -> dict[str, float]:
    """Providers whose failed-CALL ratio is at or above ``error_ratio_threshold``.

    The denominator is ``attempted`` and the numerator is ``failed_call``, one
    per call. Summing the per-request error counters instead would count each
    retry, so a call that went 429, 429, 200 scored 2.0 and failed a run that
    was only throttled. Run fec56aea (2026-09-14) logged 54 such rate limits
    and was healthy.

    A provider with no attempts is never unhealthy, so a run that never needed
    a geocoder stays green.
    """
    out: dict[str, float] = {}
    for provider, counts in sorted(health.items()):
        if not isinstance(counts, dict):
            continue
        ratio = failed_call_ratio(counts)
        if ratio is None:
            continue
        if ratio >= error_ratio_threshold:
            out[provider] = ratio
    return out


def describe_unhealthy(ratios: dict[str, float]) -> str:
    """One short line naming each unhealthy provider and its failure rate."""
    return ", ".join(
        f"{provider} {ratio * 100:.0f}% of calls failed"
        for provider, ratio in sorted(ratios.items())
    )


__all__ = [
    "COUNTER_FIELDS",
    "ERROR_FIELDS",
    "OUTCOME_FIELDS",
    "GeocoderHealthState",
    "GeocoderProviderHealthCounters",
    "begin_geocoder_health_tracking",
    "describe_unhealthy",
    "failed_call_ratio",
    "end_geocoder_health_tracking",
    "merge_health_snapshots",
    "record_geocoder_attempt",
    "record_geocoder_failed_call",
    "record_geocoder_http_status",
    "record_geocoder_match",
    "record_geocoder_skipped_no_credential",
    "record_geocoder_transport_error",
    "snapshot_geocoder_health",
    "unhealthy_providers",
]
