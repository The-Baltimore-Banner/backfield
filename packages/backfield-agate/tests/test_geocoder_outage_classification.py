"""A provider failure, a genuine no-match and a skipped provider are three things.

Before this, all three produced one observable: a location with no geometry. So
a run whose geocoder returned HTTP 401 for every call looked exactly like a run
about places that do not geocode, and reported success.

These tests drive the REAL adapter through a mocked HTTP transport rather than
a fake geocoder that returns ``None``. A fake cannot tell a 401 from an empty
result -- which is the very distinction under test, so it would pass either way.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from unittest.mock import patch

import httpx
import pytest
from agate_utils.geocoding import pelias as pelias_mod
from agate_utils.geocoding.provider_health import (
    begin_geocoder_health_tracking,
    end_geocoder_health_tracking,
    snapshot_geocoder_health,
)
from worker.geocoder_health import geocoder_failure_reason

SEARCH_URL = "https://api.geocode.earth/v1/search"


@contextmanager
def _transport(handler):
    """Make every ``httpx.AsyncClient`` built inside pelias.py use ``handler``."""

    real_client_cls = httpx.AsyncClient

    def _factory(*_args, **_kwargs):
        # Bind the real class first: the patch below replaces the name, so
        # looking it up inside would call this factory again.
        return real_client_cls(transport=httpx.MockTransport(handler))

    with patch.object(pelias_mod.httpx, "AsyncClient", _factory):
        with patch("backfield_observability.external.emit_external_request"):
            yield


@contextmanager
def _tracking():
    token = begin_geocoder_health_tracking()
    try:
        yield
    finally:
        end_geocoder_health_tracking(token)


def _run(coro_factory):
    return asyncio.run(coro_factory())


def test_auth_failure_is_recorded_as_a_provider_error_not_a_no_match() -> None:
    """HTTP 401: the provider rejected us. It is not evidence about the place."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    with _tracking():
        with _transport(handler):
            result = _run(lambda: pelias_mod.geocode_search(text="Baltimore", api_key="k"))

        # The caller still gets None -- that part is unchanged and is exactly
        # why the failure used to be invisible.
        assert result is None

        snap = snapshot_geocoder_health()["pelias"]
        assert snap["attempted"] == 1
        assert snap["auth_error"] == 1
        # The decisive assertion: a rejected request must NOT be filed as the
        # provider saying "no such place".
        assert snap["no_match"] == 0
        assert snap["matched"] == 0


def test_empty_result_is_recorded_as_a_no_match_not_a_provider_error() -> None:
    """HTTP 200 with no features: the provider answered, and has no such place."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"features": []})

    with _tracking():
        with _transport(handler):
            result = _run(
                lambda: pelias_mod.geocode_search(text="Nowhere At All", api_key="k")
            )

        assert result is None

        snap = snapshot_geocoder_health()["pelias"]
        assert snap["attempted"] == 1
        assert snap["no_match"] == 1
        assert snap["auth_error"] == 0
        assert snap["http_error"] == 0
        assert snap["transport_error"] == 0


def test_a_match_is_recorded_as_a_match() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "features": [
                    {
                        "geometry": {"type": "Point", "coordinates": [-76.6, 39.3]},
                        "properties": {"label": "Baltimore, MD, USA", "layer": "locality"},
                    }
                ]
            },
        )

    with _tracking():
        with _transport(handler):
            _run(lambda: pelias_mod.geocode_search(text="Baltimore", api_key="k"))

        snap = snapshot_geocoder_health()["pelias"]
        assert snap["attempted"] == 1
        assert snap["matched"] == 1
        assert snap["no_match"] == 0


def test_transport_failure_is_recorded() -> None:
    """A timeout has no HTTP status, so the status recorder never saw it.

    Before this counter a full network outage recorded nothing at all, which
    reads downstream as a quiet, healthy run.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host", request=request)

    with _tracking():
        with _transport(handler):
            with patch("agate_utils.geocoding.pelias.asyncio.sleep"):
                result = _run(
                    lambda: pelias_mod.geocode_search(text="Baltimore", api_key="k")
                )

        assert result is None
        snap = snapshot_geocoder_health()["pelias"]
        assert snap["transport_error"] >= 1
        assert snap["no_match"] == 0


def test_missing_credential_is_recorded_as_skipped_not_as_a_failure() -> None:
    """The third case: the provider was never asked."""
    from agate_nodes.geocode_agent.models.point import point as point_mod

    point = point_mod.Point(
        name="Saint Agnes Hospital", location="Saint Agnes Hospital"
    )

    with _tracking():
        # No pelias_api_key. The fallback providers are stubbed out: without
        # this the test reaches the PUBLIC Nominatim service over the network,
        # which is slow, rate-limited and not ours to call from a test run.
        with patch("backfield_observability.external.emit_external_request"):
            with patch.object(
                point_mod, "nominatim_geocode", return_value=None, create=True
            ):
                try:
                    _run(
                        lambda: point.geocode(
                            pelias_api_key=None, geocodio_api_key=None
                        )
                    )
                except Exception:
                    pass

        snap = snapshot_geocoder_health().get("pelias", {})
        assert snap.get("skipped_no_credential") == 1
        assert snap.get("attempted", 0) == 0
        assert snap.get("auth_error", 0) == 0
        assert snap.get("no_match", 0) == 0


# --------------------------------------------------------------------------
# The verdict built on those counters.
# --------------------------------------------------------------------------


def _health(**counts: int) -> dict[str, dict[str, int]]:
    base = {
        "auth_error": 0,
        "rate_limit": 0,
        "http_error": 0,
        "transport_error": 0,
        "attempted": 0,
        "matched": 0,
        "no_match": 0,
        "failed_call": 0,
        "skipped_no_credential": 0,
    }
    base.update(counts)
    return {"pelias": base}


def test_total_auth_failure_fails_the_verdict() -> None:
    reason = geocoder_failure_reason(
        _health(attempted=100, auth_error=100, failed_call=100)
    )
    assert reason is not None
    assert "100 of 100 calls failed" in reason
    # The per-request counters stay in the message, to say HOW it failed.
    assert "auth_error=100" in reason


def test_a_run_of_genuine_no_matches_stays_clean() -> None:
    """The control that stops the signal being 'count the empty geometry'.

    100 lookups, every one answered, none of them a known place. Nothing is
    wrong with the dependency and the run must not be failed.
    """
    assert geocoder_failure_reason(_health(attempted=100, no_match=100)) is None


def test_a_healthy_run_stays_clean() -> None:
    assert (
        geocoder_failure_reason(_health(attempted=100, matched=90, no_match=10)) is None
    )


def test_a_skipped_provider_alone_does_not_fail_a_run() -> None:
    """Not configuring a provider is a choice, not an outage."""
    assert geocoder_failure_reason(_health(skipped_no_credential=50)) is None


def test_one_failure_in_a_tiny_run_does_not_fail_it() -> None:
    """Below the sample floor a single timeout is noise, not an outage."""
    assert (
        geocoder_failure_reason(
            _health(attempted=1, transport_error=1, failed_call=1)
        )
        is None
    )


def test_a_minority_of_failures_does_not_fail_the_run() -> None:
    assert (
        geocoder_failure_reason(
            _health(attempted=100, http_error=10, failed_call=10, matched=90)
        )
        is None
    )


@pytest.mark.parametrize("field", ["auth_error", "http_error", "transport_error"])
def test_every_failure_kind_is_named_in_the_reason(field: str) -> None:
    reason = geocoder_failure_reason(
        _health(**{"attempted": 10, "failed_call": 10, field: 10})
    )
    assert reason is not None
    assert f"{field}=10" in reason


def test_per_request_errors_alone_do_not_fail_a_run() -> None:
    """The regression control for the ratio's numerator.

    Every call here hit a rate limit and every call then succeeded on retry.
    Ten per-request errors against ten attempts would read as a 100% failure
    rate; ten FAILED CALLS against ten attempts is zero. The run is healthy and
    must stay green.
    """
    assert (
        geocoder_failure_reason(
            _health(attempted=10, rate_limit=10, failed_call=0, matched=10)
        )
        is None
    )


def test_the_ratio_cannot_be_pushed_over_one_by_retries() -> None:
    """A call retried four times records four errors against one attempt."""
    assert (
        geocoder_failure_reason(
            _health(attempted=5, rate_limit=20, failed_call=0, matched=5)
        )
        is None
    )


# --------------------------------------------------------------------------
# The accounting invariant.
# --------------------------------------------------------------------------


def _assert_invariant(snap: dict[str, int]) -> None:
    """Every attempt gets at most one terminal outcome, and never more.

    ``<=`` rather than ``==`` because a malformed 200 body leaves an attempt
    with no outcome. That under-counts failures, which fails safe; recording
    one in both places would double-count, which does not.
    """
    outcomes = snap["matched"] + snap["no_match"] + snap["failed_call"]
    assert outcomes <= snap["attempted"], (
        f"{outcomes} outcomes for {snap['attempted']} attempts: {snap}"
    )


def test_a_retried_rate_limit_that_then_succeeds_is_not_a_failed_call() -> None:
    """The regression this invariant exists to stop.

    Counting per-request 429s as failures made the ratio exceed 1.0 for a call
    that worked. Run fec56aea (2026-09-14) logged 54 retried rate limits and
    was healthy; scoring it that way would have failed it.
    """
    responses = [
        httpx.Response(429, json={}, headers={"Retry-After": "0"}),
        httpx.Response(200, json={"features": []}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    with _tracking():
        with _transport(handler):
            with patch("agate_utils.geocoding.pelias.asyncio.sleep"):
                _run(lambda: pelias_mod.geocode_search(text="Baltimore", api_key="k"))

        snap = snapshot_geocoder_health()["pelias"]
        _assert_invariant(snap)
        assert snap["attempted"] == 1
        assert snap["rate_limit"] == 1, "the 429 is still reported"
        assert snap["failed_call"] == 0, "but the call did not fail"
        assert snap["no_match"] == 1

    # And the verdict agrees.
    assert geocoder_failure_reason({"pelias": snap}) is None


def test_an_auth_failure_is_one_failed_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={})

    with _tracking():
        with _transport(handler):
            _run(lambda: pelias_mod.geocode_search(text="Baltimore", api_key="k"))
        snap = snapshot_geocoder_health()["pelias"]
        _assert_invariant(snap)
        assert snap["attempted"] == 1
        assert snap["failed_call"] == 1


def test_a_transport_failure_is_one_failed_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with _tracking():
        with _transport(handler):
            with patch("agate_utils.geocoding.pelias.asyncio.sleep"):
                _run(lambda: pelias_mod.geocode_search(text="Baltimore", api_key="k"))
        snap = snapshot_geocoder_health()["pelias"]
        _assert_invariant(snap)
        assert snap["failed_call"] == 1


def test_the_ratio_can_never_exceed_one() -> None:
    """Structural: ``failed_call`` is bounded by ``attempted`` by construction."""
    from agate_utils.geocoding.provider_health import failed_call_ratio

    assert failed_call_ratio({"attempted": 0}) is None
    assert failed_call_ratio({"attempted": 10, "failed_call": 10}) == 1.0
    assert failed_call_ratio({"attempted": 10, "failed_call": 0}) == 0.0
