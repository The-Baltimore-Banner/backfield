"""PELIAS_BASE_URL and the local placeholder key (BBA1-5313)."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from agate_utils.geocoding.pelias import (
    PELIAS_DEFAULT_BASE_URL,
    PELIAS_LOCAL_PLACEHOLDER_KEY,
    _pelias_get,
    geocode_search,
    geocode_structured,
    pelias_base_url,
    pelias_key_or_local_placeholder,
    pelias_uses_local_server,
    reverse_geocode,
)

LOCAL_BASE = "http://localhost:4000/v1"


@pytest.fixture(autouse=True)
def _gates_off(monkeypatch: pytest.MonkeyPatch) -> None:
    # Turn off the Redis rate and concurrency gates, so these tests need no Redis.
    monkeypatch.setenv("GEOCODE_PELIAS_MAX_RPS", "0")
    monkeypatch.setenv("GEOCODE_PELIAS_MAX_CONCURRENT", "0")


def _empty_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={"features": []},
        request=httpx.Request("GET", LOCAL_BASE + "/search"),
    )


def test_base_url_defaults_to_geocode_earth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PELIAS_BASE_URL", raising=False)
    assert pelias_base_url() == PELIAS_DEFAULT_BASE_URL
    assert pelias_uses_local_server() is False


def test_blank_base_url_uses_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PELIAS_BASE_URL", "   ")
    assert pelias_base_url() == PELIAS_DEFAULT_BASE_URL


def test_trailing_slash_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PELIAS_BASE_URL", LOCAL_BASE + "/")
    assert pelias_base_url() == LOCAL_BASE
    assert pelias_uses_local_server() is True


def test_hosted_url_with_trailing_slash_is_not_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PELIAS_BASE_URL", PELIAS_DEFAULT_BASE_URL + "/")
    assert pelias_base_url() == PELIAS_DEFAULT_BASE_URL
    assert pelias_uses_local_server() is False


def test_missing_key_stays_none_on_hosted_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # Negative check: with no local URL and no key, Pelias calls stay blocked.
    monkeypatch.delenv("PELIAS_BASE_URL", raising=False)
    assert pelias_key_or_local_placeholder(None) is None
    assert pelias_key_or_local_placeholder("") is None


def test_missing_key_gets_placeholder_on_local_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PELIAS_BASE_URL", LOCAL_BASE)
    assert pelias_key_or_local_placeholder(None) == PELIAS_LOCAL_PLACEHOLDER_KEY


def test_real_key_is_kept_on_either_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PELIAS_BASE_URL", raising=False)
    assert pelias_key_or_local_placeholder("real-key") == "real-key"
    monkeypatch.setenv("PELIAS_BASE_URL", LOCAL_BASE)
    assert pelias_key_or_local_placeholder("real-key") == "real-key"


def test_pelias_get_drops_placeholder_before_request() -> None:
    async def _run() -> None:
        client = AsyncMock()
        client.get = AsyncMock(return_value=_empty_response())
        with patch("backfield_observability.external.emit_external_request"):
            await _pelias_get(
                client,
                LOCAL_BASE + "/search",
                {"text": "x", "api_key": PELIAS_LOCAL_PLACEHOLDER_KEY},
            )
        sent_params = client.get.await_args.kwargs["params"]
        assert sent_params == {"text": "x"}

    asyncio.run(_run())


def test_pelias_get_keeps_real_key() -> None:
    async def _run() -> None:
        client = AsyncMock()
        client.get = AsyncMock(return_value=_empty_response())
        with patch("backfield_observability.external.emit_external_request"):
            await _pelias_get(client, LOCAL_BASE + "/search", {"text": "x", "api_key": "real-key"})
        sent_params = client.get.await_args.kwargs["params"]
        assert sent_params == {"text": "x", "api_key": "real-key"}

    asyncio.run(_run())


def test_search_uses_local_url_and_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PELIAS_BASE_URL", LOCAL_BASE + "/")
    mock_get = AsyncMock(return_value=_empty_response())
    with patch("agate_utils.geocoding.pelias._pelias_get", mock_get):
        asyncio.run(
            geocode_search(
                "3801 Canterbury Rd Baltimore MD", api_key=PELIAS_LOCAL_PLACEHOLDER_KEY
            )
        )
    url = mock_get.await_args.args[1]
    assert url == LOCAL_BASE + "/search"


def test_structured_uses_local_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PELIAS_BASE_URL", LOCAL_BASE)
    mock_get = AsyncMock(return_value=_empty_response())
    with patch("agate_utils.geocoding.pelias._pelias_get", mock_get):
        asyncio.run(
            geocode_structured(
                address="3801 Canterbury Rd",
                locality="Baltimore",
                region="MD",
                api_key=PELIAS_LOCAL_PLACEHOLDER_KEY,
            )
        )
    assert mock_get.await_args.args[1] == LOCAL_BASE + "/search/structured"


def test_reverse_uses_local_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PELIAS_BASE_URL", LOCAL_BASE)
    mock_get = AsyncMock(return_value=_empty_response())
    with patch("agate_utils.geocoding.pelias._pelias_get", mock_get):
        asyncio.run(reverse_geocode(39.2904, -76.6122, api_key=PELIAS_LOCAL_PLACEHOLDER_KEY))
    assert mock_get.await_args.args[1] == LOCAL_BASE + "/reverse"


def test_search_uses_hosted_url_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PELIAS_BASE_URL", raising=False)
    mock_get = AsyncMock(return_value=_empty_response())
    with patch("agate_utils.geocoding.pelias._pelias_get", mock_get):
        asyncio.run(geocode_search("Penn Station Baltimore", api_key="real-key"))
    assert mock_get.await_args.args[1] == PELIAS_DEFAULT_BASE_URL + "/search"
