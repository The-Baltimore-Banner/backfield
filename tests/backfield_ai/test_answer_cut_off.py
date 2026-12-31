"""An answer that reaches the output limit: the limits sent, the second request, and the records.

The provider is faked at the HTTP layer, so these tests read the request that LiteLLM really
sends to Amazon Bedrock and not only the arguments we pass to LiteLLM.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import httpx
import litellm
import pytest
from backfield_ai import agate_llm_bridge, completion
from backfield_ai.agate_llm_bridge import call_llm_tracked_sync
from backfield_ai.completion import (
    AnswerCutOffError,
    LiteLLMCompletionRejectedError,
    ReplacedAnswer,
    completion_text_sync,
)
from backfield_ai.prompt_budget import ModelContextLimits

SONNET = "bedrock/us.anthropic.claude-sonnet-5-5"
CUT_OFF = '{"locations":[["Harbor Hall","12 Example St, Spring'
COMPLETE = '{"locations":[["Harbor Hall","12 Example St, Springfield"]]}'

Reply = httpx.Response | httpx.RequestError


def _bedrock_reply(
    text: str, stop_reason: str = "end_turn", *, output_tokens: int = 40
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
            "stopReason": stop_reason,
            "usage": {
                "inputTokens": 1000,
                "outputTokens": output_tokens,
                "totalTokens": 1000 + output_tokens,
            },
            "metrics": {"latencyMs": 5},
        },
    )


class FakeProvider:
    """Answers HTTP requests from a list and keeps what was sent."""

    def __init__(self, replies: list[Reply]) -> None:
        self.replies = replies
        self.requests: list[httpx.Request] = []

    def send(self, _client: httpx.Client, request: httpx.Request, **_kwargs: Any) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies[len(self.requests) - 1]
        reply.request = request
        if isinstance(reply, httpx.RequestError):
            raise reply
        return reply

    @property
    def max_tokens_sent(self) -> list[int | None]:
        return [
            json.loads(request.content)["inferenceConfig"].get("maxTokens")
            for request in self.requests
        ]

    @property
    def read_timeouts(self) -> list[float]:
        return [request.extensions["timeout"]["read"] for request in self.requests]


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeProvider]:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    def install(*replies: Reply) -> FakeProvider:
        fake = FakeProvider(list(replies))
        monkeypatch.setattr(httpx.Client, "send", lambda *a, **kw: fake.send(*a, **kw))
        return fake

    return install


@pytest.fixture
def records(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(agate_llm_bridge, "persist_llm_attempt", lambda **row: rows.append(row))
    monkeypatch.setattr(agate_llm_bridge.time, "sleep", lambda _seconds: None)
    return rows


def _complete(model: str = SONNET, **overrides: Any) -> completion.LiteLLMCompletionResult:
    arguments: dict[str, Any] = {
        "litellm_model": model,
        "messages": [{"role": "user", "content": "List the places."}],
        "api_key": None,
        "temperature": 0.0,
        "timeout": 120.0,
        "force_json_response": True,
        **overrides,
    }
    return completion_text_sync(**arguments)


def _call(**overrides: Any) -> str:
    arguments: dict[str, Any] = {
        "prompt": "List the places.",
        "model": SONNET,
        "system_message": None,
        "force_json": True,
        "max_retries": 3,
        "temperature": 0.0,
        "openai_api_key": None,
        "anthropic_api_key": None,
        "gemini_api_key": None,
        "openrouter_api_key": None,
        "azure_api_key": None,
        "azure_api_base": None,
        "project_system_prompt": None,
        "timeout": 120.0,
        "deadline": time.monotonic() + 600.0,
        **overrides,
    }
    return call_llm_tracked_sync(**arguments)


# --- What is sent to Bedrock ---


def test_bedrock_request_carries_an_explicit_output_limit(provider: Any) -> None:
    fake = provider(_bedrock_reply(COMPLETE))

    assert _complete().text == COMPLETE

    assert fake.requests[0].url.path.endswith("/converse")
    assert fake.max_tokens_sent == [8192]


def test_bedrock_answer_that_is_cut_off_is_asked_for_again_with_more_room(provider: Any) -> None:
    fake = provider(_bedrock_reply(CUT_OFF, "max_tokens"), _bedrock_reply(COMPLETE))

    assert _complete().text == COMPLETE

    assert fake.max_tokens_sent == [8192, 32768]


def test_a_callers_own_limit_wins_on_the_first_request(provider: Any) -> None:
    fake = provider(_bedrock_reply(CUT_OFF, "max_tokens"), _bedrock_reply(COMPLETE))

    _complete(max_tokens=3000)

    assert fake.max_tokens_sent == [3000, 12000]


def test_claude_text_answers_keep_the_provider_default(provider: Any) -> None:
    fake = provider(_bedrock_reply("A sentence that stops in the", "max_tokens"))

    assert _complete(force_json_response=False).text == "A sentence that stops in the"

    assert fake.max_tokens_sent == [None]


@pytest.mark.parametrize("stop_reason", ["refusal", "guardrail_intervened"])
def test_an_answer_the_provider_stopped_on_purpose_is_not_asked_for_again(
    provider: Any, stop_reason: str
) -> None:
    fake = provider(_bedrock_reply(CUT_OFF, stop_reason))

    with pytest.raises(LiteLLMCompletionRejectedError, match="content filter") as error:
        _complete()

    assert not isinstance(error.value, AnswerCutOffError)
    assert len(fake.requests) == 1


def test_no_second_request_when_the_caller_turned_it_off(provider: Any) -> None:
    fake = provider(_bedrock_reply(CUT_OFF, "max_tokens"))

    with pytest.raises(AnswerCutOffError, match="output limit of 8192 tokens"):
        _complete(allow_max_tokens_bump=False)

    assert len(fake.requests) == 1


def test_no_second_request_when_the_model_allows_no_more(
    provider: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        completion,
        "resolve_model_context_limits",
        lambda model: ModelContextLimits(model, 200_000, 4096, "test"),
    )
    fake = provider(_bedrock_reply(CUT_OFF, "max_tokens", output_tokens=4096))

    with pytest.raises(AnswerCutOffError, match="output limit of 4096 tokens"):
        _complete()

    assert fake.max_tokens_sent == [4096]


def test_an_answer_cut_off_twice_gives_a_plain_error(provider: Any) -> None:
    provider(_bedrock_reply(CUT_OFF, "max_tokens"), _bedrock_reply(CUT_OFF, "max_tokens"))

    with pytest.raises(AnswerCutOffError) as error:
        _complete()

    message = str(error.value)
    assert "cut off because it reached the output limit of 32768 tokens" in message
    assert "json" not in message.lower()
    assert "unterminated" not in message.lower()


def test_a_runaway_answer_too_nested_to_read_counts_as_cut_off(provider: Any) -> None:
    provider(_bedrock_reply("[" * 200_000, "max_tokens"))

    with pytest.raises(AnswerCutOffError):
        _complete(allow_max_tokens_bump=False)


# --- The first limit and the size of the second request ---


@pytest.mark.parametrize(
    ("model", "model_limit", "force_json", "expected"),
    [
        (SONNET, 128_000, True, 8192),
        ("anthropic/claude-sonnet-5-5", 128_000, True, 8192),
        ("openrouter/anthropic/claude-sonnet-5.5", 64_000, True, 8192),
        ("bedrock/anthropic.claude-old", 4096, True, 4096),
        ("bedrock/anthropic.claude-unlisted", None, True, 4096),
        (SONNET, 128_000, False, None),
        ("gpt-4o-mini", 16_384, True, None),
        ("openai/gpt-5-nano", 128_000, True, None),
        ("openai/ft:gpt-4o-mini:newsroom:claude-replacement:abc", 16_384, True, None),
        ("gemini/gemini-2.5-flash", 65_535, True, None),
        ("gpt-5.6-terra", 128_000, True, 8192),
        ("gpt-6-luna", 128_000, False, 8192),
    ],
)
def test_first_output_limit(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    model_limit: int | None,
    force_json: bool,
    expected: int | None,
) -> None:
    monkeypatch.setattr(
        completion,
        "resolve_model_context_limits",
        lambda name: ModelContextLimits(name, 200_000, model_limit, "test"),
    )

    limit = completion._effective_max_tokens(model, None, force_json_response=force_json)

    assert limit == expected


def test_litellm_knows_the_output_limit_of_the_bedrock_model() -> None:
    assert completion.resolve_model_context_limits(SONNET).max_output_tokens == 128_000


def _openai_style_reply(text: str, finish: str, completion_tokens: int) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        usage={
            "prompt_tokens": 10,
            "completion_tokens": completion_tokens,
            "total_tokens": 10 + completion_tokens,
        },
    )


@pytest.mark.parametrize(
    ("produced", "model_limit", "second_limit"),
    [
        # The provider's default was small: ask for four times what came back.
        (4096, 128_000, 16_384),
        (30_000, 128_000, 65_536),
        (4096, 8192, 8192),
        (8192, 10_000, 10_000),
        # The provider's default already was (about) the most the model can give.
        (16_384, 16_384, None),
        (65_530, 65_535, None),
        (70_000, 128_000, None),
    ],
)
def test_cut_off_answer_from_a_model_with_no_limit_sent(
    monkeypatch: pytest.MonkeyPatch,
    produced: int,
    model_limit: int,
    second_limit: int | None,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> litellm.ModelResponse:
        calls.append(dict(kwargs))
        if len(calls) == 1:
            return _openai_style_reply(CUT_OFF, "length", produced)
        return _openai_style_reply(COMPLETE, "stop", 50)

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setattr(
        completion,
        "resolve_model_context_limits",
        lambda name: ModelContextLimits(name, 200_000, model_limit, "test"),
    )

    if second_limit is None:
        with pytest.raises(AnswerCutOffError, match=f"output limit of {produced} tokens"):
            _complete("gpt-4o-mini", api_key="k")
        assert len(calls) == 1
    else:
        assert _complete("gpt-4o-mini", api_key="k").text == COMPLETE
        assert [call.get("max_tokens") for call in calls] == [None, second_limit]


def test_a_refusal_of_the_second_request_is_reported_as_a_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused = _openai_style_reply("", "stop", 5)
    refused.choices[0].message.refusal = "I can't help with that."
    replies = [_openai_style_reply(CUT_OFF, "length", 4096), refused]
    monkeypatch.setattr(litellm, "completion", lambda **_kwargs: replies.pop(0))

    with pytest.raises(LiteLLMCompletionRejectedError, match="Model refused"):
        _complete("gpt-4o", api_key="k")


# --- Records of both requests ---


def test_both_requests_are_recorded_with_tokens_and_cost(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    provider(
        _bedrock_reply(CUT_OFF, "max_tokens", output_tokens=8192),
        _bedrock_reply(COMPLETE, output_tokens=9000),
    )

    assert _call() == COMPLETE

    assert [
        (row["attempt_number"], row["status"], row["prompt_tokens"], row["completion_tokens"])
        for row in records
    ] == [(1, "failed", 1000, 8192), (2, "succeeded", 1000, 9000)]
    assert records[0]["error_type"] == "AnswerCutOffError"
    assert "output limit of 8192 tokens" in records[0]["error_message"]
    assert all(row["estimated_cost"] > 0 for row in records)
    assert records[1]["estimated_cost"] > records[0]["estimated_cost"]


def test_an_answer_cut_off_twice_is_recorded_twice_and_not_started_over(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    fake = provider(
        _bedrock_reply(CUT_OFF, "max_tokens", output_tokens=8192),
        _bedrock_reply(CUT_OFF, "max_tokens", output_tokens=32768),
    )

    with pytest.raises(Exception, match="output limit of 32768 tokens"):
        _call()

    assert len(fake.requests) == 2
    assert [(row["status"], row["completion_tokens"]) for row in records] == [
        ("failed", 8192),
        ("failed", 32768),
    ]


def test_first_answer_is_recorded_before_the_second_request_is_sent(provider: Any) -> None:
    fake = provider(_bedrock_reply(CUT_OFF, "max_tokens"), _bedrock_reply(COMPLETE))
    seen: list[tuple[int, ReplacedAnswer]] = []

    _complete(on_replaced_answer=lambda replaced: seen.append((len(fake.requests), replaced)))

    assert [(sent, replaced.next_max_tokens) for sent, replaced in seen] == [(1, 32768)]


# --- Time and errors of the second request ---


def test_second_request_gets_the_rest_of_the_callers_time(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    fake = provider(_bedrock_reply(CUT_OFF, "max_tokens"), _bedrock_reply(COMPLETE))

    _call()

    first, second = fake.read_timeouts
    assert first == 120.0
    assert 500.0 < second <= 600.0


def test_second_request_keeps_the_request_timeout_without_a_deadline(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    fake = provider(_bedrock_reply(CUT_OFF, "max_tokens"), _bedrock_reply(COMPLETE))

    _call(deadline=None)

    assert fake.read_timeouts == [120.0, 120.0]


def test_a_second_request_that_times_out_ends_the_call_and_keeps_the_first_record(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    fake = provider(
        _bedrock_reply(CUT_OFF, "max_tokens", output_tokens=8192),
        httpx.ReadTimeout("too slow"),
        _bedrock_reply(COMPLETE),
    )

    with pytest.raises(Exception, match="cut off.*8192 tokens.*32768 tokens failed"):
        _call()

    assert len(fake.requests) == 2
    assert [(row["status"], row["completion_tokens"]) for row in records] == [
        ("failed", 8192),
        ("failed", None),
    ]
    assert records[0]["estimated_cost"] > 0
    # The provider may bill the answer that nobody read, so the total is marked incomplete.
    assert records[1]["estimated_cost"] is None
    assert records[1]["cost_estimate_incomplete"] is True


def test_a_larger_limit_that_the_provider_rejects_ends_the_call(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    fake = provider(
        _bedrock_reply(CUT_OFF, "max_tokens"),
        httpx.Response(400, json={"message": "The maximum tokens you requested exceeds the limit"}),
    )

    with pytest.raises(Exception, match="reached the output limit of 8192 tokens"):
        _call()

    assert len(fake.requests) == 2
    assert records[1]["estimated_cost"] == Decimal(0)


def test_throttled_second_request_is_tried_again_with_the_larger_limit(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    fake = provider(
        _bedrock_reply(CUT_OFF, "max_tokens"),
        httpx.Response(429, json={"message": "Too many tokens, please wait"}),
        _bedrock_reply(COMPLETE),
    )

    assert _call() == COMPLETE

    assert fake.max_tokens_sent == [8192, 32768, 32768]
    assert fake.read_timeouts[2] > 500.0
    assert [row["attempt_number"] for row in records] == [1, 2, 3]
    assert [row["status"] for row in records] == ["failed", "failed", "succeeded"]


def test_larger_request_that_times_out_after_throttling_is_not_sent_again(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    fake = provider(
        _bedrock_reply(CUT_OFF, "max_tokens"),
        httpx.Response(429, json={"message": "Too many tokens, please wait"}),
        httpx.ReadTimeout("too slow"),
        _bedrock_reply(COMPLETE),
    )

    with pytest.raises(Exception, match="limit of 32768 tokens.*output limit of 8192 tokens"):
        _call(max_retries=5)

    assert len(fake.requests) == 3
    assert records[2]["estimated_cost"] is None
    assert records[2]["cost_estimate_incomplete"] is True


def test_no_second_request_when_the_caller_has_no_time_left(
    provider: Any, records: list[dict[str, Any]]
) -> None:
    fake = provider(_bedrock_reply(CUT_OFF, "max_tokens"), _bedrock_reply(COMPLETE))

    with pytest.raises(Exception, match="output limit of 8192 tokens"):
        _call(deadline=time.monotonic() + 0.5)

    assert len(fake.requests) == 1
    assert len(records) == 1


def test_no_further_request_when_the_time_runs_out_after_throttling(
    provider: Any, records: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = provider(
        _bedrock_reply(CUT_OFF, "max_tokens"),
        httpx.Response(429, json={"message": "Too many tokens, please wait"}),
        _bedrock_reply(COMPLETE),
    )
    real_monotonic = time.monotonic
    waited = 0.0

    def wait(_seconds: float) -> None:
        nonlocal waited
        waited = 700.0

    monkeypatch.setattr(agate_llm_bridge.time, "sleep", wait)
    monkeypatch.setattr(agate_llm_bridge.time, "monotonic", lambda: real_monotonic() + waited)

    with pytest.raises(Exception, match="after 1 attempts.*output limit of 8192 tokens"):
        _call()

    assert len(fake.requests) == 2
    assert len(records) == 2
