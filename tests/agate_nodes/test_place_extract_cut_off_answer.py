"""Place Extract when the model's list of places is longer than its output limit."""

from __future__ import annotations

from typing import Any

import litellm
import pytest
from agate_runtime import Edge, GraphSpec, NodeConfig, execute_graph
from agate_runtime.executor import GraphExecutionError

CUT_OFF = '{"locations":[["Harbor Hall, Springfield, IL","Fireworks start at Harbor'


def _run_place_extract() -> dict[str, Any]:
    spec = GraphSpec(
        name="events-guide",
        nodes=[
            NodeConfig(id="a", type="TextInput", params={"text": "Fireworks at Harbor Hall."}),
            NodeConfig(
                id="b",
                type="PlaceExtract",
                params={"model": "bedrock/us.anthropic.claude-sonnet-5-5"},
            ),
        ],
        edges=[Edge(source="a", target="b", sourceHandle="text", targetHandle="text")],
    )
    return execute_graph(spec)


def _reply(text: str, finish: str) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        usage={"prompt_tokens": 10, "completion_tokens": 4096, "total_tokens": 4106},
    )


def test_a_cut_off_list_is_finished_by_the_second_request(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = [_reply(CUT_OFF, "length"), _reply('{"locations":[]}', "stop")]
    limits: list[int | None] = []

    def fake_completion(**kwargs: Any) -> litellm.ModelResponse:
        limits.append(kwargs.get("max_tokens"))
        return replies.pop(0)

    monkeypatch.setattr(litellm, "completion", fake_completion)

    _run_place_extract()

    assert limits == [8192, 32768]


def test_a_list_that_is_still_cut_off_names_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **_kwargs: _reply(CUT_OFF, "length"))

    with pytest.raises(GraphExecutionError) as error:
        _run_place_extract()

    message = str(error.value)
    assert "cut off because it reached the output limit of 32768 tokens" in message
    assert "Failed to parse" not in message
    assert "Unterminated" not in message
