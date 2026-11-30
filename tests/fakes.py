"""Test doubles for the Anthropic client: records requests, replays scripted stream events."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text=t))


def cite(index: int, cited_text: str) -> SimpleNamespace:
    citation = SimpleNamespace(
        type="search_result_location",
        search_result_index=index,
        cited_text=cited_text,
        source="x",
        title="x",
        start_block_index=0,
        end_block_index=1,
    )
    return SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="citations_delta", citation=citation))


@dataclass
class Script:
    events: list[SimpleNamespace] = field(default_factory=list)
    stop_reason: str = "end_turn"
    error: Exception | None = None


class _Stream:
    def __init__(self, script: Script) -> None:
        self._script = script

    async def __aenter__(self) -> _Stream:
        if self._script.error:
            raise self._script.error
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self) -> _Stream:
        self._iter = iter(
            [SimpleNamespace(type="message_start"), *self._script.events, SimpleNamespace(type="message_stop")]
        )
        return self

    async def __anext__(self) -> SimpleNamespace:
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration from None

    async def get_final_message(self) -> SimpleNamespace:
        return SimpleNamespace(
            model="claude-opus-5-5",
            stop_reason=self._script.stop_reason,
            usage=SimpleNamespace(
                input_tokens=1200, output_tokens=80, cache_read_input_tokens=400, cache_creation_input_tokens=0
            ),
        )


class FakeAnthropic:
    def __init__(self, script: Script | None = None) -> None:
        self.script = script or Script(events=[text("Answer.")])
        self.requests: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs: Any) -> _Stream:
        self.requests.append(kwargs)
        return _Stream(self.script)


class FakeReranker:
    """Reverses the order - makes it obvious in tests that reranking was applied."""

    name = "fake-reranker"

    def scores(self, query: str, passages: list[str]) -> list[float]:
        return [float(i) for i in range(len(passages))]
