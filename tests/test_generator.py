import asyncio

import anthropic
import httpx

from rag_assistant.llm.generator import (
    AnswerGenerator,
    CitationEvent,
    DoneEvent,
    ErrorEvent,
    TextDelta,
    Turn,
    build_messages,
)
from rag_assistant.llm.prompts import SYSTEM_PROMPT
from rag_assistant.models import SearchHit
from tests.fakes import FakeAnthropic, Script, cite, text

HITS = [
    SearchHit(
        "c1", "d1", "Handbook", "handbook.md", "Parents get 16 weeks.\n\nPaid in full.", "Parental leave", None, 4, 0.1
    ),
    SearchHit("c2", "d2", "Security Policy", "policy.pdf", "Use 14 characters.", None, 2, 0, 0.1),
]


def run(gen: AnswerGenerator, question: str = "Q?", history: list[Turn] | None = None) -> list[object]:
    async def collect() -> list[object]:
        return [e async for e in gen.stream(question, HITS, history or [])]

    return asyncio.run(collect())


def generator(script: Script) -> tuple[AnswerGenerator, FakeAnthropic]:
    fake = FakeAnthropic(script)
    return AnswerGenerator(fake, "claude-opus-5-5", "low", 4096), fake  # type: ignore[arg-type]


def test_retrieved_chunks_are_sent_as_citable_search_results() -> None:
    (msg,) = build_messages("How long is parental leave?", HITS, [])
    content = msg["content"]
    assert isinstance(content, list)
    first, second, question = content
    assert first == {
        "type": "search_result",
        "source": "handbook.md#chunk-4",
        "title": "Handbook — Parental leave",
        # One text block per paragraph = finer-grained citations.
        "content": [{"type": "text", "text": "Parents get 16 weeks."}, {"type": "text", "text": "Paid in full."}],
        "citations": {"enabled": True},
    }
    assert second["title"] == "Security Policy — p. 2"
    assert question == {"type": "text", "text": "How long is parental leave?"}


def test_history_is_replayed_as_plain_alternating_text() -> None:
    history = [
        Turn("assistant", "orphan"),  # must not start with assistant
        Turn("user", "first"),
        Turn("assistant", "answer"),
        Turn("user", "dangling"),  # the new question follows; avoid two user turns in a row
    ]
    messages = build_messages("next?", HITS, history)
    assert [(m["role"], m["content"]) for m in messages[:2]] == [("user", "first"), ("assistant", "answer")]
    assert messages[2]["role"] == "user" and len(messages) == 3


def test_request_uses_cached_system_prompt_effort_and_server_side_fallback() -> None:
    gen, fake = generator(Script(events=[text("ok")]))
    run(gen)
    (request,) = fake.requests
    assert request["model"] == "claude-opus-5-5"
    assert request["system"] == [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    assert request["output_config"] == {"effort": "low"}
    assert request["betas"] == ["server-side-fallback-2026-07-01"] and request["fallbacks"] == "default"
    assert "temperature" not in request and "thinking" not in request


def test_stream_maps_citations_to_sources_and_reports_usage() -> None:
    gen, _ = generator(
        Script(events=[text("Parents get "), text("16 weeks."), cite(0, "Parents get 16 weeks."), cite(9, "bogus")])
    )
    events = run(gen)
    assert [e for e in events if isinstance(e, TextDelta)] == [TextDelta("Parents get "), TextDelta("16 weeks.")]
    assert [e for e in events if isinstance(e, CitationEvent)] == [CitationEvent(1, "c1", "Parents get 16 weeks.")]
    done = events[-1]
    assert isinstance(done, DoneEvent)
    assert done.usage["cache_read_input_tokens"] == 400 and done.model == "claude-opus-5-5"


def test_refusal_is_reported_as_an_error_event() -> None:
    gen, _ = generator(Script(events=[], stop_reason="refusal"))
    events = run(gen)
    assert isinstance(events[0], ErrorEvent) and events[0].code == "refusal"
    assert isinstance(events[-1], DoneEvent) and events[-1].stop_reason == "refusal"


def test_api_errors_become_typed_error_events() -> None:
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    gen, _ = generator(Script(error=anthropic.RateLimitError("slow down", response=response, body=None)))
    (event,) = run(gen)
    assert isinstance(event, ErrorEvent) and event.code == "llm_rate_limited"
