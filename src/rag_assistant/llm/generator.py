"""Answer generation with Claude: retrieved chunks in, streamed and cited answer out.

Retrieved chunks are passed as `search_result` content blocks with citations enabled. Claude then
returns `search_result_location` citations pointing at the exact chunk (and text block) supporting
each claim. That makes grounding verifiable without asking the model to format [1]-style markers
itself, which it can hallucinate.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

import anthropic
from anthropic.types.beta import (
    BetaAssistantMessageParam,
    BetaMessageParam,
    BetaSearchResultBlockParam,
    BetaTextBlockParam,
    BetaUserMessageParam,
)

from rag_assistant.llm.prompts import SYSTEM_PROMPT
from rag_assistant.models import SearchHit

log = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_HISTORY_TURNS = 6


# ----------------------------------------------------------------------------- stream events
@dataclass(frozen=True)
class TextDelta:
    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class CitationEvent:
    source: int  # 1-based index into the sources list sent to the client
    chunk_id: str
    cited_text: str
    type: Literal["citation"] = "citation"


@dataclass(frozen=True)
class DoneEvent:
    model: str | None
    stop_reason: str | None
    usage: dict[str, int] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    type: Literal["done"] = "done"


@dataclass(frozen=True)
class ErrorEvent:
    code: str
    message: str
    type: Literal["error"] = "error"


GenerationEvent = TextDelta | CitationEvent | DoneEvent | ErrorEvent


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    content: str


# ----------------------------------------------------------------------------- request building
def _search_result(hit: SearchHit) -> BetaSearchResultBlockParam:
    # Paragraph-level text blocks give Claude finer citation boundaries: a citation covers whole
    # blocks, so one big block would always cite the entire chunk.
    paragraphs = [p.strip() for p in hit.text.split("\n\n") if p.strip()] or [hit.text]
    title = hit.document_title + (f" — {hit.location}" if hit.location else "")
    return {
        "type": "search_result",
        "source": f"{hit.filename}#chunk-{hit.chunk_index}",
        "title": title,
        "content": [{"type": "text", "text": p} for p in paragraphs],
        "citations": {"enabled": True},
    }


def build_messages(question: str, hits: list[SearchHit], history: list[Turn]) -> list[BetaMessageParam]:
    """History as plain text, then the current question preceded by its search results.

    Earlier answers are replayed as plain text: their citations referred to earlier search results,
    and the API rejects cited text blocks in user turns anyway. Only the current turn carries search
    results, so `search_result_index` in citations maps 1:1 onto `hits`.
    """
    messages: list[BetaMessageParam] = []
    for turn in history[-MAX_HISTORY_TURNS * 2 :]:
        if not turn.content.strip():
            continue
        if messages and messages[-1]["role"] == turn.role:
            continue  # keep strict alternation if the client sent something odd
        messages.append(
            BetaUserMessageParam(role="user", content=turn.content)
            if turn.role == "user"
            else BetaAssistantMessageParam(role="assistant", content=turn.content)
        )
    if messages and messages[0]["role"] != "user":
        messages.pop(0)
    if messages and messages[-1]["role"] == "user":
        messages.pop()

    content: list[BetaSearchResultBlockParam | BetaTextBlockParam] = [_search_result(h) for h in hits]
    content.append({"type": "text", "text": question})
    messages.append(BetaUserMessageParam(role="user", content=content))
    return messages


# ----------------------------------------------------------------------------- generation
class AnswerGenerator:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        effort: str,
        max_tokens: int,
    ) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens

    def request_params(self, question: str, hits: list[SearchHit], history: list[Turn]) -> dict[str, Any]:
        return {
            "model": self._model,
            "max_tokens": self._max_tokens,
            # Stable system prompt marked cacheable: repeated questions only pay full price for the
            # changing part (search results + question). Thinking is adaptive by default on this model.
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "output_config": {"effort": self._effort},
            "messages": build_messages(question, hits, history),
            # If the model declines for policy reasons, the API transparently retries on the
            # server-defined fallback model inside the same call.
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }

    async def stream(self, question: str, hits: list[SearchHit], history: list[Turn]) -> AsyncIterator[GenerationEvent]:
        started = time.perf_counter()
        first_token: float | None = None
        params = self.request_params(question, hits, history)
        try:
            async with self._client.beta.messages.stream(**params) as stream:
                async for event in stream:
                    if event.type != "content_block_delta":
                        continue  # raw delta events only; the SDK's derived events would duplicate them
                    delta = event.delta
                    if delta.type == "text_delta":
                        if first_token is None:
                            first_token = time.perf_counter()
                        yield TextDelta(delta.text)
                    elif delta.type == "citations_delta" and delta.citation.type == "search_result_location":
                        index = delta.citation.search_result_index
                        if 0 <= index < len(hits):
                            yield CitationEvent(index + 1, hits[index].chunk_id, delta.citation.cited_text)
                final = await stream.get_final_message()
        except anthropic.AuthenticationError:
            yield ErrorEvent("llm_auth", "The Anthropic API key is missing or invalid.")
            return
        except anthropic.RateLimitError:
            yield ErrorEvent("llm_rate_limited", "The model is rate limited right now. Please retry shortly.")
            return
        except anthropic.APIStatusError as error:
            log.warning("Anthropic API error %s: %s", error.status_code, error.message)
            yield ErrorEvent("llm_error", f"The model returned an error ({error.status_code}).")
            return
        except anthropic.APIConnectionError:
            yield ErrorEvent("llm_unreachable", "Could not reach the Anthropic API.")
            return

        if final.stop_reason == "refusal":
            yield ErrorEvent("refusal", "The model declined to answer this request.")
        usage = final.usage
        yield DoneEvent(
            model=final.model,
            stop_reason=final.stop_reason,
            usage={
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_input_tokens": usage.cache_read_input_tokens or 0,
                "cache_creation_input_tokens": usage.cache_creation_input_tokens or 0,
            },
            timings_ms={
                "time_to_first_token": round(((first_token or time.perf_counter()) - started) * 1000, 1),
                "generation": round((time.perf_counter() - started) * 1000, 1),
            },
        )
