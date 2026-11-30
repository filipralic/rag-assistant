from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from starlette.concurrency import run_in_threadpool

from rag_assistant.llm.generator import AnswerGenerator, DoneEvent, GenerationEvent, TextDelta, Turn
from rag_assistant.llm.prompts import NO_CONTEXT_ANSWER
from rag_assistant.models import SearchHit
from rag_assistant.retrieval.retriever import Retriever


@dataclass(frozen=True)
class SourcesEvent:
    sources: list[SearchHit]
    retrieval_ms: float
    type: Literal["sources"] = "sources"


ChatEvent = SourcesEvent | GenerationEvent


def retrieval_query(question: str, history: list[Turn]) -> str:
    """Follow-ups like "and for contractors?" don't retrieve well on their own. Prepending the
    previous user question restores the topic without an extra LLM round-trip to rewrite the query."""
    previous = next((t.content for t in reversed(history) if t.role == "user"), None)
    return f"{previous}\n{question}" if previous else question


class ChatService:
    """Retrieve -> (relevance gate) -> generate. Emits a sources event first so the UI can show
    what was retrieved while the answer is still streaming."""

    def __init__(self, retriever: Retriever, generator: AnswerGenerator | None, top_k: int) -> None:
        self._retriever = retriever
        self._generator = generator
        self._top_k = top_k

    @property
    def llm_available(self) -> bool:
        return self._generator is not None

    async def answer(
        self, question: str, history: list[Turn], document_ids: list[str] | None = None
    ) -> AsyncIterator[ChatEvent]:
        started = time.perf_counter()
        # Embedding + search are CPU/IO bound and synchronous; keep the event loop free.
        result = await run_in_threadpool(
            self._retriever.retrieve, retrieval_query(question, history), self._top_k, "hybrid", document_ids
        )
        hits = result.hits
        yield SourcesEvent(hits, round((time.perf_counter() - started) * 1000, 1))

        if not hits:
            # Nothing relevant: answer deterministically instead of paying for (and risking) an
            # ungrounded model answer.
            yield TextDelta(NO_CONTEXT_ANSWER)
            yield DoneEvent(model=None, stop_reason="no_context")
            return

        assert self._generator is not None, "checked by the API layer"
        async for event in self._generator.stream(question, hits, history):
            yield event
