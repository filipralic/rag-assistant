from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path
from typing import Any

import anthropic
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from rag_assistant import __version__
from rag_assistant.api.schemas import (
    ChatIn,
    ChunkOut,
    DocumentOut,
    HealthOut,
    HitOut,
    IngestOut,
    SearchIn,
    SearchOut,
)
from rag_assistant.config import Settings, get_settings
from rag_assistant.embeddings import Embedder, create_embedder
from rag_assistant.ingestion.chunker import ChunkerConfig, estimate_tokens
from rag_assistant.ingestion.loaders import EmptyDocument, UnsupportedFileType
from rag_assistant.ingestion.pipeline import IngestionPipeline
from rag_assistant.llm.chat import ChatEvent, ChatService, SourcesEvent
from rag_assistant.llm.generator import AnswerGenerator, Turn
from rag_assistant.retrieval.reranker import Reranker
from rag_assistant.retrieval.retriever import Retriever
from rag_assistant.store import VectorStore, create_store

log = logging.getLogger(__name__)
SAMPLES_DIR = Path(__file__).resolve().parents[3] / "samples"


def _sse(event: ChatEvent) -> str:
    if isinstance(event, SourcesEvent):
        payload: dict[str, Any] = {
            "sources": [HitOut.of(h).model_dump() for h in event.sources],
            "retrieval_ms": event.retrieval_ms,
        }
    else:
        payload = {k: v for k, v in dataclasses.asdict(event).items() if k != "type"}
    return f"event: {event.type}\ndata: {json.dumps(payload)}\n\n"


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    reranker: Reranker | None = None,
    llm_client: anthropic.AsyncAnthropic | None = None,
) -> FastAPI:
    """Application factory. Collaborators can be injected (tests use an offline embedder,
    the in-memory store and a fake LLM client)."""
    settings = settings or get_settings()
    embedder = embedder or create_embedder(settings)
    store = store or create_store(settings, embedder.dimension)
    if llm_client is None and settings.anthropic_api_key:
        llm_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

    pipeline = IngestionPipeline(
        embedder, store, ChunkerConfig(settings.chunk_size_tokens, settings.chunk_overlap_tokens)
    )
    if reranker is None and settings.reranker_model != "none":
        from rag_assistant.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker(settings.reranker_model)
    retriever = Retriever(embedder, store, settings.candidate_k, settings.min_similarity, reranker, settings.rerank_k)
    generator = (
        AnswerGenerator(llm_client, settings.llm_model, settings.llm_effort, settings.llm_max_tokens)
        if llm_client
        else None
    )
    chat = ChatService(retriever, generator, settings.top_k)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        store.close()

    app = FastAPI(
        title="RAG Assistant API",
        version=__version__,
        description="Upload documents, search them, and ask questions answered by Claude with citations.",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------ health
    @app.get("/api/health", response_model=HealthOut, tags=["system"])
    def health() -> HealthOut:
        stats = store.stats()
        return HealthOut(
            status="ok",
            embedding_model=embedder.name,
            embedding_dimension=embedder.dimension,
            reranker_model=retriever.reranker_name,
            vector_store=type(store).__name__,
            llm_model=settings.llm_model,
            llm_configured=chat.llm_available,
            documents=stats["documents"],
            chunks=stats["chunks"],
        )

    # ------------------------------------------------------------------ documents
    def _ingest(data: bytes, filename: str) -> IngestOut:
        try:
            result = pipeline.ingest(data, filename)
        except UnsupportedFileType as e:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(e)) from e
        except EmptyDocument as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
        return IngestOut(
            document=DocumentOut.of(result.document), duplicate=result.duplicate, timings_ms=result.timings_ms
        )

    @app.post("/api/documents", response_model=IngestOut, status_code=201, tags=["documents"])
    async def upload_document(file: UploadFile = File(...)) -> Any:  # noqa: B008
        """Parse, chunk, embed and index a PDF, Markdown, HTML or text file. Idempotent by content hash."""
        max_bytes = settings.max_upload_mb * 1024 * 1024
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"File exceeds {settings.max_upload_mb} MB")
        result = await run_in_threadpool(_ingest, data, file.filename or "upload.txt")
        return JSONResponse(result.model_dump(mode="json"), status_code=200 if result.duplicate else 201)

    @app.post("/api/documents/samples", response_model=list[IngestOut], tags=["documents"])
    async def load_samples() -> list[IngestOut]:
        """Index the bundled sample knowledge base (handy for demos)."""
        files = sorted(p for p in SAMPLES_DIR.glob("*") if p.is_file() and not p.name.startswith("."))
        return [await run_in_threadpool(_ingest, p.read_bytes(), p.name) for p in files]

    @app.get("/api/documents", response_model=list[DocumentOut], tags=["documents"])
    def list_documents() -> list[DocumentOut]:
        return [DocumentOut.of(d) for d in store.list_documents()]

    @app.get("/api/documents/{document_id}/chunks", response_model=list[ChunkOut], tags=["documents"])
    def document_chunks(document_id: str) -> list[ChunkOut]:
        """Inspect how a document was chunked."""
        if store.get_document(document_id) is None:
            raise HTTPException(404, "Document not found")
        return [
            ChunkOut(
                index=c.index, heading=c.heading, page=c.page, text=c.text, tokens_estimate=estimate_tokens(c.text)
            )
            for c in store.get_chunks(document_id)
        ]

    @app.delete("/api/documents/{document_id}", status_code=204, tags=["documents"])
    def delete_document(document_id: str) -> None:
        if not store.delete_document(document_id):
            raise HTTPException(404, "Document not found")

    # ------------------------------------------------------------------ retrieval
    @app.post("/api/search", response_model=SearchOut, tags=["retrieval"])
    def search(body: SearchIn) -> SearchOut:
        """Run retrieval only (no LLM) - for debugging and comparing vector / keyword / hybrid modes."""
        result = retriever.retrieve(body.query, body.top_k, body.mode, body.document_ids)
        return SearchOut(mode=result.mode, hits=[HitOut.of(h) for h in result.hits], timings_ms=result.timings_ms)

    # ------------------------------------------------------------------ chat
    @app.post(
        "/api/chat",
        tags=["chat"],
        responses={200: {"content": {"text/event-stream": {}}, "description": "Server-Sent Events stream"}},
    )
    async def chat_stream(body: ChatIn, request: Request) -> StreamingResponse:
        """Answer a question with retrieval-augmented generation, streamed as Server-Sent Events:

        `sources` (retrieved chunks) -> `text`* (answer deltas) and `citation`* (source spans) -> `done`
        (usage, timings), or `error`.
        """
        if not chat.llm_available:
            raise HTTPException(503, "LLM is not configured: set ANTHROPIC_API_KEY. Search and ingestion still work.")
        history = [Turn(t.role, t.content) for t in body.history]

        async def events() -> AsyncIterator[str]:
            async for event in chat.answer(body.question, history, body.document_ids):
                if await request.is_disconnected():
                    break  # stop generating (and paying for tokens) when the client goes away
                yield _sse(event)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ UI
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return resources.files("rag_assistant").joinpath("static/index.html").read_text(encoding="utf-8")

    return app
