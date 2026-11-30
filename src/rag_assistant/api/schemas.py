from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from rag_assistant.models import DocumentInfo, SearchHit


class DocumentOut(BaseModel):
    id: str
    filename: str
    title: str
    content_type: str
    num_chunks: int
    created_at: datetime

    @classmethod
    def of(cls, d: DocumentInfo) -> DocumentOut:
        return cls(
            id=d.id,
            filename=d.filename,
            title=d.title,
            content_type=d.content_type,
            num_chunks=d.num_chunks,
            created_at=d.created_at,
        )


class IngestOut(BaseModel):
    document: DocumentOut
    duplicate: bool = Field(description="True if this exact file was already indexed (nothing was re-processed)")
    timings_ms: dict[str, float]


class ChunkOut(BaseModel):
    index: int
    heading: str | None
    page: int | None
    text: str
    tokens_estimate: int


class HitOut(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    filename: str
    heading: str | None
    page: int | None
    chunk_index: int
    text: str
    score: float
    similarity: float | None
    ranks: dict[str, int]

    @classmethod
    def of(cls, h: SearchHit) -> HitOut:
        return cls(
            chunk_id=h.chunk_id,
            document_id=h.document_id,
            document_title=h.document_title,
            filename=h.filename,
            heading=h.heading,
            page=h.page,
            chunk_index=h.chunk_index,
            text=h.text,
            score=h.score,
            similarity=None if h.similarity is None else round(h.similarity, 4),
            ranks=h.ranks,
        )


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    document_ids: list[str] | None = None


class SearchOut(BaseModel):
    mode: str
    hits: list[HitOut]
    timings_ms: dict[str, float]


class TurnIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[TurnIn] = Field(default_factory=list, max_length=40)
    document_ids: list[str] | None = None


class HealthOut(BaseModel):
    status: Literal["ok"]
    embedding_model: str
    embedding_dimension: int
    reranker_model: str | None
    vector_store: str
    llm_model: str
    llm_configured: bool
    documents: int
    chunks: int
