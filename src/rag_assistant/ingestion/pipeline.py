from __future__ import annotations

import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from rag_assistant.embeddings.base import Embedder
from rag_assistant.ingestion.chunker import ChunkerConfig, chunk_sections
from rag_assistant.ingestion.loaders import content_type_for, parse_document
from rag_assistant.models import DocumentInfo
from rag_assistant.store.base import VectorStore

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    document: DocumentInfo
    duplicate: bool
    timings_ms: dict[str, float]


class IngestionPipeline:
    """parse -> clean -> chunk -> embed -> store. Idempotent by content hash."""

    def __init__(self, embedder: Embedder, store: VectorStore, chunker: ChunkerConfig) -> None:
        self._embedder = embedder
        self._store = store
        self._chunker = chunker

    def ingest(self, data: bytes, filename: str) -> IngestResult:
        started = time.perf_counter()
        content_type = content_type_for(filename)
        sha256 = hashlib.sha256(data).hexdigest()
        if existing := self._store.find_by_sha256(sha256):
            return IngestResult(existing, duplicate=True, timings_ms={})

        parsed = parse_document(data, filename)
        t_parse = time.perf_counter()

        document_id = str(uuid.uuid4())
        chunks = [replace(c, id=str(uuid.uuid4())) for c in chunk_sections(document_id, parsed.sections, self._chunker)]
        t_chunk = time.perf_counter()

        embeddings = self._embedder.embed_documents([c.embedding_text(parsed.title) for c in chunks])
        t_embed = time.perf_counter()

        info = DocumentInfo(
            id=document_id,
            filename=filename,
            title=parsed.title,
            content_type=content_type,
            sha256=sha256,
            num_chunks=len(chunks),
            created_at=datetime.now(UTC),
        )
        self._store.add_document(info, chunks, embeddings)
        t_store = time.perf_counter()

        timings = {
            "parse": round((t_parse - started) * 1000, 1),
            "chunk": round((t_chunk - t_parse) * 1000, 1),
            "embed": round((t_embed - t_chunk) * 1000, 1),
            "store": round((t_store - t_embed) * 1000, 1),
        }
        log.info("ingested %s: %d chunks %s", filename, len(chunks), timings)
        return IngestResult(info, duplicate=False, timings_ms=timings)
