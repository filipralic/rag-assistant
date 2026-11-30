"""PgVectorStore against a real PostgreSQL + pgvector (CI service container).

Run locally with:  TEST_DATABASE_URL=postgres://... uv run pytest tests/test_pgvector_store.py
"""

import os
from collections.abc import Iterator

import psycopg
import pytest

from rag_assistant.embeddings.hashing import HashingEmbedder
from rag_assistant.ingestion.chunker import ChunkerConfig
from rag_assistant.ingestion.pipeline import IngestionPipeline
from rag_assistant.retrieval.retriever import Retriever

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture
def store() -> Iterator["object"]:
    from rag_assistant.store.pgvector_store import PgVectorStore

    with psycopg.connect(URL, autocommit=True) as conn:  # type: ignore[arg-type]
        conn.execute("DROP TABLE IF EXISTS chunks, documents CASCADE")
    s = PgVectorStore(URL, dimension=256)  # type: ignore[arg-type]
    yield s
    s.close()


def test_hybrid_search_delete_and_dedup(store) -> None:  # type: ignore[no-untyped-def]
    embedder = HashingEmbedder()
    pipeline = IngestionPipeline(embedder, store, ChunkerConfig(100, 10))
    leave = pipeline.ingest(b"# HR\n## Parental leave\nNew parents receive 16 weeks of paid leave.", "hr.md")
    pipeline.ingest(b"# Robot\n## Errors\nError E-204 means the battery overheats.", "robot.md")
    assert pipeline.ingest(b"# HR\n## Parental leave\nNew parents receive 16 weeks of paid leave.", "x.md").duplicate
    assert store.stats() == {"documents": 2, "chunks": 2}

    retriever = Retriever(embedder, store, candidate_k=10, min_similarity=0.15)
    top = retriever.retrieve("how many weeks of parental leave for parents", 3).hits[0]
    assert "16 weeks" in top.text and top.ranks.keys() == {"vector", "keyword"}
    assert "E-204" in store.keyword_search("what does E-204 mean", 3)[0].text
    assert store.vector_search(embedder.embed_query("battery overheats"), 1, [leave.document.id])[0].filename == "hr.md"

    assert store.delete_document(leave.document.id)
    assert store.get_chunks(leave.document.id) == []  # cascaded


def test_refuses_to_mix_embedding_dimensions(store) -> None:  # type: ignore[no-untyped-def]
    from rag_assistant.store.pgvector_store import PgVectorStore

    with pytest.raises(RuntimeError, match="256-dim"):
        PgVectorStore(URL, dimension=384)  # type: ignore[arg-type]
