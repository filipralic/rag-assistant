from __future__ import annotations

from typing import Any

from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from rag_assistant.embeddings.base import Vector
from rag_assistant.models import Chunk, DocumentInfo, SearchHit

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           uuid PRIMARY KEY,
    filename     text NOT NULL,
    title        text NOT NULL,
    content_type text NOT NULL,
    sha256       text NOT NULL UNIQUE,      -- re-uploading the same file is a no-op
    num_chunks   int  NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    idx         int  NOT NULL,
    text        text NOT NULL,
    heading     text,
    page        int,
    embedding   vector({dim}) NOT NULL,
    -- Full-text index for the keyword half of hybrid search; headings are searchable too.
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(heading, '') || ' ' || text)) STORED,
    UNIQUE (document_id, idx)
);

-- Approximate nearest-neighbour index (HNSW) for cosine distance.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);
"""

_HIT_COLUMNS = """
    c.id::text AS chunk_id, c.document_id::text AS document_id, d.title AS document_title,
    d.filename, c.text, c.heading, c.page, c.idx AS chunk_index
"""


class PgVectorStore:
    """PostgreSQL + pgvector: vectors, metadata and full-text search in one transactional database."""

    def __init__(self, database_url: str, dimension: int, pool_size: int = 5) -> None:
        self.dimension = dimension
        # The extension must exist before connections register the `vector` type.
        with Connection.connect(database_url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._pool = ConnectionPool(database_url, min_size=1, max_size=pool_size, configure=register_vector, open=True)
        with self._pool.connection() as conn:
            conn.execute(_SCHEMA.replace("{dim}", str(dimension)))
            row = conn.execute(
                """SELECT atttypmod FROM pg_attribute
                    WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"""
            ).fetchone()
            if row and row[0] != dimension:
                raise RuntimeError(
                    f"Database holds {row[0]}-dim embeddings but the embedder produces {dimension}. "
                    "Re-index (drop the chunks table) after changing embedding models."
                )

    def add_document(self, info: DocumentInfo, chunks: list[Chunk], embeddings: Vector) -> None:
        # One transaction: a document is never visible half-indexed.
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """INSERT INTO documents (id, filename, title, content_type, sha256, num_chunks, created_at)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (info.id, info.filename, info.title, info.content_type, info.sha256, info.num_chunks, info.created_at),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks (id, document_id, idx, text, heading, page, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    [
                        (c.id, c.document_id, c.index, c.text, c.heading, c.page, v)
                        for c, v in zip(chunks, embeddings, strict=True)
                    ],
                )

    def _doc(self, row: dict[str, Any]) -> DocumentInfo:
        return DocumentInfo(
            id=str(row["id"]),
            filename=row["filename"],
            title=row["title"],
            content_type=row["content_type"],
            sha256=row["sha256"],
            num_chunks=row["num_chunks"],
            created_at=row["created_at"],
        )

    def _one_doc(self, where: str, value: str) -> DocumentInfo | None:
        with self._pool.connection() as conn:
            row = (
                conn.cursor(row_factory=dict_row)
                .execute(f"SELECT * FROM documents WHERE {where} = %s", (value,))
                .fetchone()
            )
        return self._doc(row) if row else None

    def find_by_sha256(self, sha256: str) -> DocumentInfo | None:
        return self._one_doc("sha256", sha256)

    def get_document(self, document_id: str) -> DocumentInfo | None:
        return self._one_doc("id::text", document_id)

    def list_documents(self) -> list[DocumentInfo]:
        with self._pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row).execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            )
        return [self._doc(r) for r in rows]

    def delete_document(self, document_id: str) -> bool:
        with self._pool.connection() as conn:
            return conn.execute("DELETE FROM documents WHERE id::text = %s", (document_id,)).rowcount > 0

    def get_chunks(self, document_id: str) -> list[Chunk]:
        with self._pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    """SELECT id::text, document_id::text, idx, text, heading, page
                         FROM chunks WHERE document_id::text = %s ORDER BY idx""",
                    (document_id,),
                )
                .fetchall()
            )
        return [Chunk(r["document_id"], r["idx"], r["text"], r["heading"], r["page"], id=r["id"]) for r in rows]

    @staticmethod
    def _filter(document_ids: list[str] | None) -> tuple[str, list[Any]]:
        return ("AND c.document_id::text = ANY(%s)", [document_ids]) if document_ids is not None else ("", [])

    def _hits(self, rows: list[dict[str, Any]], similarity: bool) -> list[SearchHit]:
        return [
            SearchHit(
                chunk_id=r["chunk_id"],
                document_id=r["document_id"],
                document_title=r["document_title"],
                filename=r["filename"],
                text=r["text"],
                heading=r["heading"],
                page=r["page"],
                chunk_index=r["chunk_index"],
                score=float(r["score"]),
                similarity=float(r["score"]) if similarity else None,
            )
            for r in rows
        ]

    def vector_search(self, query: Vector, k: int, document_ids: list[str] | None = None) -> list[SearchHit]:
        clause, params = self._filter(document_ids)
        with self._pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"""SELECT {_HIT_COLUMNS}, 1 - (c.embedding <=> %s) AS score
                      FROM chunks c JOIN documents d ON d.id = c.document_id
                     WHERE true {clause}
                     ORDER BY c.embedding <=> %s
                     LIMIT %s""",
                    [query, *params, query, k],
                )
                .fetchall()
            )
        return self._hits(rows, similarity=True)

    def keyword_search(self, query: str, k: int, document_ids: list[str] | None = None) -> list[SearchHit]:
        clause, params = self._filter(document_ids)
        # OR the query's lexemes together: natural-language questions rarely contain every term
        # of the answer, so websearch/plainto (AND semantics) would return almost nothing.
        with self._pool.connection() as conn:
            rows = (
                conn.cursor(row_factory=dict_row)
                .execute(
                    f"""WITH q AS (
                        SELECT to_tsquery('english', string_agg(lexeme, ' | ')) AS query
                          FROM unnest(to_tsvector('english', %s))
                    )
                    SELECT {_HIT_COLUMNS}, ts_rank_cd(c.tsv, q.query) AS score
                      FROM chunks c JOIN documents d ON d.id = c.document_id, q
                     WHERE q.query IS NOT NULL AND c.tsv @@ q.query {clause}
                     ORDER BY score DESC
                     LIMIT %s""",
                    [query, *params, k],
                )
                .fetchall()
            )
        return self._hits(rows, similarity=False)

    def stats(self) -> dict[str, int]:
        with self._pool.connection() as conn:
            docs, chunks = conn.execute(
                "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)"
            ).fetchone()  # type: ignore[misc]
        return {"documents": int(docs), "chunks": int(chunks)}

    def close(self) -> None:
        self._pool.close()
