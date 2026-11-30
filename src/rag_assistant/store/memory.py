from __future__ import annotations

import math
import re
import threading
from collections import Counter

import numpy as np

from rag_assistant.embeddings.base import Vector
from rag_assistant.models import Chunk, DocumentInfo, SearchHit

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "so",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords, light plural stemming - roughly what Postgres' english config does."""
    out = []
    for token in _TOKEN.findall(text.lower()):
        if token in _STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        out.append(token)
    return out


class InMemoryStore:
    """Brute-force cosine search + BM25, held in process memory.

    Exact (not approximate) nearest neighbours: fine up to ~100k chunks and ideal for tests.
    Production uses PgVectorStore with an HNSW index.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._lock = threading.RLock()
        self._docs: dict[str, DocumentInfo] = {}
        self._chunks: list[Chunk] = []
        self._vectors: list[Vector] = []
        self._tokens: list[Counter[str]] = []
        self._k1, self._b = k1, b

    def add_document(self, info: DocumentInfo, chunks: list[Chunk], embeddings: Vector) -> None:
        with self._lock:
            self._docs[info.id] = info
            for chunk, vector in zip(chunks, embeddings, strict=True):
                self._chunks.append(chunk)
                self._vectors.append(vector)
                self._tokens.append(Counter(tokenize(f"{chunk.heading or ''} {chunk.text}")))

    def find_by_sha256(self, sha256: str) -> DocumentInfo | None:
        return next((d for d in self._docs.values() if d.sha256 == sha256), None)

    def get_document(self, document_id: str) -> DocumentInfo | None:
        return self._docs.get(document_id)

    def list_documents(self) -> list[DocumentInfo]:
        return sorted(self._docs.values(), key=lambda d: d.created_at, reverse=True)

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            if self._docs.pop(document_id, None) is None:
                return False
            keep = [i for i, c in enumerate(self._chunks) if c.document_id != document_id]
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = [self._vectors[i] for i in keep]
            self._tokens = [self._tokens[i] for i in keep]
            return True

    def get_chunks(self, document_id: str) -> list[Chunk]:
        return [c for c in self._chunks if c.document_id == document_id]

    def _hit(self, i: int, score: float, similarity: float | None = None) -> SearchHit:
        c = self._chunks[i]
        doc = self._docs[c.document_id]
        return SearchHit(
            chunk_id=c.id,
            document_id=c.document_id,
            document_title=doc.title,
            filename=doc.filename,
            text=c.text,
            heading=c.heading,
            page=c.page,
            chunk_index=c.index,
            score=score,
            similarity=similarity,
        )

    def _allowed(self, document_ids: list[str] | None) -> list[int]:
        if document_ids is None:
            return list(range(len(self._chunks)))
        wanted = set(document_ids)
        return [i for i, c in enumerate(self._chunks) if c.document_id in wanted]

    def vector_search(self, query: Vector, k: int, document_ids: list[str] | None = None) -> list[SearchHit]:
        with self._lock:
            idx = self._allowed(document_ids)
            if not idx:
                return []
            sims = np.stack([self._vectors[i] for i in idx]) @ query
            order = np.argsort(-sims)[:k]
            return [self._hit(idx[j], float(sims[j]), float(sims[j])) for j in order]

    def keyword_search(self, query: str, k: int, document_ids: list[str] | None = None) -> list[SearchHit]:
        terms = set(tokenize(query))
        with self._lock:
            idx = self._allowed(document_ids)
            if not terms or not idx:
                return []
            n = len(self._tokens)
            avgdl = sum(sum(t.values()) for t in self._tokens) / n
            df = {t: sum(1 for doc in self._tokens if t in doc) for t in terms}
            scored = []
            for i in idx:
                tf = self._tokens[i]
                dl = sum(tf.values())
                score = 0.0
                for t in terms:
                    if tf[t]:
                        idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                        score += (
                            idf * tf[t] * (self._k1 + 1) / (tf[t] + self._k1 * (1 - self._b + self._b * dl / avgdl))
                        )
                if score > 0:
                    scored.append((score, i))
            scored.sort(reverse=True)
            return [self._hit(i, s) for s, i in scored[:k]]

    def stats(self) -> dict[str, int]:
        return {"documents": len(self._docs), "chunks": len(self._chunks)}

    def close(self) -> None:
        pass
