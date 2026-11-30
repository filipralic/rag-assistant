from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Literal

from rag_assistant.embeddings.base import Embedder
from rag_assistant.models import SearchHit
from rag_assistant.retrieval.reranker import Reranker, rerank
from rag_assistant.store.base import VectorStore

SearchMode = Literal["hybrid", "vector", "keyword"]
RRF_K = 60
KEYWORD_KEEP_RANK = 3


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[SearchHit]
    mode: SearchMode
    timings_ms: dict[str, float]


def reciprocal_rank_fusion(rankings: dict[str, list[SearchHit]], k: int = RRF_K) -> list[SearchHit]:
    """Fuse ranked lists by score = sum(1 / (k + rank)).

    Uses ranks only, so it needs no calibration between incomparable scores (cosine similarity
    vs BM25). k=60 is the constant from Cormack et al. (2009); it damps the influence of top ranks.
    """
    fused: dict[str, SearchHit] = {}
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, hits in rankings.items():
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(hit.chunk_id, {})[name] = rank
            existing = fused.get(hit.chunk_id)
            # Keep the similarity from the vector retriever when we have it.
            if existing is None or (existing.similarity is None and hit.similarity is not None):
                fused[hit.chunk_id] = hit
    ordered = sorted(fused, key=lambda cid: scores[cid], reverse=True)
    return [replace(fused[cid], score=round(scores[cid], 6), ranks=ranks[cid]) for cid in ordered]


class Retriever:
    """Two-stage retrieval.

    Stage 1 (recall): semantic (vector) + lexical (keyword) candidates, fused with RRF, then a
    relevance gate so the LLM is never asked to answer from irrelevant context.
    Stage 2 (precision, optional): a cross-encoder reranks the surviving candidates.
    """

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        candidate_k: int,
        min_similarity: float,
        reranker: Reranker | None = None,
        rerank_k: int = 20,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._candidate_k = candidate_k
        self._min_similarity = min_similarity
        self._reranker = reranker
        self._rerank_k = rerank_k

    @property
    def reranker_name(self) -> str | None:
        return self._reranker.name if self._reranker else None

    def retrieve(
        self,
        query: str,
        top_k: int,
        mode: SearchMode = "hybrid",
        document_ids: list[str] | None = None,
        use_reranker: bool = True,
    ) -> RetrievalResult:
        timings: dict[str, float] = {}
        rankings: dict[str, list[SearchHit]] = {}

        if mode in ("hybrid", "vector"):
            t = time.perf_counter()
            vector = self._embedder.embed_query(query)
            timings["embed_query"] = _ms(t)
            t = time.perf_counter()
            rankings["vector"] = self._store.vector_search(vector, self._candidate_k, document_ids)
            timings["vector_search"] = _ms(t)

        if mode in ("hybrid", "keyword"):
            t = time.perf_counter()
            rankings["keyword"] = self._store.keyword_search(query, self._candidate_k, document_ids)
            timings["keyword_search"] = _ms(t)

        fused = reciprocal_rank_fusion(rankings) if len(rankings) > 1 else _single(rankings)

        # Relevance gate: keep a chunk if it is semantically close, OR one of the very best keyword
        # matches (an exact hit on a product code is relevant even when its embedding isn't close).
        # Weak keyword-only matches on common words ("policy") are dropped, so an off-topic question
        # yields no context and the LLM is never asked to answer from noise.
        relevant = [
            h
            for h in fused
            if mode == "keyword"
            or (h.similarity is not None and h.similarity >= self._min_similarity)
            or h.ranks.get("keyword", 99) <= KEYWORD_KEEP_RANK
        ]
        if use_reranker and self._reranker and len(relevant) > 1:
            t = time.perf_counter()
            relevant = rerank(self._reranker, query, relevant[: self._rerank_k])
            timings["rerank"] = _ms(t)
        return RetrievalResult(hits=relevant[:top_k], mode=mode, timings_ms=timings)


def _single(rankings: dict[str, list[SearchHit]]) -> list[SearchHit]:
    ((name, hits),) = rankings.items()
    return [replace(h, ranks={name: i}) for i, h in enumerate(hits, start=1)]


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
