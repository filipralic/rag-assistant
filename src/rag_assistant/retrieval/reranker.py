from __future__ import annotations

from typing import Protocol

from rag_assistant.models import SearchHit


class Reranker(Protocol):
    name: str

    def scores(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Second-stage reranking with a cross-encoder (default: jina-reranker-v1-turbo-en, 38M params).

    Bi-encoders (the embedding model) and BM25 score query and passage independently, which is
    what makes them fast enough to search everything. A cross-encoder reads the query and passage
    *together*, which is far more accurate but too slow to run over a whole corpus - so it reorders
    only the few dozen candidates that first-stage retrieval returned.
    """

    def __init__(self, model_name: str = "jinaai/jina-reranker-v1-turbo-en") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.name = model_name
        self._model = TextCrossEncoder(model_name)

    def scores(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, passages)]


def rerank(reranker: Reranker, query: str, hits: list[SearchHit]) -> list[SearchHit]:
    from dataclasses import replace

    if not hits:
        return hits
    passages = [
        f"{h.document_title} > {h.heading}\n{h.text}" if h.heading else f"{h.document_title}\n{h.text}" for h in hits
    ]
    scored = zip(reranker.scores(query, passages), hits, strict=True)
    ordered = sorted(scored, key=lambda pair: pair[0], reverse=True)
    return [replace(h, score=round(s, 4), ranks={**h.ranks, "rerank": i}) for i, (s, h) in enumerate(ordered, start=1)]
