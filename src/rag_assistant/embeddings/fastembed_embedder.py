from __future__ import annotations

import numpy as np
from fastembed import TextEmbedding

from rag_assistant.embeddings.base import Vector, normalize


class FastEmbedEmbedder:
    """Local ONNX embeddings (default: BAAI/bge-small-en-v1.5, 384 dims).

    Runs on CPU with no API key or per-token cost, so ingestion of large corpora is free and the
    retrieval eval runs in CI. bge is an asymmetric model: `query_embed` adds the instruction
    prefix the model was trained with for queries, `passage_embed` doesn't.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32) -> None:
        self.name = model_name
        self._model = TextEmbedding(model_name)
        self._batch_size = batch_size
        self.dimension = int(self.embed_query("dimension probe").shape[0])

    def embed_documents(self, texts: list[str]) -> Vector:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = np.array(list(self._model.passage_embed(texts, batch_size=self._batch_size)), dtype=np.float32)
        return normalize(vectors)

    def embed_query(self, text: str) -> Vector:
        return normalize(np.array(next(iter(self._model.query_embed(text))), dtype=np.float32))
