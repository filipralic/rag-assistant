from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float32]


class Embedder(Protocol):
    """Maps text to L2-normalized vectors, so cosine similarity == dot product."""

    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> Vector:
        """Shape (n, dimension)."""
        ...

    def embed_query(self, text: str) -> Vector:
        """Shape (dimension,). Asymmetric models embed queries differently from passages."""
        ...


def normalize(matrix: Vector) -> Vector:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)
