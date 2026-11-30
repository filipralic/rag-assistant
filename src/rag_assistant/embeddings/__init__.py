from rag_assistant.config import Settings
from rag_assistant.embeddings.base import Embedder

__all__ = ["Embedder", "create_embedder"]


def create_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hashing":
        from rag_assistant.embeddings.hashing import HashingEmbedder

        return HashingEmbedder()
    from rag_assistant.embeddings.fastembed_embedder import FastEmbedEmbedder

    return FastEmbedEmbedder(settings.embedding_model)
