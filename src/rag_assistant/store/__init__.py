from rag_assistant.config import Settings
from rag_assistant.store.base import VectorStore

__all__ = ["VectorStore", "create_store"]


def create_store(settings: Settings, dimension: int) -> VectorStore:
    if settings.database_url:
        from rag_assistant.store.pgvector_store import PgVectorStore

        return PgVectorStore(settings.database_url, dimension)
    from rag_assistant.store.memory import InMemoryStore

    return InMemoryStore()
