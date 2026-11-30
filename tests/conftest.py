from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from rag_assistant.api.app import create_app
from rag_assistant.config import Settings
from rag_assistant.embeddings.hashing import HashingEmbedder
from rag_assistant.store.memory import InMemoryStore
from tests.fakes import FakeAnthropic


@pytest.fixture
def settings() -> Settings:
    # Offline, deterministic configuration: hashing embeddings, no reranker model download.
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        embedding_provider="hashing",
        reranker_model="none",
        min_similarity=0.15,
        anthropic_api_key=None,
        database_url=None,
    )


@pytest.fixture
def llm() -> FakeAnthropic:
    return FakeAnthropic()


@pytest.fixture
def client(settings: Settings, llm: FakeAnthropic) -> Iterator[TestClient]:
    app = create_app(settings, embedder=HashingEmbedder(), store=InMemoryStore(), llm_client=llm)  # type: ignore[arg-type]
    with TestClient(app) as c:
        yield c
