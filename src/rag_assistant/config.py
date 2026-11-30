from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables (or a .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM (Claude) ---
    anthropic_api_key: str | None = None
    llm_model: str = "claude-opus-5-5"
    # Grounded Q&A over short retrieved context is not reasoning-heavy: low effort keeps answers fast
    # and cheap. Raise to "medium"/"high" for analytical questions across many sources.
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_max_tokens: int = 4096

    # --- Embeddings ---
    embedding_provider: Literal["fastembed", "hashing"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # --- Reranking (second stage). "none" disables it. ---
    reranker_model: str = "jinaai/jina-reranker-v1-turbo-en"
    rerank_k: int = Field(default=20, ge=2, le=100)

    # --- Vector store ---
    # postgres://... -> pgvector (production). Unset -> in-memory store (dev, tests).
    database_url: str | None = None

    # --- Chunking ---
    chunk_size_tokens: int = Field(default=220, ge=50, le=2000)
    chunk_overlap_tokens: int = Field(default=40, ge=0, le=500)

    # --- Retrieval ---
    top_k: int = Field(default=6, ge=1, le=20)
    candidate_k: int = Field(default=24, ge=1, le=200)
    # Below this cosine similarity (and with no keyword hit) a chunk is considered irrelevant.
    # Tuned for bge-small; see eval/ for how retrieval quality is measured.
    min_similarity: float = 0.55

    max_upload_mb: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
