"""Environment-backed configuration for the SentinelOps Hybrid RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RAGSettings(BaseSettings):
    """Settings for runbook chunking, hybrid indexing, and reranked retrieval."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    runbooks_dir: Path = Field(default=Path("data/runbooks"))
    qdrant_db_path: Path = Field(default=Path("data/qdrant_db"))
    qdrant_collection_name: str = Field(default="sentinelops_runbooks", min_length=1)
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        min_length=1,
    )
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        min_length=1,
    )
    rrf_k: int = Field(default=60, ge=1)
    retrieval_top_n: int = Field(default=15, ge=1)
    max_chunk_chars: int = Field(default=1800, ge=200)


def get_rag_settings() -> RAGSettings:
    """Load RAG settings from environment variables / `.env`."""
    return RAGSettings()
