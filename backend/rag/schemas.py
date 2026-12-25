"""Pydantic v2 schemas for runbook chunks, hybrid indices, and retrieval results."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class DocumentChunk(BaseModel):
    """Structure-aware Markdown chunk with preserved header and service metadata."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    section_anchor: str = Field(min_length=1)
    service_tags: list[str] = Field(default_factory=list)
    content: str = Field(min_length=1)
    header_level: int = Field(ge=0, le=6)
    token_count: int = Field(ge=1)

    @property
    def citation(self) -> str:
        """Exact citation string in `filename#section` format."""
        return f"{self.source_file}#{self.section_anchor}"


class BM25IndexPayload(BaseModel):
    """Serializable BM25 corpus and chunk store persisted as JSON."""

    model_config = ConfigDict(frozen=True)

    version: str = "1.0.0"
    chunks: list[DocumentChunk]
    tokenized_corpus: list[list[str]]


class RankedCandidate(BaseModel):
    """Intermediate ranked search result from a single retriever (dense or BM25)."""

    model_config = ConfigDict(frozen=True)

    chunk: DocumentChunk
    rank: int = Field(ge=1)
    score: float


class RetrievedChunk(BaseModel):
    """Final hybrid-retrieved and cross-encoder-reranked chunk with citation."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    service_tags: list[str] = Field(default_factory=list)
    content: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    rrf_score: float = Field(ge=0.0)
    rerank_score: float
    dense_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)


class IndexSummary(BaseModel):
    """Audit summary returned after building the hybrid Qdrant + BM25 index."""

    model_config = ConfigDict(frozen=True)

    runbooks_dir: Path
    qdrant_db_path: Path
    collection_name: str
    documents_indexed: int = Field(ge=0)
    chunks_indexed: int = Field(ge=0)
    embedding_model: str
    embedding_dim: int = Field(ge=1)
