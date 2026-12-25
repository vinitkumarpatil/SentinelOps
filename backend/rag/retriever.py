"""Hybrid retriever combining Qdrant dense search, BM25, RRF, and Cross-Encoder reranking."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from backend.rag.config import get_rag_settings
from backend.rag.indexer import (
    EmbeddingProvider,
    SentenceTransformerEmbedder,
    load_bm25_index,
    tokenize_for_bm25,
)
from backend.rag.schemas import DocumentChunk, RankedCandidate, RetrievedChunk


class RerankerProvider(Protocol):
    """Protocol implemented by cross-encoder reranking backends."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return relevance scores aligned 1:1 with `documents`."""
        ...


class CrossEncoderReranker:
    """Local sentence-transformers Cross-Encoder reranker."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model_name = model_name
        self._model = CrossEncoder(model_name)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score `(query, document)` pairs with the cross-encoder model."""
        if not documents:
            return []
        pairs = [(query, doc) for doc in documents]
        scores = self._model.predict(pairs, show_progress_bar=False)
        return [float(val) for val in scores]


def _normalize_service_filter(service_name: str | None) -> str | None:
    """Normalize optional service filter tags consistently."""
    if service_name is None:
        return None
    normalized = service_name.strip().lower()
    return normalized or None


def _validate_query(query: str) -> str:
    """Validate and strip retrieval query strings."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Search query must not be empty or whitespace")
    return cleaned


def reciprocal_rank_fusion(
    dense_results: Sequence[RankedCandidate],
    bm25_results: Sequence[RankedCandidate],
    *,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Merge dense and sparse rankings using Reciprocal Rank Fusion (RRF)."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")

    chunks_by_id: dict[str, DocumentChunk] = {}
    rrf_scores: dict[str, float] = {}
    dense_ranks: dict[str, int] = {}
    bm25_ranks: dict[str, int] = {}

    for candidate in dense_results:
        cid = candidate.chunk.chunk_id
        chunks_by_id[cid] = candidate.chunk
        dense_ranks[cid] = candidate.rank
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + candidate.rank)

    for candidate in bm25_results:
        cid = candidate.chunk.chunk_id
        chunks_by_id[cid] = candidate.chunk
        bm25_ranks[cid] = candidate.rank
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + candidate.rank)

    fused = [
        RetrievedChunk(
            chunk_id=chunk.chunk_id,
            source_file=chunk.source_file,
            section_title=chunk.section_title,
            service_tags=chunk.service_tags,
            content=chunk.content,
            citation=chunk.citation,
            rrf_score=round(rrf_scores[cid], 8),
            rerank_score=0.0,
            dense_rank=dense_ranks.get(cid),
            bm25_rank=bm25_ranks.get(cid),
        )
        for cid, chunk in chunks_by_id.items()
    ]
    fused.sort(key=lambda item: (-item.rrf_score, item.chunk_id))
    return fused


class HybridRetriever:
    """Executes dense + BM25 search, RRF fusion, and Cross-Encoder reranking."""

    def __init__(
        self,
        *,
        qdrant_db_path: Path | str | None = None,
        collection_name: str | None = None,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        rrf_k: int | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        settings = get_rag_settings()
        self._qdrant_db_path = (
            Path(qdrant_db_path) if qdrant_db_path is not None else settings.qdrant_db_path
        )
        if not self._qdrant_db_path.is_dir():
            raise FileNotFoundError(f"Qdrant database directory not found: {self._qdrant_db_path}")

        self._collection_name = collection_name or settings.qdrant_collection_name
        self._rrf_k = rrf_k if rrf_k is not None else settings.rrf_k
        self._embedder: EmbeddingProvider = (
            embedder
            if embedder is not None
            else SentenceTransformerEmbedder(embedding_model or settings.embedding_model)
        )
        self._reranker: RerankerProvider = (
            reranker
            if reranker is not None
            else CrossEncoderReranker(reranker_model or settings.reranker_model)
        )

        bm25_payload = load_bm25_index(self._qdrant_db_path)
        self._chunks: list[DocumentChunk] = bm25_payload.chunks
        self._tokenized_corpus: list[list[str]] = bm25_payload.tokenized_corpus

        self._owns_client = client is None
        self._client = (
            client if client is not None else QdrantClient(path=str(self._qdrant_db_path))
        )

    def close(self) -> None:
        """Release the local Qdrant storage lock when owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> HybridRetriever:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def search_dense(
        self,
        query: str,
        *,
        top_n: int = 15,
        service_name: str | None = None,
    ) -> list[RankedCandidate]:
        """Run dense vector similarity search in Qdrant with optional service filter."""
        cleaned = _validate_query(query)
        if top_n < 1:
            raise ValueError("top_n must be at least 1")

        service_filter = _normalize_service_filter(service_name)
        query_filter: models.Filter | None = None
        if service_filter is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="service_tags",
                        match=models.MatchValue(value=service_filter),
                    )
                ]
            )

        query_vector = self._embedder.encode([cleaned])[0]
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_n,
            with_payload=True,
        )

        results: list[RankedCandidate] = []
        for rank, point in enumerate(response.points, start=1):
            if point.payload is None:
                continue
            chunk = DocumentChunk.model_validate(point.payload)
            results.append(
                RankedCandidate(
                    chunk=chunk,
                    rank=rank,
                    score=float(point.score),
                )
            )
        return results

    def search_bm25(
        self,
        query: str,
        *,
        top_n: int = 15,
        service_name: str | None = None,
    ) -> list[RankedCandidate]:
        """Run BM25Okapi lexical search with optional service metadata filtering."""
        cleaned = _validate_query(query)
        if top_n < 1:
            raise ValueError("top_n must be at least 1")

        query_tokens = tokenize_for_bm25(cleaned)
        if not query_tokens:
            return []

        service_filter = _normalize_service_filter(service_name)
        candidate_indices = [
            idx
            for idx, chunk in enumerate(self._chunks)
            if service_filter is None or service_filter in chunk.service_tags
        ]
        if not candidate_indices:
            return []

        filtered_corpus = [self._tokenized_corpus[idx] for idx in candidate_indices]
        bm25 = BM25Okapi(filtered_corpus)
        raw_scores = [float(score) for score in bm25.get_scores(query_tokens)]

        # Exclude zero-overlap documents so lexical-only matches stay meaningful.
        scored_pairs = [
            (candidate_indices[pos], score) for pos, score in enumerate(raw_scores) if score > 0.0
        ]
        scored_pairs.sort(key=lambda item: (-item[1], self._chunks[item[0]].chunk_id))

        return [
            RankedCandidate(
                chunk=self._chunks[chunk_idx],
                rank=rank,
                score=score,
            )
            for rank, (chunk_idx, score) in enumerate(scored_pairs[:top_n], start=1)
        ]

    def search_hybrid_rrf(
        self,
        query: str,
        *,
        top_n: int = 15,
        service_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Fuse top-`top_n` dense and BM25 candidates via Reciprocal Rank Fusion."""
        cleaned = _validate_query(query)
        dense = self.search_dense(cleaned, top_n=top_n, service_name=service_name)
        bm25 = self.search_bm25(cleaned, top_n=top_n, service_name=service_name)
        return reciprocal_rank_fusion(dense, bm25, rrf_k=self._rrf_k)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        top_n: int = 15,
        service_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Execute dense + BM25 → RRF → Cross-Encoder reranking and return top-`k` chunks."""
        cleaned = _validate_query(query)
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if top_n < 1:
            raise ValueError("top_n must be at least 1")

        fused = self.search_hybrid_rrf(cleaned, top_n=top_n, service_name=service_name)
        if not fused:
            return []

        rerank_scores = self._reranker.score(
            cleaned,
            [item.content for item in fused],
        )
        if len(rerank_scores) != len(fused):
            raise ValueError("Reranker returned mismatched number of scores")

        reranked = [
            item.model_copy(update={"rerank_score": round(float(score), 6)})
            for item, score in zip(fused, rerank_scores, strict=True)
        ]
        reranked.sort(key=lambda item: (-item.rerank_score, -item.rrf_score, item.chunk_id))
        return reranked[:top_k]
