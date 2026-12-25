"""Unit and integration tests for Stage 2 SentinelOps Hybrid RAG engine."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from backend.rag.chunker import chunk_markdown_text, chunk_runbooks_dir, slugify_section
from backend.rag.config import RAGSettings
from backend.rag.indexer import (
    HybridIndexer,
    load_bm25_index,
    tokenize_for_bm25,
)
from backend.rag.retriever import HybridRetriever, reciprocal_rank_fusion
from backend.rag.schemas import DocumentChunk, RankedCandidate, RetrievedChunk

RUNBOOKS_DIR = Path("data/runbooks")
QDRANT_DB_PATH = Path("data/qdrant_db")

EXPECTED_RUNBOOKS: tuple[str, ...] = (
    "runbook_db_conn_pool_exhaustion.md",
    "runbook_memory_leak.md",
    "runbook_upstream_gateway_502_spike.md",
    "runbook_cache_stampede.md",
    "postmortem_tls_cert_expiry.md",
    "runbook_kafka_consumer_lag.md",
    "postmortem_dns_timeout.md",
    "runbook_redis_oom.md",
)


class _DeterministicFakeEmbedder:
    """Fast deterministic embedder returning orthogonal-ish vectors for unit tests."""

    @property
    def model_name(self) -> str:
        return "fake-deterministic-embedder"

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "pool" in lower else 0.1,
                    1.0 if "memory" in lower or "heap" in lower else 0.1,
                    1.0 if "dns" in lower or "resolv" in lower else 0.1,
                    1.0 if "kafka" in lower else 0.1,
                ]
            )
        return vectors


class _KeywordFakeReranker:
    """Deterministic reranker scoring exact term overlap for unit tests."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        q_tokens = set(tokenize_for_bm25(query))
        return [float(len(q_tokens & set(tokenize_for_bm25(doc)))) for doc in documents]


@pytest.fixture(scope="module")
def indexed_retriever() -> Iterator[HybridRetriever]:
    """Load the real runbook hybrid retriever once per test module."""
    if not (QDRANT_DB_PATH / "bm25_index.json").is_file():
        with HybridIndexer(qdrant_db_path=QDRANT_DB_PATH) as indexer:
            indexer.index_runbooks(RUNBOOKS_DIR)
    retriever = HybridRetriever(qdrant_db_path=QDRANT_DB_PATH)
    yield retriever
    retriever.close()


def test_rag_settings_reads_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RAGSettings honors environment variable overrides."""
    monkeypatch.setenv("QDRANT_DB_PATH", "tmp/custom_qdrant")
    monkeypatch.setenv("QDRANT_COLLECTION_NAME", "custom_collection")
    monkeypatch.setenv("RRF_K", "40")
    monkeypatch.setenv("RETRIEVAL_TOP_N", "20")
    settings = RAGSettings(_env_file=None)
    assert settings.qdrant_db_path == Path("tmp/custom_qdrant")
    assert settings.qdrant_collection_name == "custom_collection"
    assert settings.rrf_k == 40
    assert settings.retrieval_top_n == 20


def test_runbook_corpus_contains_eight_markdown_documents() -> None:
    """Verify all 4 fault runbooks and 4 distractor docs exist in data/runbooks."""
    present = {path.name for path in RUNBOOKS_DIR.glob("*.md")}
    assert set(EXPECTED_RUNBOOKS).issubset(present)
    assert len(present) == 8


def test_chunker_headers_code_fences_metadata_and_oversized_split(tmp_path: Path) -> None:
    """Verify header splitting ignores fenced code comments and preserves citations."""
    sample = """---
title: Sample Incident Runbook
services:
  - Inventory-DB
  - Checkout-API
---

# Sample Incident Runbook

## Diagnostics

Run this check:

```bash
# This comment must NOT become a new header chunk
psql -c "SELECT 1;"
```

Check `POOL_TIMEOUT` counts immediately.

## Mitigation

Paragraph one describing mitigation steps in sufficient detail for testing splits.

Paragraph two describing rollback safety notes and verification commands in detail.
"""
    chunks = chunk_markdown_text(sample, source_file="sample.md", max_chunk_chars=220)
    assert chunks
    assert all(c.source_file == "sample.md" for c in chunks)
    assert all(c.service_tags == ["inventory-db", "checkout-api"] for c in chunks)
    # Code comment line must remain inside the Diagnostics chunk, never as its own section.
    assert not any("comment must NOT" in c.section_title for c in chunks)
    diag_chunks = [c for c in chunks if c.section_title == "Diagnostics"]
    assert len(diag_chunks) == 1
    assert diag_chunks[0].citation == "sample.md#diagnostics"
    assert "# This comment must NOT" in diag_chunks[0].content
    # Unique deterministic chunk IDs even when oversized sections split into parts.
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))

    # Empty markdown & error paths.
    assert chunk_markdown_text("   \n\n  ", source_file="empty.md") == []
    assert slugify_section("Post-Incident & Verification!") == "post-incident-verification"
    with pytest.raises(ValueError, match="max_chunk_chars"):
        chunk_markdown_text(sample, source_file="sample.md", max_chunk_chars=50)
    with pytest.raises(FileNotFoundError):
        chunk_runbooks_dir(tmp_path / "missing_dir")


def test_bm25_tokenizer_preserves_exact_error_codes() -> None:
    """Verify exact SRE codes stay intact alongside component sub-tokens."""
    tokens = tokenize_for_bm25("Error POOL_TIMEOUT on catalog:sku: with ERR_TLS_CERT_EXPIRED")
    assert "pool_timeout" in tokens
    assert "pool" in tokens
    assert "timeout" in tokens
    assert "catalog:sku" in tokens
    assert "err_tls_cert_expired" in tokens


def test_reciprocal_rank_fusion_math_and_validation() -> None:
    """Verify exact RRF score computation and deterministic sorting."""
    chunk_a = DocumentChunk(
        chunk_id="a::sec::0",
        source_file="a.md",
        section_title="Sec A",
        section_anchor="sec-a",
        service_tags=["checkout-api"],
        content="alpha content",
        header_level=2,
        token_count=2,
    )
    chunk_b = DocumentChunk(
        chunk_id="b::sec::0",
        source_file="b.md",
        section_title="Sec B",
        section_anchor="sec-b",
        service_tags=["payment-worker"],
        content="beta content",
        header_level=2,
        token_count=2,
    )
    dense = [
        RankedCandidate(chunk=chunk_a, rank=1, score=0.9),
        RankedCandidate(chunk=chunk_b, rank=2, score=0.7),
    ]
    bm25 = [
        RankedCandidate(chunk=chunk_b, rank=1, score=5.2),
        RankedCandidate(chunk=chunk_a, rank=3, score=1.8),
    ]
    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60)
    assert [item.chunk_id for item in fused] == ["b::sec::0", "a::sec::0"]
    assert fused[0].rrf_score == pytest.approx(1 / 62 + 1 / 61, abs=1e-7)
    assert fused[1].rrf_score == pytest.approx(1 / 61 + 1 / 63, abs=1e-7)
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 1

    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion(dense, bm25, rrf_k=0)


def test_indexer_and_retriever_filtering_and_error_paths(tmp_path: Path) -> None:
    """Verify local Qdrant + BM25 indexing, service filtering, and error handling."""
    docs_dir = tmp_path / "runbooks"
    docs_dir.mkdir()
    (docs_dir / "db.md").write_text(
        "---\ntitle: DB Runbook\nservices: [inventory-db]\n---\n\n## Pool\nPOOL_TIMEOUT hit\n",
        encoding="utf-8",
    )
    (docs_dir / "dns.md").write_text(
        "---\ntitle: DNS Postmortem\nservices: [checkout-api]\n---\n\n"
        "## CoreDNS\nEAI_AGAIN spike\n",
        encoding="utf-8",
    )

    db_dir = tmp_path / "qdrant"
    embedder = _DeterministicFakeEmbedder()
    reranker = _KeywordFakeReranker()

    with HybridIndexer(
        qdrant_db_path=db_dir,
        collection_name="unit_test_col",
        embedder=embedder,
    ) as indexer:
        summary = indexer.index_runbooks(docs_dir)
        assert summary.documents_indexed == 2
        assert summary.chunks_indexed == 2
        with pytest.raises(ValueError, match="empty chunk"):
            indexer.index_chunks([], runbooks_dir=docs_dir, documents_indexed=0)

    assert load_bm25_index(db_dir).chunks

    with HybridRetriever(
        qdrant_db_path=db_dir,
        collection_name="unit_test_col",
        embedder=embedder,
        reranker=reranker,
    ) as retriever:
        filtered = retriever.retrieve(
            "POOL_TIMEOUT EAI_AGAIN",
            top_k=5,
            service_name="inventory-db",
        )
        assert len(filtered) == 1
        assert filtered[0].source_file == "db.md"
        assert filtered[0].citation == "db.md#pool"

        # Unknown service returns empty results cleanly.
        assert retriever.retrieve("POOL_TIMEOUT", service_name="unknown-svc") == []

        with pytest.raises(ValueError, match="empty"):
            retriever.retrieve("   ")
        with pytest.raises(ValueError, match="top_k"):
            retriever.retrieve("POOL_TIMEOUT", top_k=0)

    with pytest.raises(FileNotFoundError):
        HybridRetriever(
            qdrant_db_path=tmp_path / "missing_qdrant",
            embedder=embedder,
            reranker=reranker,
        )
    with pytest.raises(FileNotFoundError):
        load_bm25_index(tmp_path / "missing_qdrant")


def _reciprocal_rank(results: Sequence[str], target_file: str) -> float:
    """Compute reciprocal rank of the first result matching `target_file`."""
    for idx, source_file in enumerate(results, start=1):
        if source_file == target_file:
            return 1.0 / idx
    return 0.0


def test_exact_error_code_queries_bm25_rrf_beats_or_matches_dense(
    indexed_retriever: HybridRetriever,
) -> None:
    """Verify exact error codes achieve higher MRR with BM25+RRF than dense-only."""
    cases: tuple[tuple[str, str], ...] = (
        ("POOL_TIMEOUT", "runbook_db_conn_pool_exhaustion.md"),
        ("PG_53300", "runbook_db_conn_pool_exhaustion.md"),
        ("OOM_KILLED_137", "runbook_memory_leak.md"),
        ("ECONNRESET_UPSTREAM", "runbook_upstream_gateway_502_spike.md"),
        ("SINGLEFLIGHT_SATURATED", "runbook_cache_stampede.md"),
        ("ACME_HTTP01_FAILED", "postmortem_tls_cert_expiry.md"),
        ("OFFSET_OUT_OF_RANGE", "runbook_kafka_consumer_lag.md"),
        ("EAI_AGAIN", "postmortem_dns_timeout.md"),
        ("BGSAVE_FORK_ENOMEM", "runbook_redis_oom.md"),
    )

    dense_rr_total = 0.0
    rrf_rr_total = 0.0

    for code_query, expected_file in cases:
        dense_hits = indexed_retriever.search_dense(code_query, top_n=15)
        rrf_hits = indexed_retriever.search_hybrid_rrf(code_query, top_n=15)
        assert rrf_hits, f"Expected hybrid RRF results for '{code_query}'"

        dense_files = [hit.chunk.source_file for hit in dense_hits]
        rrf_files = [hit.source_file for hit in rrf_hits]
        dense_rr_total += _reciprocal_rank(dense_files, expected_file)
        rrf_rr_total += _reciprocal_rank(rrf_files, expected_file)

    dense_mrr = dense_rr_total / len(cases)
    rrf_mrr = rrf_rr_total / len(cases)
    assert rrf_mrr >= 0.85, f"Expected BM25+RRF MRR >= 0.85, got {rrf_mrr:.4f}"
    assert rrf_mrr > dense_mrr, (
        f"Expected BM25+RRF (MRR={rrf_mrr:.4f}) to outperform dense-only (MRR={dense_mrr:.4f}) "
        "on exact error-code queries"
    )


def test_semantic_symptom_queries_retrieve_matching_runbooks(
    indexed_retriever: HybridRetriever,
) -> None:
    """Verify paraphrased symptom queries without error codes surface the right runbook."""
    cases: tuple[tuple[str, str], ...] = (
        (
            "database callers waiting in line because active sessions consumed all slots",
            "runbook_db_conn_pool_exhaustion.md",
        ),
        (
            "worker process memory keeps climbing continuously until garbage collection stalls",
            "runbook_memory_leak.md",
        ),
        (
            "external payment processor rejecting HTTP calls and triggering client retry storms",
            "runbook_upstream_gateway_502_spike.md",
        ),
        (
            "popular catalog entries expired at once causing a thundering herd against postgres",
            "runbook_cache_stampede.md",
        ),
        (
            "browsers failing secure HTTPS handshake because website certificate went stale",
            "postmortem_tls_cert_expiry.md",
        ),
    )

    for symptom_query, expected_file in cases:
        results = indexed_retriever.retrieve(symptom_query, top_k=3, top_n=15)
        assert results
        top_files = [item.source_file for item in results]
        assert expected_file in top_files, (
            f"Expected '{expected_file}' in top-3 for '{symptom_query}', got {top_files}"
        )


def test_reranker_top1_accuracy_on_all_four_fault_scenarios(
    indexed_retriever: HybridRetriever,
) -> None:
    """Verify Cross-Encoder reranking places the exact fault runbook at rank #1."""
    scenarios: tuple[tuple[str, str, str], ...] = (
        (
            "inventory-db db_conn_pool_pct at 98% with POOL_TIMEOUT and high p95 latency",
            "inventory-db",
            "runbook_db_conn_pool_exhaustion.md",
        ),
        (
            "payment-worker memory_pct climbing to 94% with gc_overhead_exceeded HEAP_PRESSURE",
            "payment-worker",
            "runbook_memory_leak.md",
        ),
        (
            "checkout-api error_rate_pct jumped to 30% with upstream_bad_gateway HTTP 502 spike",
            "checkout-api",
            "runbook_upstream_gateway_502_spike.md",
        ),
        (
            "checkout-api cache_miss_burst on catalog:sku: spiking CPU and inventory-db pool",
            "checkout-api",
            "runbook_cache_stampede.md",
        ),
    )

    for query, service, expected_file in scenarios:
        results = indexed_retriever.retrieve(
            query,
            top_k=5,
            top_n=15,
            service_name=service,
        )
        assert len(results) >= 1
        assert all(isinstance(item, RetrievedChunk) for item in results)
        # Strictly descending by rerank_score.
        rerank_scores = [item.rerank_score for item in results]
        assert rerank_scores == sorted(rerank_scores, reverse=True)
        # Exact service filter compliance and citation format.
        for item in results:
            assert service in item.service_tags
            assert item.citation.startswith(f"{item.source_file}#")
            assert item.rrf_score > 0.0
        # Exact top-1 match for the fault scenario.
        assert results[0].source_file == expected_file, (
            f"Expected rank #1 '{expected_file}' for service='{service}', "
            f"got '{results[0].source_file}' ({results[0].citation})"
        )
