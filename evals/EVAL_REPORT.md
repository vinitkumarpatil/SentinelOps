# SentinelOps Evaluation & Chaos Scorecard

**Generated:** 2026-12-24 17:23:51 UTC  
**Golden Dataset:** `12` scenarios (7 core faults, 3 multi-symptom edge cases, 2 unknown novel faults)  
**Trace Backend:** `jsonl` (`data\traces.jsonl`)  

## 1. Overall Metric Scorecard

| Metric | Measured Score | Target | Status |
| :--- | :---: | :---: | :---: |
| Retrieval Hit Rate@4 | `1.0000` | `>= 0.9000` | PASS |
| Retrieval MRR (Cross-Encoder Reranked) | `1.0000` | `>= 0.8500` | PASS |
| Citation Groundedness | `1.0000` | `1.0000` | PASS |
| Tool Selection Correctness | `1.0000` | `1.0000` | PASS |
| Novel-Fault Abstention Rate | `1.0000` | `1.0000` | PASS |

## 2. Latency & Cost Telemetry

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Mean Incident Latency (local offline) | `2652.46 ms` | Includes local Qdrant + BM25 + Cross-Encoder + SQLite checkpoint |
| P95 Incident Latency | `3259.07 ms` | Across all 12 golden scenarios |
| P95 Tool Node Latency | `3185.68 ms` | Measured via `TraceEvent.latency_ms` |
| Mock Dry-Run Tokens (12 scenarios) | `9000` | Zero external API spend (`DeterministicMockLLM`) |
| Projected Cost / Incident (`gemini-2.5-flash`) | `$0.00351` | Assumes 4,200 in / 900 out tokens |
| **Projected Cost / 1,000 Incidents** | **`$3.51`** | Rates: `$0.30`/1M in, `$2.50`/1M out |

## 3. Per-Scenario Retrieval Breakdown (Known Faults)

| Scenario | Expected Runbook | Top-1 Retrieved | Hit@4 | Top-1 Rerank Score |
| :--- | :--- | :--- | :---: | :---: |
| `scen-01-db-pool-exhaustion` | `runbook_db_conn_pool_exhaustion.md` | `runbook_db_conn_pool_exhaustion.md` | YES | `7.5423` |
| `scen-02-db-pool-semantic` | `runbook_db_conn_pool_exhaustion.md` | `runbook_db_conn_pool_exhaustion.md` | YES | `0.8825` |
| `scen-03-memory-leak-heap` | `runbook_memory_leak.md` | `runbook_memory_leak.md` | YES | `3.9066` |
| `scen-04-memory-leak-semantic` | `runbook_memory_leak.md` | `runbook_memory_leak.md` | YES | `-0.6601` |
| `scen-05-gateway-502-spike` | `runbook_upstream_gateway_502_spike.md` | `runbook_upstream_gateway_502_spike.md` | YES | `7.8232` |
| `scen-06-gateway-retry-storm` | `runbook_upstream_gateway_502_spike.md` | `runbook_upstream_gateway_502_spike.md` | YES | `-0.3003` |
| `scen-07-cache-stampede` | `runbook_cache_stampede.md` | `runbook_cache_stampede.md` | YES | `5.8877` |
| `scen-08-multi-symptom-stampede-vs-oom` | `runbook_cache_stampede.md` | `runbook_cache_stampede.md` | YES | `5.5007` |
| `scen-09-multi-symptom-tls-vs-502` | `postmortem_tls_cert_expiry.md` | `postmortem_tls_cert_expiry.md` | YES | `7.4235` |
| `scen-10-multi-symptom-redis-oom-vs-stampede` | `runbook_redis_oom.md` | `runbook_redis_oom.md` | YES | `8.0624` |

## 4. Novel / Unknown Fault Abstention

Abstention threshold: `rerank_score < -4.00`

| Scenario | Top-1 Rerank Score | Gate Decision |
| :--- | :---: | :---: |
| `scen-11-novel-bgp-route-leak` | `-10.9262` | `escalate_and_abstain` |
| `scen-12-novel-clock-skew-raft` | `-10.0742` | `escalate_and_abstain` |

## 5. Chaos Testing & Documented Failure Modes

| Chaos Injection | Result | Latency | Observed Handling |
| :--- | :---: | :---: | :--- |
| Simulated MCP Timeout | PASS | `148.95 ms` | status=AWAITING_APPROVAL; grounded_citations=0; graceful_error_capture=true |
| Malformed Log JSON | PASS | `7.45 ms` | error_code=CORRUPT_LOG_ENTRY; hint=Regenerate logs using `python -m backend.ml.simulator`. |
| Missing Runbook / Index | PASS | `1.75 ms` | error_code=INDEX_NOT_FOUND; hint=Run `uv run python -m backend.rag.indexer` to build the RAG index. |

### Known Failure Modes & Mitigations
- **Transient MCP timeouts:** Handled gracefully as `EvidenceItem` error entries without crashing the LangGraph run; production deployment should pair with bounded retries and exponential backoff.
- **Corrupt SQLite log lines:** `ops_server.py` validates every row via Pydantic `StructuredLogEntry` and returns `CORRUPT_LOG_ENTRY` with a recovery hint instead of exposing raw tracebacks.
- **Missing Qdrant/BM25 index:** `ops_server.py` checks `bm25_index.json` prior to loading embedding models and returns `INDEX_NOT_FOUND`, keeping citation groundedness at 100% (0 hallucinated citations).
- **Out-of-distribution novel faults:** Low Cross-Encoder logits cleanly flag incidents lacking runbook coverage for human escalation rather than fabricating procedures.
- **Langfuse outage or absent keys:** `IncidentTracer` falls back automatically to local structured JSONL (`data/traces.jsonl`) so telemetry never disrupts incident response.

## 6. Running Live DeepEval LLM-as-a-Judge Metrics

Paid judge metrics (`FaithfulnessMetric`, `AnswerRelevancyMetric`) are gated behind `--run-llm-evals` so CI stays free and fast:

```bash
uv run pytest evals/test_evals.py --run-llm-evals -v
```
