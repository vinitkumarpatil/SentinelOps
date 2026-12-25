# SentinelOps — Autonomous Multi-Agent Incident Intelligence & Self-Healing Platform

SentinelOps is a production-grade monorepo combining **causal ML anomaly detection**, **hybrid BM25 + dense RAG with Cross-Encoder reranking**, a **Streamable HTTP Model Context Protocol (MCP) tool server**, a **checkpointed 6-node LangGraph multi-agent orchestrator with human-in-the-loop (HITL) safety gates**, **OpenTelemetry-compatible cost/latency observability**, and a **FastAPI SSE + Next.js Mission Control dashboard**.

## Architecture

```mermaid
flowchart LR
    UI["Next.js Mission Control UI<br/>(:3000)"]
    API["FastAPI HTTP + SSE API<br/>(:8000)"]
    ML["Stage 1: ML Detector<br/>IsolationForest + z-score"]
    LG["Stage 4: LangGraph Orchestrator<br/>6 Nodes + HITL interrupt()"]
    CKPT[("SQLite Checkpoints<br/>data/checkpoints.db")]
    MCP["Stage 3: FastMCP Server<br/>Streamable HTTP (:8001)"]
    DB[("SQLite Telemetry & Logs<br/>data/telemetry.db")]
    RAG["Stage 2: Hybrid RAG<br/>Qdrant + BM25 + RRF + Reranker"]
    AUDIT[("Audit Log<br/>data/audit_log.json")]
    OBS["Stage 5: OpenTelemetry Tracer<br/>Langfuse / data/traces.jsonl"]

    UI -->|"POST /simulate, /decision"| API
    API -->|"SSE /stream"| UI
    API --> ML
    ML -->|"IncidentAlert"| LG
    LG <--> CKPT
    LG -->|"MCP tools"| MCP
    MCP --> DB
    MCP --> RAG
    MCP -->|"HMAC-verified"| AUDIT
    API --> OBS
    LG --> OBS
```

### Multi-Agent Execution Flow
1. **`triage_node`** — Analyzes `IncidentAlert` z-score deviations and forms ranked hypotheses.
2. **`investigate_node`** — Calls MCP `query_service_metrics` and `search_error_logs`; loops back strictly bounded by `AgentBudget` (`max_steps=8`, `max_tokens=25000`).
3. **`runbook_rag_node`** — Calls MCP `search_runbooks` to ground findings in cited `filename#section` runbook chunks.
4. **`rca_and_plan_node`** — Synthesizes typed `RootCauseReport` + `RemediationPlan` with mandatory citations.
5. **`human_approval_gate`** — Pauses via LangGraph `interrupt()` persisted in SQLite until an operator approves or rejects.
6. **`execute_remediation_node`** — Only on approval, mints a short-lived, action- & service-scoped **HMAC-SHA256 approval token** and invokes MCP `execute_remediation`. Rejections terminate safely as `ESCALATED_TO_HUMAN`.

---

## Measured Evaluation Benchmarks

All numbers below are measured directly from the repository pipelines (no synthetic placeholders).

### Stage 1 — ML Anomaly Detection ([data/models/metrics.json](data/models/metrics.json))
- **Chronological Split:** `1,791` train (`0` anomalies, zero leakage) | `897` validation (`100` anomalies) | `897` holdout test (`100` anomalies)
- **Holdout Test Precision / Recall / F1:** `0.8621` / **`1.0000`** / **`0.9259`**
- **Confusion Matrix:** `TN=781, FP=16, FN=0, TP=100` (16 FPs are 4-minute post-fault rolling-window cooldown samples across 4 fault episodes; per-fault recall is `1.00` on all 4 scenarios).

### Stage 2 — Hybrid RAG Comparison
- **Exact Error-Code MRR (9 SRE error codes):** Dense-only (`all-MiniLM-L6-v2`) **`0.8000`** vs BM25 + RRF **`0.9111`** (**+0.1111 MRR gain**).
- **Reranker Top-1 Accuracy (4 Stage 1 fault scenarios with `service_name` filter):** **`4/4 (100%)`**.

### Stage 5 — End-to-End Scorecard & Chaos Tests ([evals/EVAL_REPORT.md](evals/EVAL_REPORT.md))
| Metric | Measured Score | Target | Status |
| :--- | :---: | :---: | :---: |
| Retrieval Hit Rate@4 (10 known scenarios) | `1.0000` | `>= 0.9000` | PASS |
| Retrieval MRR (Cross-Encoder Reranked) | `1.0000` | `>= 0.8500` | PASS |
| Citation Groundedness | `1.0000` | `1.0000` | PASS |
| Tool Selection Correctness | `1.0000` | `1.0000` | PASS |
| Novel-Fault Abstention Rate (`rerank_score < -4.00`) | `1.0000` | `1.0000` | PASS |

- **Novel-fault Cross-Encoder separation:** Known semantic queries scored as low as `-0.6601`; unknown novel faults (BGP route leak, NTP clock skew) scored `-10.9262` and `-10.0742`.
- **Offline Latency (local CPU + Qdrant + Cross-Encoder + SQLite):** mean `2652.46 ms`, P95 incident `3259.07 ms`, P95 tool node `3185.68 ms`.
- **Projected Cost (`gemini-2.5-flash` at 4,200 in / 900 out tokens):** `$0.00351`/incident → **`$3.51` per 1,000 incidents**.
- **Chaos Tests:** Simulated MCP Timeout (`148.95 ms`, graceful capture, 0 hallucinated citations), Malformed Log JSON (`7.45 ms`, `CORRUPT_LOG_ENTRY`), Missing Runbook Index (`1.75 ms`, `INDEX_NOT_FOUND`).

---

## Key Architectural Tradeoffs

| Decision | Choice Made | Rationale & Tradeoff |
| :--- | :--- | :--- |
| Vector + Sparse Storage | Local disk Qdrant + JSON `BM25Okapi` | Zero external infrastructure to run locally and safe JSON deserialization (no pickle). Swap to remote Qdrant cluster for multi-replica production writes. |
| Anomaly Detection | `IsolationForest` + causal rolling features | Zero-leakage training on normal baseline alone with z-score feature attribution; trades 4-minute post-fault rolling cooldown FPs for `1.00` recall. |
| Remediation Auth | Scoped HMAC-SHA256 approval tokens | Prevents replay across services/actions and fails closed when unconfigured; direct operator token supported for backwards compatibility. |
| Offline CI vs Live LLM | `DeterministicMockLLM` + `--run-llm-evals` flag | Keeps PR CI deterministic, fast, and `$0` spend; live Gemini structured outputs and DeepEval LLM-as-a-Judge run on demand via env/flag. |
| Observability Export | OpenTelemetry + optional Langfuse + JSONL fallback | Never drops telemetry or disrupts incident response when external tracing backends are unconfigured or unreachable. |

---

## Quickstart

### 1. Configure Environment & Install
```bash
cp .env.example .env
uv sync --extra dev --extra ml --extra rag --extra mcp --extra agents --extra evals --extra observability
```
Set `REMEDIATION_APPROVAL_TOKEN` in `.env` before executing approved remediations. Optionally set `GOOGLE_API_KEY` and `USE_MOCK_LLM=false` to switch from `DeterministicMockLLM` to live Gemini.

### 2. Generate Data, Train Model & Index Runbooks
```bash
uv run python -m backend.ml.simulator
uv run python -m backend.ml.train
uv run python -m backend.rag.indexer
```

### 3. Run Services Locally
```bash
# Terminal 1 — FastMCP Streamable HTTP server (:8001)
uv run python -m backend.mcp_servers.ops_server

# Terminal 2 — FastAPI SSE API (:8000)
uv run uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 3 — Next.js Mission Control UI (:3000)
cd frontend && npm install && npm run dev
```

### 4. Or Run via Docker Compose
```bash
docker compose up --build
```

### 5. Verification & Evals
```bash
uv run pytest -v                        # Unit & integration tests
uv run pytest evals/test_evals.py -v    # Offline retrieval, abstention & groundedness evals
uv run python -m evals.failure_analysis # Chaos tests + regenerate evals/EVAL_REPORT.md
uv run ruff check .                     # Lint gate
uv run mypy backend evals tests         # Strict typecheck
```
To run paid DeepEval LLM-as-a-Judge metrics (`FaithfulnessMetric`, `AnswerRelevancyMetric`):
```bash
uv run pytest evals/test_evals.py --run-llm-evals -v
```
