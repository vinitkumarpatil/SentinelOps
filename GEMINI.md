# SentinelOps Engineering Rules (`GEMINI.md`)

SentinelOps is an Autonomous Multi-Agent Incident Intelligence & Self-Healing Platform.
All contributors and coding agents working in this repository MUST follow these rules.

## 1. Runtime, Packaging & Typing
- **Python 3.11+** is required across all backend and evaluation code (`requires-python = ">=3.11"`).
- Manage dependencies and virtual environments with **`uv`** and **`pyproject.toml`**. Commit `uv.lock` once generated. Do not introduce ad-hoc `requirements.txt` files.
- Use **strict type hints** on every function, method, parameter, and return value (`from __future__ import annotations` where helpful; compatible with `mypy --strict`).
- Use **Pydantic v2** models (`BaseModel`) for **all structured I/O** — API request/response payloads, agent state/messages, MCP tool inputs/outputs, RAG documents/chunks, and ML telemetry/anomaly records. Do not pass untyped `dict[str, Any]` across module boundaries.

## 2. Configuration & Secrets
- **Never hardcode API keys, tokens, passwords, or environment-specific URLs** anywhere in code, tests, docs, or configs.
- Always load configuration and secrets via **`pydantic-settings`** (`BaseSettings`) from environment variables / `.env`.
- Keep `.env` untracked (enforced in `.gitignore`). Whenever a new environment variable is added, document a placeholder entry in `.env.example`.

## 3. Testing Discipline
- **Every new module MUST include corresponding `pytest` tests in `tests/`.**
- Keep unit tests fast, deterministic, and offline (mock external LLM/HTTP calls). Put live/LLM-graded evaluations in `evals/`.
- Test both happy paths and validation/error paths (e.g., invalid Pydantic payloads, missing configuration, empty retrieval results).

## 4. Mandatory Verification Gate
Before finishing **any** task or declaring work complete, always run:
```bash
pytest -v
ruff check .
```
If `uv` is managing the environment, run them via `uv run pytest -v` and `uv run ruff check .`. Fix all failures and lint warnings before completing the task.

## 5. Monorepo Layout
- `backend/ml/` — Synthetic telemetry generator & ML anomaly detection.
- `backend/rag/` — Hybrid retrieval (BM25 + dense) & reranking pipeline.
- `backend/mcp_servers/` — FastMCP Streamable HTTP tool servers.
- `backend/agents/` — LangGraph multi-agent orchestrator.
- `backend/api/` — FastAPI HTTP + SSE streaming endpoints.
- `evals/` — Golden datasets & DeepEval test suite.
- `frontend/` — Next.js App Router dashboard (reserved; currently empty).
- `data/runbooks/` — Realistic microservice runbooks & postmortems.
- `tests/` — `pytest` unit & integration test suite.
