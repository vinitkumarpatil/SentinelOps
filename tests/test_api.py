"""Unit and integration tests for Stage 6 FastAPI SSE backend."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn

from backend.agents.llm import DeterministicMockLLM
from backend.api.config import APISettings
from backend.api.main import create_app
from backend.api.schemas import (
    DecisionResponse,
    MetricsOverviewResponse,
    SimulateIncidentResponse,
    SSEEventPayload,
)
from backend.mcp_servers.client import SentinelOpsMCPClient
from backend.mcp_servers.config import MCPSettings
from backend.mcp_servers.ops_server import create_ops_server
from backend.mcp_servers.schemas import RemediationAuditRecord
from backend.rag.schemas import RetrievedChunk

TEST_APPROVAL_SECRET = "test-stage6-api-secret-4e9d"
TELEMETRY_DB_PATH = Path("data/telemetry.db")
MODEL_ARTIFACT_PATH = Path("data/models/anomaly_detector.joblib")
MODEL_METRICS_PATH = Path("data/models/metrics.json")


class _StubRetriever:
    """Fast deterministic runbook retriever for FastAPI SSE integration tests."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        top_n: int = 15,
        service_name: str | None = None,
    ) -> list[RetrievedChunk]:
        del query, service_name
        return [
            RetrievedChunk(
                chunk_id="runbook_db_conn_pool_exhaustion.md::immediate-mitigation::0",
                source_file="runbook_db_conn_pool_exhaustion.md",
                section_title="Immediate Mitigation",
                service_tags=["inventory-db", "checkout-api"],
                content="Terminate idle-in-transaction sessions and reset pool safely.",
                citation="runbook_db_conn_pool_exhaustion.md#immediate-mitigation",
                rrf_score=0.032786,
                rerank_score=7.95,
                dense_rank=1,
                bm25_rank=1,
            )
        ][:top_k]


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_port(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise TimeoutError(f"MCP server did not start on 127.0.0.1:{port}")


@contextmanager
def _running_mcp_server(settings: MCPSettings) -> Iterator[str]:
    server = create_ops_server(settings, retriever=_StubRetriever())
    uv_server = uvicorn.Server(
        uvicorn.Config(
            server.streamable_http_app(),
            host="127.0.0.1",
            port=settings.mcp_server_port,
            log_level="warning",
        )
    )
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()
    try:
        _wait_for_port(settings.mcp_server_port)
        yield f"http://127.0.0.1:{settings.mcp_server_port}/mcp"
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5.0)


def test_api_settings_parses_cors_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify APISettings loads comma-separated CORS origins from env."""
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000, https://ops.example.com ")
    monkeypatch.setenv("USE_MOCK_LLM", "true")
    settings = APISettings(_env_file=None)
    assert settings.cors_origin_list == ["http://localhost:3000", "https://ops.example.com"]
    assert settings.use_mock_llm is True


async def test_api_simulate_sse_approve_and_metrics_overview(tmp_path: Path) -> None:
    """End-to-end test: simulate -> SSE stream -> approve HITL -> audit & overview metrics."""
    audit_path = tmp_path / "audit_log.json"
    checkpoints_path = tmp_path / "checkpoints.db"
    traces_path = tmp_path / "traces.jsonl"
    port = _get_free_port()

    mcp_settings = MCPSettings(
        _env_file=None,
        mcp_server_host="127.0.0.1",
        mcp_server_port=port,
        mcp_server_url=f"http://127.0.0.1:{port}/mcp",
        telemetry_db_path=TELEMETRY_DB_PATH,
        audit_log_path=audit_path,
        remediation_approval_token=TEST_APPROVAL_SECRET,
    )
    api_settings = APISettings(
        _env_file=None,
        use_mock_llm=True,
        mcp_server_url=mcp_settings.mcp_server_url,
        remediation_approval_token=TEST_APPROVAL_SECRET,
        telemetry_db_path=TELEMETRY_DB_PATH,
        model_artifact_path=MODEL_ARTIFACT_PATH,
        model_metrics_path=MODEL_METRICS_PATH,
        checkpoints_db_path=checkpoints_path,
        audit_log_path=audit_path,
        traces_jsonl_path=traces_path,
    )

    with _running_mcp_server(mcp_settings) as mcp_url:
        app = create_app(
            api_settings,
            llm=DeterministicMockLLM(),
            mcp_client_factory=lambda: SentinelOpsMCPClient(server_url=mcp_url),
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            # Unknown thread returns 404 on stream and decision.
            assert (await client.get("/api/incidents/unknown-id/stream")).status_code == 404
            assert (
                await client.post(
                    "/api/incidents/unknown-id/decision",
                    json={"decision": "approve"},
                )
            ).status_code == 404

            # Invalid fault scenario fails Pydantic validation (422).
            bad_sim = await client.post(
                "/api/incidents/simulate",
                json={"fault_type": "solar_flare"},
            )
            assert bad_sim.status_code == 422

            # Trigger real Stage 1 detection + Stage 4 LangGraph run.
            sim_resp = await client.post(
                "/api/incidents/simulate",
                json={"fault_type": "db_conn_pool_exhaustion"},
            )
            assert sim_resp.status_code == 201
            sim = SimulateIncidentResponse.model_validate(sim_resp.json())
            assert sim.alert.affected_service == "inventory-db"
            assert sim.alert.is_anomaly is True

            # Wait for background task to reach HITL interrupt, then replay SSE events.
            task = app.state.incident_service._threads[sim.thread_id].task
            assert task is not None
            await task

            sse_events: list[SSEEventPayload] = []
            async for frame in app.state.incident_service.stream_events(sim.thread_id):
                for line in frame.splitlines():
                    if line.startswith("data: "):
                        sse_events.append(SSEEventPayload.model_validate_json(line[6:]))
                if sse_events and sse_events[-1].event_type == "hitl_pause":
                    break

            event_types = [ev.event_type for ev in sse_events]
            assert "started" in event_types
            assert "trace" in event_types
            assert "citations" in event_types
            assert event_types[-1] == "hitl_pause"
            pause_ev = sse_events[-1]
            assert pause_ev.root_cause_report is not None
            assert pause_ev.remediation_plan is not None
            assert pause_ev.tokens_used > 0

            # Resume with operator approval.
            decision_resp = await client.post(
                f"/api/incidents/{sim.thread_id}/decision",
                json={"decision": "approve", "comment": "Looks accurate, execute reset."},
            )
            assert decision_resp.status_code == 200
            decision = DecisionResponse.model_validate(decision_resp.json())
            assert decision.status == "REMEDIATED"
            assert decision.remediation_summary is not None

            # Double-decision after finalization returns 409 Conflict.
            conflict = await client.post(
                f"/api/incidents/{sim.thread_id}/decision",
                json={"decision": "reject"},
            )
            assert conflict.status_code == 409

            # Verify overview aggregates cost, latency, telemetry, model F1, and audit log.
            overview_resp = await client.get("/api/metrics/overview")
            assert overview_resp.status_code == 200
            overview = MetricsOverviewResponse.model_validate(overview_resp.json())
            assert overview.total_incidents_traced >= 2
            assert overview.telemetry_total_rows == 3600
            assert overview.telemetry_anomaly_rows == 200
            assert overview.model_f1 is not None and overview.model_f1 >= 0.90
            assert len(overview.recent_audit_logs) == 1
            assert overview.recent_audit_logs[0].status == "executed"

    raw_audit = audit_path.read_text(encoding="utf-8")
    assert TEST_APPROVAL_SECRET not in raw_audit
    parsed = [RemediationAuditRecord.model_validate(x) for x in json.loads(raw_audit)]
    assert parsed[0].action_type == "restart_pool"


async def test_api_hitl_reject_skips_audit_execution(tmp_path: Path) -> None:
    """Verify rejecting a paused incident via POST /decision ends as ESCALATED_TO_HUMAN."""
    audit_path = tmp_path / "audit_log.json"
    checkpoints_path = tmp_path / "checkpoints.db"
    traces_path = tmp_path / "traces.jsonl"
    port = _get_free_port()

    mcp_settings = MCPSettings(
        _env_file=None,
        mcp_server_host="127.0.0.1",
        mcp_server_port=port,
        mcp_server_url=f"http://127.0.0.1:{port}/mcp",
        telemetry_db_path=TELEMETRY_DB_PATH,
        audit_log_path=audit_path,
        remediation_approval_token=TEST_APPROVAL_SECRET,
    )
    api_settings = APISettings(
        _env_file=None,
        use_mock_llm=True,
        mcp_server_url=mcp_settings.mcp_server_url,
        remediation_approval_token=TEST_APPROVAL_SECRET,
        telemetry_db_path=TELEMETRY_DB_PATH,
        model_artifact_path=MODEL_ARTIFACT_PATH,
        model_metrics_path=MODEL_METRICS_PATH,
        checkpoints_db_path=checkpoints_path,
        audit_log_path=audit_path,
        traces_jsonl_path=traces_path,
    )

    with _running_mcp_server(mcp_settings) as mcp_url:
        app = create_app(
            api_settings,
            llm=DeterministicMockLLM(),
            mcp_client_factory=lambda: SentinelOpsMCPClient(server_url=mcp_url),
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            sim_resp = await client.post(
                "/api/incidents/simulate",
                json={"fault_type": "memory_leak"},
            )
            assert sim_resp.status_code == 201
            sim = SimulateIncidentResponse.model_validate(sim_resp.json())
            task = app.state.incident_service._threads[sim.thread_id].task
            assert task is not None
            await task

            dec_resp = await client.post(
                f"/api/incidents/{sim.thread_id}/decision",
                json={"decision": "reject", "comment": "Defer to maintenance window."},
            )
            assert dec_resp.status_code == 200
            decision = DecisionResponse.model_validate(dec_resp.json())
            assert decision.status == "ESCALATED_TO_HUMAN"

    assert not audit_path.exists()
