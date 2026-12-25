"""Unit and integration tests for Stage 4 LangGraph incident orchestrator."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
import uvicorn

from backend.agents.config import AgentSettings
from backend.agents.graph import (
    build_incident_graph,
    open_incident_checkpointer,
    resume_incident_approval,
    start_incident_investigation,
)
from backend.agents.llm import DeterministicMockLLM, GeminiStructuredLLM
from backend.agents.schemas import (
    AgentBudget,
    HumanDecision,
    RemediationPlan,
    RootCauseReport,
    TraceEvent,
)
from backend.mcp_servers.auth import mint_signed_approval_token, verify_approval_token
from backend.mcp_servers.client import SentinelOpsMCPClient
from backend.mcp_servers.config import MCPSettings
from backend.mcp_servers.ops_server import create_ops_server
from backend.mcp_servers.schemas import RemediationAuditRecord
from backend.ml.schemas import FeatureContribution, IncidentAlert
from backend.rag.schemas import RetrievedChunk

TEST_APPROVAL_SECRET = "test-stage4-hmac-secret-7c1e"
TELEMETRY_DB_PATH = Path("data/telemetry.db")


class _StubRetriever:
    """Fast deterministic runbook retriever for agent graph integration tests."""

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
                content="Terminate orphaned idle transactions and restore PgBouncer pool.",
                citation="runbook_db_conn_pool_exhaustion.md#immediate-mitigation",
                rrf_score=0.032786,
                rerank_score=8.15,
                dense_rank=1,
                bm25_rank=1,
            )
        ][:top_k]


def _make_pool_alert() -> IncidentAlert:
    return IncidentAlert(
        timestamp=datetime(2026, 12, 1, 15, 30, 0, tzinfo=UTC),
        affected_service="inventory-db",
        severity="critical",
        anomaly_score=0.22,
        threshold=0.082,
        is_anomaly=True,
        top_contributing_features=[
            FeatureContribution(
                feature_name="db_conn_pool_pct",
                value=98.4,
                baseline_mean=48.1,
                z_score=14.2,
                abs_z_score=14.2,
            ),
            FeatureContribution(
                feature_name="p95_latency_ms",
                value=340.0,
                baseline_mean=45.0,
                z_score=11.8,
                abs_z_score=11.8,
            ),
            FeatureContribution(
                feature_name="error_rate_pct",
                value=15.6,
                baseline_mean=0.1,
                z_score=10.5,
                abs_z_score=10.5,
            ),
        ],
    )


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


def test_agent_config_budget_and_signed_approval_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AgentSettings, AgentBudget guardrails, Gemini key check, and HMAC tokens."""
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("CHECKPOINTS_DB_PATH", "custom/checkpoints.db")
    settings = AgentSettings(_env_file=None)
    assert settings.gemini_model == "gemini-2.5-pro"
    assert settings.checkpoints_db_path == Path("custom/checkpoints.db")

    budget = AgentBudget()
    assert budget.max_steps == 8
    assert budget.max_tokens == 25_000
    assert budget.is_exhausted is False
    assert budget.consume(steps=8).is_exhausted is True
    assert budget.consume(tokens=25_000).is_exhausted is True

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        GeminiStructuredLLM(api_key="  ")

    token = mint_signed_approval_token(
        secret=TEST_APPROVAL_SECRET,
        incident_id="inc-001",
        action_type="restart_pool",
        target_service="inventory-db",
        ttl_seconds=60,
    )
    assert verify_approval_token(
        provided=token,
        secret=TEST_APPROVAL_SECRET,
        action_type="restart_pool",
        target_service="inventory-db",
    )
    # Direct operator token compatibility.
    assert verify_approval_token(
        provided=TEST_APPROVAL_SECRET,
        secret=TEST_APPROVAL_SECRET,
        action_type="restart_pool",
        target_service="inventory-db",
    )
    # Wrong action, wrong service, wrong secret, tampered payload, expired token rejected.
    assert not verify_approval_token(
        provided=token,
        secret=TEST_APPROVAL_SECRET,
        action_type="flush_cache",
        target_service="inventory-db",
    )
    assert not verify_approval_token(
        provided=token,
        secret=TEST_APPROVAL_SECRET,
        action_type="restart_pool",
        target_service="checkout-api",
    )
    assert not verify_approval_token(
        provided=token,
        secret="other-secret",
        action_type="restart_pool",
        target_service="inventory-db",
    )
    assert not verify_approval_token(
        provided=token + "tamper",
        secret=TEST_APPROVAL_SECRET,
        action_type="restart_pool",
        target_service="inventory-db",
    )
    assert not verify_approval_token(
        provided=token,
        secret=TEST_APPROVAL_SECRET,
        action_type="restart_pool",
        target_service="inventory-db",
        now_epoch=int(time.time()) + 3600,
    )
    with pytest.raises(ValueError, match="without a configured secret"):
        mint_signed_approval_token(
            secret="",
            incident_id="inc-001",
            action_type="restart_pool",
            target_service="inventory-db",
        )


async def test_happy_path_hitl_interrupt_and_approve_writes_audit_log(tmp_path: Path) -> None:
    """Verify full graph execution -> HITL interrupt -> checkpoint resume -> audit log."""
    audit_path = tmp_path / "audit_log.json"
    checkpoints_path = tmp_path / "checkpoints.db"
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
    agent_settings = AgentSettings(
        _env_file=None,
        checkpoints_db_path=checkpoints_path,
        mcp_server_url=mcp_settings.mcp_server_url,
        remediation_approval_token=TEST_APPROVAL_SECRET,
    )

    callback_events: list[TraceEvent] = []
    event_queue: asyncio.Queue[TraceEvent] = asyncio.Queue()

    with _running_mcp_server(mcp_settings) as url:
        async with (
            SentinelOpsMCPClient(server_url=url) as mcp_client,
            open_incident_checkpointer(checkpoints_path) as checkpointer,
        ):
            graph = build_incident_graph(
                llm=DeterministicMockLLM(),
                mcp_client=mcp_client,
                checkpointer=checkpointer,
                settings=agent_settings,
                trace_callback=callback_events.append,
                trace_queue=event_queue,
            )
            paused_state = await start_incident_investigation(
                graph,
                _make_pool_alert(),
                incident_id="inc-happy-01",
            )

            assert paused_state["status"] == "AWAITING_APPROVAL"
            assert "__interrupt__" in paused_state
            assert not audit_path.exists()

            report = RootCauseReport.model_validate(paused_state["root_cause_report"])
            plan = RemediationPlan.model_validate(paused_state["remediation_plan"])
            assert "runbook_db_conn_pool_exhaustion.md#immediate-mitigation" in (
                report.runbook_citations
            )
            assert plan.target_service == "inventory-db"
            assert plan.action_type == "restart_pool"

            # Verify live trace events emitted before pause.
            assert [e.node_name for e in callback_events] == [
                "triage_node",
                "investigate_node",
                "runbook_rag_node",
                "rca_and_plan_node",
            ]
            assert event_queue.qsize() == 4
            assert all(e.latency_ms >= 0.0 for e in callback_events)

            # Build a fresh compiled graph against the same SQLite checkpoint to resume.
            resumed_graph = build_incident_graph(
                llm=DeterministicMockLLM(),
                mcp_client=mcp_client,
                checkpointer=checkpointer,
                settings=agent_settings,
                trace_callback=callback_events.append,
                trace_queue=event_queue,
            )
            final_state = await resume_incident_approval(
                resumed_graph,
                incident_id="inc-happy-01",
                decision=HumanDecision(
                    decision="approve",
                    comment="Approved pool reset during peak incident",
                    operator_id="oncall-sre",
                ),
            )

            assert final_state["status"] == "REMEDIATED"
            node_names = [
                TraceEvent.model_validate(item).node_name for item in final_state["trace_events"]
            ]
            assert "human_approval_gate" in node_names
            assert "execute_remediation_node" in node_names

    assert audit_path.is_file()
    raw_audit = audit_path.read_text(encoding="utf-8")
    assert TEST_APPROVAL_SECRET not in raw_audit
    records = [RemediationAuditRecord.model_validate(item) for item in json.loads(raw_audit)]
    assert len(records) == 1
    assert records[0].status == "executed"
    assert records[0].action_type == "restart_pool"
    assert records[0].target_service == "inventory-db"


async def test_hitl_reject_path_skips_remediation(tmp_path: Path) -> None:
    """Verify rejecting at HITL gate escalates gracefully without calling remediation."""
    audit_path = tmp_path / "audit_log.json"
    checkpoints_path = tmp_path / "checkpoints.db"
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
    agent_settings = AgentSettings(
        _env_file=None,
        checkpoints_db_path=checkpoints_path,
        mcp_server_url=mcp_settings.mcp_server_url,
        remediation_approval_token=TEST_APPROVAL_SECRET,
    )

    with _running_mcp_server(mcp_settings) as url:
        async with (
            SentinelOpsMCPClient(server_url=url) as mcp_client,
            open_incident_checkpointer(checkpoints_path) as checkpointer,
        ):
            graph = build_incident_graph(
                llm=DeterministicMockLLM(),
                mcp_client=mcp_client,
                checkpointer=checkpointer,
                settings=agent_settings,
            )
            paused_state = await start_incident_investigation(
                graph,
                _make_pool_alert(),
                incident_id="inc-reject-01",
            )
            assert paused_state["status"] == "AWAITING_APPROVAL"

            final_state = await resume_incident_approval(
                graph,
                incident_id="inc-reject-01",
                decision=HumanDecision(
                    decision="reject",
                    comment="Hold for manual DB lock inspection",
                    operator_id="sre-lead",
                ),
            )

    assert final_state["status"] == "ESCALATED_TO_HUMAN"
    assert final_state.get("remediation_result") is None
    node_names = [TraceEvent.model_validate(e).node_name for e in final_state["trace_events"]]
    assert "execute_remediation_node" not in node_names
    assert not audit_path.exists()


async def test_budget_exhaustion_stops_investigation_loop_cleanly(tmp_path: Path) -> None:
    """Verify both step ceiling and token ceiling terminate looping cleanly."""
    audit_path = tmp_path / "audit_log.json"
    checkpoints_path = tmp_path / "checkpoints.db"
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
    agent_settings = AgentSettings(
        _env_file=None,
        checkpoints_db_path=checkpoints_path,
        mcp_server_url=mcp_settings.mcp_server_url,
        remediation_approval_token=TEST_APPROVAL_SECRET,
    )

    with _running_mcp_server(mcp_settings) as url:
        async with (
            SentinelOpsMCPClient(server_url=url) as mcp_client,
            open_incident_checkpointer(checkpoints_path) as checkpointer,
        ):
            looping_graph = build_incident_graph(
                llm=DeterministicMockLLM(force_insufficient_evidence=True, tokens_per_call=250),
                mcp_client=mcp_client,
                checkpointer=checkpointer,
                settings=agent_settings,
            )

            step_limited = await start_incident_investigation(
                looping_graph,
                _make_pool_alert(),
                incident_id="inc-budget-steps",
                budget=AgentBudget(max_steps=4, max_tokens=25_000),
            )
            assert step_limited["status"] == "BUDGET_EXHAUSTED"
            step_budget = AgentBudget.model_validate(step_limited["budget"])
            assert step_budget.current_steps == 4
            assert "__interrupt__" not in step_limited

            token_limited = await start_incident_investigation(
                looping_graph,
                _make_pool_alert(),
                incident_id="inc-budget-tokens",
                budget=AgentBudget(max_steps=20, max_tokens=600),
            )
            assert token_limited["status"] == "BUDGET_EXHAUSTED"
            tok_budget = AgentBudget.model_validate(token_limited["budget"])
            assert tok_budget.total_tokens >= 600
            assert tok_budget.current_steps < 20
            assert "__interrupt__" not in token_limited

    assert not audit_path.exists()
