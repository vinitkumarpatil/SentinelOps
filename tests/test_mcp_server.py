"""Unit and Streamable HTTP integration tests for the Stage 3 SentinelOps MCP server."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn

from backend.mcp_servers.client import MCPClientError, SentinelOpsMCPClient
from backend.mcp_servers.config import MCPSettings
from backend.mcp_servers.ops_server import create_ops_server
from backend.mcp_servers.schemas import (
    LogSearchResponse,
    MetricsQueryResponse,
    RemediationAuditRecord,
    RemediationResponse,
    RunbookSearchResponse,
    ToolErrorResponse,
)
from backend.rag.schemas import RetrievedChunk

TEST_APPROVAL_TOKEN = "test-unit-approval-token-9f3a"
TELEMETRY_DB_PATH = Path("data/telemetry.db")


class _StubRetriever:
    """Fast deterministic retriever double for MCP transport tests."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        top_n: int = 15,
        service_name: str | None = None,
    ) -> list[RetrievedChunk]:
        del top_n
        chunk = RetrievedChunk(
            chunk_id="runbook_db_conn_pool_exhaustion.md::immediate-mitigation::0",
            source_file="runbook_db_conn_pool_exhaustion.md",
            section_title="Immediate Mitigation",
            service_tags=["inventory-db", "checkout-api"],
            content=f"Mitigation guidance matching query: {query}",
            citation="runbook_db_conn_pool_exhaustion.md#immediate-mitigation",
            rrf_score=0.032786,
            rerank_score=7.42,
            dense_rank=1,
            bm25_rank=1,
        )
        if service_name is not None and service_name not in chunk.service_tags:
            return []
        return [chunk][:top_k]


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
    raise TimeoutError(f"MCP server did not start listening on 127.0.0.1:{port}")


@contextmanager
def _running_mcp_server(
    settings: MCPSettings,
    *,
    retriever: _StubRetriever | None = None,
) -> Iterator[str]:
    server = create_ops_server(settings, retriever=retriever)
    app = server.streamable_http_app()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=settings.mcp_server_port,
        log_level="warning",
    )
    uv_server = uvicorn.Server(config)
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()
    try:
        _wait_for_port(settings.mcp_server_port)
        yield f"http://127.0.0.1:{settings.mcp_server_port}/mcp"
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5.0)


def test_mcp_settings_env_overrides_and_safe_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MCPSettings loads env vars and never hardcodes an approval token."""
    monkeypatch.delenv("REMEDIATION_APPROVAL_TOKEN", raising=False)
    defaults = MCPSettings(_env_file=None)
    assert defaults.remediation_approval_token == ""
    assert defaults.mcp_server_port == 8001

    monkeypatch.setenv("MCP_SERVER_PORT", "9010")
    monkeypatch.setenv("REMEDIATION_APPROVAL_TOKEN", "ephemeral-secret")
    monkeypatch.setenv("AUDIT_LOG_PATH", "custom/audit.json")
    configured = MCPSettings(_env_file=None)
    assert configured.mcp_server_port == 9010
    assert configured.remediation_approval_token == "ephemeral-secret"
    assert configured.audit_log_path == Path("custom/audit.json")


async def test_mcp_tool_discovery_and_end_to_end_queries(tmp_path: Path) -> None:
    """Verify Streamable HTTP tool discovery, metrics, logs, runbooks, and errors."""
    port = _get_free_port()
    settings = MCPSettings(
        _env_file=None,
        mcp_server_host="127.0.0.1",
        mcp_server_port=port,
        mcp_server_url=f"http://127.0.0.1:{port}/mcp",
        telemetry_db_path=TELEMETRY_DB_PATH,
        audit_log_path=tmp_path / "audit_log.json",
        remediation_approval_token=TEST_APPROVAL_TOKEN,
    )

    with _running_mcp_server(settings, retriever=_StubRetriever()) as url:
        async with SentinelOpsMCPClient(server_url=url) as client:
            tools = await client.list_tools()
            tool_names = {tool.name for tool in tools}
            assert tool_names == {
                "query_service_metrics",
                "search_error_logs",
                "search_runbooks",
                "execute_remediation",
            }
            assert all(tool.description for tool in tools)
            assert all("properties" in tool.input_schema for tool in tools)

            # Metrics query over real telemetry DB covering recent fault episode.
            metrics = await client.query_service_metrics("inventory-db", minutes_back=120)
            assert isinstance(metrics, MetricsQueryResponse)
            assert metrics.service_name == "inventory-db"
            assert metrics.sample_count > 0
            assert metrics.anomaly_count > 0
            assert "cache_stampede" in metrics.fault_types_observed
            assert set(metrics.metrics_summary) == {
                "cpu_pct",
                "memory_pct",
                "p95_latency_ms",
                "error_rate_pct",
                "db_conn_pool_pct",
            }

            # Graceful error on invalid service / range (no raw traceback).
            bad_svc = await client.query_service_metrics("nonexistent-svc")
            assert isinstance(bad_svc, ToolErrorResponse)
            assert bad_svc.error_code == "INVALID_SERVICE"
            assert "checkout-api" in bad_svc.recovery_hint

            bad_range = await client.query_service_metrics("checkout-api", minutes_back=0)
            assert isinstance(bad_range, ToolErrorResponse)
            assert bad_range.error_code == "INVALID_RANGE"

            # Correlated JSON log search over real telemetry DB.
            logs = await client.search_error_logs(
                "inventory-db",
                severity="ERROR",
                keyword="POOL_TIMEOUT",
                limit=5,
            )
            assert isinstance(logs, LogSearchResponse)
            assert 1 <= logs.returned_count <= 5
            assert all(entry.level == "ERROR" for entry in logs.logs)
            assert all(entry.service == "inventory-db" for entry in logs.logs)
            assert all("POOL_TIMEOUT" in entry.model_dump_json() for entry in logs.logs)

            bad_sev = await client.search_error_logs("inventory-db", severity="TRACE")
            assert isinstance(bad_sev, ToolErrorResponse)
            assert bad_sev.error_code == "INVALID_SEVERITY"

            bad_limit = await client.search_error_logs("inventory-db", limit=500)
            assert isinstance(bad_limit, ToolErrorResponse)
            assert bad_limit.error_code == "INVALID_LIMIT"

            # Hybrid RAG runbook tool.
            runbooks = await client.search_runbooks(
                "POOL_TIMEOUT connection exhaustion",
                service_name="inventory-db",
                top_k=2,
            )
            assert isinstance(runbooks, RunbookSearchResponse)
            assert runbooks.returned_count == 1
            assert runbooks.chunks[0].citation == (
                "runbook_db_conn_pool_exhaustion.md#immediate-mitigation"
            )

            empty_filtered = await client.search_runbooks(
                "POOL_TIMEOUT",
                service_name="payment-worker",
            )
            assert isinstance(empty_filtered, RunbookSearchResponse)
            assert empty_filtered.returned_count == 0

            bad_query = await client.search_runbooks("   ")
            assert isinstance(bad_query, ToolErrorResponse)
            assert bad_query.error_code == "INVALID_QUERY"

            bad_top_k = await client.search_runbooks("POOL_TIMEOUT", top_k=50)
            assert isinstance(bad_top_k, ToolErrorResponse)
            assert bad_top_k.error_code == "INVALID_TOP_K"


async def test_remediation_authorization_and_audit_logging(tmp_path: Path) -> None:
    """Verify invalid tokens are rejected and authorized actions are audit-logged."""
    audit_path = tmp_path / "audit_log.json"
    port = _get_free_port()
    settings = MCPSettings(
        _env_file=None,
        mcp_server_host="127.0.0.1",
        mcp_server_port=port,
        mcp_server_url=f"http://127.0.0.1:{port}/mcp",
        telemetry_db_path=TELEMETRY_DB_PATH,
        audit_log_path=audit_path,
        remediation_approval_token=TEST_APPROVAL_TOKEN,
    )

    with _running_mcp_server(settings, retriever=_StubRetriever()) as url:
        async with SentinelOpsMCPClient(server_url=url) as client:
            # Missing token rejected.
            empty_tok = await client.execute_remediation(
                action_type="restart_pool",
                target_service="inventory-db",
                parameters={"pool": "primary"},
                approval_token="",
            )
            assert isinstance(empty_tok, ToolErrorResponse)
            assert empty_tok.error_code == "UNAUTHORIZED_ACTION"

            # Wrong token rejected.
            wrong_tok = await client.execute_remediation(
                action_type="flush_cache",
                target_service="checkout-api",
                parameters={"prefix": "catalog:sku:"},
                approval_token="wrong-secret-token",
            )
            assert isinstance(wrong_tok, ToolErrorResponse)
            assert wrong_tok.error_code == "UNAUTHORIZED_ACTION"

            # Validation errors return structured payloads without executing.
            bad_action = await client.execute_remediation(
                action_type="drop_database",
                target_service="inventory-db",
                parameters={},
                approval_token=TEST_APPROVAL_TOKEN,
            )
            assert isinstance(bad_action, ToolErrorResponse)
            assert bad_action.error_code == "INVALID_ACTION"

            bad_replicas = await client.execute_remediation(
                action_type="scale_replicas",
                target_service="checkout-api",
                parameters={"replicas": 0},
                approval_token=TEST_APPROVAL_TOKEN,
            )
            assert isinstance(bad_replicas, ToolErrorResponse)
            assert bad_replicas.error_code == "INVALID_PARAMETERS"

            # Authorized call succeeds and writes audit log.
            authorized = await client.execute_remediation(
                action_type="scale_replicas",
                target_service="checkout-api",
                parameters={"replicas": 6},
                approval_token=TEST_APPROVAL_TOKEN,
            )
            assert isinstance(authorized, RemediationResponse)
            assert authorized.audit_record.status == "executed"
            assert authorized.audit_record.target_service == "checkout-api"
            assert authorized.audit_record.parameters == {"replicas": 6}

    raw_audit = audit_path.read_text(encoding="utf-8")
    # Never leak approval tokens (valid or invalid) into the audit log.
    assert TEST_APPROVAL_TOKEN not in raw_audit
    assert "wrong-secret-token" not in raw_audit

    entries = [RemediationAuditRecord.model_validate(item) for item in json.loads(raw_audit)]
    assert [entry.status for entry in entries] == ["rejected", "rejected", "executed"]
    assert entries[0].token_provided is False
    assert entries[1].token_provided is True
    assert entries[2].token_provided is True


async def test_missing_resources_and_unconfigured_approval_fail_gracefully(tmp_path: Path) -> None:
    """Verify missing DB, missing RAG index, and unset secret return structured errors."""
    port = _get_free_port()
    settings = MCPSettings(
        _env_file=None,
        mcp_server_host="127.0.0.1",
        mcp_server_port=port,
        mcp_server_url=f"http://127.0.0.1:{port}/mcp",
        telemetry_db_path=tmp_path / "missing.db",
        qdrant_db_path=tmp_path / "missing_qdrant",
        audit_log_path=tmp_path / "audit_log.json",
        remediation_approval_token="",
    )

    with _running_mcp_server(settings) as url:
        async with SentinelOpsMCPClient(server_url=url) as client:
            db_err = await client.query_service_metrics("checkout-api")
            assert isinstance(db_err, ToolErrorResponse)
            assert db_err.error_code == "TELEMETRY_DB_MISSING"
            assert "simulator" in db_err.recovery_hint

            log_err = await client.search_error_logs("checkout-api")
            assert isinstance(log_err, ToolErrorResponse)
            assert log_err.error_code == "TELEMETRY_DB_MISSING"

            rag_err = await client.search_runbooks("POOL_TIMEOUT")
            assert isinstance(rag_err, ToolErrorResponse)
            assert rag_err.error_code == "INDEX_NOT_FOUND"
            assert "indexer" in rag_err.recovery_hint

            tok_err = await client.execute_remediation(
                action_type="rollback_deploy",
                target_service="payment-worker",
                parameters={"revision": 12},
                approval_token="any-token",
            )
            assert isinstance(tok_err, ToolErrorResponse)
            assert tok_err.error_code == "APPROVAL_NOT_CONFIGURED"


async def test_mcp_client_error_paths() -> None:
    """Verify client rejects calls when disconnected or pointed at an unreachable server."""
    disconnected = SentinelOpsMCPClient(server_url="http://127.0.0.1:1/mcp")
    with pytest.raises(MCPClientError, match="not connected"):
        await disconnected.list_tools()

    with pytest.raises(MCPClientError, match="Failed to connect"):
        async with SentinelOpsMCPClient(server_url="http://127.0.0.1:1/mcp"):
            pass
