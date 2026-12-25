"""FastMCP Streamable HTTP server exposing SentinelOps observability and remediation tools."""

from __future__ import annotations

import json
import logging
import sqlite3
import tempfile
import threading
import uuid
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from mcp.server.fastmcp import FastMCP

from backend.mcp_servers.auth import verify_approval_token
from backend.mcp_servers.config import MCPSettings, get_mcp_settings
from backend.mcp_servers.schemas import (
    REMEDIATION_ACTIONS,
    LogSearchResponse,
    MetricPoint,
    MetricsQueryResponse,
    MetricSummary,
    ParamValue,
    RemediationAuditRecord,
    RemediationResponse,
    RunbookSearchResponse,
    ToolErrorResponse,
)
from backend.ml.schemas import SERVICE_NAMES, LogLevel, ServiceName, StructuredLogEntry
from backend.rag.indexer import load_bm25_index
from backend.rag.retriever import HybridRetriever
from backend.rag.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

_VALID_SEVERITIES: tuple[LogLevel, ...] = ("INFO", "WARN", "ERROR")
_MAX_MINUTES_BACK = 10_080
_MAX_LOG_LIMIT = 200
_MAX_RUNBOOK_TOP_K = 15
_MAX_RECENT_POINTS = 60
_METRIC_COLS: tuple[str, ...] = (
    "cpu_pct",
    "memory_pct",
    "p95_latency_ms",
    "error_rate_pct",
    "db_conn_pool_pct",
)


class RunbookRetrieverProtocol(Protocol):
    """Protocol satisfied by `HybridRetriever` and test doubles."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        top_n: int = 15,
        service_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-`k` ranked runbook chunks."""
        ...


def _parse_utc_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string into timezone-aware UTC."""
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _append_audit_record(
    audit_log_path: Path,
    record: RemediationAuditRecord,
    lock: threading.Lock,
) -> None:
    """Atomically append a remediation audit entry to the JSON audit log."""
    with lock:
        audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict[str, object]] = []
        if audit_log_path.is_file():
            raw_text = audit_log_path.read_text(encoding="utf-8").strip()
            if raw_text:
                loaded = json.loads(raw_text)
                if not isinstance(loaded, list):
                    raise ValueError(f"Audit log at {audit_log_path} is not a JSON list")
                existing = loaded

        existing.append(record.model_dump(mode="json"))
        serialized = json.dumps(existing, indent=2) + "\n"

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=audit_log_path.parent,
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_file.write(serialized)
            tmp_path = Path(tmp_file.name)
        tmp_path.replace(audit_log_path)


def _validate_service(service_name: str) -> tuple[ServiceName | None, ToolErrorResponse | None]:
    """Validate service name against supported SentinelOps microservices."""
    cleaned = service_name.strip().lower()
    if cleaned not in SERVICE_NAMES:
        return None, ToolErrorResponse(
            error_code="INVALID_SERVICE",
            message=f"Unknown service_name '{service_name}'.",
            recovery_hint=f"Use one of the valid services: {', '.join(SERVICE_NAMES)}.",
            details={"provided_service": service_name},
        )
    return cleaned, None


def _summarize_metric(values: list[float]) -> MetricSummary:
    """Compute summary statistics over a non-empty list of numeric values."""
    return MetricSummary(
        latest=round(values[-1], 3),
        mean=round(sum(values) / len(values), 3),
        min=round(min(values), 3),
        max=round(max(values), 3),
    )


def create_ops_server(
    settings: MCPSettings | None = None,
    *,
    retriever: RunbookRetrieverProtocol | None = None,
) -> FastMCP:
    """Create and configure the SentinelOps FastMCP Streamable HTTP server."""
    cfg = settings if settings is not None else get_mcp_settings()
    audit_lock = threading.Lock()
    retriever_lock = threading.Lock()
    cached_retriever: dict[str, RunbookRetrieverProtocol] = {}
    if retriever is not None:
        cached_retriever["instance"] = retriever

    def _get_retriever() -> RunbookRetrieverProtocol:
        with retriever_lock:
            existing = cached_retriever.get("instance")
            if existing is not None:
                return existing
            # Validate BM25 artifact exists before loading heavy embedding models.
            load_bm25_index(cfg.qdrant_db_path)
            instance = HybridRetriever(
                qdrant_db_path=cfg.qdrant_db_path,
                collection_name=cfg.qdrant_collection_name,
            )
            cached_retriever["instance"] = instance
            return instance

    mcp = FastMCP(
        name="sentinelops-ops-server",
        instructions=(
            "SentinelOps incident intelligence MCP server providing read-only telemetry "
            "and log queries, hybrid runbook retrieval, and approval-gated remediations."
        ),
        host=cfg.mcp_server_host,
        port=cfg.mcp_server_port,
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
    )

    @mcp.tool()
    def query_service_metrics(
        service_name: str,
        minutes_back: int = 30,
    ) -> MetricsQueryResponse | ToolErrorResponse:
        """Query telemetry trends and anomaly statistics for a microservice.

        Args:
            service_name: Target service (`checkout-api`, `payment-worker`, or `inventory-db`).
            minutes_back: Lookback window in minutes anchored to the latest recorded sample.
        """
        valid_service, err = _validate_service(service_name)
        if err is not None or valid_service is None:
            return err or ToolErrorResponse(
                error_code="INVALID_SERVICE",
                message="Invalid service name.",
                recovery_hint=f"Use one of: {', '.join(SERVICE_NAMES)}.",
            )

        if minutes_back < 1 or minutes_back > _MAX_MINUTES_BACK:
            return ToolErrorResponse(
                error_code="INVALID_RANGE",
                message=f"minutes_back must be between 1 and {_MAX_MINUTES_BACK}.",
                recovery_hint="Retry with a positive lookback such as minutes_back=30 or 60.",
                details={"minutes_back": minutes_back},
            )

        if not cfg.telemetry_db_path.is_file():
            return ToolErrorResponse(
                error_code="TELEMETRY_DB_MISSING",
                message=f"Telemetry database not found at '{cfg.telemetry_db_path}'.",
                recovery_hint="Run `uv run python -m backend.ml.simulator` to generate telemetry.",
            )

        try:
            with closing(sqlite3.connect(cfg.telemetry_db_path)) as conn:
                conn.row_factory = sqlite3.Row
                latest_row = conn.execute(
                    "SELECT MAX(timestamp) AS max_ts FROM telemetry WHERE service_name = ?",
                    (valid_service,),
                ).fetchone()
                if latest_row is None or latest_row["max_ts"] is None:
                    return ToolErrorResponse(
                        error_code="NO_TELEMETRY_DATA",
                        message=f"No telemetry rows found for service '{valid_service}'.",
                        recovery_hint=(
                            "Regenerate telemetry using `python -m backend.ml.simulator`."
                        ),
                    )

                window_end = _parse_utc_timestamp(str(latest_row["max_ts"]))
                window_start = window_end - timedelta(minutes=minutes_back)

                rows = conn.execute(
                    """
                    SELECT
                        timestamp,
                        cpu_pct,
                        memory_pct,
                        p95_latency_ms,
                        error_rate_pct,
                        db_conn_pool_pct,
                        is_anomaly,
                        fault_type
                    FROM telemetry
                    WHERE service_name = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp ASC
                    """,
                    (valid_service, window_start.isoformat(), window_end.isoformat()),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.exception("SQLite error querying metrics for %s", valid_service)
            return ToolErrorResponse(
                error_code="DATABASE_ERROR",
                message=f"Failed to query telemetry database: {exc}",
                recovery_hint="Verify SQLite file integrity or re-run the telemetry simulator.",
            )

        if not rows:
            return ToolErrorResponse(
                error_code="NO_TELEMETRY_DATA",
                message=f"No telemetry rows found in the requested {minutes_back}m window.",
                recovery_hint="Increase minutes_back (e.g., 60 or 180) and retry.",
            )

        series_by_metric: dict[str, list[float]] = {col: [] for col in _METRIC_COLS}
        anomaly_count = 0
        fault_types: set[str] = set()
        points: list[MetricPoint] = []

        for row in rows:
            is_anom = bool(row["is_anomaly"])
            fault_type = str(row["fault_type"]) if row["fault_type"] is not None else None
            if is_anom:
                anomaly_count += 1
            if fault_type is not None:
                fault_types.add(fault_type)
            for col in _METRIC_COLS:
                series_by_metric[col].append(float(row[col]))
            points.append(
                MetricPoint(
                    timestamp=_parse_utc_timestamp(str(row["timestamp"])),
                    cpu_pct=float(row["cpu_pct"]),
                    memory_pct=float(row["memory_pct"]),
                    p95_latency_ms=float(row["p95_latency_ms"]),
                    error_rate_pct=float(row["error_rate_pct"]),
                    db_conn_pool_pct=float(row["db_conn_pool_pct"]),
                    is_anomaly=is_anom,
                    fault_type=fault_type,
                )
            )

        sample_count = len(rows)
        return MetricsQueryResponse(
            service_name=valid_service,
            minutes_back=minutes_back,
            window_start=window_start,
            window_end=window_end,
            sample_count=sample_count,
            anomaly_count=anomaly_count,
            anomaly_rate_pct=round((anomaly_count / sample_count) * 100.0, 2),
            fault_types_observed=sorted(fault_types),
            metrics_summary={
                col: _summarize_metric(vals) for col, vals in series_by_metric.items()
            },
            recent_points=points[-_MAX_RECENT_POINTS:],
        )

    @mcp.tool()
    def search_error_logs(
        service_name: str,
        severity: str = "ERROR",
        keyword: str | None = None,
        limit: int = 20,
    ) -> LogSearchResponse | ToolErrorResponse:
        """Retrieve correlated structured JSON logs for a service.

        Args:
            service_name: Target service (`checkout-api`, `payment-worker`, or `inventory-db`).
            severity: Log level filter (`INFO`, `WARN`, or `ERROR`).
            keyword: Optional case-insensitive substring filter over the JSON log payload.
            limit: Maximum number of newest-first log entries to return (1..200).
        """
        valid_service, err = _validate_service(service_name)
        if err is not None or valid_service is None:
            return err or ToolErrorResponse(
                error_code="INVALID_SERVICE",
                message="Invalid service name.",
                recovery_hint=f"Use one of: {', '.join(SERVICE_NAMES)}.",
            )

        normalized_severity = severity.strip().upper()
        if normalized_severity not in _VALID_SEVERITIES:
            return ToolErrorResponse(
                error_code="INVALID_SEVERITY",
                message=f"Unsupported severity '{severity}'.",
                recovery_hint=f"Use one of: {', '.join(_VALID_SEVERITIES)}.",
                details={"severity": severity},
            )
        valid_severity = normalized_severity

        if limit < 1 or limit > _MAX_LOG_LIMIT:
            return ToolErrorResponse(
                error_code="INVALID_LIMIT",
                message=f"limit must be between 1 and {_MAX_LOG_LIMIT}.",
                recovery_hint="Retry with limit=20 or another value in 1..200.",
                details={"limit": limit},
            )

        if not cfg.telemetry_db_path.is_file():
            return ToolErrorResponse(
                error_code="TELEMETRY_DB_MISSING",
                message=f"Telemetry database not found at '{cfg.telemetry_db_path}'.",
                recovery_hint="Run `uv run python -m backend.ml.simulator` to generate logs.",
            )

        cleaned_keyword = keyword.strip() if keyword is not None and keyword.strip() else None
        sql = "SELECT log_json FROM logs WHERE service_name = ? AND level = ?"
        params: list[str | int] = [valid_service, valid_severity]
        if cleaned_keyword is not None:
            sql += " AND LOWER(log_json) LIKE ?"
            params.append(f"%{cleaned_keyword.lower()}%")
        sql += " ORDER BY timestamp DESC, id DESC LIMIT ?"
        params.append(limit)

        try:
            with closing(sqlite3.connect(cfg.telemetry_db_path)) as conn:
                rows = conn.execute(sql, params).fetchall()
            parsed_logs = [StructuredLogEntry.model_validate_json(str(row[0])) for row in rows]
        except sqlite3.Error as exc:
            logger.exception("SQLite error searching logs for %s", valid_service)
            return ToolErrorResponse(
                error_code="DATABASE_ERROR",
                message=f"Failed to query logs database: {exc}",
                recovery_hint="Verify SQLite file integrity or re-run the telemetry simulator.",
            )
        except ValueError as exc:
            logger.exception("Malformed JSON log payload for %s", valid_service)
            return ToolErrorResponse(
                error_code="CORRUPT_LOG_ENTRY",
                message=f"Stored log payload failed validation: {exc}",
                recovery_hint="Regenerate logs using `python -m backend.ml.simulator`.",
            )

        return LogSearchResponse(
            service_name=valid_service,
            severity=valid_severity,
            keyword=cleaned_keyword,
            returned_count=len(parsed_logs),
            logs=parsed_logs,
        )

    @mcp.tool()
    def search_runbooks(
        query: str,
        service_name: str | None = None,
        top_k: int = 4,
    ) -> RunbookSearchResponse | ToolErrorResponse:
        """Search engineering runbooks and postmortems using Stage 2 Hybrid RAG.

        Args:
            query: Natural-language symptoms or exact error codes (e.g., `POOL_TIMEOUT`).
            service_name: Optional service metadata filter (e.g., `inventory-db`).
            top_k: Number of reranked cited chunks to return (1..15).
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            return ToolErrorResponse(
                error_code="INVALID_QUERY",
                message="Search query must not be empty.",
                recovery_hint="Provide incident symptoms or an error code such as `POOL_TIMEOUT`.",
            )

        if top_k < 1 or top_k > _MAX_RUNBOOK_TOP_K:
            return ToolErrorResponse(
                error_code="INVALID_TOP_K",
                message=f"top_k must be between 1 and {_MAX_RUNBOOK_TOP_K}.",
                recovery_hint="Retry with top_k=4 or another integer between 1 and 15.",
                details={"top_k": top_k},
            )

        normalized_service = (
            service_name.strip().lower()
            if service_name is not None and service_name.strip()
            else None
        )

        try:
            active_retriever = _get_retriever()
            chunks = active_retriever.retrieve(
                cleaned_query,
                top_k=top_k,
                service_name=normalized_service,
            )
        except FileNotFoundError as exc:
            return ToolErrorResponse(
                error_code="INDEX_NOT_FOUND",
                message=str(exc),
                recovery_hint="Run `uv run python -m backend.rag.indexer` to build the RAG index.",
            )
        except Exception as exc:  # pragma: no cover - defensive boundary
            logger.exception("Runbook retrieval failed")
            return ToolErrorResponse(
                error_code="RETRIEVAL_ERROR",
                message=f"Hybrid runbook retrieval failed: {exc}",
                recovery_hint="Check Qdrant index health or rebuild with `backend.rag.indexer`.",
            )

        return RunbookSearchResponse(
            query=cleaned_query,
            service_name=normalized_service,
            returned_count=len(chunks),
            chunks=chunks,
        )

    @mcp.tool()
    def execute_remediation(
        action_type: str,
        target_service: str,
        parameters: dict[str, ParamValue],
        approval_token: str,
    ) -> RemediationResponse | ToolErrorResponse:
        """Execute a simulated mutating remediation action gated by an approval token.

        Args:
            action_type: One of `restart_pool`, `scale_replicas`, `flush_cache`, `rollback_deploy`.
            target_service: Target microservice name.
            parameters: Action-specific JSON scalar parameters (e.g., `{"replicas": 6}`).
            approval_token: Required non-empty human-approval token matching server config.
        """
        cleaned_action = action_type.strip().lower()
        if cleaned_action not in REMEDIATION_ACTIONS:
            return ToolErrorResponse(
                error_code="INVALID_ACTION",
                message=f"Unsupported action_type '{action_type}'.",
                recovery_hint=f"Use one of: {', '.join(REMEDIATION_ACTIONS)}.",
                details={"action_type": action_type},
            )
        valid_action = cleaned_action

        valid_service, err = _validate_service(target_service)
        if err is not None or valid_service is None:
            return err or ToolErrorResponse(
                error_code="INVALID_SERVICE",
                message="Invalid target_service.",
                recovery_hint=f"Use one of: {', '.join(SERVICE_NAMES)}.",
            )

        if valid_action == "scale_replicas" and "replicas" in parameters:
            replicas = parameters["replicas"]
            if (
                isinstance(replicas, bool)
                or not isinstance(replicas, int)
                or not (1 <= replicas <= 50)
            ):
                return ToolErrorResponse(
                    error_code="INVALID_PARAMETERS",
                    message="Parameter 'replicas' must be an integer between 1 and 50.",
                    recovery_hint="Pass parameters such as {'replicas': 4}.",
                )

        now = datetime.now(tz=UTC)
        provided = approval_token.strip()
        expected = cfg.remediation_approval_token

        if not expected:
            rejected = RemediationAuditRecord(
                audit_id=uuid.uuid4().hex,
                timestamp=now,
                action_type=valid_action,
                target_service=valid_service,
                parameters=parameters,
                status="rejected",
                token_provided=bool(provided),
                reason="server_approval_token_unconfigured",
                message="Remediation blocked: server REMEDIATION_APPROVAL_TOKEN is not configured.",
            )
            _append_audit_record(cfg.audit_log_path, rejected, audit_lock)
            return ToolErrorResponse(
                error_code="APPROVAL_NOT_CONFIGURED",
                message="Server REMEDIATION_APPROVAL_TOKEN is not configured.",
                recovery_hint="Set REMEDIATION_APPROVAL_TOKEN in `.env` or environment variables.",
            )

        if not verify_approval_token(
            provided=provided,
            secret=expected,
            action_type=valid_action,
            target_service=valid_service,
        ):
            rejected = RemediationAuditRecord(
                audit_id=uuid.uuid4().hex,
                timestamp=now,
                action_type=valid_action,
                target_service=valid_service,
                parameters=parameters,
                status="rejected",
                token_provided=bool(provided),
                reason="invalid_approval_token",
                message=(
                    f"Unauthorized attempt to execute '{valid_action}' on '{valid_service}' "
                    "was rejected."
                ),
            )
            _append_audit_record(cfg.audit_log_path, rejected, audit_lock)
            return ToolErrorResponse(
                error_code="UNAUTHORIZED_ACTION",
                message="Remediation rejected: missing or invalid approval_token.",
                recovery_hint=(
                    "Obtain a valid human-approval token matching REMEDIATION_APPROVAL_TOKEN "
                    "and retry."
                ),
                details={"action_type": valid_action, "target_service": valid_service},
            )

        record = RemediationAuditRecord(
            audit_id=uuid.uuid4().hex,
            timestamp=now,
            action_type=valid_action,
            target_service=valid_service,
            parameters=parameters,
            status="executed",
            token_provided=True,
            reason="approval_token_verified",
            message=(
                f"Simulated remediation '{valid_action}' executed successfully on "
                f"'{valid_service}'."
            ),
        )
        try:
            _append_audit_record(cfg.audit_log_path, record, audit_lock)
        except (OSError, ValueError) as exc:
            logger.exception("Failed writing audit log")
            return ToolErrorResponse(
                error_code="AUDIT_LOG_ERROR",
                message=f"Failed to persist audit record: {exc}",
                recovery_hint="Ensure AUDIT_LOG_PATH is writable and contains valid JSON.",
            )

        return RemediationResponse(
            audit_record=record,
            summary=record.message,
        )

    return mcp


def main() -> None:
    """Run the SentinelOps FastMCP server over Streamable HTTP."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_mcp_settings()
    server = create_ops_server(settings)
    logger.info(
        "Starting SentinelOps MCP server on http://%s:%d/mcp",
        settings.mcp_server_host,
        settings.mcp_server_port,
    )
    server.run(transport="streamable-http")


if __name__ == "__main__":
    main()
