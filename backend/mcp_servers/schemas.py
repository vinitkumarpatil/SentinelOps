"""Pydantic v2 schemas for SentinelOps MCP tool inputs, outputs, and errors."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.ml.schemas import LogAttributeValue, LogLevel, ServiceName, StructuredLogEntry
from backend.rag.schemas import RetrievedChunk

RemediationAction = Literal[
    "restart_pool",
    "scale_replicas",
    "flush_cache",
    "rollback_deploy",
]
REMEDIATION_ACTIONS: tuple[RemediationAction, ...] = (
    "restart_pool",
    "scale_replicas",
    "flush_cache",
    "rollback_deploy",
)

AuditStatus = Literal["executed", "rejected"]
ParamValue = LogAttributeValue


class ToolErrorResponse(BaseModel):
    """Structured MCP error payload with recovery hint instead of raw tracebacks."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[False] = False
    error_code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    recovery_hint: str = Field(min_length=1)
    details: dict[str, ParamValue] = Field(default_factory=dict)


class MetricSummary(BaseModel):
    """Aggregate summary statistics for a single telemetry metric."""

    model_config = ConfigDict(frozen=True)

    latest: float
    mean: float
    min: float
    max: float


class MetricPoint(BaseModel):
    """Compact telemetry observation returned in trend responses."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    cpu_pct: float
    memory_pct: float
    p95_latency_ms: float
    error_rate_pct: float
    db_conn_pool_pct: float
    is_anomaly: bool
    fault_type: str | None = None


class MetricsQueryResponse(BaseModel):
    """Structured response for `query_service_metrics`."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[True] = True
    service_name: ServiceName
    minutes_back: int = Field(ge=1)
    window_start: datetime
    window_end: datetime
    sample_count: int = Field(ge=0)
    anomaly_count: int = Field(ge=0)
    anomaly_rate_pct: float = Field(ge=0.0, le=100.0)
    fault_types_observed: list[str] = Field(default_factory=list)
    metrics_summary: dict[str, MetricSummary]
    recent_points: list[MetricPoint] = Field(default_factory=list)


class LogSearchResponse(BaseModel):
    """Structured response for `search_error_logs`."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[True] = True
    service_name: ServiceName
    severity: LogLevel
    keyword: str | None = None
    returned_count: int = Field(ge=0)
    logs: list[StructuredLogEntry] = Field(default_factory=list)


class RunbookSearchResponse(BaseModel):
    """Structured response for `search_runbooks`."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[True] = True
    query: str
    service_name: str | None = None
    returned_count: int = Field(ge=0)
    chunks: list[RetrievedChunk] = Field(default_factory=list)


class RemediationAuditRecord(BaseModel):
    """Immutable audit log record persisted to `data/audit_log.json`."""

    model_config = ConfigDict(frozen=True)

    audit_id: str = Field(min_length=1)
    timestamp: datetime
    action_type: RemediationAction
    target_service: ServiceName
    parameters: dict[str, ParamValue] = Field(default_factory=dict)
    status: AuditStatus
    token_provided: bool
    reason: str = Field(min_length=1)
    message: str = Field(min_length=1)


class RemediationResponse(BaseModel):
    """Structured response for an authorized `execute_remediation` call."""

    model_config = ConfigDict(frozen=True)

    ok: Literal[True] = True
    audit_record: RemediationAuditRecord
    summary: str = Field(min_length=1)


class MCPToolInfo(BaseModel):
    """Metadata discovered dynamically via MCP `list_tools()`."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    description: str
    input_schema: dict[str, object] = Field(default_factory=dict)


class MCPToolCallResult(BaseModel):
    """Generic result wrapper returned by `SentinelOpsMCPClient.call_tool()`."""

    model_config = ConfigDict(frozen=True)

    tool_name: str = Field(min_length=1)
    is_error: bool
    raw_text: str
