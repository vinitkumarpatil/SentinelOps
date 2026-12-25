"""Pydantic v2 request, response, and SSE streaming schemas for FastAPI."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.agents.schemas import (
    DecisionAction,
    HumanDecision,
    IncidentStatus,
    RemediationPlan,
    RootCauseReport,
    TraceEvent,
)
from backend.mcp_servers.schemas import RemediationAuditRecord
from backend.ml.schemas import FaultType, IncidentAlert, ServiceName
from backend.rag.schemas import RetrievedChunk

SSEEventType = Literal[
    "started",
    "trace",
    "citations",
    "hitl_pause",
    "completed",
    "error",
]


class HealthResponse(BaseModel):
    """Container and load-balancer healthcheck payload."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"
    service: str = "sentinelops-api"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class SimulateIncidentRequest(BaseModel):
    """Request body for injecting a fault scenario and starting investigation."""

    fault_type: FaultType
    service_name: ServiceName | None = None


class SimulateIncidentResponse(BaseModel):
    """Immediate response returned when a simulated incident investigation begins."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(min_length=1)
    status: IncidentStatus
    fault_type: FaultType
    alert: IncidentAlert
    stream_url: str = Field(min_length=1)


class DecisionRequest(BaseModel):
    """Human-in-the-loop approval or rejection payload."""

    decision: DecisionAction
    comment: str | None = Field(default=None, max_length=1000)
    operator_id: str | None = Field(default="mission-control-operator", max_length=120)


class DecisionResponse(BaseModel):
    """Response returned after resuming a paused LangGraph thread."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(min_length=1)
    status: IncidentStatus
    decision: HumanDecision
    remediation_summary: str | None = None
    error_message: str | None = None
    trace_events: list[TraceEvent] = Field(default_factory=list)


class SSEEventPayload(BaseModel):
    """Structured event serialized over Server-Sent Events (SSE)."""

    model_config = ConfigDict(frozen=True)

    event_type: SSEEventType
    thread_id: str = Field(min_length=1)
    status: IncidentStatus
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    trace_event: TraceEvent | None = None
    citations: list[RetrievedChunk] = Field(default_factory=list)
    root_cause_report: RootCauseReport | None = None
    remediation_plan: RemediationPlan | None = None
    message: str | None = None
    tokens_used: int = Field(default=0, ge=0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class MetricsOverviewResponse(BaseModel):
    """Operational metrics snapshot returned by `GET /api/metrics/overview`."""

    model_config = ConfigDict(frozen=True)

    total_incidents_traced: int = Field(ge=0)
    mean_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    total_tokens: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    cost_per_1000_incidents_usd: float = Field(ge=0.0)
    telemetry_total_rows: int = Field(ge=0)
    telemetry_anomaly_rows: int = Field(ge=0)
    model_precision: float | None = None
    model_recall: float | None = None
    model_f1: float | None = None
    recent_audit_logs: list[RemediationAuditRecord] = Field(default_factory=list)
