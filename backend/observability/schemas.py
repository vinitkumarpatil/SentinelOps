"""Pydantic v2 schemas for traces, spans, and per-incident cost/latency telemetry."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ExportBackend = Literal["langfuse", "jsonl"]
SpanStatus = Literal["ok", "error"]
SpanAttributeValue = str | int | float | bool


class SpanRecord(BaseModel):
    """Structured record captured for one OpenTelemetry span."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    span_id: str = Field(min_length=1)
    latency_ms: float = Field(ge=0.0)
    tool_name: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    status: SpanStatus = "ok"
    attributes: dict[str, SpanAttributeValue] = Field(default_factory=dict)


class IncidentTelemetrySummary(BaseModel):
    """Per-incident telemetry and cost summary emitted to Langfuse or local JSONL."""

    model_config = ConfigDict(frozen=True)

    incident_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    status: str = Field(min_length=1)
    export_backend: ExportBackend
    total_latency_ms: float = Field(ge=0.0)
    p95_tool_latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    spans: list[SpanRecord] = Field(default_factory=list)
