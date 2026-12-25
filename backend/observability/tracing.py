"""OpenTelemetry-compatible incident tracing with optional Langfuse export and JSONL fallback."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode, Tracer

from backend.observability.config import ObservabilitySettings, get_observability_settings
from backend.observability.schemas import (
    ExportBackend,
    IncidentTelemetrySummary,
    SpanAttributeValue,
    SpanRecord,
    SpanStatus,
)

logger = logging.getLogger(__name__)

_JSONL_LOCK = threading.Lock()


class TraceExporterProtocol(Protocol):
    """Protocol implemented by optional external trace exporters such as Langfuse."""

    def export(self, summary: IncidentTelemetrySummary) -> None:
        """Export a finalized incident telemetry summary."""
        ...


class LangfuseTraceExporter:
    """Optional Langfuse exporter activated only when Langfuse credentials are configured."""

    def __init__(self, settings: ObservabilitySettings) -> None:
        from langfuse import Langfuse  # type: ignore[import-not-found]

        self._client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )

    def export(self, summary: IncidentTelemetrySummary) -> None:
        """Publish an incident trace and span metadata to Langfuse."""
        trace_obj = self._client.trace(
            id=summary.trace_id,
            name=f"sentinelops.incident.{summary.incident_id}",
            metadata={
                "incident_id": summary.incident_id,
                "status": summary.status,
                "total_latency_ms": summary.total_latency_ms,
                "p95_tool_latency_ms": summary.p95_tool_latency_ms,
                "estimated_cost_usd": summary.estimated_cost_usd,
            },
        )
        for span in summary.spans:
            trace_obj.span(
                name=span.name,
                metadata={
                    "tool_name": span.tool_name,
                    "latency_ms": span.latency_ms,
                    "status": span.status,
                    "input_tokens": span.input_tokens,
                    "output_tokens": span.output_tokens,
                    **span.attributes,
                },
            )
        self._client.flush()


def compute_p95(values: list[float]) -> float:
    """Compute the 95th percentile using deterministic linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    position = 0.95 * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    interpolated = ordered[lower] * (1.0 - weight) + ordered[upper] * weight
    return round(interpolated, 4)


def estimate_cost_usd(
    *,
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m_usd: float,
    output_cost_per_1m_usd: float,
) -> float:
    """Compute estimated USD cost from token counts and per-1M token pricing."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    cost = (input_tokens / 1_000_000.0) * input_cost_per_1m_usd + (
        output_tokens / 1_000_000.0
    ) * output_cost_per_1m_usd
    return round(cost, 8)


def append_trace_jsonl(summary: IncidentTelemetrySummary, jsonl_path: Path | str) -> Path:
    """Append a finalized telemetry summary as one structured JSONL line."""
    target = Path(jsonl_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = summary.model_dump_json() + "\n"
    with _JSONL_LOCK, target.open("a", encoding="utf-8") as handle:
        handle.write(line)
    return target


def _try_build_langfuse_exporter(
    settings: ObservabilitySettings,
) -> TraceExporterProtocol | None:
    """Attempt to initialize Langfuse only when credentials and SDK are present."""
    if not settings.langfuse_enabled:
        return None
    try:
        return LangfuseTraceExporter(settings)
    except Exception as exc:
        logger.warning("Langfuse unavailable (%s); falling back to local JSONL tracing", exc)
        return None


class IncidentTracer:
    """Collects OpenTelemetry spans, latency percentiles, and token costs per incident."""

    def __init__(
        self,
        incident_id: str,
        *,
        settings: ObservabilitySettings | None = None,
        exporter: TraceExporterProtocol | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        cleaned_id = incident_id.strip()
        if not cleaned_id:
            raise ValueError("incident_id must not be empty")

        self._incident_id = cleaned_id
        self._settings = settings if settings is not None else get_observability_settings()
        self._tracer: Tracer = tracer or trace.get_tracer(self._settings.otel_service_name)
        self._exporter: TraceExporterProtocol | None = (
            exporter if exporter is not None else _try_build_langfuse_exporter(self._settings)
        )
        self._started_at = time.perf_counter()
        self._spans: list[SpanRecord] = []
        self._input_tokens = 0
        self._output_tokens = 0
        self._trace_id = f"{time.time_ns():032x}"[-32:]

    @property
    def incident_id(self) -> str:
        """Incident identifier associated with this tracer."""
        return self._incident_id

    @property
    def spans(self) -> list[SpanRecord]:
        """Snapshot of recorded spans in completion order."""
        return list(self._spans)

    def record_token_usage(self, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Accumulate LLM input and output tokens for this incident."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts must be non-negative")
        self._input_tokens += input_tokens
        self._output_tokens += output_tokens

    @contextmanager
    def span(
        self,
        name: str,
        *,
        tool_name: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        attributes: dict[str, SpanAttributeValue] | None = None,
    ) -> Iterator[dict[str, SpanAttributeValue]]:
        """Record a timed OpenTelemetry span and capture tool/token metadata."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts must be non-negative")

        span_attrs: dict[str, SpanAttributeValue] = dict(attributes or {})
        span_attrs["incident_id"] = self._incident_id
        if tool_name is not None:
            span_attrs["tool_name"] = tool_name

        started = time.perf_counter()
        span_status: SpanStatus = "ok"

        with self._tracer.start_as_current_span(name) as otel_span:
            for key, value in span_attrs.items():
                otel_span.set_attribute(key, value)
            try:
                yield span_attrs
            except Exception as exc:
                span_status = "error"
                span_attrs["error_type"] = type(exc).__name__
                otel_span.set_status(Status(StatusCode.ERROR, str(exc)))
                otel_span.record_exception(exc)
                raise
            finally:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 4)
                otel_ctx = otel_span.get_span_context()
                trace_id = f"{otel_ctx.trace_id:032x}" if otel_ctx.trace_id != 0 else self._trace_id
                span_id = (
                    f"{otel_ctx.span_id:016x}"
                    if otel_ctx.span_id != 0
                    else f"{time.perf_counter_ns():016x}"[-16:]
                )
                if otel_ctx.trace_id != 0:
                    self._trace_id = trace_id
                self._input_tokens += input_tokens
                self._output_tokens += output_tokens
                self._spans.append(
                    SpanRecord(
                        name=name,
                        trace_id=trace_id,
                        span_id=span_id,
                        latency_ms=elapsed_ms,
                        tool_name=tool_name,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        status=span_status,
                        attributes=span_attrs,
                    )
                )

    def finalize(self, *, status: str = "completed") -> IncidentTelemetrySummary:
        """Compute summary metrics and export to Langfuse or fall back to local JSONL."""
        total_latency_ms = round((time.perf_counter() - self._started_at) * 1000.0, 4)
        tool_latencies = [s.latency_ms for s in self._spans if s.tool_name is not None]
        p95_tool_latency_ms = compute_p95(tool_latencies)
        cost_usd = estimate_cost_usd(
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            input_cost_per_1m_usd=self._settings.input_token_cost_per_1m_usd,
            output_cost_per_1m_usd=self._settings.output_token_cost_per_1m_usd,
        )

        export_backend: ExportBackend = "jsonl"
        summary = IncidentTelemetrySummary(
            incident_id=self._incident_id,
            trace_id=self._trace_id,
            timestamp=datetime.now(tz=UTC),
            status=status,
            export_backend=export_backend,
            total_latency_ms=total_latency_ms,
            p95_tool_latency_ms=p95_tool_latency_ms,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_tokens=self._input_tokens + self._output_tokens,
            estimated_cost_usd=cost_usd,
            spans=list(self._spans),
        )

        if self._exporter is not None:
            try:
                self._exporter.export(summary)
                export_backend = "langfuse"
                return summary.model_copy(update={"export_backend": export_backend})
            except Exception as exc:
                logger.warning("Trace export failed (%s); falling back to JSONL", exc)

        append_trace_jsonl(summary, self._settings.traces_jsonl_path)
        return summary
