"""Unit tests for OpenTelemetry-compatible tracing, cost telemetry, and JSONL fallback."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from backend.observability.config import ObservabilitySettings
from backend.observability.schemas import IncidentTelemetrySummary
from backend.observability.tracing import IncidentTracer, compute_p95, estimate_cost_usd


class _RecordingExporter:
    """In-memory stub simulating a Langfuse exporter."""

    def __init__(self, *, should_fail: bool = False) -> None:
        self.exported: list[IncidentTelemetrySummary] = []
        self._should_fail = should_fail

    def export(self, summary: IncidentTelemetrySummary) -> None:
        if self._should_fail:
            raise RuntimeError("Simulated Langfuse outage")
        self.exported.append(summary)


def test_observability_settings_and_cost_math(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify env configuration, Langfuse gating, percentile, and cost calculations."""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    defaults = ObservabilitySettings(_env_file=None)
    assert defaults.langfuse_enabled is False

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    enabled = ObservabilitySettings(_env_file=None)
    assert enabled.langfuse_enabled is True

    assert compute_p95([]) == 0.0
    assert compute_p95([12.5]) == 12.5
    assert compute_p95([10.0, 20.0, 30.0, 40.0, 100.0]) == pytest.approx(88.0)

    cost = estimate_cost_usd(
        input_tokens=100_000,
        output_tokens=20_000,
        input_cost_per_1m_usd=0.30,
        output_cost_per_1m_usd=2.50,
    )
    assert cost == pytest.approx(0.08)

    with pytest.raises(ValueError, match="non-negative"):
        estimate_cost_usd(
            input_tokens=-1,
            output_tokens=0,
            input_cost_per_1m_usd=0.30,
            output_cost_per_1m_usd=2.50,
        )


def test_incident_tracer_jsonl_fallback_and_otel_spans(tmp_path: Path) -> None:
    """Verify OTel span recording and graceful JSONL fallback without Langfuse keys."""
    jsonl_path = tmp_path / "traces.jsonl"
    memory_exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
    otel_tracer = provider.get_tracer("sentinelops-test")

    settings = ObservabilitySettings(
        _env_file=None,
        traces_jsonl_path=jsonl_path,
        langfuse_public_key="",
        langfuse_secret_key="",
    )
    tracer = IncidentTracer("inc-obs-01", settings=settings, tracer=otel_tracer)

    with tracer.span("mcp.metrics", tool_name="query_service_metrics"):
        time.sleep(0.005)
    with tracer.span("llm.triage", input_tokens=400, output_tokens=150):
        pass
    with (
        pytest.raises(RuntimeError, match="tool boom"),
        tracer.span("mcp.logs", tool_name="search_error_logs"),
    ):
        raise RuntimeError("tool boom")

    tracer.record_token_usage(input_tokens=100, output_tokens=50)
    summary = tracer.finalize(status="FAILED")

    assert summary.export_backend == "jsonl"
    assert summary.input_tokens == 500
    assert summary.output_tokens == 200
    assert summary.total_tokens == 700
    assert summary.total_latency_ms > 0.0
    assert summary.p95_tool_latency_ms > 0.0
    assert summary.estimated_cost_usd > 0.0
    assert len(summary.spans) == 3
    assert summary.spans[2].status == "error"
    assert len(memory_exporter.get_finished_spans()) == 3

    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = IncidentTelemetrySummary.model_validate_json(lines[0])
    assert parsed.incident_id == "inc-obs-01"


def test_incident_tracer_langfuse_exporter_and_failure_fallback(tmp_path: Path) -> None:
    """Verify exporter receives summaries and falls back to JSONL on exporter failure."""
    jsonl_path = tmp_path / "traces.jsonl"
    settings = ObservabilitySettings(_env_file=None, traces_jsonl_path=jsonl_path)

    ok_exporter = _RecordingExporter()
    tracer_ok = IncidentTracer("inc-lf-ok", settings=settings, exporter=ok_exporter)
    with tracer_ok.span("step.ok", input_tokens=100, output_tokens=20):
        pass
    summary_ok = tracer_ok.finalize(status="REMEDIATED")
    assert summary_ok.export_backend == "langfuse"
    assert len(ok_exporter.exported) == 1
    assert not jsonl_path.exists()

    bad_exporter = _RecordingExporter(should_fail=True)
    tracer_fb = IncidentTracer("inc-lf-fb", settings=settings, exporter=bad_exporter)
    with tracer_fb.span("step.fb", input_tokens=50, output_tokens=10):
        pass
    summary_fb = tracer_fb.finalize(status="ESCALATED_TO_HUMAN")
    assert summary_fb.export_backend == "jsonl"
    assert jsonl_path.is_file()

    with pytest.raises(ValueError, match="incident_id"):
        IncidentTracer("   ", settings=settings)
