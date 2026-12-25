"""Orchestration service backing FastAPI endpoints and real-time SSE streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, closing
from dataclasses import dataclass, field
from datetime import UTC, datetime

from backend.agents.config import AgentSettings
from backend.agents.graph import (
    MCPToolClientProtocol,
    build_incident_graph,
    open_incident_checkpointer,
    resume_incident_approval,
    start_incident_investigation,
)
from backend.agents.llm import (
    DeterministicMockLLM,
    GeminiStructuredLLM,
    StructuredLLMProtocol,
)
from backend.agents.schemas import (
    AgentBudget,
    HumanDecision,
    IncidentStatus,
    IncidentWorkflowState,
    RemediationPlan,
    RootCauseReport,
    TraceEvent,
)
from backend.api.config import APISettings
from backend.api.schemas import (
    DecisionRequest,
    DecisionResponse,
    MetricsOverviewResponse,
    SimulateIncidentRequest,
    SimulateIncidentResponse,
    SSEEventPayload,
)
from backend.mcp_servers.client import SentinelOpsMCPClient
from backend.mcp_servers.schemas import RemediationAuditRecord
from backend.ml.detector import AnomalyDetector
from backend.ml.schemas import (
    FaultType,
    FaultWindow,
    IncidentAlert,
    ServiceName,
    TrainingMetrics,
)
from backend.ml.simulator import generate_telemetry
from backend.observability.config import ObservabilitySettings
from backend.observability.schemas import IncidentTelemetrySummary
from backend.observability.tracing import IncidentTracer, compute_p95, estimate_cost_usd
from backend.rag.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

MCPClientFactory = Callable[[], AbstractAsyncContextManager[MCPToolClientProtocol]]

_DEFAULT_FAULT_SERVICE: dict[FaultType, ServiceName] = {
    "db_conn_pool_exhaustion": "inventory-db",
    "memory_leak": "payment-worker",
    "upstream_gateway_502_spike": "checkout-api",
    "cache_stampede": "checkout-api",
}


class IncidentNotFoundError(LookupError):
    """Raised when an incident thread ID is unknown."""


class IncidentStateError(RuntimeError):
    """Raised when an incident is not paused awaiting human approval."""


@dataclass
class _ThreadSession:
    """In-memory event history and live subscriber queues for one incident thread."""

    thread_id: str
    fault_type: FaultType
    alert: IncidentAlert
    status: IncidentStatus = "INVESTIGATING"
    history: list[SSEEventPayload] = field(default_factory=list)
    subscribers: list[asyncio.Queue[SSEEventPayload | None]] = field(default_factory=list)
    done: bool = False
    started_at: float = field(default_factory=time.perf_counter)
    tokens_used: int = 0
    task: asyncio.Task[None] | None = None

    def publish(self, event: SSEEventPayload) -> None:
        self.status = event.status
        self.history.append(event)
        for queue in list(self.subscribers):
            queue.put_nowait(event)

    def close_streams(self) -> None:
        self.done = True
        for queue in list(self.subscribers):
            queue.put_nowait(None)


def _default_mcp_factory(server_url: str) -> AbstractAsyncContextManager[MCPToolClientProtocol]:
    return SentinelOpsMCPClient(server_url=server_url)


class IncidentService:
    """Coordinates Stage 1 anomaly detection, Stage 4 LangGraph runs, and SSE streams."""

    def __init__(
        self,
        settings: APISettings,
        *,
        detector: AnomalyDetector | None = None,
        llm: StructuredLLMProtocol | None = None,
        mcp_client_factory: MCPClientFactory | None = None,
    ) -> None:
        self._settings = settings
        self._detector = detector
        self._llm_override = llm
        self._mcp_client_factory: MCPClientFactory = mcp_client_factory or (
            lambda: _default_mcp_factory(settings.mcp_server_url)
        )
        self._threads: dict[str, _ThreadSession] = {}

    def _get_detector(self) -> AnomalyDetector:
        if self._detector is None:
            self._detector = AnomalyDetector.from_artifact(self._settings.model_artifact_path)
        return self._detector

    def _get_llm(self) -> StructuredLLMProtocol:
        if self._llm_override is not None:
            return self._llm_override
        if not self._settings.use_mock_llm and self._settings.google_api_key.strip():
            return GeminiStructuredLLM(
                api_key=self._settings.google_api_key,
                model=self._settings.gemini_model,
            )
        return DeterministicMockLLM()

    def _agent_settings(self) -> AgentSettings:
        return AgentSettings(
            _env_file=None,
            gemini_model=self._settings.gemini_model,
            google_api_key=self._settings.google_api_key,
            checkpoints_db_path=self._settings.checkpoints_db_path,
            mcp_server_url=self._settings.mcp_server_url,
            remediation_approval_token=self._settings.remediation_approval_token,
        )

    def _obs_settings(self) -> ObservabilitySettings:
        return ObservabilitySettings(
            _env_file=None,
            traces_jsonl_path=self._settings.traces_jsonl_path,
            input_token_cost_per_1m_usd=self._settings.input_token_cost_per_1m_usd,
            output_token_cost_per_1m_usd=self._settings.output_token_cost_per_1m_usd,
        )

    def _estimate_cost(self, total_tokens: int) -> float:
        input_tokens = int(total_tokens * 0.78)
        output_tokens = total_tokens - input_tokens
        return estimate_cost_usd(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_cost_per_1m_usd=self._settings.input_token_cost_per_1m_usd,
            output_cost_per_1m_usd=self._settings.output_token_cost_per_1m_usd,
        )

    def _detect_simulated_alert(self, req: SimulateIncidentRequest) -> IncidentAlert:
        target_service = req.service_name or _DEFAULT_FAULT_SERVICE[req.fault_type]
        sim_output = generate_telemetry(
            steps_per_service=60,
            seed=self._settings.telemetry_seed,
            start_time=datetime(2026, 12, 1, 18, 0, 0, tzinfo=UTC),
            fault_schedule=[
                FaultWindow(
                    service_name=target_service,
                    fault_type=req.fault_type,
                    start_step=30,
                    end_step=55,
                )
            ],
        )
        detector = self._get_detector()
        alerts = detector.detect(sim_output.telemetry, top_k=5)
        svc_alerts = [a for a in alerts if a.affected_service == target_service]
        if svc_alerts:
            return max(svc_alerts, key=lambda item: item.anomaly_score)
        if alerts:
            return max(alerts, key=lambda item: item.anomaly_score)
        # Fallback synthetic alert if threshold was manually raised above score range.
        raise RuntimeError(f"AnomalyDetector emitted no alerts for fault '{req.fault_type}'")

    async def simulate_incident(self, req: SimulateIncidentRequest) -> SimulateIncidentResponse:
        """Inject a fault, detect the anomaly via Stage 1 ML, and start LangGraph."""
        alert = self._detect_simulated_alert(req)
        thread_id = f"inc-{uuid.uuid4().hex[:10]}"
        session = _ThreadSession(
            thread_id=thread_id,
            fault_type=req.fault_type,
            alert=alert,
            status="INVESTIGATING",
        )
        self._threads[thread_id] = session
        session.publish(
            SSEEventPayload(
                event_type="started",
                thread_id=thread_id,
                status="INVESTIGATING",
                message=(
                    f"Detected {alert.severity.upper()} anomaly on {alert.affected_service} "
                    f"({req.fault_type}, score={alert.anomaly_score:.4f})"
                ),
            )
        )
        session.task = asyncio.create_task(self._run_investigation(session))
        return SimulateIncidentResponse(
            thread_id=thread_id,
            status="INVESTIGATING",
            fault_type=req.fault_type,
            alert=alert,
            stream_url=f"/api/incidents/{thread_id}/stream",
        )

    async def _run_investigation(self, session: _ThreadSession) -> None:
        tracer = IncidentTracer(session.thread_id, settings=self._obs_settings())

        def _on_trace(event: TraceEvent) -> None:
            session.tokens_used += event.tokens_used
            elapsed_ms = round((time.perf_counter() - session.started_at) * 1000.0, 2)
            session.publish(
                SSEEventPayload(
                    event_type="trace",
                    thread_id=session.thread_id,
                    status="INVESTIGATING",
                    trace_event=event,
                    tokens_used=session.tokens_used,
                    total_latency_ms=elapsed_ms,
                    estimated_cost_usd=self._estimate_cost(session.tokens_used),
                    message=event.summary,
                )
            )

        try:
            async with (
                self._mcp_client_factory() as mcp_client,
                open_incident_checkpointer(self._settings.checkpoints_db_path) as checkpointer,
            ):
                graph = build_incident_graph(
                    llm=self._get_llm(),
                    mcp_client=mcp_client,
                    checkpointer=checkpointer,
                    settings=self._agent_settings(),
                    trace_callback=_on_trace,
                )
                with tracer.span("api.incident_investigation", tool_name="langgraph.start"):
                    state: IncidentWorkflowState = await start_incident_investigation(
                        graph,
                        session.alert,
                        incident_id=session.thread_id,
                    )

            budget = AgentBudget.model_validate(state["budget"])
            session.tokens_used = budget.total_tokens
            input_tokens = int(budget.total_tokens * 0.78)
            output_tokens = budget.total_tokens - input_tokens
            tracer.record_token_usage(input_tokens=input_tokens, output_tokens=output_tokens)
            elapsed_ms = round((time.perf_counter() - session.started_at) * 1000.0, 2)
            cost_usd = self._estimate_cost(budget.total_tokens)

            chunks = [RetrievedChunk.model_validate(c) for c in state.get("runbook_chunks", [])]
            if chunks:
                session.publish(
                    SSEEventPayload(
                        event_type="citations",
                        thread_id=session.thread_id,
                        status=state["status"],
                        citations=chunks,
                        tokens_used=budget.total_tokens,
                        total_latency_ms=elapsed_ms,
                        estimated_cost_usd=cost_usd,
                        message=f"Retrieved {len(chunks)} grounded runbook citations",
                    )
                )

            if state["status"] == "AWAITING_APPROVAL":
                report = (
                    RootCauseReport.model_validate(state["root_cause_report"])
                    if state.get("root_cause_report") is not None
                    else None
                )
                plan = (
                    RemediationPlan.model_validate(state["remediation_plan"])
                    if state.get("remediation_plan") is not None
                    else None
                )
                session.publish(
                    SSEEventPayload(
                        event_type="hitl_pause",
                        thread_id=session.thread_id,
                        status="AWAITING_APPROVAL",
                        citations=chunks,
                        root_cause_report=report,
                        remediation_plan=plan,
                        tokens_used=budget.total_tokens,
                        total_latency_ms=elapsed_ms,
                        estimated_cost_usd=cost_usd,
                        message="Paused at human approval gate; operator decision required.",
                    )
                )
                tracer.finalize(status="AWAITING_APPROVAL")
            else:
                session.publish(
                    SSEEventPayload(
                        event_type="completed",
                        thread_id=session.thread_id,
                        status=state["status"],
                        tokens_used=budget.total_tokens,
                        total_latency_ms=elapsed_ms,
                        estimated_cost_usd=cost_usd,
                        message=state.get("error_message")
                        or f"Ended with status {state['status']}",
                    )
                )
                tracer.finalize(status=str(state["status"]))
                session.close_streams()
        except Exception as exc:
            logger.exception("Background investigation failed for %s", session.thread_id)
            elapsed_ms = round((time.perf_counter() - session.started_at) * 1000.0, 2)
            session.publish(
                SSEEventPayload(
                    event_type="error",
                    thread_id=session.thread_id,
                    status="FAILED",
                    total_latency_ms=elapsed_ms,
                    tokens_used=session.tokens_used,
                    estimated_cost_usd=self._estimate_cost(session.tokens_used),
                    message=str(exc),
                )
            )
            tracer.finalize(status="FAILED")
            session.close_streams()

    async def resume_decision(self, thread_id: str, req: DecisionRequest) -> DecisionResponse:
        """Resume a paused HITL thread with an approve/reject decision."""
        session = self._threads.get(thread_id)
        if session is None:
            raise IncidentNotFoundError(f"Unknown incident thread_id '{thread_id}'")
        if session.task is not None and not session.task.done():
            await session.task
        if session.status != "AWAITING_APPROVAL":
            raise IncidentStateError(
                f"Incident '{thread_id}' is in status '{session.status}', not AWAITING_APPROVAL"
            )

        decision = HumanDecision(
            decision=req.decision,
            comment=req.comment,
            operator_id=req.operator_id,
        )
        tracer = IncidentTracer(f"{thread_id}-resume", settings=self._obs_settings())

        def _on_trace(event: TraceEvent) -> None:
            elapsed_ms = round((time.perf_counter() - session.started_at) * 1000.0, 2)
            session.publish(
                SSEEventPayload(
                    event_type="trace",
                    thread_id=thread_id,
                    status="INVESTIGATING",
                    trace_event=event,
                    tokens_used=session.tokens_used,
                    total_latency_ms=elapsed_ms,
                    estimated_cost_usd=self._estimate_cost(session.tokens_used),
                    message=event.summary,
                )
            )

        async with (
            self._mcp_client_factory() as mcp_client,
            open_incident_checkpointer(self._settings.checkpoints_db_path) as checkpointer,
        ):
            graph = build_incident_graph(
                llm=self._get_llm(),
                mcp_client=mcp_client,
                checkpointer=checkpointer,
                settings=self._agent_settings(),
                trace_callback=_on_trace,
            )
            with tracer.span("api.incident_resume", tool_name="langgraph.resume"):
                final_state = await resume_incident_approval(
                    graph,
                    incident_id=thread_id,
                    decision=decision,
                )

        final_status: IncidentStatus = final_state["status"]
        raw_rem = final_state.get("remediation_result")
        rem_summary: str | None = None
        if isinstance(raw_rem, dict):
            summary_val = raw_rem.get("summary")
            if isinstance(summary_val, str):
                rem_summary = summary_val

        elapsed_ms = round((time.perf_counter() - session.started_at) * 1000.0, 2)
        cost_usd = self._estimate_cost(session.tokens_used)
        session.publish(
            SSEEventPayload(
                event_type="completed",
                thread_id=thread_id,
                status=final_status,
                tokens_used=session.tokens_used,
                total_latency_ms=elapsed_ms,
                estimated_cost_usd=cost_usd,
                message=rem_summary or f"Workflow finalized with status {final_status}",
            )
        )
        tracer.finalize(status=final_status)
        session.close_streams()

        trace_events = [
            TraceEvent.model_validate(item) for item in final_state.get("trace_events", [])
        ]
        return DecisionResponse(
            thread_id=thread_id,
            status=final_status,
            decision=decision,
            remediation_summary=rem_summary,
            error_message=final_state.get("error_message"),
            trace_events=trace_events,
        )

    async def stream_events(self, thread_id: str) -> AsyncIterator[str]:
        """Yield SSE-formatted frames replaying history and streaming live updates."""
        session = self._threads.get(thread_id)
        if session is None:
            raise IncidentNotFoundError(f"Unknown incident thread_id '{thread_id}'")

        queue: asyncio.Queue[SSEEventPayload | None] = asyncio.Queue()
        replay = list(session.history)
        if not session.done:
            session.subscribers.append(queue)

        try:
            for item in replay:
                yield f"event: {item.event_type}\ndata: {item.model_dump_json()}\n\n"
            if session.done:
                return
            while True:
                queued_item = await queue.get()
                if queued_item is None:
                    break
                yield f"event: {queued_item.event_type}\ndata: {queued_item.model_dump_json()}\n\n"
        finally:
            if queue in session.subscribers:
                session.subscribers.remove(queue)

    def get_metrics_overview(self) -> MetricsOverviewResponse:
        """Aggregate cost, latency, telemetry, model quality, and recent audit logs."""
        latencies: list[float] = []
        total_tokens = 0
        total_cost = 0.0
        if self._settings.traces_jsonl_path.is_file():
            for line in self._settings.traces_jsonl_path.read_text(encoding="utf-8").splitlines():
                cleaned = line.strip()
                if not cleaned:
                    continue
                summary = IncidentTelemetrySummary.model_validate_json(cleaned)
                latencies.append(summary.total_latency_ms)
                total_tokens += summary.total_tokens
                total_cost += summary.estimated_cost_usd

        total_incidents = len(latencies)
        mean_latency = round(sum(latencies) / total_incidents, 2) if total_incidents else 0.0
        p95_latency = round(compute_p95(latencies), 2) if latencies else 0.0
        cost_per_1000 = (
            round((total_cost / total_incidents) * 1000.0, 2) if total_incidents else 0.0
        )

        total_rows = 0
        anomaly_rows = 0
        if self._settings.telemetry_db_path.is_file():
            with closing(sqlite3.connect(self._settings.telemetry_db_path)) as conn:
                row = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(is_anomaly), 0) FROM telemetry"
                ).fetchone()
                if row is not None:
                    total_rows = int(row[0] or 0)
                    anomaly_rows = int(row[1] or 0)

        model_precision: float | None = None
        model_recall: float | None = None
        model_f1: float | None = None
        if self._settings.model_metrics_path.is_file():
            metrics = TrainingMetrics.model_validate_json(
                self._settings.model_metrics_path.read_text(encoding="utf-8")
            )
            model_precision = metrics.precision
            model_recall = metrics.recall
            model_f1 = metrics.f1

        recent_logs: list[RemediationAuditRecord] = []
        if self._settings.audit_log_path.is_file():
            raw_audit = self._settings.audit_log_path.read_text(encoding="utf-8").strip()
            if raw_audit:
                loaded = json.loads(raw_audit)
                if isinstance(loaded, list):
                    parsed = [RemediationAuditRecord.model_validate(entry) for entry in loaded]
                    recent_logs = list(reversed(parsed[-20:]))

        return MetricsOverviewResponse(
            total_incidents_traced=total_incidents,
            mean_latency_ms=mean_latency,
            p95_latency_ms=p95_latency,
            total_tokens=total_tokens,
            total_cost_usd=round(total_cost, 6),
            cost_per_1000_incidents_usd=cost_per_1000,
            telemetry_total_rows=total_rows,
            telemetry_anomaly_rows=anomaly_rows,
            model_precision=model_precision,
            model_recall=model_recall,
            model_f1=model_f1,
            recent_audit_logs=recent_logs,
        )
