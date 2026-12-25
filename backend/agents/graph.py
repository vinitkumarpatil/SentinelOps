"""Stateful 6-node LangGraph incident orchestrator with HITL interrupt and SQLite checkpoints."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from backend.agents.config import AgentSettings, get_agent_settings
from backend.agents.llm import StructuredLLMProtocol
from backend.agents.schemas import (
    AgentBudget,
    EvidenceItem,
    HumanDecision,
    IncidentStatus,
    IncidentWorkflowState,
    RemediationPlan,
    RootCauseReport,
    TraceEvent,
    TraceStatus,
    TriageResult,
)
from backend.mcp_servers.auth import mint_signed_approval_token
from backend.mcp_servers.schemas import (
    LogSearchResponse,
    MetricsQueryResponse,
    ParamValue,
    RemediationResponse,
    RunbookSearchResponse,
    ToolErrorResponse,
)
from backend.ml.schemas import IncidentAlert
from backend.rag.schemas import RetrievedChunk

TraceCallback = Callable[[TraceEvent], None]


class MCPToolClientProtocol(Protocol):
    """Protocol satisfied by `SentinelOpsMCPClient` and test doubles."""

    async def query_service_metrics(
        self,
        service_name: str,
        minutes_back: int = 30,
    ) -> MetricsQueryResponse | ToolErrorResponse: ...

    async def search_error_logs(
        self,
        service_name: str,
        severity: str = "ERROR",
        keyword: str | None = None,
        limit: int = 20,
    ) -> LogSearchResponse | ToolErrorResponse: ...

    async def search_runbooks(
        self,
        query: str,
        service_name: str | None = None,
        top_k: int = 4,
    ) -> RunbookSearchResponse | ToolErrorResponse: ...

    async def execute_remediation(
        self,
        action_type: str,
        target_service: str,
        parameters: dict[str, ParamValue],
        approval_token: str,
    ) -> RemediationResponse | ToolErrorResponse: ...


@asynccontextmanager
async def open_incident_checkpointer(
    db_path: Path | str | None = None,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open and initialize the SQLite LangGraph checkpointer (`data/checkpoints.db`)."""
    target = Path(db_path) if db_path is not None else get_agent_settings().checkpoints_db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(target)) as saver:
        await saver.setup()
        yield saver


def _build_initial_state(
    alert: IncidentAlert,
    *,
    incident_id: str | None = None,
    budget: AgentBudget | None = None,
) -> IncidentWorkflowState:
    """Create the initial JSON-serializable state dict for a new incident."""
    cfg = get_agent_settings()
    active_budget = (
        budget
        if budget is not None
        else AgentBudget(max_steps=cfg.default_max_steps, max_tokens=cfg.default_max_tokens)
    )
    return {
        "incident_id": incident_id or f"inc-{uuid.uuid4().hex[:12]}",
        "status": "INVESTIGATING",
        "alert": alert.model_dump(mode="json"),
        "budget": active_budget.model_dump(mode="json"),
        "triage": None,
        "evidence": [],
        "investigation_keyword": None,
        "investigation_severity": "ERROR",
        "investigation_minutes_back": 120,
        "investigation_sufficient": False,
        "runbook_chunks": [],
        "runbook_citations": [],
        "root_cause_report": None,
        "remediation_plan": None,
        "human_decision": None,
        "remediation_result": None,
        "error_message": None,
        "trace_events": [],
    }


def _extract_runbook_query(
    alert: IncidentAlert,
    triage: TriageResult,
    evidence: list[EvidenceItem],
) -> str:
    """Construct a focused query combining error codes, metrics, and hypotheses."""
    feature_terms = " ".join(feat.feature_name for feat in alert.top_contributing_features[:3])
    hypothesis_terms = " ".join(triage.hypothesis_list[:2])
    snippet_terms = " ".join(item.summary for item in evidence[:2])
    return f"{triage.target_service} {feature_terms} {hypothesis_terms} {snippet_terms}".strip()


def build_incident_graph(
    *,
    llm: StructuredLLMProtocol,
    mcp_client: MCPToolClientProtocol,
    checkpointer: BaseCheckpointSaver[str],
    settings: AgentSettings | None = None,
    trace_callback: TraceCallback | None = None,
    trace_queue: asyncio.Queue[TraceEvent] | None = None,
) -> CompiledStateGraph[IncidentWorkflowState, None, IncidentWorkflowState, IncidentWorkflowState]:
    """Compile the 6-node SentinelOps LangGraph orchestrator with HITL interrupt."""
    cfg = settings if settings is not None else get_agent_settings()

    def _emit_trace(
        state: IncidentWorkflowState,
        *,
        node_name: str,
        started_at: float,
        step_number: int,
        status: TraceStatus,
        summary: str,
        tool_called: str | None = None,
        tokens_used: int = 0,
    ) -> dict[str, object]:
        event = TraceEvent(
            incident_id=state["incident_id"],
            node_name=node_name,
            latency_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
            tool_called=tool_called,
            tokens_used=tokens_used,
            step_number=step_number,
            status=status,
            summary=summary,
        )
        if trace_callback is not None:
            trace_callback(event)
        if trace_queue is not None:
            trace_queue.put_nowait(event)
        return event.model_dump(mode="json")

    async def triage_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        started = time.perf_counter()
        alert = IncidentAlert.model_validate(state["alert"])
        budget = AgentBudget.model_validate(state["budget"])
        triage, tokens = llm.generate_triage(alert)
        updated_budget = budget.consume(steps=1, tokens=tokens)
        event = _emit_trace(
            state,
            node_name="triage_node",
            started_at=started,
            step_number=updated_budget.current_steps,
            status="completed",
            summary=f"Generated {len(triage.hypothesis_list)} triage hypotheses",
            tokens_used=tokens,
        )
        return {
            "triage": triage.model_dump(mode="json"),
            "budget": updated_budget.model_dump(mode="json"),
            "trace_events": [*state.get("trace_events", []), event],
        }

    async def investigate_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        started = time.perf_counter()
        triage = TriageResult.model_validate(state["triage"])
        budget = AgentBudget.model_validate(state["budget"])
        existing_evidence = [EvidenceItem.model_validate(e) for e in state.get("evidence", [])]
        minutes_back = state.get("investigation_minutes_back", 120)
        severity = state.get("investigation_severity", "ERROR")
        keyword = state.get("investigation_keyword")

        metrics_res = await mcp_client.query_service_metrics(
            triage.target_service,
            minutes_back=minutes_back,
        )
        if isinstance(metrics_res, MetricsQueryResponse):
            existing_evidence.append(
                EvidenceItem(
                    source_tool="query_service_metrics",
                    summary=(
                        f"{metrics_res.sample_count} samples ({metrics_res.anomaly_count} "
                        f"anomalies, faults={metrics_res.fault_types_observed})"
                    ),
                    raw_snippet=metrics_res.model_dump_json()[:600],
                )
            )
        else:
            existing_evidence.append(
                EvidenceItem(
                    source_tool="query_service_metrics",
                    summary=f"Tool error ({metrics_res.error_code}): {metrics_res.message}",
                    raw_snippet=metrics_res.model_dump_json()[:600],
                )
            )

        logs_res = await mcp_client.search_error_logs(
            triage.target_service,
            severity=severity,
            keyword=keyword,
            limit=10,
        )
        if isinstance(logs_res, LogSearchResponse):
            snippet = logs_res.logs[0].model_dump_json()[:600] if logs_res.logs else "[]"
            existing_evidence.append(
                EvidenceItem(
                    source_tool="search_error_logs",
                    summary=(
                        f"Retrieved {logs_res.returned_count} {logs_res.severity} logs "
                        f"(keyword={keyword or 'none'})"
                    ),
                    raw_snippet=snippet,
                )
            )
        else:
            existing_evidence.append(
                EvidenceItem(
                    source_tool="search_error_logs",
                    summary=f"Tool error ({logs_res.error_code}): {logs_res.message}",
                    raw_snippet=logs_res.model_dump_json()[:600],
                )
            )

        decision, tokens = llm.assess_evidence(triage, existing_evidence, budget)
        updated_budget = budget.consume(steps=1, tokens=tokens)
        event = _emit_trace(
            state,
            node_name="investigate_node",
            started_at=started,
            step_number=updated_budget.current_steps,
            status="completed",
            tool_called="query_service_metrics,search_error_logs",
            tokens_used=tokens,
            summary=(f"Evidence sufficient={decision.sufficient}; {decision.rationale}"),
        )
        return {
            "evidence": [item.model_dump(mode="json") for item in existing_evidence],
            "investigation_sufficient": decision.sufficient,
            "investigation_keyword": decision.follow_up_keyword,
            "investigation_severity": decision.follow_up_severity,
            "investigation_minutes_back": decision.minutes_back,
            "budget": updated_budget.model_dump(mode="json"),
            "trace_events": [*state.get("trace_events", []), event],
        }

    async def runbook_rag_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        started = time.perf_counter()
        alert = IncidentAlert.model_validate(state["alert"])
        triage = TriageResult.model_validate(state["triage"])
        budget = AgentBudget.model_validate(state["budget"])
        evidence = [EvidenceItem.model_validate(e) for e in state.get("evidence", [])]

        query = _extract_runbook_query(alert, triage, evidence)
        res = await mcp_client.search_runbooks(
            query=query,
            service_name=triage.target_service,
            top_k=4,
        )

        chunks: list[RetrievedChunk] = []
        if isinstance(res, RunbookSearchResponse):
            chunks = res.chunks
            summary = f"Retrieved {len(chunks)} cited runbook chunks"
            status: TraceStatus = "completed"
        else:
            evidence.append(
                EvidenceItem(
                    source_tool="search_runbooks",
                    summary=f"Tool error ({res.error_code}): {res.message}",
                    raw_snippet=res.model_dump_json()[:600],
                )
            )
            summary = f"Runbook search returned error: {res.error_code}"
            status = "error"

        citations = [chunk.citation for chunk in chunks]
        updated_budget = budget.consume(steps=1)
        event = _emit_trace(
            state,
            node_name="runbook_rag_node",
            started_at=started,
            step_number=updated_budget.current_steps,
            status=status,
            tool_called="search_runbooks",
            summary=summary,
        )
        return {
            "evidence": [item.model_dump(mode="json") for item in evidence],
            "runbook_chunks": [chunk.model_dump(mode="json") for chunk in chunks],
            "runbook_citations": citations,
            "budget": updated_budget.model_dump(mode="json"),
            "trace_events": [*state.get("trace_events", []), event],
        }

    async def rca_and_plan_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        started = time.perf_counter()
        alert = IncidentAlert.model_validate(state["alert"])
        triage = TriageResult.model_validate(state["triage"])
        budget = AgentBudget.model_validate(state["budget"])
        evidence = [EvidenceItem.model_validate(e) for e in state.get("evidence", [])]
        chunks = [RetrievedChunk.model_validate(c) for c in state.get("runbook_chunks", [])]

        output, tokens = llm.synthesize_rca_and_plan(alert, triage, evidence, chunks)
        # Ensure retrieved runbook citations are preserved on the report.
        merged_citations = list(
            dict.fromkeys([*output.report.runbook_citations, *(c.citation for c in chunks)])
        )
        grounded_report = output.report.model_copy(update={"runbook_citations": merged_citations})
        updated_budget = budget.consume(steps=1, tokens=tokens)
        event = _emit_trace(
            state,
            node_name="rca_and_plan_node",
            started_at=started,
            step_number=updated_budget.current_steps,
            status="completed",
            tokens_used=tokens,
            summary=(
                f"Proposed {output.plan.action_type} on {output.plan.target_service} "
                f"(confidence={grounded_report.confidence_score:.2f})"
            ),
        )
        return {
            "status": "AWAITING_APPROVAL",
            "root_cause_report": grounded_report.model_dump(mode="json"),
            "remediation_plan": output.plan.model_dump(mode="json"),
            "budget": updated_budget.model_dump(mode="json"),
            "trace_events": [*state.get("trace_events", []), event],
        }

    async def human_approval_gate(state: IncidentWorkflowState) -> IncidentWorkflowState:
        started = time.perf_counter()
        raw_decision = interrupt(
            {
                "incident_id": state["incident_id"],
                "message": "Human approval required before executing mutating remediation.",
                "triage": state.get("triage"),
                "root_cause_report": state.get("root_cause_report"),
                "remediation_plan": state.get("remediation_plan"),
            }
        )
        decision = HumanDecision.model_validate(raw_decision)
        budget = AgentBudget.model_validate(state["budget"])
        next_status: IncidentStatus = (
            "INVESTIGATING" if decision.decision == "approve" else "ESCALATED_TO_HUMAN"
        )
        event = _emit_trace(
            state,
            node_name="human_approval_gate",
            started_at=started,
            step_number=budget.current_steps,
            status="completed",
            summary=(
                f"Operator decision={decision.decision}"
                + (f" ({decision.comment})" if decision.comment else "")
            ),
        )
        return {
            "human_decision": decision.model_dump(mode="json"),
            "status": next_status,
            "trace_events": [*state.get("trace_events", []), event],
        }

    async def execute_remediation_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        started = time.perf_counter()
        plan = RemediationPlan.model_validate(state["remediation_plan"])
        decision = HumanDecision.model_validate(state["human_decision"])
        budget = AgentBudget.model_validate(state["budget"])

        if decision.decision != "approve":
            event = _emit_trace(
                state,
                node_name="execute_remediation_node",
                started_at=started,
                step_number=budget.current_steps,
                status="skipped",
                summary="Skipped remediation because human decision was not approve",
            )
            return {
                "status": "ESCALATED_TO_HUMAN",
                "trace_events": [*state.get("trace_events", []), event],
            }

        try:
            approval_token = mint_signed_approval_token(
                secret=cfg.remediation_approval_token,
                incident_id=state["incident_id"],
                action_type=plan.action_type,
                target_service=plan.target_service,
            )
        except ValueError as exc:
            updated_budget = budget.consume(steps=1)
            event = _emit_trace(
                state,
                node_name="execute_remediation_node",
                started_at=started,
                step_number=updated_budget.current_steps,
                status="error",
                summary=f"Failed to mint approval token: {exc}",
            )
            return {
                "status": "FAILED",
                "error_message": str(exc),
                "budget": updated_budget.model_dump(mode="json"),
                "trace_events": [*state.get("trace_events", []), event],
            }

        result = await mcp_client.execute_remediation(
            action_type=plan.action_type,
            target_service=plan.target_service,
            parameters=plan.parameters,
            approval_token=approval_token,
        )
        updated_budget = budget.consume(steps=1)
        if isinstance(result, RemediationResponse):
            next_status: IncidentStatus = "REMEDIATED"
            summary = f"Executed {plan.action_type} on {plan.target_service}"
            trace_status: TraceStatus = "completed"
            error_message = None
        else:
            next_status = "FAILED"
            summary = f"Remediation rejected/failed ({result.error_code}): {result.message}"
            trace_status = "error"
            error_message = result.message

        event = _emit_trace(
            state,
            node_name="execute_remediation_node",
            started_at=started,
            step_number=updated_budget.current_steps,
            status=trace_status,
            tool_called="execute_remediation",
            summary=summary,
        )
        return {
            "status": next_status,
            "remediation_result": result.model_dump(mode="json"),
            "error_message": error_message,
            "budget": updated_budget.model_dump(mode="json"),
            "trace_events": [*state.get("trace_events", []), event],
        }

    async def budget_exhausted_node(state: IncidentWorkflowState) -> IncidentWorkflowState:
        started = time.perf_counter()
        budget = AgentBudget.model_validate(state["budget"])
        message = (
            f"AgentBudget exhausted (steps={budget.current_steps}/{budget.max_steps}, "
            f"tokens={budget.total_tokens}/{budget.max_tokens}); halting cleanly."
        )
        event = _emit_trace(
            state,
            node_name="budget_exhausted_node",
            started_at=started,
            step_number=budget.current_steps,
            status="error",
            summary=message,
        )
        return {
            "status": "BUDGET_EXHAUSTED",
            "error_message": message,
            "trace_events": [*state.get("trace_events", []), event],
        }

    def _route_after_triage(state: IncidentWorkflowState) -> str:
        budget = AgentBudget.model_validate(state["budget"])
        return "budget_exhausted_node" if budget.is_exhausted else "investigate_node"

    def _route_after_investigate(state: IncidentWorkflowState) -> str:
        budget = AgentBudget.model_validate(state["budget"])
        if budget.is_exhausted:
            return "budget_exhausted_node"
        if state.get("investigation_sufficient", False):
            return "runbook_rag_node"
        return "investigate_node"

    def _route_after_rag(state: IncidentWorkflowState) -> str:
        budget = AgentBudget.model_validate(state["budget"])
        return "budget_exhausted_node" if budget.is_exhausted else "rca_and_plan_node"

    def _route_after_rca(state: IncidentWorkflowState) -> str:
        budget = AgentBudget.model_validate(state["budget"])
        return "budget_exhausted_node" if budget.is_exhausted else "human_approval_gate"

    def _route_after_approval(state: IncidentWorkflowState) -> str:
        decision = HumanDecision.model_validate(state["human_decision"])
        if decision.decision == "approve":
            return "execute_remediation_node"
        return END

    graph: StateGraph[
        IncidentWorkflowState,
        None,
        IncidentWorkflowState,
        IncidentWorkflowState,
    ] = StateGraph(IncidentWorkflowState)
    graph.add_node("triage_node", triage_node)
    graph.add_node("investigate_node", investigate_node)
    graph.add_node("runbook_rag_node", runbook_rag_node)
    graph.add_node("rca_and_plan_node", rca_and_plan_node)
    graph.add_node("human_approval_gate", human_approval_gate)
    graph.add_node("execute_remediation_node", execute_remediation_node)
    graph.add_node("budget_exhausted_node", budget_exhausted_node)

    graph.add_edge(START, "triage_node")
    graph.add_conditional_edges(
        "triage_node",
        _route_after_triage,
        {"investigate_node": "investigate_node", "budget_exhausted_node": "budget_exhausted_node"},
    )
    graph.add_conditional_edges(
        "investigate_node",
        _route_after_investigate,
        {
            "investigate_node": "investigate_node",
            "runbook_rag_node": "runbook_rag_node",
            "budget_exhausted_node": "budget_exhausted_node",
        },
    )
    graph.add_conditional_edges(
        "runbook_rag_node",
        _route_after_rag,
        {
            "rca_and_plan_node": "rca_and_plan_node",
            "budget_exhausted_node": "budget_exhausted_node",
        },
    )
    graph.add_conditional_edges(
        "rca_and_plan_node",
        _route_after_rca,
        {
            "human_approval_gate": "human_approval_gate",
            "budget_exhausted_node": "budget_exhausted_node",
        },
    )
    graph.add_conditional_edges(
        "human_approval_gate",
        _route_after_approval,
        {"execute_remediation_node": "execute_remediation_node", END: END},
    )
    graph.add_edge("execute_remediation_node", END)
    graph.add_edge("budget_exhausted_node", END)

    return graph.compile(checkpointer=checkpointer)


async def start_incident_investigation(
    graph: CompiledStateGraph[
        IncidentWorkflowState,
        None,
        IncidentWorkflowState,
        IncidentWorkflowState,
    ],
    alert: IncidentAlert,
    *,
    incident_id: str | None = None,
    budget: AgentBudget | None = None,
) -> IncidentWorkflowState:
    """Start a new checkpointed incident workflow until completion or HITL interrupt."""
    initial_state = _build_initial_state(alert, incident_id=incident_id, budget=budget)
    thread_id = initial_state["incident_id"]
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    return cast(IncidentWorkflowState, await graph.ainvoke(initial_state, config=config))


async def resume_incident_approval(
    graph: CompiledStateGraph[
        IncidentWorkflowState,
        None,
        IncidentWorkflowState,
        IncidentWorkflowState,
    ],
    *,
    incident_id: str,
    decision: HumanDecision,
) -> IncidentWorkflowState:
    """Resume a paused incident workflow from its SQLite checkpoint with human decision."""
    config: RunnableConfig = {"configurable": {"thread_id": incident_id}}
    return cast(
        IncidentWorkflowState,
        await graph.ainvoke(Command(resume=decision.model_dump(mode="json")), config=config),
    )


def extract_root_cause_report(state: IncidentWorkflowState) -> RootCauseReport | None:
    """Parse `RootCauseReport` from workflow state if synthesized."""
    raw = state.get("root_cause_report")
    return RootCauseReport.model_validate(raw) if raw is not None else None
