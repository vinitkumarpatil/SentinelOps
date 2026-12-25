"""Pydantic v2 state, structured output, HITL, and trace schemas for Stage 4 agents."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from backend.mcp_servers.schemas import ParamValue, RemediationAction
from backend.ml.schemas import LogLevel, ServiceName, Severity

RiskLevel = Literal["low", "medium", "high", "critical"]
IncidentStatus = Literal[
    "INVESTIGATING",
    "AWAITING_APPROVAL",
    "REMEDIATED",
    "ESCALATED_TO_HUMAN",
    "BUDGET_EXHAUSTED",
    "FAILED",
]
TraceStatus = Literal["completed", "interrupted", "skipped", "error"]
DecisionAction = Literal["approve", "reject"]


class TriageResult(BaseModel):
    """Output of Node 1 (`triage_node`)."""

    model_config = ConfigDict(frozen=True)

    severity: Severity
    hypothesis_list: list[str] = Field(min_length=1)
    target_service: ServiceName


class EvidenceItem(BaseModel):
    """Single piece of diagnostic evidence gathered from an MCP tool."""

    model_config = ConfigDict(frozen=True)

    source_tool: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    raw_snippet: str


class InvestigationDecision(BaseModel):
    """LLM assessment of whether gathered evidence is sufficient for RCA."""

    model_config = ConfigDict(frozen=True)

    sufficient: bool
    follow_up_keyword: str | None = None
    follow_up_severity: LogLevel = "ERROR"
    minutes_back: int = Field(default=60, ge=1, le=10_080)
    rationale: str = Field(min_length=1)


class RootCauseReport(BaseModel):
    """Grounded root-cause synthesis produced by Node 4 (`rca_and_plan_node`)."""

    model_config = ConfigDict(frozen=True)

    root_cause: str = Field(min_length=1)
    confidence_score: float = Field(ge=0.0, le=1.0)
    supporting_evidence: list[EvidenceItem] = Field(min_length=1)
    runbook_citations: list[str] = Field(default_factory=list)
    blast_radius: str = Field(min_length=1)


class RemediationPlan(BaseModel):
    """Proposed remediation action awaiting human approval."""

    model_config = ConfigDict(frozen=True)

    action_type: RemediationAction
    target_service: ServiceName
    parameters: dict[str, ParamValue] = Field(default_factory=dict)
    risk_level: RiskLevel
    rollback_plan: str = Field(min_length=1)


class RcaAndPlanOutput(BaseModel):
    """Combined structured output for Node 4 (`rca_and_plan_node`)."""

    model_config = ConfigDict(frozen=True)

    report: RootCauseReport
    plan: RemediationPlan


class AgentBudget(BaseModel):
    """Execution guardrails bounding agent steps and LLM token consumption."""

    model_config = ConfigDict(frozen=True)

    max_steps: int = Field(default=8, ge=1)
    current_steps: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    max_tokens: int = Field(default=25_000, ge=1)

    @property
    def is_exhausted(self) -> bool:
        """Return True once step or token ceiling has been reached."""
        return self.current_steps >= self.max_steps or self.total_tokens >= self.max_tokens

    def consume(self, *, steps: int = 1, tokens: int = 0) -> AgentBudget:
        """Return an updated budget reflecting consumed steps and tokens."""
        return self.model_copy(
            update={
                "current_steps": self.current_steps + steps,
                "total_tokens": self.total_tokens + tokens,
            }
        )


class HumanDecision(BaseModel):
    """Operator decision payload supplied when resuming the HITL interrupt."""

    model_config = ConfigDict(frozen=True)

    decision: DecisionAction
    comment: str | None = None
    operator_id: str | None = None


class TraceEvent(BaseModel):
    """Step-level execution event emitted for live SSE streaming and audit trails."""

    model_config = ConfigDict(frozen=True)

    incident_id: str = Field(min_length=1)
    node_name: str = Field(min_length=1)
    latency_ms: float = Field(ge=0.0)
    tool_called: str | None = None
    tokens_used: int = Field(default=0, ge=0)
    step_number: int = Field(ge=0)
    status: TraceStatus
    summary: str = Field(min_length=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class IncidentWorkflowState(TypedDict, total=False):
    """JSON-serializable LangGraph state persisted in SQLite checkpoints."""

    incident_id: str
    status: IncidentStatus
    alert: dict[str, object]
    budget: dict[str, object]
    triage: dict[str, object] | None
    evidence: list[dict[str, object]]
    investigation_keyword: str | None
    investigation_severity: LogLevel
    investigation_minutes_back: int
    investigation_sufficient: bool
    runbook_chunks: list[dict[str, object]]
    runbook_citations: list[str]
    root_cause_report: dict[str, object] | None
    remediation_plan: dict[str, object] | None
    human_decision: dict[str, object] | None
    remediation_result: dict[str, object] | None
    error_message: str | None
    trace_events: list[dict[str, object]]
