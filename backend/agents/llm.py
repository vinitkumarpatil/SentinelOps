"""Structured LLM adapters: `google-genai` Gemini client and deterministic CI mock."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Protocol, TypeVar

from pydantic import BaseModel

from backend.agents.schemas import (
    AgentBudget,
    EvidenceItem,
    InvestigationDecision,
    RcaAndPlanOutput,
    RemediationPlan,
    RiskLevel,
    RootCauseReport,
    TriageResult,
)
from backend.mcp_servers.schemas import RemediationAction
from backend.ml.schemas import IncidentAlert
from backend.rag.schemas import RetrievedChunk

TModel = TypeVar("TModel", bound=BaseModel)


class StructuredLLMProtocol(Protocol):
    """Protocol implemented by Gemini and deterministic mock LLM adapters."""

    def generate_triage(self, alert: IncidentAlert) -> tuple[TriageResult, int]:
        """Analyze an incoming `IncidentAlert` and return initial triage + token count."""
        ...

    def assess_evidence(
        self,
        triage: TriageResult,
        evidence: Sequence[EvidenceItem],
        budget: AgentBudget,
    ) -> tuple[InvestigationDecision, int]:
        """Decide whether gathered evidence suffices for root-cause synthesis."""
        ...

    def synthesize_rca_and_plan(
        self,
        alert: IncidentAlert,
        triage: TriageResult,
        evidence: Sequence[EvidenceItem],
        runbook_chunks: Sequence[RetrievedChunk],
    ) -> tuple[RcaAndPlanOutput, int]:
        """Produce a grounded `RootCauseReport` and `RemediationPlan` + token count."""
        ...


class GeminiStructuredLLM:
    """Google GenAI (`google-genai`) structured-output adapter for SentinelOps."""

    def __init__(self, *, api_key: str, model: str = "gemini-2.5-flash") -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("GOOGLE_API_KEY must be configured for GeminiStructuredLLM")

        from google import genai

        self._model = model
        self._client = genai.Client(api_key=cleaned_key)

    def _generate_model(self, prompt: str, schema: type[TModel]) -> tuple[TModel, int]:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.1,
            ),
        )
        raw_text = response.text
        if not raw_text:
            raise ValueError(f"Gemini returned an empty response for {schema.__name__}")

        usage = getattr(response, "usage_metadata", None)
        total_tokens = int(getattr(usage, "total_token_count", 0) or 0)
        return schema.model_validate_json(raw_text), total_tokens

    def generate_triage(self, alert: IncidentAlert) -> tuple[TriageResult, int]:
        """Generate structured initial hypotheses from an `IncidentAlert`."""
        prompt = (
            "You are the SentinelOps Triage Agent. Analyze the following anomaly alert and "
            "produce 2-4 concise, ranked root-cause hypotheses.\n\n"
            f"Alert JSON:\n{alert.model_dump_json(indent=2)}"
        )
        return self._generate_model(prompt, TriageResult)

    def assess_evidence(
        self,
        triage: TriageResult,
        evidence: Sequence[EvidenceItem],
        budget: AgentBudget,
    ) -> tuple[InvestigationDecision, int]:
        """Assess evidence completeness and decide whether to loop for deeper logs."""
        evidence_json = json.dumps([item.model_dump() for item in evidence], indent=2)
        prompt = (
            "You are the SentinelOps Investigation Agent. Determine if the gathered evidence "
            "is sufficient to identify the root cause with high confidence. If insufficient, "
            "set sufficient=false and provide a narrow follow_up_keyword.\n\n"
            f"Triage:\n{triage.model_dump_json(indent=2)}\n\n"
            f"Budget remaining steps: {budget.max_steps - budget.current_steps}\n\n"
            f"Evidence:\n{evidence_json}"
        )
        return self._generate_model(prompt, InvestigationDecision)

    def synthesize_rca_and_plan(
        self,
        alert: IncidentAlert,
        triage: TriageResult,
        evidence: Sequence[EvidenceItem],
        runbook_chunks: Sequence[RetrievedChunk],
    ) -> tuple[RcaAndPlanOutput, int]:
        """Synthesize a grounded `RootCauseReport` and safe `RemediationPlan`."""
        evidence_json = json.dumps([item.model_dump() for item in evidence], indent=2)
        runbooks_json = json.dumps(
            [
                {
                    "citation": chunk.citation,
                    "service_tags": chunk.service_tags,
                    "content": chunk.content,
                }
                for chunk in runbook_chunks
            ],
            indent=2,
        )
        prompt = (
            "You are the SentinelOps RCA & Remediation Agent. Ground your root cause and "
            "remediation plan strictly in the provided evidence and runbooks. Include exact "
            "`filename#section` citations in `runbook_citations`. Choose one action_type from: "
            "restart_pool, scale_replicas, flush_cache, rollback_deploy.\n\n"
            f"Alert:\n{alert.model_dump_json(indent=2)}\n\n"
            f"Triage:\n{triage.model_dump_json(indent=2)}\n\n"
            f"Evidence:\n{evidence_json}\n\n"
            f"Runbooks:\n{runbooks_json}"
        )
        return self._generate_model(prompt, RcaAndPlanOutput)


class DeterministicMockLLM:
    """Offline deterministic LLM adapter for CI tests and zero-cost local dry runs."""

    def __init__(
        self,
        *,
        force_insufficient_evidence: bool = False,
        tokens_per_call: int = 250,
    ) -> None:
        self._force_insufficient = force_insufficient_evidence
        self._tokens_per_call = tokens_per_call

    def generate_triage(self, alert: IncidentAlert) -> tuple[TriageResult, int]:
        """Derive deterministic hypotheses from the alert's top contributing features."""
        top_names = [feat.feature_name for feat in alert.top_contributing_features[:3]]
        joined = " ".join(top_names)
        hypotheses: list[str] = []
        if "db_conn_pool" in joined:
            hypotheses.append("Database connection pool exhaustion causing acquisition timeouts")
        if "memory_pct" in joined:
            hypotheses.append("Sustained heap memory leak triggering GC overhead")
        if "error_rate_pct" in joined:
            hypotheses.append("Upstream gateway HTTP 502 spike or retry storm")
        if "cpu_pct" in joined:
            hypotheses.append("Cache stampede driving CPU and database saturation")
        if not hypotheses:
            hypotheses.append(f"Anomalous metric drift detected on {alert.affected_service}")

        return (
            TriageResult(
                severity=alert.severity,
                hypothesis_list=hypotheses,
                target_service=alert.affected_service,
            ),
            self._tokens_per_call,
        )

    def assess_evidence(
        self,
        triage: TriageResult,
        evidence: Sequence[EvidenceItem],
        budget: AgentBudget,
    ) -> tuple[InvestigationDecision, int]:
        """Mark evidence sufficient once gathered unless configured to loop for tests."""
        del triage, budget
        if self._force_insufficient:
            return (
                InvestigationDecision(
                    sufficient=False,
                    follow_up_keyword="POOL_TIMEOUT",
                    follow_up_severity="ERROR",
                    minutes_back=120,
                    rationale="Mock LLM forced loop to verify AgentBudget termination.",
                ),
                self._tokens_per_call,
            )

        has_metrics = any(item.source_tool == "query_service_metrics" for item in evidence)
        has_logs = any(item.source_tool == "search_error_logs" for item in evidence)
        sufficient = has_metrics and has_logs
        return (
            InvestigationDecision(
                sufficient=sufficient,
                follow_up_keyword=None if sufficient else "ERROR",
                follow_up_severity="ERROR",
                minutes_back=120,
                rationale=(
                    "Both metric trends and log snippets are available."
                    if sufficient
                    else "Need additional correlated error log evidence."
                ),
            ),
            self._tokens_per_call,
        )

    def synthesize_rca_and_plan(
        self,
        alert: IncidentAlert,
        triage: TriageResult,
        evidence: Sequence[EvidenceItem],
        runbook_chunks: Sequence[RetrievedChunk],
    ) -> tuple[RcaAndPlanOutput, int]:
        """Synthesize deterministic RCA report and safe remediation plan."""
        combined_text = " ".join(
            [
                *triage.hypothesis_list,
                *(item.summary for item in evidence),
                *(item.raw_snippet for item in evidence),
            ]
        ).lower()

        action_type: RemediationAction
        risk_level: RiskLevel
        if "pool_timeout" in combined_text or "db_conn_pool" in combined_text:
            action_type = "restart_pool"
            params: dict[str, str | int | float | bool] = {"pool": "primary"}
            root_cause = (
                f"Connection pool exhaustion on {triage.target_service} saturated active "
                "connections and caused request timeouts."
            )
            risk_level = "medium"
            rollback = "Restore previous PgBouncer pool configuration and pause prefetch traffic."
        elif "memory" in combined_text or "gc_overhead" in combined_text:
            action_type = "rollback_deploy"
            params = {"revision": 1}
            root_cause = (
                f"Sustained memory leak on {triage.target_service} caused GC thrashing "
                "and elevated tail latency."
            )
            risk_level = "medium"
            rollback = "Re-apply prior stable container digest with maxUnavailable=1."
        elif "cache_miss_burst" in combined_text or "stampede" in combined_text:
            action_type = "flush_cache"
            params = {"key_prefix": "catalog:sku:", "enable_singleflight": True}
            root_cause = (
                f"Hot-key cache stampede affecting {triage.target_service} drove thundering-herd "
                "load onto CPU and database connections."
            )
            risk_level = "medium"
            rollback = "Re-enable stale-while-revalidate and throttle cache warmer concurrency."
        else:
            action_type = "scale_replicas"
            params = {"replicas": 6}
            root_cause = (
                f"Upstream gateway failures elevated error rates and latency on "
                f"{triage.target_service}."
            )
            risk_level = "low"
            rollback = "Scale deployment replicas back to baseline count once error rate < 0.5%."

        citations = [chunk.citation for chunk in runbook_chunks]
        report = RootCauseReport(
            root_cause=root_cause,
            confidence_score=0.88 if citations else 0.72,
            supporting_evidence=list(evidence[:6])
            or [
                EvidenceItem(
                    source_tool="anomaly_detector",
                    summary=f"Anomaly score {alert.anomaly_score:.4f} >= {alert.threshold:.4f}",
                    raw_snippet=alert.model_dump_json(),
                )
            ],
            runbook_citations=citations,
            blast_radius=f"Localized impact on {triage.target_service} and dependent callers",
        )
        plan = RemediationPlan(
            action_type=action_type,
            target_service=triage.target_service,
            parameters=params,
            risk_level=risk_level,
            rollback_plan=rollback,
        )
        return RcaAndPlanOutput(report=report, plan=plan), self._tokens_per_call
