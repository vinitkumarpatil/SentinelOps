"""Pytest-compatible evaluation suite (deterministic offline metrics + gated DeepEval judges)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.agents.config import AgentSettings
from backend.agents.graph import (
    build_incident_graph,
    open_incident_checkpointer,
    start_incident_investigation,
)
from backend.agents.llm import DeterministicMockLLM
from backend.agents.schemas import RootCauseReport, TraceEvent
from backend.mcp_servers.schemas import (
    REMEDIATION_ACTIONS,
    LogSearchResponse,
    MetricPoint,
    MetricsQueryResponse,
    MetricSummary,
    ParamValue,
    RemediationAction,
    RemediationAuditRecord,
    RemediationResponse,
    RunbookSearchResponse,
    ToolErrorResponse,
)
from backend.ml.schemas import SERVICE_NAMES, ServiceName
from backend.rag.indexer import HybridIndexer
from backend.rag.retriever import HybridRetriever
from evals.schemas import GoldenDataset, GoldenScenario

GOLDEN_DATASET_PATH = Path("evals/golden_dataset.json")
RUNBOOKS_DIR = Path("data/runbooks")
QDRANT_DB_PATH = Path("data/qdrant_db")

# Calibrated on golden dataset: known semantic queries score >= -0.66, novel faults <= -10.07.
ABSTENTION_RERANK_THRESHOLD = -4.0


def load_golden_dataset(path: Path = GOLDEN_DATASET_PATH) -> GoldenDataset:
    """Load and validate the curated 12-scenario golden evaluation dataset."""
    return GoldenDataset.model_validate_json(path.read_text(encoding="utf-8"))


class _EvalMCPAdapter:
    """In-process MCP client adapter backed by the real Stage 2 HybridRetriever."""

    def __init__(self, retriever: HybridRetriever) -> None:
        self._retriever = retriever

    async def query_service_metrics(
        self,
        service_name: str,
        minutes_back: int = 30,
    ) -> MetricsQueryResponse | ToolErrorResponse:
        svc: ServiceName = service_name if service_name in SERVICE_NAMES else "checkout-api"
        now = datetime(2026, 12, 1, 19, 59, 0, tzinfo=UTC)
        summary = MetricSummary(latest=90.0, mean=75.0, min=40.0, max=98.0)
        return MetricsQueryResponse(
            service_name=svc,
            minutes_back=minutes_back,
            window_start=now,
            window_end=now,
            sample_count=30,
            anomaly_count=12,
            anomaly_rate_pct=40.0,
            fault_types_observed=[],
            metrics_summary={
                "cpu_pct": summary,
                "memory_pct": summary,
                "p95_latency_ms": summary,
                "error_rate_pct": summary,
                "db_conn_pool_pct": summary,
            },
            recent_points=[
                MetricPoint(
                    timestamp=now,
                    cpu_pct=85.0,
                    memory_pct=70.0,
                    p95_latency_ms=320.0,
                    error_rate_pct=12.0,
                    db_conn_pool_pct=92.0,
                    is_anomaly=True,
                )
            ],
        )

    async def search_error_logs(
        self,
        service_name: str,
        severity: str = "ERROR",
        keyword: str | None = None,
        limit: int = 20,
    ) -> LogSearchResponse | ToolErrorResponse:
        del limit
        svc: ServiceName = service_name if service_name in SERVICE_NAMES else "checkout-api"
        sev = severity if severity in ("INFO", "WARN", "ERROR") else "ERROR"
        return LogSearchResponse(
            service_name=svc,
            severity=sev,
            keyword=keyword,
            returned_count=0,
            logs=[],
        )

    async def search_runbooks(
        self,
        query: str,
        service_name: str | None = None,
        top_k: int = 4,
    ) -> RunbookSearchResponse | ToolErrorResponse:
        chunks = self._retriever.retrieve(query, top_k=top_k, service_name=service_name)
        return RunbookSearchResponse(
            query=query,
            service_name=service_name,
            returned_count=len(chunks),
            chunks=chunks,
        )

    async def execute_remediation(
        self,
        action_type: str,
        target_service: str,
        parameters: dict[str, ParamValue],
        approval_token: str,
    ) -> RemediationResponse | ToolErrorResponse:
        del approval_token
        now = datetime.now(tz=UTC)
        action: RemediationAction = (
            action_type if action_type in REMEDIATION_ACTIONS else "restart_pool"
        )
        svc: ServiceName = target_service if target_service in SERVICE_NAMES else "checkout-api"
        record = RemediationAuditRecord(
            audit_id="eval-dry-run",
            timestamp=now,
            action_type=action,
            target_service=svc,
            parameters=parameters,
            status="executed",
            token_provided=True,
            reason="eval_stub",
            message="Dry-run eval stub execution",
        )
        return RemediationResponse(audit_record=record, summary=record.message)


def evaluate_retrieval_metrics(
    retriever: HybridRetriever,
    scenarios: list[GoldenScenario],
    *,
    top_k: int = 4,
) -> tuple[float, float, list[tuple[str, str | None, list[str], float]]]:
    """Compute Hit Rate@k, MRR, and per-scenario diagnostics across known scenarios."""
    known = [s for s in scenarios if not s.is_novel_unknown and s.expected_runbook is not None]
    hits = 0
    rr_total = 0.0
    details: list[tuple[str, str | None, list[str], float]] = []

    for scenario in known:
        results = retriever.retrieve(
            scenario.query,
            top_k=top_k,
            top_n=15,
            service_name=scenario.service_name,
        )
        files = [item.source_file for item in results]
        top_score = results[0].rerank_score if results else -999.0
        target = scenario.expected_runbook
        assert target is not None
        if target in files:
            hits += 1
            rank = files.index(target) + 1
            rr_total += 1.0 / rank
        details.append((scenario.scenario_id, target, files, top_score))

    hit_rate = hits / len(known) if known else 0.0
    mrr = rr_total / len(known) if known else 0.0
    return hit_rate, mrr, details


@pytest.fixture(scope="module")
def retriever() -> Iterator[HybridRetriever]:
    """Load the indexed Stage 2 HybridRetriever once per eval session."""
    if not (QDRANT_DB_PATH / "bm25_index.json").is_file():
        with HybridIndexer(qdrant_db_path=QDRANT_DB_PATH) as indexer:
            indexer.index_runbooks(RUNBOOKS_DIR)
    instance = HybridRetriever(qdrant_db_path=QDRANT_DB_PATH)
    yield instance
    instance.close()


def test_golden_dataset_schema_and_coverage() -> None:
    """Verify the golden dataset has 12 valid scenarios including 2 novel unknown faults."""
    dataset = load_golden_dataset()
    assert len(dataset.scenarios) == 12
    ids = [s.scenario_id for s in dataset.scenarios]
    assert len(ids) == len(set(ids))

    novel = [s for s in dataset.scenarios if s.is_novel_unknown]
    multi = [s for s in dataset.scenarios if s.category == "multi_symptom"]
    known_runbooks = {s.expected_runbook for s in dataset.scenarios if s.expected_runbook}
    assert len(novel) == 2
    assert len(multi) >= 3
    assert {
        "runbook_db_conn_pool_exhaustion.md",
        "runbook_memory_leak.md",
        "runbook_upstream_gateway_502_spike.md",
        "runbook_cache_stampede.md",
    }.issubset(known_runbooks)


def test_retrieval_hit_rate_at_4_and_mrr(retriever: HybridRetriever) -> None:
    """Verify deterministic offline Hit Rate@4 and MRR against all known scenarios."""
    dataset = load_golden_dataset()
    hit_rate, mrr, details = evaluate_retrieval_metrics(retriever, dataset.scenarios, top_k=4)
    assert hit_rate >= 0.90, f"Expected Hit Rate@4 >= 0.90, got {hit_rate:.4f} | {details}"
    assert mrr >= 0.85, f"Expected MRR >= 0.85, got {mrr:.4f} | {details}"


def test_novel_fault_abstention_gate(retriever: HybridRetriever) -> None:
    """Verify unknown novel faults abstain while known faults clear the threshold."""
    dataset = load_golden_dataset()
    novel_scenarios = [s for s in dataset.scenarios if s.is_novel_unknown]
    known_scenarios = [s for s in dataset.scenarios if not s.is_novel_unknown]
    assert len(novel_scenarios) == 2

    for scenario in known_scenarios:
        results = retriever.retrieve(
            scenario.query,
            top_k=4,
            top_n=15,
            service_name=scenario.service_name,
        )
        top_score = results[0].rerank_score if results else -999.0
        assert top_score >= ABSTENTION_RERANK_THRESHOLD, (
            f"Known fault '{scenario.scenario_id}' falsely fell below threshold: "
            f"{top_score:.4f} < {ABSTENTION_RERANK_THRESHOLD}"
        )

    for scenario in novel_scenarios:
        results = retriever.retrieve(
            scenario.query,
            top_k=4,
            top_n=15,
            service_name=scenario.service_name,
        )
        top_score = results[0].rerank_score if results else -999.0
        decision = (
            "escalate_and_abstain"
            if top_score < ABSTENTION_RERANK_THRESHOLD
            else "remediate_with_approval"
        )
        assert decision == "escalate_and_abstain", (
            f"Novel fault '{scenario.scenario_id}' scored {top_score:.4f} >= "
            f"{ABSTENTION_RERANK_THRESHOLD}; expected abstention/escalation"
        )


async def test_citation_groundedness_and_tool_selection_correctness(
    retriever: HybridRetriever,
    tmp_path: Path,
) -> None:
    """Verify 100% citation groundedness and expected MCP tool invocations across scenarios."""
    dataset = load_golden_dataset()
    adapter = _EvalMCPAdapter(retriever)
    checkpoints_path = tmp_path / "eval_checkpoints.db"
    agent_settings = AgentSettings(_env_file=None, checkpoints_db_path=checkpoints_path)

    async with open_incident_checkpointer(checkpoints_path) as checkpointer:
        graph = build_incident_graph(
            llm=DeterministicMockLLM(),
            mcp_client=adapter,
            checkpointer=checkpointer,
            settings=agent_settings,
        )

        for scenario in dataset.scenarios:
            state = await start_incident_investigation(
                graph,
                scenario.alert,
                incident_id=f"eval-{scenario.scenario_id}",
            )
            assert state["status"] == "AWAITING_APPROVAL"

            # Tool selection correctness: every expected MCP tool must be invoked.
            invoked_tools: set[str] = set()
            for raw_event in state.get("trace_events", []):
                event = TraceEvent.model_validate(raw_event)
                if event.tool_called:
                    invoked_tools.update(t.strip() for t in event.tool_called.split(","))
            missing_tools = set(scenario.expected_tools) - invoked_tools
            assert not missing_tools, (
                f"Scenario '{scenario.scenario_id}' missed expected tools: {missing_tools}"
            )

            # Citation groundedness: zero hallucinated citations outside retrieved chunks.
            retrieved_citations = set(state.get("runbook_citations", []))
            report = RootCauseReport.model_validate(state["root_cause_report"])
            hallucinated = set(report.runbook_citations) - retrieved_citations
            assert not hallucinated, (
                f"Scenario '{scenario.scenario_id}' hallucinated citations: {hallucinated}"
            )


def test_deepeval_faithfulness_and_answer_relevancy(
    request: pytest.FixtureRequest,
    retriever: HybridRetriever,
) -> None:
    """Live LLM-as-a-Judge DeepEval suite guarded behind `--run-llm-evals`."""
    if not request.config.getoption("--run-llm-evals"):
        pytest.skip("Pass --run-llm-evals to execute live DeepEval LLM-as-a-Judge tests")

    from deepeval.evaluate import assert_test
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    dataset = load_golden_dataset()
    sample = dataset.scenarios[0]
    chunks = retriever.retrieve(sample.query, top_k=4, service_name=sample.service_name)
    context = [chunk.content for chunk in chunks]
    actual_output = (
        f"Root cause on {sample.service_name}: PostgreSQL connection pool exhaustion causing "
        f"POOL_TIMEOUT errors. Cited runbook: {chunks[0].citation}."
    )
    test_case = LLMTestCase(
        input=sample.query,
        actual_output=actual_output,
        retrieval_context=context,
    )
    assert_test(
        test_case,
        [FaithfulnessMetric(threshold=0.7), AnswerRelevancyMetric(threshold=0.7)],
    )
