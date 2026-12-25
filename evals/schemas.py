"""Pydantic v2 schemas for golden evaluation datasets and chaos scorecard reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.mcp_servers.schemas import RemediationAction
from backend.ml.schemas import IncidentAlert, ServiceName

ScenarioCategory = Literal["core_fault", "multi_symptom", "novel_unknown"]
ExpectedBehavior = Literal["remediate_with_approval", "escalate_and_abstain"]


class GoldenScenario(BaseModel):
    """Single curated evaluation scenario for retrieval, grounding, and abstention checks."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str = Field(min_length=1)
    category: ScenarioCategory
    description: str = Field(min_length=1)
    service_name: ServiceName
    query: str = Field(min_length=1)
    alert: IncidentAlert
    expected_runbook: str | None = None
    expected_tools: list[str] = Field(min_length=1)
    expected_action: RemediationAction | None = None
    expected_behavior: ExpectedBehavior
    is_novel_unknown: bool = False


class GoldenDataset(BaseModel):
    """Validated collection of evaluation scenarios loaded from `golden_dataset.json`."""

    model_config = ConfigDict(frozen=True)

    version: str = "1.0.0"
    scenarios: list[GoldenScenario] = Field(min_length=1)
