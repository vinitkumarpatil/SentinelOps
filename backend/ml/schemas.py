"""Pydantic v2 schemas for telemetry simulation, ML training, and anomaly alerts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ServiceName = Literal["checkout-api", "payment-worker", "inventory-db"]
SERVICE_NAMES: tuple[ServiceName, ...] = (
    "checkout-api",
    "payment-worker",
    "inventory-db",
)

FaultType = Literal[
    "db_conn_pool_exhaustion",
    "memory_leak",
    "upstream_gateway_502_spike",
    "cache_stampede",
]
FAULT_TYPES: tuple[FaultType, ...] = (
    "db_conn_pool_exhaustion",
    "memory_leak",
    "upstream_gateway_502_spike",
    "cache_stampede",
)

Severity = Literal["low", "medium", "high", "critical"]
LogLevel = Literal["INFO", "WARN", "ERROR"]
LogAttributeValue = str | int | float | bool


def _ensure_utc(value: datetime) -> datetime:
    """Normalize a datetime value to timezone-aware UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class TelemetryRecord(BaseModel):
    """Single microservice telemetry observation."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    service_name: ServiceName
    cpu_pct: float = Field(ge=0.0, le=100.0)
    memory_pct: float = Field(ge=0.0, le=100.0)
    p95_latency_ms: float = Field(ge=0.0)
    error_rate_pct: float = Field(ge=0.0, le=100.0)
    db_conn_pool_pct: float = Field(ge=0.0, le=100.0)
    is_anomaly: bool = False
    fault_type: FaultType | None = None

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Ensure timestamps are timezone-aware UTC."""
        return _ensure_utc(value)

    @model_validator(mode="after")
    def validate_fault_label_consistency(self) -> Self:
        """Ensure `is_anomaly` and `fault_type` agree."""
        if self.is_anomaly and self.fault_type is None:
            raise ValueError("fault_type must be set when is_anomaly is True")
        if not self.is_anomaly and self.fault_type is not None:
            raise ValueError("fault_type must be None when is_anomaly is False")
        return self


class StructuredLogEntry(BaseModel):
    """Structured JSON log line correlated with telemetry events."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    service: ServiceName
    level: LogLevel
    trace_id: str = Field(min_length=1)
    component: str = Field(min_length=1)
    event: str = Field(min_length=1)
    message: str = Field(min_length=1)
    attributes: dict[str, LogAttributeValue] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Ensure log timestamps are timezone-aware UTC."""
        return _ensure_utc(value)


class FaultWindow(BaseModel):
    """Definition of an injected fault interval on a specific service."""

    model_config = ConfigDict(frozen=True)

    service_name: ServiceName
    fault_type: FaultType
    start_step: int = Field(ge=0)
    end_step: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """Ensure fault interval has positive duration."""
        if self.end_step <= self.start_step:
            raise ValueError("end_step must be strictly greater than start_step")
        return self


class SimulationOutput(BaseModel):
    """Complete output of a telemetry simulation run."""

    telemetry: list[TelemetryRecord]
    logs: list[StructuredLogEntry]


class FeatureConfig(BaseModel):
    """Deterministic rolling-window feature engineering configuration."""

    model_config = ConfigDict(frozen=True)

    window_size: int = Field(default=5, ge=2)
    lag_steps: int = Field(default=5, ge=1)
    latency_error_epsilon: float = Field(default=0.1, gt=0.0)


class ConfusionMatrix(BaseModel):
    """Binary confusion matrix counts."""

    model_config = ConfigDict(frozen=True)

    tn: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    tp: int = Field(ge=0)


class EvaluationMetrics(BaseModel):
    """Binary classification metrics on an evaluation split."""

    model_config = ConfigDict(frozen=True)

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    confusion_matrix: ConfusionMatrix


class SplitSummary(BaseModel):
    """Audit metadata verifying strictly chronological, zero-leakage splits."""

    model_config = ConfigDict(frozen=True)

    train_rows: int = Field(ge=0)
    val_rows: int = Field(ge=0)
    test_rows: int = Field(ge=0)
    train_anomalies: int = Field(ge=0)
    val_anomalies: int = Field(ge=0)
    test_anomalies: int = Field(ge=0)
    train_start: datetime
    train_end: datetime
    val_start: datetime
    val_end: datetime
    test_start: datetime
    test_end: datetime


class TrainingMetrics(BaseModel):
    """Persisted model evaluation report written to `metrics.json`."""

    model_config = ConfigDict(frozen=True)

    model_version: str
    trained_at: datetime
    random_seed: int
    feature_count: int = Field(ge=1)
    feature_columns: list[str]
    threshold: float
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    confusion_matrix: ConfusionMatrix
    validation_metrics: EvaluationMetrics
    test_metrics: EvaluationMetrics
    per_fault_recall: dict[str, float]
    split_summary: SplitSummary


class ArtifactMetadata(BaseModel):
    """Validated metadata stored alongside the serialized sklearn pipeline."""

    model_config = ConfigDict(frozen=True)

    model_version: str
    trained_at: datetime
    feature_columns: list[str] = Field(min_length=1)
    feature_config: FeatureConfig
    threshold: float
    baseline_means: dict[str, float]
    baseline_stds: dict[str, float]


class FeatureContribution(BaseModel):
    """Per-feature z-score deviation relative to the normal training baseline."""

    model_config = ConfigDict(frozen=True)

    feature_name: str
    value: float
    baseline_mean: float
    z_score: float
    abs_z_score: float = Field(ge=0.0)


class IncidentAlert(BaseModel):
    """Structured incident alert emitted when an anomaly is detected."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    affected_service: ServiceName
    severity: Severity
    anomaly_score: float
    threshold: float
    is_anomaly: bool = True
    top_contributing_features: list[FeatureContribution] = Field(min_length=1)

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Ensure alert timestamps are timezone-aware UTC."""
        return _ensure_utc(value)


class DetectionResult(BaseModel):
    """Row-level anomaly detection output."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    service_name: ServiceName
    anomaly_score: float
    is_anomaly: bool
    alert: IncidentAlert | None = None

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Ensure detection timestamps are timezone-aware UTC."""
        return _ensure_utc(value)
