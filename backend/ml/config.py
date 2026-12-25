"""Environment-backed configuration for the SentinelOps ML pipeline."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MLSettings(BaseSettings):
    """Settings for telemetry simulation, anomaly training, and inference."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    telemetry_seed: int = Field(default=42, ge=0)
    anomaly_threshold: float = Field(default=0.75, ge=0.0)
    telemetry_db_path: Path = Field(default=Path("data/telemetry.db"))
    model_artifact_path: Path = Field(default=Path("data/models/anomaly_detector.joblib"))
    model_metrics_path: Path = Field(default=Path("data/models/metrics.json"))


def get_ml_settings() -> MLSettings:
    """Load ML pipeline settings from environment variables / `.env`."""
    return MLSettings()
