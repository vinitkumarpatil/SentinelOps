"""Environment-backed configuration for SentinelOps observability and cost telemetry."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ObservabilitySettings(BaseSettings):
    """Settings for OpenTelemetry spans, optional Langfuse export, and token pricing."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    otel_service_name: str = Field(default="sentinelops", min_length=1)
    traces_jsonl_path: Path = Field(default=Path("data/traces.jsonl"))
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", min_length=1)
    input_token_cost_per_1m_usd: float = Field(default=0.30, ge=0.0)
    output_token_cost_per_1m_usd: float = Field(default=2.50, ge=0.0)

    @property
    def langfuse_enabled(self) -> bool:
        """Return True only when both Langfuse API credentials are provided."""
        return bool(self.langfuse_public_key.strip() and self.langfuse_secret_key.strip())


def get_observability_settings() -> ObservabilitySettings:
    """Load observability settings from environment variables / `.env`."""
    return ObservabilitySettings()
