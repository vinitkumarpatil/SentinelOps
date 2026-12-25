"""Environment-backed configuration for the SentinelOps FastAPI SSE server."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class APISettings(BaseSettings):
    """Settings for the FastAPI HTTP/SSE API server and downstream integrations."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="SentinelOps", min_length=1)
    api_host: str = Field(default="0.0.0.0", min_length=1)
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = Field(default="http://localhost:3000,http://127.0.0.1:3000")
    use_mock_llm: bool = Field(default=True)
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)
    google_api_key: str = Field(default="")
    mcp_server_url: str = Field(default="http://127.0.0.1:8001/mcp", min_length=1)
    remediation_approval_token: str = Field(default="")
    telemetry_seed: int = Field(default=42, ge=0)
    telemetry_db_path: Path = Field(default=Path("data/telemetry.db"))
    model_artifact_path: Path = Field(default=Path("data/models/anomaly_detector.joblib"))
    model_metrics_path: Path = Field(default=Path("data/models/metrics.json"))
    checkpoints_db_path: Path = Field(default=Path("data/checkpoints.db"))
    audit_log_path: Path = Field(default=Path("data/audit_log.json"))
    traces_jsonl_path: Path = Field(default=Path("data/traces.jsonl"))
    input_token_cost_per_1m_usd: float = Field(default=0.30, ge=0.0)
    output_token_cost_per_1m_usd: float = Field(default=2.50, ge=0.0)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


def get_api_settings() -> APISettings:
    """Load API settings from environment variables / `.env`."""
    return APISettings()
