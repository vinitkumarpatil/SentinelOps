"""Environment-backed configuration for the SentinelOps LangGraph agent orchestrator."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    """Settings for Gemini LLM calls, checkpointer storage, and MCP integration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)
    google_api_key: str = Field(default="")
    checkpoints_db_path: Path = Field(default=Path("data/checkpoints.db"))
    mcp_server_url: str = Field(default="http://127.0.0.1:8001/mcp", min_length=1)
    remediation_approval_token: str = Field(default="")
    default_max_steps: int = Field(default=8, ge=1, le=50)
    default_max_tokens: int = Field(default=25_000, ge=100)


def get_agent_settings() -> AgentSettings:
    """Load agent orchestrator settings from environment variables / `.env`."""
    return AgentSettings()
