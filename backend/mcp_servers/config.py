"""Environment-backed configuration for the SentinelOps FastMCP server and client."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPSettings(BaseSettings):
    """Settings for the FastMCP Streamable HTTP server, tools, and client."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mcp_server_host: str = Field(default="127.0.0.1", min_length=1)
    mcp_server_port: int = Field(default=8001, ge=1, le=65535)
    mcp_server_url: str = Field(default="http://127.0.0.1:8001/mcp", min_length=1)
    telemetry_db_path: Path = Field(default=Path("data/telemetry.db"))
    qdrant_db_path: Path = Field(default=Path("data/qdrant_db"))
    qdrant_collection_name: str = Field(default="sentinelops_runbooks", min_length=1)
    audit_log_path: Path = Field(default=Path("data/audit_log.json"))
    remediation_approval_token: str = Field(default="")


def get_mcp_settings() -> MCPSettings:
    """Load MCP server and client settings from environment variables / `.env`."""
    return MCPSettings()
