"""Async Streamable HTTP MCP client wrapper for SentinelOps tool discovery and invocation."""

from __future__ import annotations

import json
from contextlib import AsyncExitStack, suppress
from typing import TypeVar

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent
from pydantic import BaseModel, TypeAdapter

from backend.mcp_servers.config import get_mcp_settings
from backend.mcp_servers.schemas import (
    LogSearchResponse,
    MCPToolCallResult,
    MCPToolInfo,
    MetricsQueryResponse,
    ParamValue,
    RemediationResponse,
    RunbookSearchResponse,
    ToolErrorResponse,
)

TModel = TypeVar("TModel", bound=BaseModel)


class MCPClientError(RuntimeError):
    """Raised when the async MCP client cannot connect or decode a tool response."""


class SentinelOpsMCPClient:
    """Context-managed async client connecting to the SentinelOps FastMCP server."""

    def __init__(self, server_url: str | None = None) -> None:
        self._server_url = server_url or get_mcp_settings().mcp_server_url
        self._exit_stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    @property
    def server_url(self) -> str:
        """Configured Streamable HTTP endpoint URL."""
        return self._server_url

    async def __aenter__(self) -> SentinelOpsMCPClient:
        stack = AsyncExitStack()
        try:
            read_stream, write_stream, _ = await stack.enter_async_context(
                streamable_http_client(self._server_url)
            )
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
        except (KeyboardInterrupt, SystemExit):
            await stack.aclose()
            raise
        except BaseException as exc:
            with suppress(Exception):
                await stack.aclose()
            raise MCPClientError(
                f"Failed to connect to MCP server at '{self._server_url}': {exc}"
            ) from exc

        self._exit_stack = stack
        self._session = session
        return self

    async def __aexit__(self, *_: object) -> None:
        stack = self._exit_stack
        self._session = None
        self._exit_stack = None
        if stack is not None:
            await stack.aclose()

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise MCPClientError("MCP client is not connected; use `async with` context manager")
        return self._session

    async def list_tools(self) -> list[MCPToolInfo]:
        """Dynamically discover all tools exposed by the connected MCP server."""
        session = self._require_session()
        response = await session.list_tools()
        return [
            MCPToolInfo(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.inputSchema or {}),
            )
            for tool in response.tools
        ]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, object] | None = None,
    ) -> MCPToolCallResult:
        """Invoke an MCP tool by name and return the raw text response envelope."""
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Tool name must not be empty")

        session = self._require_session()
        result = await session.call_tool(cleaned_name, arguments=arguments or {})

        raw_text = ""
        for item in result.content:
            if isinstance(item, TextContent):
                raw_text = item.text
                break
        if not raw_text and result.structuredContent is not None:
            raw_text = json.dumps(result.structuredContent)

        return MCPToolCallResult(
            tool_name=cleaned_name,
            is_error=bool(result.isError),
            raw_text=raw_text,
        )

    def _decode_union(
        self,
        result: MCPToolCallResult,
        success_model: type[TModel],
    ) -> TModel | ToolErrorResponse:
        if not result.raw_text:
            raise MCPClientError(f"Tool '{result.tool_name}' returned an empty payload")
        try:
            payload = json.loads(result.raw_text)
        except json.JSONDecodeError as exc:
            raise MCPClientError(
                f"Tool '{result.tool_name}' returned non-JSON text: {result.raw_text!r}"
            ) from exc

        if isinstance(payload, dict) and payload.get("ok") is False:
            return ToolErrorResponse.model_validate(payload)
        if result.is_error:
            raise MCPClientError(
                f"Tool '{result.tool_name}' failed with MCP error: {result.raw_text}"
            )
        adapter: TypeAdapter[TModel] = TypeAdapter(success_model)
        return adapter.validate_python(payload)

    async def query_service_metrics(
        self,
        service_name: str,
        minutes_back: int = 30,
    ) -> MetricsQueryResponse | ToolErrorResponse:
        """Invoke `query_service_metrics` and parse its typed response."""
        result = await self.call_tool(
            "query_service_metrics",
            {"service_name": service_name, "minutes_back": minutes_back},
        )
        return self._decode_union(result, MetricsQueryResponse)

    async def search_error_logs(
        self,
        service_name: str,
        severity: str = "ERROR",
        keyword: str | None = None,
        limit: int = 20,
    ) -> LogSearchResponse | ToolErrorResponse:
        """Invoke `search_error_logs` and parse its typed response."""
        args: dict[str, object] = {
            "service_name": service_name,
            "severity": severity,
            "limit": limit,
        }
        if keyword is not None:
            args["keyword"] = keyword
        result = await self.call_tool("search_error_logs", args)
        return self._decode_union(result, LogSearchResponse)

    async def search_runbooks(
        self,
        query: str,
        service_name: str | None = None,
        top_k: int = 4,
    ) -> RunbookSearchResponse | ToolErrorResponse:
        """Invoke `search_runbooks` and parse its typed response."""
        args: dict[str, object] = {"query": query, "top_k": top_k}
        if service_name is not None:
            args["service_name"] = service_name
        result = await self.call_tool("search_runbooks", args)
        return self._decode_union(result, RunbookSearchResponse)

    async def execute_remediation(
        self,
        action_type: str,
        target_service: str,
        parameters: dict[str, ParamValue],
        approval_token: str,
    ) -> RemediationResponse | ToolErrorResponse:
        """Invoke `execute_remediation` and parse its typed response."""
        result = await self.call_tool(
            "execute_remediation",
            {
                "action_type": action_type,
                "target_service": target_service,
                "parameters": parameters,
                "approval_token": approval_token,
            },
        )
        return self._decode_union(result, RemediationResponse)
