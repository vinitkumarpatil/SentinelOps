"""FastAPI application exposing SentinelOps simulation, SSE streaming, HITL, and metrics."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.agents.llm import StructuredLLMProtocol
from backend.api.config import APISettings, get_api_settings
from backend.api.schemas import (
    DecisionRequest,
    DecisionResponse,
    HealthResponse,
    MetricsOverviewResponse,
    SimulateIncidentRequest,
    SimulateIncidentResponse,
)
from backend.api.service import (
    IncidentNotFoundError,
    IncidentService,
    IncidentStateError,
    MCPClientFactory,
)
from backend.ml.detector import AnomalyDetector


def create_app(
    settings: APISettings | None = None,
    *,
    detector: AnomalyDetector | None = None,
    llm: StructuredLLMProtocol | None = None,
    mcp_client_factory: MCPClientFactory | None = None,
) -> FastAPI:
    """Create and configure the SentinelOps FastAPI application."""
    cfg = settings if settings is not None else get_api_settings()
    service = IncidentService(
        cfg,
        detector=detector,
        llm=llm,
        mcp_client_factory=mcp_client_factory,
    )

    application = FastAPI(
        title="SentinelOps Mission Control API",
        version="1.0.0",
        description="Autonomous Multi-Agent Incident Intelligence & Self-Healing Platform API",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.incident_service = service

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def healthcheck() -> HealthResponse:
        """Liveness and container healthcheck endpoint."""
        return HealthResponse()

    @application.post(
        "/api/incidents/simulate",
        response_model=SimulateIncidentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["incidents"],
    )
    async def simulate_incident(req: SimulateIncidentRequest) -> SimulateIncidentResponse:
        """Inject a fault scenario, run Stage 1 ML detection, and launch LangGraph."""
        try:
            return await service.simulate_incident(req)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

    @application.get("/api/incidents/{thread_id}/stream", tags=["incidents"])
    async def stream_incident(thread_id: str) -> StreamingResponse:
        """Stream real-time SSE node transitions, citations, and HITL pause payloads."""
        try:
            generator = service.stream_events(thread_id)
            # Validate thread exists before returning 200 SSE response headers.
            first_chunk = await anext(generator)
        except IncidentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except StopAsyncIteration:

            async def _empty() -> StreamingResponse:  # pragma: no cover - defensive
                return StreamingResponse(iter(()), media_type="text/event-stream")

            return await _empty()

        async def _event_stream() -> AsyncIterator[str]:
            yield first_chunk
            async for frame in generator:
                yield frame

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post(
        "/api/incidents/{thread_id}/decision",
        response_model=DecisionResponse,
        tags=["incidents"],
    )
    async def submit_decision(thread_id: str, req: DecisionRequest) -> DecisionResponse:
        """Resume a paused HITL LangGraph thread with approve or reject."""
        try:
            return await service.resume_decision(thread_id, req)
        except IncidentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except IncidentStateError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @application.get(
        "/api/metrics/overview",
        response_model=MetricsOverviewResponse,
        tags=["metrics"],
    )
    async def metrics_overview() -> MetricsOverviewResponse:
        """Return cost, latency, telemetry anomaly counts, model F1, and recent audit logs."""
        return service.get_metrics_overview()

    return application


app = create_app()
