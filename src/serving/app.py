"""FastAPI inference application with Prometheus /metrics endpoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.config import load_serving_config
from src.serving.recommender_service import RecommenderService
from src.serving.schemas import (
    EventIn,
    EventResponse,
    HealthResponse,
    RecommendationResponse,
    SimilarItemsResponse,
)


def create_app(service: RecommenderService | None = None) -> FastAPI:
    """Create and configure the FastAPI recommendation application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "service", None) is None:
            cfg = load_serving_config()
            svc = RecommenderService(cfg)
            svc.load_models()
            svc.postgres.ensure_schema()
            app.state.service = svc
        yield

    app = FastAPI(
        title="Personalized Product Recommendation Engine",
        version="0.1.0",
        lifespan=lifespan,
    )
    if service is not None:
        app.state.service = service

    def _get_service() -> RecommenderService:
        svc: RecommenderService | None = getattr(app.state, "service", None)
        if svc is None or not svc.models_loaded:
            raise HTTPException(status_code=503, detail="Recommender service not initialized")
        return svc

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        svc: RecommenderService | None = getattr(app.state, "service", None)
        if svc is None:
            raise HTTPException(status_code=503, detail="Service uninitialized")
        return svc.health()

    @app.get("/v1/recommendations/{visitor_id}", response_model=RecommendationResponse)
    def recommend_for_visitor(
        visitor_id: int,
        background_tasks: BackgroundTasks,
        k: int = Query(default=10, ge=1, le=100),
        recent_items: str | None = Query(
            default=None,
            description="Comma-separated item IDs (max 50) for session cold-start context",
        ),
        exclude_seen: bool = Query(default=True),
    ) -> RecommendationResponse:
        svc = _get_service()
        parsed_recent: list[int] | None = None
        if recent_items:
            try:
                parsed_recent = [int(x.strip()) for x in recent_items.split(",") if x.strip()]
            except ValueError as exc:
                raise HTTPException(
                    status_code=422, detail="recent_items must be comma-separated integers"
                ) from exc
            if len(parsed_recent) > 50:
                raise HTTPException(
                    status_code=422, detail="recent_items cannot exceed 50 items"
                )
        return svc.get_recommendations(
            visitor_id=visitor_id,
            k=k,
            recent_items=parsed_recent,
            exclude_seen=exclude_seen,
            background_tasks=background_tasks,
        )

    @app.get("/v1/similar-items/{itemid}", response_model=SimilarItemsResponse)
    def similar_items(
        itemid: int,
        k: int = Query(default=10, ge=1, le=100),
    ) -> SimilarItemsResponse:
        svc = _get_service()
        return svc.get_similar_items(item_id=itemid, k=k)

    @app.post("/v1/events", response_model=EventResponse)
    def ingest_event(payload: EventIn) -> EventResponse:
        svc = _get_service()
        return svc.record_event(payload)

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
