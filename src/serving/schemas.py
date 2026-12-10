"""Pydantic request and response schemas for the FastAPI inference service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models_loaded: bool
    model_version: str
    postgres: Literal["up", "down"]
    redis: Literal["up", "down"]


class RecommendedItem(BaseModel):
    itemid: int
    rank: int
    categoryid: int | None = None
    reason: str


class RecommendationResponse(BaseModel):
    visitor_id: int
    strategy: str
    model_version: str
    cache_hit: bool
    latency_ms: float
    items: list[RecommendedItem]


class SimilarItem(BaseModel):
    itemid: int
    rank: int
    categoryid: int | None = None


class SimilarItemsResponse(BaseModel):
    itemid: int
    cache_hit: bool
    latency_ms: float
    items: list[SimilarItem]


class EventIn(BaseModel):
    visitorid: int = Field(ge=0)
    itemid: int = Field(ge=0)
    event: Literal["view", "addtocart", "transaction"]
    timestamp: int = Field(ge=0)


class EventResponse(BaseModel):
    status: Literal["accepted"]
    postgres_logged: bool
    cache_invalidated: bool
