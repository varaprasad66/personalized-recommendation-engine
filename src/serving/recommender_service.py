"""Inference orchestration, cold-start routing, caching, and logging."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks

from src.config import ServingConfig
from src.models.collaborative import ALSRecommender
from src.models.content import ContentRecommender
from src.models.popularity import PopularityRecommender
from src.models.ranker import LightGBMRanker
from src.models.reranker import MMRReranker
from src.serving.metrics import (
    CACHE_HITS,
    CACHE_MISSES,
    FEEDBACK_EVENTS,
    RECOMMENDATION_LATENCY,
    RECOMMENDATION_REQUESTS,
)
from src.serving.schemas import (
    EventIn,
    EventResponse,
    HealthResponse,
    RecommendationResponse,
    RecommendedItem,
    SimilarItem,
    SimilarItemsResponse,
)
from src.serving.storage import PostgresStore, RedisCache


class RecommenderService:
    """Production inference service wrapping persisted Milestone 2-4 models."""

    def __init__(
        self,
        config: ServingConfig,
        redis_cache: RedisCache | None = None,
        postgres_store: PostgresStore | None = None,
    ) -> None:
        self.config = config
        self.redis = redis_cache or RedisCache(config.redis.url)
        self.postgres = postgres_store or PostgresStore(config.postgres.dsn)

        self.popularity: PopularityRecommender | None = None
        self.als: ALSRecommender | None = None
        self.content: ContentRecommender | None = None
        self.ranker: LightGBMRanker | None = None
        self.reranker: MMRReranker | None = None
        self._item_to_category: dict[int, int | None] = {}
        self._seen_by_user: dict[int, set[int]] = {}
        self.models_loaded: bool = False

    def load_models(self, model_dir: Path | None = None) -> None:
        """Load persisted model artifacts from model_dir."""
        target_dir = model_dir or self.config.models.model_dir
        pop_path = target_dir / "popularity.json"
        als_path = target_dir / "als.joblib"
        cnt_path = target_dir / "content.joblib"
        rnk_path = target_dir / "lgbm_ranker.joblib"
        mmr_path = target_dir / "mmr_reranker.joblib"

        if not pop_path.exists():
            raise FileNotFoundError(f"Popularity artifact not found: {pop_path}")

        self.popularity = PopularityRecommender.load(pop_path)
        self.als = ALSRecommender.load(als_path) if als_path.exists() else None
        self.content = ContentRecommender.load(cnt_path) if cnt_path.exists() else None
        self.ranker = LightGBMRanker.load(rnk_path) if rnk_path.exists() else None
        self.reranker = MMRReranker.load(mmr_path) if mmr_path.exists() else None

        if self.ranker is not None:
            self._item_to_category = {
                iid: vals[5] for iid, vals in self.ranker._item_stats.items()
            }
            seen: dict[int, set[int]] = {}
            for vid, iid in self.ranker._user_item_counts:
                seen.setdefault(vid, set()).add(iid)
            self._seen_by_user = seen

        self.models_loaded = True

    def health(self) -> HealthResponse:
        pg_up = self.postgres.ping()
        redis_up = self.redis.ping()
        status = "ok" if (self.models_loaded and pg_up and redis_up) else "degraded"
        return HealthResponse(
            status=status,
            models_loaded=self.models_loaded,
            model_version=self.config.api.model_version,
            postgres="up" if pg_up else "down",
            redis="up" if redis_up else "down",
        )

    def get_recommendations(
        self,
        visitor_id: int,
        k: int | None = None,
        recent_items: list[int] | None = None,
        exclude_seen: bool = True,
        background_tasks: BackgroundTasks | None = None,
    ) -> RecommendationResponse:
        if not self.models_loaded or self.popularity is None:
            raise RuntimeError("Models are not loaded.")

        t0 = time.perf_counter()
        eff_k = min(k or self.config.api.default_k, self.config.api.max_k)
        use_cache = not recent_items and exclude_seen

        if use_cache:
            cached = self.redis.get_recommendations(visitor_id)
            if cached and len(cached.get("items", [])) >= eff_k:
                CACHE_HITS.labels(endpoint="recommendations").inc()
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                strategy = str(cached["strategy"])
                RECOMMENDATION_REQUESTS.labels(strategy=strategy, status="ok").inc()
                RECOMMENDATION_LATENCY.labels(strategy=strategy).observe(latency_ms / 1000.0)
                return RecommendationResponse(
                    visitor_id=visitor_id,
                    strategy=strategy,
                    model_version=self.config.api.model_version,
                    cache_hit=True,
                    latency_ms=latency_ms,
                    items=[RecommendedItem(**it) for it in cached["items"][:eff_k]],
                )
            CACHE_MISSES.labels(endpoint="recommendations").inc()

        exclude_set: set[int] | None = (
            set(self._seen_by_user.get(visitor_id, set())) if exclude_seen else None
        )
        if recent_items and exclude_seen:
            exclude_set = (exclude_set or set()) | set(recent_items)

        has_als = self.als is not None and self.als.has_user(visitor_id)
        has_cnt = self.content is not None and self.content.has_user(visitor_id)

        if (has_als or has_cnt) and (self.reranker is not None or self.ranker is not None):
            active_model = (
                self.reranker
                if (self.config.api.use_mmr_reranker and self.reranker is not None)
                else self.ranker
            )
            assert active_model is not None
            item_ids = active_model.recommend(visitor_id, k=eff_k, exclude_items=exclude_set)
            strategy = "hybrid_mmr" if active_model is self.reranker else "hybrid_ranker"
            reason = "cf+content+ranker"
        elif recent_items and self.content is not None:
            item_ids = self.content.recommend(
                visitor_id,
                k=eff_k,
                exclude_items=exclude_set,
                session_items=recent_items,
            )
            if not item_ids:
                item_ids = self.popularity.recommend(
                    visitor_id, k=eff_k, exclude_items=exclude_set
                )
                strategy = "popularity_fallback"
                reason = "popularity"
            else:
                strategy = "session_cold_start"
                reason = "session_content"
        else:
            item_ids = self.popularity.recommend(visitor_id, k=eff_k, exclude_items=exclude_set)
            strategy = "popularity_fallback"
            reason = "popularity"

        items_out = [
            RecommendedItem(
                itemid=iid,
                rank=idx,
                categoryid=self._item_to_category.get(iid),
                reason=reason,
            )
            for idx, iid in enumerate(item_ids, start=1)
        ]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        raw_items: list[dict[str, Any]] = [it.model_dump() for it in items_out]

        if use_cache and items_out:
            self.redis.set_recommendations(
                visitor_id,
                {"strategy": strategy, "items": raw_items},
                ttl_sec=self.config.redis.ttl_sec,
            )

        if self.config.postgres.log_recommendations:
            if background_tasks is not None:
                background_tasks.add_task(
                    self.postgres.log_recommendation,
                    visitor_id=visitor_id,
                    model_version=self.config.api.model_version,
                    strategy=strategy,
                    items=raw_items,
                    latency_ms=latency_ms,
                )
            else:
                self.postgres.log_recommendation(
                    visitor_id=visitor_id,
                    model_version=self.config.api.model_version,
                    strategy=strategy,
                    items=raw_items,
                    latency_ms=latency_ms,
                )

        RECOMMENDATION_REQUESTS.labels(strategy=strategy, status="ok").inc()
        RECOMMENDATION_LATENCY.labels(strategy=strategy).observe(latency_ms / 1000.0)

        return RecommendationResponse(
            visitor_id=visitor_id,
            strategy=strategy,
            model_version=self.config.api.model_version,
            cache_hit=False,
            latency_ms=latency_ms,
            items=items_out,
        )

    def get_similar_items(self, item_id: int, k: int | None = None) -> SimilarItemsResponse:
        if not self.models_loaded:
            raise RuntimeError("Models are not loaded.")

        t0 = time.perf_counter()
        eff_k = min(k or self.config.api.default_k, self.config.api.max_k)

        cached = self.redis.get_similar_items(item_id)
        if cached and len(cached) >= eff_k:
            CACHE_HITS.labels(endpoint="similar_items").inc()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return SimilarItemsResponse(
                itemid=item_id,
                cache_hit=True,
                latency_ms=latency_ms,
                items=[SimilarItem(**it) for it in cached[:eff_k]],
            )
        CACHE_MISSES.labels(endpoint="similar_items").inc()

        sim_ids = self.content.similar_items(item_id, k=eff_k) if self.content is not None else []
        items_out = [
            SimilarItem(
                itemid=iid,
                rank=idx,
                categoryid=self._item_to_category.get(iid),
            )
            for idx, iid in enumerate(sim_ids, start=1)
        ]

        if items_out:
            self.redis.set_similar_items(
                item_id,
                [it.model_dump() for it in items_out],
                ttl_sec=self.config.redis.similar_ttl_sec,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return SimilarItemsResponse(
            itemid=item_id,
            cache_hit=False,
            latency_ms=latency_ms,
            items=items_out,
        )

    def record_event(self, payload: EventIn) -> EventResponse:
        pg_logged = self.postgres.log_feedback_event(
            visitor_id=payload.visitorid,
            item_id=payload.itemid,
            event_type=payload.event,
            event_ts=payload.timestamp,
        )
        cache_invalidated = self.redis.invalidate_user(payload.visitorid)
        FEEDBACK_EVENTS.labels(event_type=payload.event).inc()
        return EventResponse(
            status="accepted",
            postgres_logged=pg_logged,
            cache_invalidated=cache_invalidated,
        )
