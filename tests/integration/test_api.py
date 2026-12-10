"""Integration tests for FastAPI inference service, routing, caching, and graceful fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from src.config import (
    ALSConfig,
    AppConfig,
    ContentConfig,
    EvaluationConfig,
    HybridConfig,
    MLflowConfig,
    ModelsConfig,
    PopularityConfig,
    RankerConfig,
    RerankerConfig,
    ServingAPIConfig,
    ServingConfig,
    ServingModelsConfig,
)
from src.pipelines.run_milestone1 import run_milestone1
from src.pipelines.run_milestone4 import run_milestone4
from src.serving.app import create_app
from src.serving.recommender_service import RecommenderService
from src.serving.storage import PostgresStore, RedisCache


class _FakeRedis(RedisCache):
    def __init__(self) -> None:
        self._store: dict[int, dict[str, Any]] = {}
        self._sim: dict[int, list[dict[str, Any]]] = {}

    def ping(self) -> bool:
        return True

    def get_recommendations(self, visitor_id: int) -> dict[str, Any] | None:
        return self._store.get(visitor_id)

    def set_recommendations(
        self, visitor_id: int, payload: dict[str, Any], ttl_sec: int
    ) -> bool:
        self._store[visitor_id] = payload
        return True

    def invalidate_user(self, visitor_id: int) -> bool:
        self._store.pop(visitor_id, None)
        return True

    def get_similar_items(self, item_id: int) -> list[dict[str, Any]] | None:
        return self._sim.get(item_id)

    def set_similar_items(
        self, item_id: int, items: list[dict[str, Any]], ttl_sec: int
    ) -> bool:
        self._sim[item_id] = items
        return True


def _prepare_models(tmp_path: Path, tmp_app_config: AppConfig) -> Path:
    run_milestone1(config=tmp_app_config, use_synthetic=True)
    models_cfg = ModelsConfig(
        evaluation=EvaluationConfig(k_values=[5, 10], exclude_seen=False),
        popularity=PopularityConfig(decay_function="exponential", half_life_days=14.0),
        als=ALSConfig(factors=8, iterations=5, use_gpu=False),
        content=ContentConfig(svd_components=8, min_df=1),
        hybrid=HybridConfig(candidate_pool_k=20),
        ranker=RankerConfig(
            candidate_pool_k=20, max_train_users=100, n_estimators=10, min_child_samples=5
        ),
        reranker=RerankerConfig(lambda_relevance=0.7),
        mlflow=MLflowConfig(enabled=False),
    )
    models_dir = tmp_path / "models"
    run_milestone4(config=tmp_app_config, models_config=models_cfg, models_dir=models_dir)
    return models_dir


def test_fastapi_endpoints_and_graceful_degradation(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    models_dir = _prepare_models(tmp_path, tmp_app_config)
    serving_cfg = ServingConfig(
        api=ServingAPIConfig(default_k=5, max_k=20, use_mmr_reranker=True),
        models=ServingModelsConfig(model_dir=models_dir),
    )
    # Point to unreachable Redis/Postgres to verify graceful degradation
    svc = RecommenderService(
        config=serving_cfg,
        redis_cache=RedisCache("redis://127.0.0.1:6399/0"),
        postgres_store=PostgresStore("postgresql://bad:bad@127.0.0.1:5499/bad"),
    )
    svc.load_models()
    client = TestClient(create_app(service=svc))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["models_loaded"] is True
    assert health.json()["status"] == "degraded"

    assert svc.ranker is not None
    warm_vid = next(iter(svc.ranker._user_stats.keys()))
    warm_resp = client.get(f"/v1/recommendations/{warm_vid}?k=5")
    assert warm_resp.status_code == 200
    assert warm_resp.json()["strategy"] == "hybrid_mmr"
    assert len(warm_resp.json()["items"]) == 5

    cold_resp = client.get("/v1/recommendations/999999999?k=5")
    assert cold_resp.status_code == 200
    assert cold_resp.json()["strategy"] == "popularity_fallback"
    assert len(cold_resp.json()["items"]) == 5

    assert svc.content is not None
    sample_item = int(svc.content._item_ids[0])
    sess_resp = client.get(f"/v1/recommendations/999999999?k=5&recent_items={sample_item}")
    assert sess_resp.status_code == 200
    assert sess_resp.json()["strategy"] == "session_cold_start"

    bad_resp = client.get("/v1/recommendations/1?recent_items=not_an_int")
    assert bad_resp.status_code == 422

    too_many = ",".join(str(i) for i in range(51))
    too_many_resp = client.get(f"/v1/recommendations/1?recent_items={too_many}")
    assert too_many_resp.status_code == 422

    # Circuit breaker should now be active for both unreachable Redis and Postgres
    assert svc.redis._in_cooldown() is True
    assert svc.postgres._in_cooldown() is True

    sim_resp = client.get(f"/v1/similar-items/{sample_item}?k=5")
    assert sim_resp.status_code == 200
    assert len(sim_resp.json()["items"]) == 5

    ev_resp = client.post(
        "/v1/events",
        json={
            "visitorid": warm_vid,
            "itemid": sample_item,
            "event": "view",
            "timestamp": 1_440_000_000_000,
        },
    )
    assert ev_resp.status_code == 200
    assert ev_resp.json()["status"] == "accepted"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "recommendation_requests_total" in metrics_resp.text


def test_fastapi_redis_cache_hit_and_invalidation(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    models_dir = _prepare_models(tmp_path, tmp_app_config)
    serving_cfg = ServingConfig(
        api=ServingAPIConfig(default_k=5, max_k=20, use_mmr_reranker=True),
        models=ServingModelsConfig(model_dir=models_dir),
    )
    fake_redis = _FakeRedis()
    svc = RecommenderService(
        config=serving_cfg,
        redis_cache=fake_redis,
        postgres_store=PostgresStore("postgresql://bad:bad@127.0.0.1:5499/bad"),
    )
    svc.load_models()
    client = TestClient(create_app(service=svc))

    assert svc.ranker is not None
    warm_vid = next(iter(svc.ranker._user_stats.keys()))
    sample_item = int(svc.content._item_ids[0]) if svc.content is not None else 1

    r1 = client.get(f"/v1/recommendations/{warm_vid}?k=5")
    assert r1.json()["cache_hit"] is False

    r2 = client.get(f"/v1/recommendations/{warm_vid}?k=5")
    assert r2.json()["cache_hit"] is True
    assert r2.json()["items"] == r1.json()["items"]

    ev = client.post(
        "/v1/events",
        json={
            "visitorid": warm_vid,
            "itemid": sample_item,
            "event": "addtocart",
            "timestamp": 1_440_000_000_100,
        },
    )
    assert ev.json()["cache_invalidated"] is True

    r3 = client.get(f"/v1/recommendations/{warm_vid}?k=5")
    assert r3.json()["cache_hit"] is False
