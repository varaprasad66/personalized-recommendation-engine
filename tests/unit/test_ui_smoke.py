"""Smoke tests for Streamlit UI helper functions."""

from __future__ import annotations

from pathlib import Path

from src.config import AppConfig, ServingAPIConfig, ServingConfig, ServingModelsConfig
from src.serving.recommender_service import RecommenderService
from src.serving.storage import PostgresStore, RedisCache
from src.ui import streamlit_app
from tests.integration.test_api import _prepare_models


def test_streamlit_local_helpers(
    tmp_path: Path, tmp_app_config: AppConfig, monkeypatch
) -> None:
    models_dir = _prepare_models(tmp_path, tmp_app_config)
    cfg = ServingConfig(
        api=ServingAPIConfig(default_k=5, max_k=20, use_mmr_reranker=True),
        models=ServingModelsConfig(model_dir=models_dir),
    )
    svc = RecommenderService(
        config=cfg,
        redis_cache=RedisCache("redis://127.0.0.1:6399/0"),
        postgres_store=PostgresStore("postgresql://bad:bad@127.0.0.1:5499/bad"),
    )
    svc.load_models()
    monkeypatch.setattr(streamlit_app, "_load_local_service", lambda: svc)

    rec_res = streamlit_app.fetch_recommendations(
        visitor_id=999_999_999,
        k=5,
        recent_items_str="",
        exclude_seen=True,
        use_api=False,
        api_url="http://localhost:8000",
    )
    assert rec_res["strategy"] == "popularity_fallback"
    assert len(rec_res["items"]) == 5

    assert svc.content is not None
    sample_item = int(svc.content._item_ids[0])
    sim_res = streamlit_app.fetch_similar_items(
        item_id=sample_item,
        k=5,
        use_api=False,
        api_url="http://localhost:8000",
    )
    assert len(sim_res["items"]) == 5
