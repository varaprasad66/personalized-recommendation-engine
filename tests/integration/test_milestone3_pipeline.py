"""Integration test for Milestone 3 benchmark pipeline (Popularity, ALS, Content, Hybrid)."""

from __future__ import annotations

import json

from src.config import (
    ALSConfig,
    AppConfig,
    ContentConfig,
    EvaluationConfig,
    HybridConfig,
    ModelsConfig,
    PopularityConfig,
)
from src.pipelines.run_milestone1 import run_milestone1
from src.pipelines.run_milestone3 import run_milestone3


def test_milestone3_end_to_end_reproducible(tmp_app_config: AppConfig) -> None:
    run_milestone1(config=tmp_app_config, use_synthetic=True)

    models_cfg = ModelsConfig(
        evaluation=EvaluationConfig(k_values=[5, 10, 20], exclude_seen=False),
        popularity=PopularityConfig(decay_function="exponential", half_life_days=14.0),
        als=ALSConfig(factors=16, iterations=8, alpha=20.0, use_gpu=False, random_state=42),
        content=ContentConfig(svd_components=16, max_tfidf_features=1000, min_df=1),
        hybrid=HybridConfig(candidate_pool_k=50),
    )

    rep1 = run_milestone3(config=tmp_app_config, models_config=models_cfg)
    rep2 = run_milestone3(config=tmp_app_config, models_config=models_cfg)

    assert rep1["evaluation_split"] == "val"
    assert rep1["als_active_device"] == "cpu"
    assert len(rep1["models"]) == 5
    # Verify evaluation metrics are identical across repeated runs
    for m1, m2 in zip(rep1["models"], rep2["models"], strict=True):
        assert m1["model_name"] == m2["model_name"]
        assert m1["metrics_by_k"] == m2["metrics_by_k"]
        assert m1["train_time_sec"] >= 0.0
        assert m1["eval_time_sec"] >= 0.0

    reports_dir = tmp_app_config.base.paths.reports_dir
    assert (reports_dir / "milestone3_benchmark.json").exists()
    assert (reports_dir / "milestone3_benchmark.md").exists()

    with (reports_dir / "milestone3_benchmark.json").open("r", encoding="utf-8") as f:
        saved = json.load(f)
    assert len(saved["models"]) == 5
