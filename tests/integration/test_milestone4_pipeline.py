"""Integration test for Milestone 4 (LightGBM LambdaRank + MMR + MLflow)."""

from __future__ import annotations

import json
from pathlib import Path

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
)
from src.pipelines.run_milestone1 import run_milestone1
from src.pipelines.run_milestone4 import run_milestone4


def test_milestone4_end_to_end_with_mlflow(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    run_milestone1(config=tmp_app_config, use_synthetic=True)

    models_cfg = ModelsConfig(
        evaluation=EvaluationConfig(k_values=[5, 10, 20], exclude_seen=False),
        popularity=PopularityConfig(decay_function="exponential", half_life_days=14.0),
        als=ALSConfig(factors=16, iterations=8, alpha=20.0, use_gpu=False, random_state=42),
        content=ContentConfig(svd_components=16, max_tfidf_features=1000, min_df=1),
        hybrid=HybridConfig(candidate_pool_k=40),
        ranker=RankerConfig(
            candidate_pool_k=30,
            max_train_users=200,
            n_estimators=20,
            min_child_samples=5,
        ),
        reranker=RerankerConfig(lambda_relevance=0.7),
        mlflow=MLflowConfig(
            enabled=True,
            tracking_uri=f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}",
            experiment_name="test-rec-engine",
        ),
    )

    models_dir = tmp_path / "models"
    rep = run_milestone4(config=tmp_app_config, models_config=models_cfg, models_dir=models_dir)

    assert rep["evaluation_split"] == "val"
    assert rep["mlflow"]["run_id"] is not None
    assert len(rep["models"]) == 7

    for fname in [
        "popularity.json",
        "als.joblib",
        "content.joblib",
        "hybrid.joblib",
        "lgbm_ranker.joblib",
        "mmr_reranker.joblib",
    ]:
        assert (models_dir / fname).exists()

    reports_dir = tmp_app_config.base.paths.reports_dir
    assert (reports_dir / "milestone4_benchmark.json").exists()
    assert (reports_dir / "milestone4_benchmark.md").exists()

    with (reports_dir / "milestone4_benchmark.json").open("r", encoding="utf-8") as f:
        saved = json.load(f)
    assert len(saved["models"]) == 7
