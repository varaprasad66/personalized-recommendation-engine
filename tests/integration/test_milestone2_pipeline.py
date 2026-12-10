"""Integration test for Milestone 2 popularity benchmark pipeline."""

from __future__ import annotations

import json

from src.config import AppConfig, EvaluationConfig, ModelsConfig, PopularityConfig
from src.pipelines.run_milestone1 import run_milestone1
from src.pipelines.run_milestone2 import run_milestone2


def test_milestone2_end_to_end_reproducible(tmp_app_config: AppConfig) -> None:
    run_milestone1(config=tmp_app_config, use_synthetic=True)

    models_cfg = ModelsConfig(
        evaluation=EvaluationConfig(k_values=[5, 10, 20], exclude_seen=False),
        popularity=PopularityConfig(
            decay_function="exponential",
            half_life_days=14.0,
            exclude_unavailable=True,
        ),
    )

    rep1 = run_milestone2(config=tmp_app_config, models_config=models_cfg)
    rep2 = run_milestone2(config=tmp_app_config, models_config=models_cfg)

    assert rep1["evaluation_split"] == "val"
    assert len(rep1["models"]) == 2
    assert rep1["models"][0]["model_name"] == "popularity_non_decayed"
    assert rep1["models"][1]["model_name"] == "popularity_exponential_hl14d"

    for k in ["5", "10", "20"]:
        assert k in rep1["models"][0]["metrics_by_k"]
        assert set(rep1["models"][0]["metrics_by_k"][k]["by_tier"].keys()) == {
            "warm",
            "light",
            "cold",
        }

    # Repeated run produces identical model evaluation metrics
    assert rep1["models"] == rep2["models"]

    reports_dir = tmp_app_config.base.paths.reports_dir
    assert (reports_dir / "milestone2_benchmark.json").exists()
    assert (reports_dir / "milestone2_benchmark.md").exists()

    with (reports_dir / "milestone2_benchmark.json").open("r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["models"] == rep1["models"]
