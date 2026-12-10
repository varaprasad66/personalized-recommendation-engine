"""Integration test for the full Milestone 1 pipeline on synthetic Retailrocket data."""

from __future__ import annotations

import json

from src.config import AppConfig
from src.pipelines.run_milestone1 import run_milestone1


def test_milestone1_end_to_end_synthetic(tmp_app_config: AppConfig) -> None:
    summary = run_milestone1(config=tmp_app_config, use_synthetic=True)

    assert summary["device"] == "cpu"
    assert summary["quality_passed"] is True
    assert summary["events_rows"] > 0
    assert summary["peak_rss_mb"] > 0

    reports_dir = tmp_app_config.base.paths.reports_dir
    assert (reports_dir / "data_quality_report.json").exists()
    assert (reports_dir / "eda_report.md").exists()
    assert (reports_dir / "eda_metrics.json").exists()

    with (reports_dir / "eda_metrics.json").open("r", encoding="utf-8") as f:
        eda = json.load(f)

    assert eda["overview"]["total_events"] == summary["events_rows"]
    assert set(eda["temporal_splits"].keys()) == {"model_train", "ranker_train", "val", "test"}

    processed_dir = tmp_app_config.base.paths.processed_dir
    assert (processed_dir / "item_snapshot_model_train.parquet").exists()

    # Re-run to verify idempotency and deterministic outputs
    summary2 = run_milestone1(config=tmp_app_config, use_synthetic=True)
    assert summary2["events_rows"] == summary["events_rows"]
    assert summary2["eda_metrics"] == summary["eda_metrics"]
