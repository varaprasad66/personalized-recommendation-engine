"""Unit tests for 4-way temporal splitting and user tier classification."""

from __future__ import annotations

from src.config import AppConfig, ExplicitCutoffsConfig
from src.data.ingest import ingest_raw_to_parquet
from src.data.split import (
    classify_user_tiers,
    compute_temporal_boundaries,
    create_temporal_splits,
)
from src.data.synthetic import generate_synthetic_retailrocket


def test_ratio_temporal_split_strictly_ordered(tmp_app_config: AppConfig) -> None:
    syn_dir = tmp_app_config.base.paths.synthetic_dir
    generate_synthetic_retailrocket(syn_dir, tmp_app_config.data.synthetic, seed=7)
    res = ingest_raw_to_parquet(
        raw_dir=syn_dir,
        processed_dir=tmp_app_config.base.paths.processed_dir,
        config=tmp_app_config,
    )

    boundaries = compute_temporal_boundaries(
        events_parquet=res.events_parquet,
        split_cfg=tmp_app_config.data.temporal_split,
        memory_limit="1GB",
        threads=1,
    )
    splits = create_temporal_splits(
        events_parquet=res.events_parquet,
        splits_dir=tmp_app_config.base.paths.processed_dir / "splits",
        boundaries=boundaries,
        memory_limit="1GB",
        threads=1,
    )

    total_split_rows = sum(s.row_count for s in splits.values())
    assert total_split_rows == res.events_row_count
    assert splits["model_train"].max_ts < splits["ranker_train"].min_ts
    assert splits["ranker_train"].max_ts < splits["val"].min_ts
    assert splits["val"].max_ts < splits["test"].min_ts


def test_explicit_timestamp_split_and_user_tiers(tmp_app_config: AppConfig) -> None:
    syn_dir = tmp_app_config.base.paths.synthetic_dir
    generate_synthetic_retailrocket(syn_dir, tmp_app_config.data.synthetic, seed=11)
    res = ingest_raw_to_parquet(
        raw_dir=syn_dir,
        processed_dir=tmp_app_config.base.paths.processed_dir,
        config=tmp_app_config,
    )

    start_ms = tmp_app_config.data.synthetic.start_timestamp_ms
    day_ms = 86_400_000
    tmp_app_config.data.temporal_split.mode = "explicit_timestamps"
    tmp_app_config.data.temporal_split.explicit_cutoffs_ms = ExplicitCutoffsConfig(
        model_train_end=start_ms + 30 * day_ms,
        ranker_train_end=start_ms + 40 * day_ms,
        val_end=start_ms + 50 * day_ms,
    )

    boundaries = compute_temporal_boundaries(
        events_parquet=res.events_parquet,
        split_cfg=tmp_app_config.data.temporal_split,
        memory_limit="1GB",
        threads=1,
    )
    splits = create_temporal_splits(
        events_parquet=res.events_parquet,
        splits_dir=tmp_app_config.base.paths.processed_dir / "splits_explicit",
        boundaries=boundaries,
        memory_limit="1GB",
        threads=1,
    )

    tiers = classify_user_tiers(
        prior_events_parquet=splits["model_train"].path,
        target_events_parquet=splits["val"].path,
        warm_min_events=5,
        light_min_events=1,
        memory_limit="1GB",
        threads=1,
    )
    assert sum(tiers.values()) == splits["val"].unique_visitors
