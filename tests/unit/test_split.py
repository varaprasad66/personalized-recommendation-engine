"""Unit tests for 4-way temporal splitting and user tier classification."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from src.config import AppConfig, ExplicitCutoffsConfig
from src.data.ingest import ingest_raw_to_parquet
from src.data.split import (
    TemporalBoundaries,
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


def test_split_rejects_empty_window(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    raw_dir = tmp_path / "empty_win_raw"
    raw_dir.mkdir(parents=True)

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])

    # Events exist at t=100, t=300, t=400, with NO events in [200, 300) for ranker_train
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [1_433_116_800_100, 1, "view", 10, ""],
                [1_433_116_800_300, 2, "view", 10, ""],
                [1_433_116_800_400, 3, "view", 10, ""],
            ]
        )

    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(
                [
                    ["timestamp", "itemid", "property", "value"],
                    [1_433_116_800_000, 10, "categoryid", "10"],
                ]
            )

    processed = tmp_path / "empty_win_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)

    boundaries = TemporalBoundaries(
        min_ts=1_433_116_800_100,
        model_train_end=1_433_116_800_200,
        ranker_train_end=1_433_116_800_300,
        val_end=1_433_116_800_400,
        max_ts=1_433_116_800_400,
    )
    with pytest.raises(ValueError, match="Temporal split 'ranker_train' is empty"):
        create_temporal_splits(
            events_parquet=res.events_parquet,
            splits_dir=processed / "splits",
            boundaries=boundaries,
            memory_limit="1GB",
            threads=1,
        )


@pytest.mark.parametrize(
    ("empty_split", "cutoffs"),
    [
        ("model_train", (1_433_116_800_100, 1_433_116_800_250, 1_433_116_800_350)),
        ("ranker_train", (1_433_116_800_150, 1_433_116_800_180, 1_433_116_800_350)),
        ("val", (1_433_116_800_150, 1_433_116_800_350, 1_433_116_800_380)),
        ("test", (1_433_116_800_150, 1_433_116_800_250, 1_433_116_800_500)),
    ],
)
def test_split_rejects_each_empty_window(
    tmp_path: Path,
    tmp_app_config: AppConfig,
    empty_split: str,
    cutoffs: tuple[int, int, int],
) -> None:
    raw_dir = tmp_path / f"empty_{empty_split}"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [1_433_116_800_100, 1, "view", 10, ""],
                [1_433_116_800_200, 2, "view", 10, ""],
                [1_433_116_800_300, 3, "view", 10, ""],
                [1_433_116_800_400, 4, "view", 10, ""],
            ]
        )
    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(
                [
                    ["timestamp", "itemid", "property", "value"],
                    [1_433_116_800_000, 10, "categoryid", "10"],
                ]
            )

    processed = tmp_path / f"proc_{empty_split}"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    boundaries = TemporalBoundaries(
        min_ts=1_433_116_800_100,
        model_train_end=cutoffs[0],
        ranker_train_end=cutoffs[1],
        val_end=cutoffs[2],
        max_ts=1_433_116_800_400,
    )
    with pytest.raises(ValueError, match=f"Temporal split '{empty_split}' is empty"):
        create_temporal_splits(
            events_parquet=res.events_parquet,
            splits_dir=processed / "splits",
            boundaries=boundaries,
            memory_limit="1GB",
            threads=1,
        )


def test_duplicate_timestamps_at_boundaries_and_reproducibility(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "dup_ts"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])

    # Duplicate timestamps exactly on boundaries 200, 300, 400
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [1_433_116_800_100, 1, "view", 10, ""],
                [1_433_116_800_200, 2, "view", 10, ""],
                [1_433_116_800_200, 3, "view", 11, ""],
                [1_433_116_800_300, 4, "view", 10, ""],
                [1_433_116_800_300, 5, "view", 11, ""],
                [1_433_116_800_400, 6, "view", 10, ""],
                [1_433_116_800_400, 7, "view", 11, ""],
            ]
        )
    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(
                [
                    ["timestamp", "itemid", "property", "value"],
                    [1_433_116_800_000, 10, "categoryid", "10"],
                ]
            )

    processed = tmp_path / "proc_dup"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    boundaries = TemporalBoundaries(
        min_ts=1_433_116_800_100,
        model_train_end=1_433_116_800_200,
        ranker_train_end=1_433_116_800_300,
        val_end=1_433_116_800_400,
        max_ts=1_433_116_800_400,
    )
    splits1 = create_temporal_splits(
        events_parquet=res.events_parquet,
        splits_dir=processed / "splits1",
        boundaries=boundaries,
        memory_limit="1GB",
        threads=1,
    )
    splits2 = create_temporal_splits(
        events_parquet=res.events_parquet,
        splits_dir=processed / "splits2",
        boundaries=boundaries,
        memory_limit="1GB",
        threads=1,
    )

    assert sum(s.row_count for s in splits1.values()) == 7
    assert splits1["model_train"].row_count == 1
    assert splits1["ranker_train"].row_count == 2
    assert splits1["val"].row_count == 2
    assert splits1["test"].row_count == 2
    for name in ["model_train", "ranker_train", "val", "test"]:
        assert splits1[name].row_count == splits2[name].row_count
        assert splits1[name].min_ts == splits2[name].min_ts
        assert splits1[name].max_ts == splits2[name].max_ts


def test_invalid_boundaries_raise_error(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    syn_dir = tmp_app_config.base.paths.synthetic_dir
    generate_synthetic_retailrocket(syn_dir, tmp_app_config.data.synthetic, seed=3)
    res = ingest_raw_to_parquet(
        raw_dir=syn_dir,
        processed_dir=tmp_app_config.base.paths.processed_dir,
        config=tmp_app_config,
    )
    tmp_app_config.data.temporal_split.mode = "explicit_timestamps"
    # Valid increasing cutoffs in config, but outside events [min_ts, max_ts]
    tmp_app_config.data.temporal_split.explicit_cutoffs_ms = ExplicitCutoffsConfig(
        model_train_end=1_000_000_000_000,
        ranker_train_end=1_100_000_000_000,
        val_end=1_200_000_000_000,
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_temporal_boundaries(
            events_parquet=res.events_parquet,
            split_cfg=tmp_app_config.data.temporal_split,
            memory_limit="1GB",
            threads=1,
        )


def test_user_tiers_exact_thresholds_and_future_only_users(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "tiers_raw"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])

    base_ts = 1_433_116_800_000
    rows = [["timestamp", "visitorid", "event", "itemid", "transactionid"]]
    # User 1: 5 prior events (exact warm threshold) + 1 val event -> warm
    for i in range(5):
        rows.append([base_ts + i, 1, "view", 10, ""])
    # User 2: 1 prior event (exact light threshold) + 1 val event -> light
    rows.append([base_ts + 10, 2, "view", 10, ""])
    # User 3: 4 prior events (just below warm) + 1 val event -> light
    for i in range(4):
        rows.append([base_ts + 20 + i, 3, "view", 10, ""])
    # User 4: 0 prior events + 10 val/test events (future-only) -> cold
    # User 5: 0 prior events + 1 val event -> cold
    for vid, ts_off in [(1, 100), (2, 101), (3, 102), (4, 103), (4, 104), (4, 105), (5, 106)]:
        rows.append([base_ts + ts_off, vid, "view", 10, ""])
    # Extra events for ranker_train and test
    rows.append([base_ts + 50, 99, "view", 10, ""])
    rows.append([base_ts + 200, 4, "view", 10, ""])

    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(
                [["timestamp", "itemid", "property", "value"], [base_ts, 10, "categoryid", "10"]]
            )

    processed = tmp_path / "tiers_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    boundaries = TemporalBoundaries(
        min_ts=base_ts,
        model_train_end=base_ts + 50,
        ranker_train_end=base_ts + 100,
        val_end=base_ts + 200,
        max_ts=base_ts + 200,
    )
    splits = create_temporal_splits(
        events_parquet=res.events_parquet,
        splits_dir=processed / "splits",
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
    assert tiers == {"warm": 1, "light": 2, "cold": 2}
