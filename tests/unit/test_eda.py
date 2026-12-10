"""Unit tests for EDA metric calculations."""

from __future__ import annotations

import csv
from pathlib import Path

from src.config import AppConfig
from src.data.eda import generate_eda_report
from src.data.ingest import extract_item_snapshot_asof, ingest_raw_to_parquet
from src.data.split import TemporalBoundaries, create_temporal_splits


def test_eda_sparsity_uses_unique_pairs(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    raw_dir = tmp_path / "eda_raw"
    raw_dir.mkdir(parents=True)

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])

    # 2 visitors x 2 items = 4 possible pairs.
    # 10 repeated events covering ONLY 2 unique pairs: (1, 100) and (2, 200) -> sparsity = 0.5
    base_ts = 1_433_116_800_000
    ev_rows = [["timestamp", "visitorid", "event", "itemid", "transactionid"]]
    for idx in range(5):
        ev_rows.append([base_ts + idx * 100, 1, "view", 100, ""])
        ev_rows.append([base_ts + idx * 100 + 50, 2, "view", 200, ""])
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(ev_rows)

    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [base_ts, 100, "categoryid", "10"],
                [base_ts, 100, "790", "n19.990"],
            ]
        )
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [base_ts, 200, "available", "1"],
            ]
        )

    processed = tmp_path / "eda_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    boundaries = TemporalBoundaries(
        min_ts=base_ts,
        model_train_end=base_ts + 200,
        ranker_train_end=base_ts + 300,
        val_end=base_ts + 400,
        max_ts=base_ts + 450,
    )
    splits = create_temporal_splits(
        events_parquet=res.events_parquet,
        splits_dir=processed / "splits",
        boundaries=boundaries,
        memory_limit="1GB",
        threads=1,
    )
    snap = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=boundaries.model_train_end,
        output_parquet=processed / "snap.parquet",
        known_items_parquet=splits["model_train"].path,
        memory_limit="1GB",
        threads=1,
    )

    metrics = generate_eda_report(
        processed_dir=processed,
        reports_dir=tmp_path / "reports",
        boundaries=boundaries,
        split_stats=splits,
        user_tiers_val={"warm": 0, "light": 2, "cold": 0},
        snapshot_parquet=snap,
        data_source_label="unit-test",
        memory_limit="1GB",
        threads=1,
    )

    assert metrics["overview"]["total_events"] == 10
    assert metrics["overview"]["unique_user_item_pairs"] == 2
    assert metrics["overview"]["matrix_sparsity"] == 0.5
    assert metrics["item_properties_stats"]["distinct_properties"] == 3
    assert metrics["item_properties_stats"]["n_prefixed_value_rows"] == 1


def test_eda_handles_empty_dataset_gracefully(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    raw_dir = tmp_path / "eda_empty"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"]])
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["timestamp", "visitorid", "event", "itemid", "transactionid"]])
    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["timestamp", "itemid", "property", "value"]])

    processed = tmp_path / "eda_empty_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    snap = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=1_433_116_800_200,
        output_parquet=processed / "snap_empty.parquet",
        memory_limit="1GB",
        threads=1,
    )
    boundaries = TemporalBoundaries(
        min_ts=0, model_train_end=1, ranker_train_end=2, val_end=3, max_ts=4
    )
    metrics = generate_eda_report(
        processed_dir=processed,
        reports_dir=tmp_path / "reports_empty",
        boundaries=boundaries,
        split_stats={},
        user_tiers_val={"warm": 0, "light": 0, "cold": 0},
        snapshot_parquet=snap,
        data_source_label="empty-test",
        memory_limit="1GB",
        threads=1,
    )
    assert metrics["overview"]["total_events"] == 0
    assert metrics["overview"]["matrix_sparsity"] == 0.0
    assert metrics["overview"]["min_timestamp_ms"] is None
