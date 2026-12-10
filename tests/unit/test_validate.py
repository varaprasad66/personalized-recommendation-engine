"""Unit tests for schema and data quality validation."""

from __future__ import annotations

import csv
from pathlib import Path

from src.config import AppConfig
from src.data.ingest import ingest_raw_to_parquet
from src.data.synthetic import generate_synthetic_retailrocket
from src.data.validate import validate_ingested_parquet


def test_validation_passes_on_valid_synthetic_data(tmp_app_config: AppConfig) -> None:
    syn_dir = tmp_app_config.base.paths.synthetic_dir
    generate_synthetic_retailrocket(syn_dir, tmp_app_config.data.synthetic, seed=42)
    ingest_raw_to_parquet(
        raw_dir=syn_dir,
        processed_dir=tmp_app_config.base.paths.processed_dir,
        config=tmp_app_config,
    )
    report = validate_ingested_parquet(
        processed_dir=tmp_app_config.base.paths.processed_dir,
        config=tmp_app_config,
    )
    assert report.passed is True
    assert all(c.passed for c in report.checks)


def test_validation_detects_bad_event_and_orphan_category(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "bad_raw"
    raw_dir.mkdir(parents=True)

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["categoryid", "parentid"])
        w.writerow([10, 9999])  # orphan parentid

    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "visitorid", "event", "itemid", "transactionid"])
        w.writerow([1_433_116_800_000, 1, "invalid_click", 10, ""])
        w.writerow([1_433_116_800_100, 1, "transaction", 10, ""])  # missing tx id

    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "itemid", "property", "value"])
            w.writerow([1_433_116_800_000, 10, "categoryid", "10"])

    processed = tmp_path / "bad_processed"
    ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    report = validate_ingested_parquet(processed_dir=processed, config=tmp_app_config)

    assert report.passed is False
    failed_names = {c.name for c in report.checks if not c.passed}
    assert "events_allowed_values" in failed_names
    assert "events_transactionid_consistency" in failed_names
    assert "category_tree_no_self_loops_or_orphans" in failed_names
