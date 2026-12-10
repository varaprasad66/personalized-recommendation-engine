"""Unit tests for schema and data quality validation."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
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


def test_validation_detects_category_cycle_and_future_timestamp(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "cycle_raw"
    raw_dir.mkdir(parents=True)

    # 2-node cycle: 10 -> 20 -> 10 (no NULL root, no orphan)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["categoryid", "parentid"],
                [10, 20],
                [20, 10],
            ]
        )

    # Future timestamp above max_timestamp_ms
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [3_000_000_000_000, 1, "view", 10, ""],
            ]
        )

    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(
                [
                    ["timestamp", "itemid", "property", "value"],
                    [1_433_116_800_000, 10, "categoryid", "bad_int"],
                    [1_433_116_800_000, 10, "available", "maybe"],
                ]
            )

    processed = tmp_path / "cycle_processed"
    ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    report = validate_ingested_parquet(processed_dir=processed, config=tmp_app_config)

    assert report.passed is False
    failed = {c.name for c in report.checks if not c.passed}
    assert "category_tree_no_cycles" in failed
    assert "events_timestamp_range" in failed
    assert "item_properties_categoryid_valid_fraction" in failed
    assert "item_properties_available_values" in failed


@pytest.mark.parametrize(
    ("bad_fraction", "threshold", "expected_pass"),
    [
        (0.09, 0.10, True),   # just below threshold (1/11 = 0.0909)
        (0.10, 0.10, True),   # exactly at threshold (1/10 = 0.10)
        (0.20, 0.10, False),  # above threshold (1/5 = 0.20)
    ],
)
def test_validation_null_fraction_threshold_boundary(
    tmp_path: Path,
    tmp_app_config: AppConfig,
    bad_fraction: float,
    threshold: float,
    expected_pass: bool,
) -> None:
    raw_dir = tmp_path / f"frac_{bad_fraction}"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [1_433_116_800_000, 1, "view", 10, ""],
            ]
        )

    total_rows = {0.09: 11, 0.10: 10, 0.20: 5}[bad_fraction]
    prop_rows = [[1_433_116_800_000, 10, "categoryid", "bad_int"]]
    for i in range(total_rows - 1):
        prop_rows.append([1_433_116_800_000 + i, 10, "categoryid", "10"])

    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["timestamp", "itemid", "property", "value"], *prop_rows])
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [1_433_116_800_000, 10, "available", "1"],
            ]
        )

    tmp_app_config.data.validation.max_null_fraction_category = threshold
    processed = tmp_path / f"proc_frac_{bad_fraction}"
    ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    report = validate_ingested_parquet(processed_dir=processed, config=tmp_app_config)

    cat_check = next(
        c for c in report.checks if c.name == "item_properties_categoryid_valid_fraction"
    )
    assert cat_check.passed is expected_pass


@pytest.mark.parametrize(
    ("case_name", "cat_rows", "expected_failed"),
    [
        ("valid_single_root", [[1, ""], [2, 1]], set()),
        (
            "self_loop",
            [[1, 1]],
            {"category_tree_no_self_loops_or_orphans", "category_tree_no_cycles"},
        ),
        ("two_node_cycle", [[1, 2], [2, 1]], {"category_tree_no_cycles"}),
        ("three_node_cycle", [[1, 2], [2, 3], [3, 1]], {"category_tree_no_cycles"}),
        (
            "missing_parent",
            [[1, ""], [2, 999]],
            {"category_tree_no_self_loops_or_orphans", "category_tree_no_cycles"},
        ),
        ("duplicate_id", [[1, ""], [1, ""]], {"category_tree_unique_ids"}),
        ("valid_multilevel", [[1, ""], [2, 1], [3, 2], [4, 3]], set()),
        # Depth 70 exceeds the 64-hop recursion safety guard
        (
            "excessively_deep",
            [[1, ""], *[[i + 1, i] for i in range(1, 70)]],
            {"category_tree_no_cycles"},
        ),
    ],
)
def test_category_tree_hierarchy_cases(
    tmp_path: Path,
    tmp_app_config: AppConfig,
    case_name: str,
    cat_rows: list[list[object]],
    expected_failed: set[str],
) -> None:
    raw_dir = tmp_path / f"cat_{case_name}"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], *cat_rows])
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [1_433_116_800_000, 1, "view", 10, ""],
            ]
        )
    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(
                [
                    ["timestamp", "itemid", "property", "value"],
                    [1_433_116_800_000, 10, "categoryid", "1"],
                ]
            )

    processed = tmp_path / f"proc_{case_name}"
    ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    report = validate_ingested_parquet(processed_dir=processed, config=tmp_app_config)
    failed = {c.name for c in report.checks if not c.passed}
    assert expected_failed.issubset(failed)
    if not expected_failed:
        assert report.passed is True
