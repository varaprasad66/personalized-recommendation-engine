"""Unit tests for n-token parsing, DuckDB ingestion, and point-in-time item snapshots."""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb
from src.config import AppConfig
from src.data.ingest import (
    extract_item_snapshot_asof,
    ingest_raw_to_parquet,
    parse_n_numeric,
    parse_n_prefixed_tokens,
)
from src.data.synthetic import generate_synthetic_retailrocket


def test_parse_n_numeric_and_mixed_tokens() -> None:
    assert parse_n_numeric("n5.000") == 5.0
    assert parse_n_numeric("n-3.675") == -3.675
    assert parse_n_numeric("460429") is None
    assert parse_n_numeric("n") is None

    nums, toks = parse_n_prefixed_tokens("24214 44214 n2017.000 n-1.500")
    assert nums == [2017.0, -1.5]
    assert toks == ["24214", "44214"]


def test_point_in_time_snapshot_prevents_future_leakage(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "raw_pit"
    raw_dir.mkdir(parents=True)

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["categoryid", "parentid"])
        w.writerow([10, ""])
        w.writerow([20, 10])

    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "visitorid", "event", "itemid", "transactionid"])
        w.writerow([1_433_116_800_000, 1, "view", 99, ""])

    # Item 99 is available=1 at t=100, then flips to available=0 at t=300 (future!)
    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "itemid", "property", "value"])
        w.writerow([1_433_116_800_100, 99, "categoryid", "20"])
        w.writerow([1_433_116_800_100, 99, "available", "1"])

    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "itemid", "property", "value"])
        w.writerow([1_433_116_800_300, 99, "available", "0"])

    processed = tmp_path / "processed_pit"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)

    snap_path = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=1_433_116_800_200,
        output_parquet=processed / "snap_200.parquet",
        memory_limit="1GB",
        threads=1,
    )

    conn = duckdb.connect(":memory:")
    row = conn.execute(
        f"SELECT itemid, categoryid, parent_categoryid, root_categoryid, category_depth, available "
        f"FROM read_parquet('{snap_path.as_posix()}')"
    ).fetchone()
    conn.close()

    assert row == (99, 20, 10, 10, 1, True)


def test_ingest_synthetic_row_counts(tmp_app_config: AppConfig) -> None:
    syn_dir = tmp_app_config.base.paths.synthetic_dir
    generate_synthetic_retailrocket(syn_dir, tmp_app_config.data.synthetic, seed=42)
    res = ingest_raw_to_parquet(
        raw_dir=syn_dir,
        processed_dir=tmp_app_config.base.paths.processed_dir,
        config=tmp_app_config,
    )
    assert res.events_row_count > 0
    assert res.item_properties_row_count == tmp_app_config.data.synthetic.num_property_snapshots
    assert res.category_tree_row_count == tmp_app_config.data.synthetic.num_categories
