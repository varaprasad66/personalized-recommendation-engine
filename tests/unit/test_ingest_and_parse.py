"""Unit tests for n-token parsing, DuckDB ingestion, and point-in-time item snapshots."""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb
import pytest
from src.config import AppConfig
from src.data.ingest import (
    extract_item_snapshot_asof,
    ingest_raw_to_parquet,
    parse_n_numeric,
    parse_n_prefixed_tokens,
)
from src.data.synthetic import generate_synthetic_retailrocket


def test_parse_n_numeric_and_mixed_tokens() -> None:
    assert parse_n_numeric("n12.5") == 12.5
    assert parse_n_numeric("12.5") is None
    assert parse_n_numeric("n0") == 0.0
    assert parse_n_numeric("n-12.5") == -12.5
    assert parse_n_numeric("n5.000") == 5.0
    assert parse_n_numeric("n-3.675") == -3.675
    assert parse_n_numeric("460429") is None
    assert parse_n_numeric("n") is None

    nums, toks = parse_n_prefixed_tokens("24214 44214 n2017.000 n-1.500 12.5")
    assert nums == [2017.0, -1.5]
    assert toks == ["24214", "44214", "12.5"]


def test_snapshot_boundary_exact_cutoff_and_repeated_ingestion(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "raw_exact"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [1_433_116_800_000, 1, "view", 55, ""],
            ]
        )
    # Before cutoff (100), exactly at cutoff (200), and after cutoff (300)
    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [1_433_116_800_100, 55, "790", "n10.000"],
                [1_433_116_800_200, 55, "available", "1"],
            ]
        )
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [1_433_116_800_200, 55, "790", "n20.000"],
                [1_433_116_800_300, 55, "available", "0"],
            ]
        )

    proc1 = tmp_path / "proc1"
    proc2 = tmp_path / "proc2"
    res1 = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=proc1, config=tmp_app_config)
    res2 = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=proc2, config=tmp_app_config)
    assert res1.events_row_count == res2.events_row_count
    assert res1.item_properties_row_count == res2.item_properties_row_count

    snap1 = extract_item_snapshot_asof(
        res1.item_properties_parquet,
        res1.category_tree_parquet,
        cutoff_ts_ms=1_433_116_800_200,
        output_parquet=proc1 / "snap.parquet",
        memory_limit="1GB",
        threads=1,
    )
    snap2 = extract_item_snapshot_asof(
        res2.item_properties_parquet,
        res2.category_tree_parquet,
        cutoff_ts_ms=1_433_116_800_200,
        output_parquet=proc2 / "snap.parquet",
        memory_limit="1GB",
        threads=1,
    )
    conn = duckdb.connect(":memory:")
    r1 = conn.execute(f"SELECT * FROM read_parquet('{snap1.as_posix()}')").fetchall()
    r2 = conn.execute(f"SELECT * FROM read_parquet('{snap2.as_posix()}')").fetchall()
    conn.close()
    assert r1 == r2
    assert r1[0][1] == 1_433_116_800_200
    assert r1[0][6] is True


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


def test_parse_n_numeric_rejects_non_finite_and_malformed() -> None:
    for bad in ["", "   ", "n", "ninf", "n-inf", "nnan", "nNaN", "inf", "nan", "n12.3.4", "abc"]:
        assert parse_n_numeric(bad) is None


def test_snapshot_deterministic_on_timestamp_tie(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "raw_tie"
    raw_dir.mkdir(parents=True)

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])

    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [1_433_116_800_000, 1, "view", 99, ""],
            ]
        )

    # Identical timestamp for (99, available): '1' vs '0' -> deterministic ORDER BY value DESC
    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [1_433_116_800_100, 99, "available", "0"],
            ]
        )
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [1_433_116_800_100, 99, "available", "1"],
            ]
        )

    processed = tmp_path / "processed_tie"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    snap_path = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=1_433_116_800_200,
        output_parquet=processed / "snap_tie.parquet",
        memory_limit="1GB",
        threads=1,
    )
    conn = duckdb.connect(":memory:")
    avail, has_avail = conn.execute(
        f"SELECT available, has_available_prop FROM read_parquet('{snap_path.as_posix()}')"
    ).fetchone()
    conn.close()
    assert avail is True
    assert has_avail is True


def test_snapshot_handles_missing_properties_and_null_availability(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "raw_missing_props"
    raw_dir.mkdir(parents=True)

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])

    # Item 99: available=0; Item 100: categoryid only (missing available);
    # Item 101: seen in events, but only has properties AFTER cutoff
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [1_433_116_800_000, 1, "view", 99, ""],
                [1_433_116_800_010, 1, "view", 100, ""],
                [1_433_116_800_020, 1, "view", 101, ""],
            ]
        )

    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [1_433_116_800_100, 99, "available", "0"],
                [1_433_116_800_100, 100, "categoryid", "10"],
            ]
        )
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [1_433_116_800_500, 101, "available", "1"],
            ]
        )

    processed = tmp_path / "processed_missing_props"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed, config=tmp_app_config)
    snap_path = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=1_433_116_800_200,
        output_parquet=processed / "snap_missing.parquet",
        known_items_parquet=res.events_parquet,
        memory_limit="1GB",
        threads=1,
    )

    conn = duckdb.connect(":memory:")
    rows = conn.execute(
        f"""
        SELECT itemid, available, has_available_prop, num_properties, has_properties
        FROM read_parquet('{snap_path.as_posix()}')
        ORDER BY itemid
        """
    ).fetchall()
    conn.close()

    assert rows == [
        (99, False, True, 1, True),
        (100, None, False, 1, True),
        (101, None, False, 0, False),
    ]


def test_ingest_raises_on_missing_raw_file(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    with pytest.raises(FileNotFoundError, match="Required raw dataset file not found"):
        ingest_raw_to_parquet(
            raw_dir=tmp_path / "does_not_exist",
            processed_dir=tmp_path / "out",
            config=tmp_app_config,
        )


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
