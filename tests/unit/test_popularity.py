"""Unit tests for PopularityRecommender (weights, time decay, availability, determinism)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from src.config import AppConfig
from src.data.ingest import extract_item_snapshot_asof, ingest_raw_to_parquet
from src.models.popularity import MS_PER_DAY, PopularityRecommender


def _build_popularity_fixture(tmp_path: Path, cfg: AppConfig) -> tuple[Path, Path, int]:
    raw_dir = tmp_path / "pop_raw"
    raw_dir.mkdir(parents=True)
    base_ts = 1_433_116_800_000
    cutoff_ts = base_ts + int(20 * MS_PER_DAY)

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])

    # Item 101: 1 transaction at t=0 (weight 8.0, decayed 20d)
    # Item 102: 2 views at t=19d (weight 2.0, decayed 1d -> beats older item under short half-life)
    # Item 103: 5 transactions, but available=0 -> excluded when exclude_unavailable=True
    # Item 104: 1 addtocart at t=20d (weight 4.0, NO available property -> MUST be retained)
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [base_ts, 1, "transaction", 101, 9001],
                [base_ts + int(19 * MS_PER_DAY), 2, "view", 102, ""],
                [base_ts + int(19 * MS_PER_DAY) + 1000, 3, "view", 102, ""],
                [base_ts + int(19 * MS_PER_DAY), 4, "transaction", 103, 9002],
                [base_ts + int(19 * MS_PER_DAY) + 1000, 5, "transaction", 103, 9003],
                [cutoff_ts, 6, "addtocart", 104, ""],
            ]
        )

    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [base_ts, 101, "available", "1"],
                [base_ts, 102, "available", "1"],
                [base_ts, 103, "available", "0"],
                [base_ts, 104, "categoryid", "10"],
            ]
        )
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["timestamp", "itemid", "property", "value"]])

    proc = tmp_path / "pop_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=proc, config=cfg)
    snap = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=cutoff_ts,
        output_parquet=proc / "snap.parquet",
        known_items_parquet=res.events_parquet,
        memory_limit="1GB",
        threads=1,
    )
    return res.events_parquet, snap, cutoff_ts


def test_non_decayed_and_availability_filtering(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    events_pq, snap_pq, cutoff_ts = _build_popularity_fixture(tmp_path, tmp_app_config)

    model = PopularityRecommender(
        decay_function="none",
        exclude_unavailable=True,
        memory_limit="1GB",
        threads=1,
    ).fit(events_pq, item_snapshot_parquet=snap_pq, cutoff_ts_ms=cutoff_ts)

    # 103 is excluded (available=0); 104 is retained (available=NULL)
    # Scores: 101=8.0, 104=4.0, 102=2.0
    recs = model.recommend(visitor_id=1, k=5)
    assert recs == [101, 104, 102]
    assert model.item_scores[101] == pytest.approx(8.0)
    assert model.item_scores[104] == pytest.approx(4.0)
    assert model.item_scores[102] == pytest.approx(2.0)

    # Excluding all items yields empty list safely
    assert model.recommend(visitor_id=1, k=5, exclude_items={101, 102, 104}) == []


def test_exponential_decay_and_reproducibility(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    events_pq, snap_pq, cutoff_ts = _build_popularity_fixture(tmp_path, tmp_app_config)

    m1 = PopularityRecommender(
        decay_function="exponential",
        half_life_days=5.0,
        exclude_unavailable=True,
        memory_limit="1GB",
        threads=1,
    ).fit(events_pq, item_snapshot_parquet=snap_pq, cutoff_ts_ms=cutoff_ts)

    m2 = PopularityRecommender(
        decay_function="exponential",
        half_life_days=5.0,
        exclude_unavailable=True,
        memory_limit="1GB",
        threads=1,
    ).fit(events_pq, item_snapshot_parquet=snap_pq, cutoff_ts_ms=cutoff_ts)

    # With 5-day half-life: 101 (20d old) = 8 * 2^(-4) = 0.5;
    # 104 (0d old) = 4.0; 102 (1d old) ~ 2 * 2^(-0.2) ~ 1.741
    assert m1.ranked_items == [104, 102, 101]
    assert m1.item_scores[101] == pytest.approx(8.0 * math.exp(-math.log(2.0) * 20.0 / 5.0))
    assert m1.ranked_items == m2.ranked_items
    assert m1.item_scores == m2.item_scores

    saved = m1.save(tmp_path / "pop_model.json")
    reloaded = PopularityRecommender.load(saved)
    assert reloaded.recommend(visitor_id=1, k=5) == m1.recommend(visitor_id=1, k=5)
    assert reloaded.item_scores == m1.item_scores


def test_popularity_empty_training_and_tie_breaking(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "pop_empty"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["timestamp", "visitorid", "event", "itemid", "transactionid"]])
    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["timestamp", "itemid", "property", "value"]])

    proc = tmp_path / "pop_empty_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=proc, config=tmp_app_config)
    m_empty = PopularityRecommender(memory_limit="1GB", threads=1).fit(res.events_parquet)
    assert m_empty.recommend(visitor_id=1, k=5) == []

    # Tie-breaking: identical scores -> ascending itemid
    tie_dir = tmp_path / "pop_tie"
    tie_dir.mkdir(parents=True)
    base_ts = 1_433_116_800_000
    with (tie_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])
    with (tie_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [base_ts, 1, "view", 300, ""],
                [base_ts, 2, "view", 100, ""],
                [base_ts, 3, "view", 200, ""],
            ]
        )
    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (tie_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["timestamp", "itemid", "property", "value"]])
    tie_proc = tmp_path / "pop_tie_proc"
    tie_res = ingest_raw_to_parquet(raw_dir=tie_dir, processed_dir=tie_proc, config=tmp_app_config)
    m_tie = PopularityRecommender(decay_function="none", memory_limit="1GB", threads=1).fit(
        tie_res.events_parquet
    )
    assert m_tie.recommend(visitor_id=1, k=3) == [100, 200, 300]
