"""Unit tests for sparse interaction matrix builder and Implicit ALS recommender."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from src.config import AppConfig
from src.data.ingest import extract_item_snapshot_asof, ingest_raw_to_parquet
from src.features.interaction_matrix import build_interaction_matrix
from src.models.collaborative import ALSRecommender


def _build_cf_fixture(tmp_path: Path, cfg: AppConfig) -> tuple[Path, Path, int]:
    raw_dir = tmp_path / "cf_raw"
    raw_dir.mkdir(parents=True)
    base_ts = 1_433_116_800_000

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""], [20, ""]])

    # Two distinct user clusters: users 1,2 like items 101,102; users 3,4 like items 201,202
    # Item 203 is unavailable (available=0); item 102 has missing availability (NULL)
    rows = [
        ["timestamp", "visitorid", "event", "itemid", "transactionid"],
        [base_ts, 1, "transaction", 101, 1],
        [base_ts + 10, 1, "view", 102, ""],
        [base_ts + 20, 2, "transaction", 101, 2],
        [base_ts + 30, 2, "addtocart", 102, ""],
        [base_ts + 40, 3, "transaction", 201, 3],
        [base_ts + 50, 3, "view", 202, ""],
        [base_ts + 60, 4, "transaction", 201, 4],
        [base_ts + 70, 4, "view", 203, ""],
    ]
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [base_ts, 101, "available", "1"],
                [base_ts, 102, "categoryid", "10"],
                [base_ts, 201, "available", "1"],
                [base_ts, 203, "available", "0"],
            ]
        )
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["timestamp", "itemid", "property", "value"]])

    proc = tmp_path / "cf_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=proc, config=cfg)
    cutoff = base_ts + 1000
    snap = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=cutoff,
        output_parquet=proc / "snap.parquet",
        known_items_parquet=res.events_parquet,
        memory_limit="1GB",
        threads=1,
    )
    return res.events_parquet, snap, cutoff


def test_interaction_matrix_and_als_recommendations(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    events_pq, snap_pq, cutoff = _build_cf_fixture(tmp_path, tmp_app_config)

    bundle = build_interaction_matrix(
        train_events_parquet=events_pq,
        cutoff_ts_ms=cutoff,
        item_snapshot_parquet=snap_pq,
        exclude_unavailable=True,
        memory_limit="1GB",
        threads=1,
    )
    assert bundle.matrix.shape == (4, 5)
    assert bundle.item_to_idx[203] in bundle.unavailable_item_indices
    assert bundle.item_to_idx[102] not in bundle.unavailable_item_indices

    als = ALSRecommender(
        factors=8,
        iterations=10,
        alpha=20.0,
        use_gpu=False,
        random_state=42,
        memory_limit="1GB",
        threads=1,
    ).fit(events_pq, item_snapshot_parquet=snap_pq, cutoff_ts_ms=cutoff)

    assert als.active_device == "cpu"
    assert als.has_user(1) is True
    assert als.has_user(9999) is False

    recs = als.recommend(visitor_id=1, k=3)
    assert len(recs) == 3
    assert 203 not in recs
    assert set(als.recommend(visitor_id=1, k=3, exclude_items={101})).isdisjoint({101})

    # Cold-start user returns empty list safely
    assert als.recommend(visitor_id=9999, k=5) == []

    # Confidence transformation math: c_ui = 1 + alpha * log1p(r_ui)
    assert als._confidence_matrix is not None
    u1_idx = als._bundle.user_to_idx[1]
    i101_idx = als._bundle.item_to_idx[101]
    raw_r = float(bundle.matrix[u1_idx, i101_idx])
    expected_conf = 1.0 + 20.0 * math.log1p(raw_r)
    assert float(als._confidence_matrix[u1_idx, i101_idx]) == pytest.approx(expected_conf, rel=1e-5)

    # Reproducibility with same seed
    als2 = ALSRecommender(
        factors=8,
        iterations=10,
        alpha=20.0,
        use_gpu=False,
        random_state=42,
        memory_limit="1GB",
        threads=1,
    ).fit(events_pq, item_snapshot_parquet=snap_pq, cutoff_ts_ms=cutoff)
    assert als.recommend(visitor_id=1, k=3) == als2.recommend(visitor_id=1, k=3)

    # Save & reload consistency
    saved = als.save(tmp_path / "als.joblib")
    reloaded = ALSRecommender.load(saved)
    assert reloaded.recommend(visitor_id=1, k=3) == als.recommend(visitor_id=1, k=3)


def test_als_empty_matrix_safe(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    raw_dir = tmp_path / "als_empty"
    raw_dir.mkdir(parents=True)
    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""]])
    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["timestamp", "visitorid", "event", "itemid", "transactionid"]])
    for part in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        with (raw_dir / part).open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["timestamp", "itemid", "property", "value"]])
    proc = tmp_path / "als_empty_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=proc, config=tmp_app_config)
    als_empty = ALSRecommender(factors=8, use_gpu=False, memory_limit="1GB", threads=1).fit(
        res.events_parquet
    )
    assert als_empty.recommend(visitor_id=1, k=5) == []
