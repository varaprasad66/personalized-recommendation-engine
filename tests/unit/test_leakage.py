"""Phase 5 Data Leakage Audit Tests across ingestion, splitting, models, and evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

from src.config import AppConfig
from src.data.ingest import extract_item_snapshot_asof, ingest_raw_to_parquet
from src.data.split import TemporalBoundaries, create_temporal_splits
from src.evaluation.evaluate import evaluate_recommender
from src.models.collaborative import ALSRecommender
from src.models.content import ContentRecommender
from src.models.popularity import PopularityRecommender


def test_zero_future_leakage_across_models_and_evaluator(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "leak_raw"
    raw_dir.mkdir(parents=True)
    base_ts = 1_433_116_800_000

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["categoryid", "parentid"], [10, ""], [20, ""]])

    # model_train (< 200): visitor 1 views item 101
    # ranker_train [200, 300): visitor 2 views item 101
    # val [300, 400): visitor 999 (COLD, 0 prior events) buys item 9999 (FUTURE-ONLY item)
    # test (>= 400): visitor 999 buys item 9999 20 times
    ev_rows = [
        ["timestamp", "visitorid", "event", "itemid", "transactionid"],
        [base_ts + 50, 1, "view", 101, ""],
        [base_ts + 60, 1, "view", 102, ""],
        [base_ts + 250, 2, "view", 101, ""],
        [base_ts + 350, 999, "transaction", 9999, 1],
    ]
    for i in range(20):
        ev_rows.append([base_ts + 450 + i, 999, "transaction", 9999, 10 + i])

    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(ev_rows)

    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [base_ts + 10, 101, "categoryid", "10"],
                [base_ts + 10, 101, "available", "1"],
                [base_ts + 10, 102, "categoryid", "10"],
                [base_ts + 10, 102, "available", "1"],
            ]
        )
    # Future-only item 9999 property appears ONLY at +350 (after model_train_end=+200)
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [base_ts + 350, 9999, "categoryid", "20"],
                [base_ts + 350, 9999, "available", "1"],
            ]
        )

    proc = tmp_path / "leak_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=proc, config=tmp_app_config)
    boundaries = TemporalBoundaries(
        min_ts=base_ts + 50,
        model_train_end=base_ts + 200,
        ranker_train_end=base_ts + 300,
        val_end=base_ts + 400,
        max_ts=base_ts + 469,
    )
    splits = create_temporal_splits(
        events_parquet=res.events_parquet,
        splits_dir=proc / "splits",
        boundaries=boundaries,
        memory_limit="1GB",
        threads=1,
    )
    snap = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=boundaries.model_train_end,
        output_parquet=proc / "snap.parquet",
        known_items_parquet=splits["model_train"].path,
        memory_limit="1GB",
        threads=1,
    )

    pop = PopularityRecommender(memory_limit="1GB", threads=1).fit(
        splits["model_train"].path,
        item_snapshot_parquet=snap,
        cutoff_ts_ms=boundaries.model_train_end,
    )
    als = ALSRecommender(
        factors=4, iterations=5, use_gpu=False, memory_limit="1GB", threads=1
    ).fit(
        splits["model_train"].path,
        item_snapshot_parquet=snap,
        cutoff_ts_ms=boundaries.model_train_end,
    )
    cnt = ContentRecommender(svd_components=4, min_df=1, memory_limit="1GB", threads=1).fit(
        splits["model_train"].path,
        res.item_properties_parquet,
        res.category_tree_parquet,
        cutoff_ts_ms=boundaries.model_train_end,
        item_snapshot_parquet=snap,
    )

    # Future item 9999 and future user 999 must NEVER appear in any model trained on model_train
    assert 9999 not in pop.item_scores
    assert als.has_user(999) is False
    assert cnt.has_user(999) is False
    assert 9999 not in cnt._item_to_idx

    # Evaluator must classify visitor 999 as cold (0 prior events), never warm
    eval_res = evaluate_recommender(
        model=pop,
        prior_events_parquet=splits["model_train"].path,
        target_events_parquet=splits["val"].path,
        item_snapshot_parquet=snap,
        k_values=[5],
        memory_limit="1GB",
        threads=1,
    )
    assert eval_res["metrics_by_k"]["5"]["by_tier"]["cold"]["users"] == 1
    assert eval_res["metrics_by_k"]["5"]["by_tier"]["warm"]["users"] == 0
