"""Unit tests for ContentRecommender and WeightedHybridRecommender."""

from __future__ import annotations

import csv
from pathlib import Path

from src.config import AppConfig
from src.data.ingest import extract_item_snapshot_asof, ingest_raw_to_parquet
from src.models.collaborative import ALSRecommender
from src.models.content import ContentRecommender
from src.models.hybrid import WeightedHybridRecommender
from src.models.popularity import PopularityRecommender


def test_content_and_weighted_hybrid_recommender(
    tmp_path: Path, tmp_app_config: AppConfig
) -> None:
    raw_dir = tmp_path / "cnt_raw"
    raw_dir.mkdir(parents=True)
    base_ts = 1_433_116_800_000
    cutoff = base_ts + 500

    with (raw_dir / "category_tree.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [["categoryid", "parentid"], [10, ""], [11, 10], [20, ""], [21, 20]]
        )

    with (raw_dir / "events.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "visitorid", "event", "itemid", "transactionid"],
                [base_ts, 1, "transaction", 101, 1],
                [base_ts + 10, 2, "view", 201, ""],
                [base_ts + 20, 3, "view", 202, ""],
            ]
        )

    # Items 101 and 102 share category 11 and property 888=abc; 103 is unavailable (available=0)
    # Item 201 & 202 are in category 21 with different property tokens
    with (raw_dir / "item_properties_part1.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [base_ts, 101, "categoryid", "11"],
                [base_ts, 101, "888", "abc"],
                [base_ts, 101, "available", "1"],
                [base_ts, 102, "categoryid", "11"],
                [base_ts, 102, "888", "abc"],
                [base_ts, 102, "available", "1"],
                [base_ts, 103, "categoryid", "11"],
                [base_ts, 103, "888", "abc"],
                [base_ts, 103, "available", "0"],
            ]
        )
    with (raw_dir / "item_properties_part2.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [
                ["timestamp", "itemid", "property", "value"],
                [base_ts, 201, "categoryid", "21"],
                [base_ts, 201, "888", "xyz"],
                [base_ts, 202, "categoryid", "21"],
                [base_ts, 202, "888", "xyz"],
                # Future update after cutoff must be ignored
                [cutoff + 1000, 102, "available", "0"],
            ]
        )

    proc = tmp_path / "cnt_proc"
    res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=proc, config=tmp_app_config)
    snap = extract_item_snapshot_asof(
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=cutoff,
        output_parquet=proc / "snap.parquet",
        known_items_parquet=res.events_parquet,
        memory_limit="1GB",
        threads=1,
    )

    content = ContentRecommender(
        svd_components=4,
        min_df=1,
        random_state=42,
        memory_limit="1GB",
        threads=1,
    ).fit(
        train_events_parquet=res.events_parquet,
        item_properties_parquet=res.item_properties_parquet,
        category_tree_parquet=res.category_tree_parquet,
        cutoff_ts_ms=cutoff,
        item_snapshot_parquet=snap,
    )

    # Item 102 is most similar to 101 (103 is excluded as available=0)
    sim_101 = content.similar_items(101, k=3)
    assert sim_101[0] == 102
    assert 103 not in sim_101

    # Session cold-start user with [101] gets [102] first
    session_recs = content.recommend(visitor_id=9999, k=2, exclude_items={101}, session_items=[101])
    assert session_recs[0] == 102

    pop = PopularityRecommender(memory_limit="1GB", threads=1).fit(
        res.events_parquet, item_snapshot_parquet=snap, cutoff_ts_ms=cutoff
    )
    als = ALSRecommender(
        factors=4, iterations=5, use_gpu=False, memory_limit="1GB", threads=1
    ).fit(res.events_parquet, item_snapshot_parquet=snap, cutoff_ts_ms=cutoff)

    hybrid = WeightedHybridRecommender(
        als_model=als,
        content_model=content,
        popularity_model=pop,
        w_als=0.5,
        w_content=0.3,
        w_popularity=0.2,
        candidate_pool_k=10,
    )
    warm_recs = hybrid.recommend(visitor_id=1, k=3)
    assert len(warm_recs) <= 3
    assert 103 not in warm_recs

    # Cold user with no session falls back to popularity
    cold_recs = hybrid.recommend(visitor_id=9999, k=3)
    assert cold_recs == pop.recommend(visitor_id=9999, k=3)

    # Save & reload consistency for Content and Hybrid
    cnt_reloaded = ContentRecommender.load(content.save(tmp_path / "content.joblib"))
    assert cnt_reloaded.similar_items(101, k=3) == sim_101
    hyb_reloaded = WeightedHybridRecommender.load(hybrid.save(tmp_path / "hybrid.joblib"))
    assert hyb_reloaded.recommend(visitor_id=1, k=3) == warm_recs


def test_weighted_hybrid_hand_calculated_scores() -> None:
    """Verify exact min-max normalization and weighted combination with stubbed components."""

    class _StubALS:
        def has_user(self, visitor_id: int) -> bool:
            return visitor_id == 1

        def recommend(
            self, visitor_id: int, k: int, exclude_items: set[int] | None = None
        ) -> list[int]:
            return [10, 20, 30][:k]

        def score_items(self, visitor_id: int, item_ids: list[int]) -> dict[int, float]:
            # Raw ALS: 10->10.0, 20->0.0, 30->5.0  => norm: 10->1.0, 20->0.0, 30->0.5
            raw = {10: 10.0, 20: 0.0, 30: 5.0}
            return {i: raw[i] for i in item_ids if i in raw}

    class _StubContent:
        def has_user(self, visitor_id: int) -> bool:
            return visitor_id == 1

        def recommend(
            self,
            visitor_id: int,
            k: int,
            exclude_items: set[int] | None = None,
            session_items: list[int] | None = None,
        ) -> list[int]:
            return [20, 30, 10][:k]

        def score_items(
            self,
            visitor_id: int,
            item_ids: list[int],
            session_items: list[int] | None = None,
        ) -> dict[int, float]:
            # Raw Content: 10->0.2, 20->0.8, 30->0.5 => norm: 10->0.0, 20->1.0, 30->0.5
            raw = {10: 0.2, 20: 0.8, 30: 0.5}
            return {i: raw[i] for i in item_ids if i in raw}

    class _StubPop:
        item_scores = {10: 1.0, 20: 1.0, 30: 3.0}  # norm: 10->0.0, 20->0.0, 30->1.0

        def recommend(
            self, visitor_id: int, k: int, exclude_items: set[int] | None = None
        ) -> list[int]:
            return [30, 10, 20][:k]

    # Weights: ALS=0.5, Content=0.3, Pop=0.2
    # Item 10: 0.5*1.0 + 0.3*0.0 + 0.2*0.0 = 0.50
    # Item 20: 0.5*0.0 + 0.3*1.0 + 0.2*0.0 = 0.30
    # Item 30: 0.5*0.5 + 0.3*0.5 + 0.2*1.0 = 0.25 + 0.15 + 0.20 = 0.60
    # Expected order: [30, 10, 20]
    hybrid = WeightedHybridRecommender(
        als_model=_StubALS(),  # type: ignore[arg-type]
        content_model=_StubContent(),  # type: ignore[arg-type]
        popularity_model=_StubPop(),  # type: ignore[arg-type]
        w_als=0.5,
        w_content=0.3,
        w_popularity=0.2,
        candidate_pool_k=10,
    )
    assert hybrid.recommend(visitor_id=1, k=3) == [30, 10, 20]
