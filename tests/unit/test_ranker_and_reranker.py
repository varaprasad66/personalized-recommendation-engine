"""Unit tests for LightGBMRanker and MMRReranker."""

from __future__ import annotations

from pathlib import Path

from src.config import AppConfig
from src.data.split import compute_temporal_boundaries, create_temporal_splits
from src.models.base import BaseRecommender
from src.models.collaborative import ALSRecommender
from src.models.content import ContentRecommender
from src.models.popularity import PopularityRecommender
from src.models.ranker import LightGBMRanker
from src.models.reranker import MMRReranker
from src.pipelines.run_milestone1 import run_milestone1


class _StubBase(BaseRecommender):
    @property
    def name(self) -> str:
        return "stub"

    def recommend(
        self, visitor_id: int, k: int, exclude_items: set[int] | None = None
    ) -> list[int]:
        # Items 1 & 2 share category 10; item 3 is category 20
        return [1, 2, 3][:k]


def test_lgbm_ranker_and_mmr_reranker(tmp_path: Path, tmp_app_config: AppConfig) -> None:
    run_milestone1(config=tmp_app_config, use_synthetic=True)
    proc = tmp_app_config.base.paths.processed_dir
    splits_dir = proc / "splits"
    boundaries = compute_temporal_boundaries(
        events_parquet=proc / "events.parquet",
        split_cfg=tmp_app_config.data.temporal_split,
        memory_limit="1GB",
        threads=1,
    )
    splits = create_temporal_splits(
        events_parquet=proc / "events.parquet",
        splits_dir=splits_dir,
        boundaries=boundaries,
        memory_limit="1GB",
        threads=1,
    )
    snap = proc / "item_snapshot_model_train.parquet"

    pop = PopularityRecommender(memory_limit="1GB", threads=1).fit(
        splits["model_train"].path, snap, boundaries.model_train_end
    )
    als = ALSRecommender(
        factors=8, iterations=5, use_gpu=False, memory_limit="1GB", threads=1
    ).fit(splits["model_train"].path, snap, boundaries.model_train_end)
    cnt = ContentRecommender(
        svd_components=8, min_df=1, memory_limit="1GB", threads=1
    ).fit(
        splits["model_train"].path,
        proc / "item_properties.parquet",
        proc / "category_tree.parquet",
        boundaries.model_train_end,
        snap,
    )

    ranker = LightGBMRanker(
        als_model=als,
        content_model=cnt,
        popularity_model=pop,
        candidate_pool_k=20,
        n_estimators=15,
        min_child_samples=5,
        memory_limit="1GB",
        threads=1,
    ).fit(
        prior_events_parquet=splits["model_train"].path,
        ranker_train_parquet=splits["ranker_train"].path,
        item_snapshot_parquet=snap,
    )

    # Known user gets ranked recommendations; cold user falls back to popularity
    warm_vid = next(iter(ranker._user_stats.keys()))
    recs = ranker.recommend(visitor_id=warm_vid, k=5)
    assert len(recs) == 5
    assert ranker.recommend(visitor_id=999_999_999, k=5) == pop.recommend(999_999_999, k=5)

    reloaded_ranker = LightGBMRanker.load(ranker.save(tmp_path / "ranker.joblib"))
    assert reloaded_ranker.recommend(visitor_id=warm_vid, k=5) == recs

    mmr_div = MMRReranker(
        base_model=_StubBase(),
        item_to_category={1: 10, 2: 10, 3: 20},
        lambda_relevance=0.2,
        candidate_multiplier=3,
    )
    # Item 1 selected first; item 3 (different category, sim=0) beats item 2 (same cat, sim=1)
    assert mmr_div.recommend(visitor_id=1, k=2) == [1, 3]
    reloaded_mmr = MMRReranker.load(mmr_div.save(tmp_path / "mmr.joblib"))
    assert reloaded_mmr.recommend(visitor_id=1, k=2) == [1, 3]
