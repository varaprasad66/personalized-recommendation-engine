"""Hand-calculable unit tests for evaluation metrics."""

from __future__ import annotations

import math

import pytest
from src.evaluation.metrics import (
    average_precision_at_k,
    catalog_coverage,
    hit_rate_at_k,
    intra_list_diversity_category,
    ndcg_at_k,
    popularity_bias_gini,
    precision_at_k,
    recall_at_k,
    tier_recommendation_overlap,
)


def test_accuracy_metrics_hand_calculated() -> None:
    # Recommended: [10, 20, 30, 40], Ground truth: {20, 40, 50}
    rec = [10, 20, 30, 40]
    gt = {20, 40, 50}

    # At K=2 -> [10, 20], 1 hit at rank 2
    assert hit_rate_at_k(rec, gt, k=2) == 1.0
    assert recall_at_k(rec, gt, k=2) == pytest.approx(1 / 3)
    assert precision_at_k(rec, gt, k=2) == pytest.approx(0.5)
    expected_ndcg_k2 = (1.0 / math.log2(2 + 1)) / (
        1.0 / math.log2(2) + 1.0 / math.log2(3)
    )
    assert ndcg_at_k(rec, gt, k=2) == pytest.approx(expected_ndcg_k2)
    # AP@2: hit at rank 2 -> precision=1/2, denom=min(2, 3)=2 -> 0.25
    assert average_precision_at_k(rec, gt, k=2) == pytest.approx(0.25)

    # At K=1 -> [10], 0 hits
    assert hit_rate_at_k(rec, gt, k=1) == 0.0
    assert recall_at_k(rec, gt, k=1) == 0.0
    assert ndcg_at_k(rec, gt, k=1) == 0.0


def test_metrics_handle_empty_and_short_lists_safely() -> None:
    assert hit_rate_at_k([], {1, 2}, k=5) == 0.0
    assert recall_at_k([], {1, 2}, k=5) == 0.0
    assert precision_at_k([], {1, 2}, k=5) == 0.0
    assert ndcg_at_k([], {1, 2}, k=5) == 0.0
    assert hit_rate_at_k([1, 2], set(), k=5) == 0.0
    assert ndcg_at_k([1], {1, 2}, k=5) == pytest.approx(
        1.0 / (1.0 / math.log2(2) + 1.0 / math.log2(3))
    )


def test_coverage_diversity_gini_and_tier_overlap() -> None:
    recs = [
        [1, 2, 3],
        [1, 2, 4],
    ]
    assert catalog_coverage(recs, catalog_size=8, k=3) == pytest.approx(4 / 8)

    # Item 1 & 2 share category 10; item 3 is category 20; item 4 has missing category (None)
    item_to_cat = {1: 10, 2: 10, 3: 20, 4: None}
    # Pairs in [1, 2, 3]: (1,2)=same, (1,3)=diff, (2,3)=diff -> 2/3
    assert intra_list_diversity_category([1, 2, 3], item_to_cat, k=3) == pytest.approx(2 / 3)
    # Pairs in [1, 2, 4]: (1,2)=same, (1,4)=unknown(0), (2,4)=unknown(0) -> 0.0
    assert intra_list_diversity_category([1, 2, 4], item_to_cat, k=3) == pytest.approx(0.0)

    # Uniform recs across 2-item catalog -> Gini = 0.0
    assert popularity_bias_gini([[1, 2], [2, 1]], catalog_size=2, k=2) == pytest.approx(0.0)
    # Concentrated recs on 1 item out of 10-item catalog -> Gini = 0.9
    assert popularity_bias_gini([[1], [1]], catalog_size=10, k=1) == pytest.approx(0.9)

    overlaps = tier_recommendation_overlap(
        {"warm": [[1, 2]], "light": [[2, 3]], "cold": [[4, 5]]},
        k=2,
    )
    assert overlaps["light_vs_warm"] == pytest.approx(1 / 3)
    assert overlaps["cold_vs_warm"] == 0.0


def test_duplicate_recommendations_do_not_inflate_metrics() -> None:
    dup_recs = [10, 10, 10]
    gt = {10}
    assert hit_rate_at_k(dup_recs, gt, k=3) == 1.0
    assert recall_at_k(dup_recs, gt, k=3) == 1.0
    assert precision_at_k(dup_recs, gt, k=3) == pytest.approx(1 / 3)
    assert ndcg_at_k(dup_recs, gt, k=3) == 1.0
    assert average_precision_at_k(dup_recs, gt, k=3) == 1.0
    assert popularity_bias_gini([dup_recs], catalog_size=1, k=3) == 0.0
    assert intra_list_diversity_category(dup_recs, {10: 1}, k=3) == 0.0
