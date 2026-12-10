"""Recommendation accuracy, diversity, coverage, and popularity-bias metrics."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence


def _dedupe_top_k(recommended: Sequence[int], k: int) -> list[int]:
    """Return up to k unique item IDs from recommended[:k] preserving rank order."""
    if k <= 0 or not recommended:
        return []
    seen: set[int] = set()
    unique: list[int] = []
    for item in recommended[:k]:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def hit_rate_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """Return 1.0 if at least one item in recommended[:k] is in ground_truth, else 0.0."""
    top_k = _dedupe_top_k(recommended, k)
    if not top_k or not ground_truth:
        return 0.0
    return 1.0 if any(item in ground_truth for item in top_k) else 0.0


def recall_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """Return |unique(recommended[:k]) & ground_truth| / |ground_truth|."""
    top_k = _dedupe_top_k(recommended, k)
    if not top_k or not ground_truth:
        return 0.0
    hits = sum(1 for item in top_k if item in ground_truth)
    return hits / len(ground_truth)


def precision_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """Return |unique(recommended[:k]) & ground_truth| / k."""
    top_k = _dedupe_top_k(recommended, k)
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in ground_truth)
    return hits / k


def ndcg_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """Compute binary-relevance NDCG@K over deduplicated top-K recommendations."""
    top_k = _dedupe_top_k(recommended, k)
    if not top_k or not ground_truth:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in ground_truth:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(k, len(ground_truth))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def average_precision_at_k(recommended: Sequence[int], ground_truth: set[int], k: int) -> float:
    """Compute Average Precision@K for a single user over deduplicated top-K."""
    top_k = _dedupe_top_k(recommended, k)
    if not top_k or not ground_truth:
        return 0.0
    hits = 0
    sum_precisions = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in ground_truth:
            hits += 1
            sum_precisions += hits / rank
    denom = min(k, len(ground_truth))
    return sum_precisions / denom if denom > 0 else 0.0


def catalog_coverage(
    all_recommendations: Iterable[Sequence[int]],
    catalog_size: int,
    k: int,
) -> float:
    """Fraction of eligible catalog items recommended to at least one user in top-K."""
    if k <= 0 or catalog_size <= 0:
        return 0.0
    unique_items: set[int] = set()
    for recs in all_recommendations:
        unique_items.update(recs[:k])
    return len(unique_items) / catalog_size


def intra_list_diversity_category(
    recommended: Sequence[int],
    item_to_category: dict[int, int | None],
    k: int,
) -> float:
    """Category-based intra-list diversity (1 - same-category pair fraction) in top-K.

    Pairs where either item lacks a known categoryid contribute 0.0 distance so
    missing metadata never artificially inflates diversity.
    """
    items = _dedupe_top_k(recommended, k)
    n = len(items)
    if k <= 1 or n < 2:
        return 0.0

    total_pairs = n * (n - 1) // 2
    diverse_pairs = 0
    for i in range(n):
        cat_i = item_to_category.get(items[i])
        if cat_i is None:
            continue
        for j in range(i + 1, n):
            cat_j = item_to_category.get(items[j])
            if cat_j is not None and cat_i != cat_j:
                diverse_pairs += 1
    return diverse_pairs / total_pairs


def popularity_bias_gini(
    all_recommendations: Iterable[Sequence[int]],
    catalog_size: int,
    k: int,
) -> float:
    """Gini coefficient of top-K recommendation frequency across the full eligible catalog.

    0.0 indicates perfectly uniform exposure across all catalog items;
    values near 1.0 indicate heavy concentration on a small subset of items.
    """
    if k <= 0 or catalog_size <= 0:
        return 0.0

    counts: Counter[int] = Counter()
    total_recs = 0
    for recs in all_recommendations:
        top_k = _dedupe_top_k(recs, k)
        counts.update(top_k)
        total_recs += len(top_k)

    if total_recs == 0:
        return 0.0

    num_nonzero = len(counts)
    num_zeros = max(0, catalog_size - num_nonzero)
    n = num_zeros + num_nonzero
    if n <= 1:
        return 0.0

    sorted_nonzero = sorted(counts.values())
    # Efficient Gini over sorted array with `num_zeros` leading zeros:
    # index `idx` (1-based) for nonzero items starts at `num_zeros + 1`.
    weighted_sum = sum(
        (2 * (num_zeros + pos) - n - 1) * cnt for pos, cnt in enumerate(sorted_nonzero, start=1)
    )
    return weighted_sum / (n * total_recs)


def tier_recommendation_overlap(
    tier_recs: dict[str, Sequence[Sequence[int]]],
    k: int,
) -> dict[str, float]:
    """Compute pairwise Jaccard overlap of unique top-K recommended items across user tiers."""
    tier_sets: dict[str, set[int]] = {}
    for tier, rec_lists in tier_recs.items():
        s: set[int] = set()
        for recs in rec_lists:
            s.update(recs[:k])
        tier_sets[tier] = s

    overlaps: dict[str, float] = {}
    tiers = sorted(tier_sets.keys())
    for idx, t1 in enumerate(tiers):
        for t2 in tiers[idx + 1 :]:
            s1, s2 = tier_sets[t1], tier_sets[t2]
            union = s1 | s2
            jaccard = (len(s1 & s2) / len(union)) if union else 0.0
            overlaps[f"{t1}_vs_{t2}"] = round(jaccard, 6)
    return overlaps
