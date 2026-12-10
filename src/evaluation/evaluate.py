"""Leak-free offline evaluation runner with warm/light/cold user tier slicing."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.ingest import _sql_path, get_duckdb_connection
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
from src.models.base import BaseRecommender


def evaluate_recommender(
    model: BaseRecommender,
    prior_events_parquet: Path,
    target_events_parquet: Path,
    item_snapshot_parquet: Path,
    k_values: list[int],
    target_events: list[str] | None = None,
    exclude_seen: bool = False,
    warm_min_events: int = 5,
    light_min_events: int = 1,
    memory_limit: str = "8GB",
    threads: int = 4,
) -> dict[str, Any]:
    """Evaluate a recommender on target_events_parquet using only prior_events_parquet for history.

    Guarantees zero leakage:
      - User tiers (warm/light/cold) and seen-item exclusions come strictly
        from prior_events_parquet.
      - Item categories and eligible catalog size come strictly from item_snapshot_parquet.
    """
    target_ev_filter = ""
    if target_events:
        ev_sql = ", ".join(f"'{e}'" for e in target_events)
        target_ev_filter = f"WHERE event IN ({ev_sql})"

    conn = get_duckdb_connection(memory_limit=memory_limit, threads=threads)
    try:
        # 1. Target ground truth per visitor
        gt_rows = conn.execute(
            f"""
            SELECT visitorid, LIST(DISTINCT itemid) AS gt_items
            FROM read_parquet('{_sql_path(target_events_parquet)}')
            {target_ev_filter}
            GROUP BY visitorid
            """
        ).fetchall()

        # 2. Prior interaction counts and seen items ONLY for target visitors
        prior_rows = conn.execute(
            f"""
            WITH target_v AS (
                SELECT DISTINCT visitorid
                FROM read_parquet('{_sql_path(target_events_parquet)}')
                {target_ev_filter}
            )
            SELECT
                t.visitorid,
                COUNT(p.itemid) AS prior_count,
                LIST(DISTINCT p.itemid) FILTER (WHERE p.itemid IS NOT NULL) AS seen_items
            FROM target_v t
            LEFT JOIN read_parquet('{_sql_path(prior_events_parquet)}') p
                ON t.visitorid = p.visitorid
            GROUP BY t.visitorid
            """
        ).fetchall()

        # 3. Point-in-time item categories & eligible catalog size
        snap_rows = conn.execute(
            f"""
            SELECT itemid, categoryid, available
            FROM read_parquet('{_sql_path(item_snapshot_parquet)}')
            """
        ).fetchall()
    finally:
        conn.close()

    ground_truth: dict[int, set[int]] = {
        int(vid): {int(i) for i in items} for vid, items in gt_rows if items
    }

    user_tiers: dict[int, str] = {}
    seen_by_user: dict[int, set[int]] = {}
    for vid, prior_cnt, seen_list in prior_rows:
        v = int(vid)
        cnt = int(prior_cnt or 0)
        if cnt >= warm_min_events:
            user_tiers[v] = "warm"
        elif cnt >= light_min_events:
            user_tiers[v] = "light"
        else:
            user_tiers[v] = "cold"
        seen_by_user[v] = {int(i) for i in (seen_list or [])}

    item_to_category: dict[int, int | None] = {}
    eligible_catalog_size = 0
    for iid, cid, avail in snap_rows:
        item_to_category[int(iid)] = int(cid) if cid is not None else None
        if avail is not False:
            eligible_catalog_size += 1

    target_visitors = sorted(ground_truth.keys())
    max_k = max(k_values)
    exclude_map = seen_by_user if exclude_seen else None
    all_recs = model.recommend_batch(
        target_visitors, k=max_k, exclude_items_by_user=exclude_map
    )

    empty_rec_users = sum(1 for vid in target_visitors if len(all_recs.get(vid, [])) == 0)

    tier_visitors: dict[str, list[int]] = defaultdict(list)
    for vid in target_visitors:
        tier_visitors[user_tiers.get(vid, "cold")].append(vid)

    def _compute_group_metrics(visitors: list[int], k: int) -> dict[str, float]:
        n = len(visitors)
        if n == 0:
            return {
                "users": 0,
                "hit_rate": 0.0,
                "recall": 0.0,
                "precision": 0.0,
                "ndcg": 0.0,
                "map": 0.0,
                "diversity_category_ild": 0.0,
            }
        hr = sum(hit_rate_at_k(all_recs.get(v, []), ground_truth[v], k) for v in visitors) / n
        rec = sum(recall_at_k(all_recs.get(v, []), ground_truth[v], k) for v in visitors) / n
        prec = sum(precision_at_k(all_recs.get(v, []), ground_truth[v], k) for v in visitors) / n
        ndcg = sum(ndcg_at_k(all_recs.get(v, []), ground_truth[v], k) for v in visitors) / n
        map_k = (
            sum(average_precision_at_k(all_recs.get(v, []), ground_truth[v], k) for v in visitors)
            / n
        )
        ild = (
            sum(
                intra_list_diversity_category(all_recs.get(v, []), item_to_category, k)
                for v in visitors
            )
            / n
        )
        return {
            "users": n,
            "hit_rate": round(hr, 6),
            "recall": round(rec, 6),
            "precision": round(prec, 6),
            "ndcg": round(ndcg, 6),
            "map": round(map_k, 6),
            "diversity_category_ild": round(ild, 6),
        }

    metrics_by_k: dict[str, Any] = {}
    all_rec_lists = [all_recs.get(v, []) for v in target_visitors]
    for k in sorted(k_values):
        tier_rec_lists = {
            tier: [all_recs.get(v, []) for v in tier_visitors.get(tier, [])]
            for tier in ["warm", "light", "cold"]
        }
        metrics_by_k[str(k)] = {
            "overall": _compute_group_metrics(target_visitors, k),
            "by_tier": {
                tier: _compute_group_metrics(tier_visitors.get(tier, []), k)
                for tier in ["warm", "light", "cold"]
            },
            "catalog_coverage": round(
                catalog_coverage(all_rec_lists, eligible_catalog_size, k), 6
            ),
            "popularity_bias_gini": round(
                popularity_bias_gini(all_rec_lists, eligible_catalog_size, k), 6
            ),
            "tier_overlap_jaccard": tier_recommendation_overlap(tier_rec_lists, k),
        }

    return {
        "model_name": model.name,
        "target_users": len(target_visitors),
        "eligible_catalog_size": eligible_catalog_size,
        "empty_recommendation_users": empty_rec_users,
        "exclude_seen": exclude_seen,
        "k_values": sorted(k_values),
        "metrics_by_k": metrics_by_k,
    }
