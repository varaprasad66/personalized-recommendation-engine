"""Milestone 3 CLI pipeline: train & evaluate Popularity, ALS, Content, and Weighted Hybrid."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.config import AppConfig, ModelsConfig, load_config, load_models_config
from src.data.split import compute_temporal_boundaries
from src.evaluation.evaluate import evaluate_recommender
from src.models.collaborative import ALSRecommender
from src.models.content import ContentRecommender
from src.models.hybrid import WeightedHybridRecommender
from src.models.popularity import PopularityRecommender
from src.pipelines.run_milestone1 import _get_peak_rss_mb


def _render_milestone3_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Milestone 3 Benchmark Report: Popularity vs ALS vs Content vs Weighted Hybrid",
        "",
        f"- **Evaluation Split**: `{report['evaluation_split']}` (strictly before `test`)",
        f"- **ALS Active Device**: `{report['als_active_device']}`",
        f"- **Exclude Seen Items**: `{report['config']['evaluation']['exclude_seen']}`",
        f"- **Elapsed Time**: `{report['elapsed_sec']}s`",
        f"- **Peak Memory**: `{report['peak_rss_mb']} MB`",
        "",
        "## 1. Overall Validation Metrics",
        "| Model | K | Hit Rate@K | Recall@K | NDCG@K | Coverage@K | Diversity (ILD) | Gini Bias |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_res in report["models"]:
        name = model_res["model_name"]
        for k_str, k_res in model_res["metrics_by_k"].items():
            ov = k_res["overall"]
            lines.append(
                f"| `{name}` | {k_str} | {ov['hit_rate']:.4f} | {ov['recall']:.4f} | "
                f"{ov['ndcg']:.4f} | {k_res['catalog_coverage']:.4f} | "
                f"{ov['diversity_category_ild']:.4f} | {k_res['popularity_bias_gini']:.4f} |"
            )

    k_ref = (
        "10"
        if "10" in report["models"][0]["metrics_by_k"]
        else next(iter(report["models"][0]["metrics_by_k"].keys()))
    )
    lines.extend(
        [
            "",
            f"## 2. User-Tier Breakdown (K={k_ref})",
            f"| Model | Tier | Users | Hit Rate@{k_ref} | Recall@{k_ref} | NDCG@{k_ref} |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_res in report["models"]:
        name = model_res["model_name"]
        by_tier = model_res["metrics_by_k"][k_ref]["by_tier"]
        for tier in ["warm", "light", "cold"]:
            t = by_tier[tier]
            lines.append(
                f"| `{name}` | `{tier}` | {t['users']:,} | "
                f"{t['hit_rate']:.4f} | {t['recall']:.4f} | {t['ndcg']:.4f} |"
            )

    lines.extend(["", f"## 3. Tier Recommendation Overlap (Jaccard @ K={k_ref})"])
    for model_res in report["models"]:
        overlap = model_res["metrics_by_k"][k_ref]["tier_overlap_jaccard"]
        lines.append(f"- `{model_res['model_name']}`: {overlap}")

    lines.append("")
    return "\n".join(lines)


def run_milestone3(
    config: AppConfig,
    models_config: ModelsConfig,
) -> dict[str, Any]:
    """Train and independently evaluate Popularity, ALS, Content, and Weighted Hybrid on val."""
    start_time = time.perf_counter()

    processed_dir = config.base.paths.processed_dir
    splits_dir = processed_dir / "splits"
    reports_dir = config.base.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    events_pq = processed_dir / "events.parquet"
    props_pq = processed_dir / "item_properties.parquet"
    cat_pq = processed_dir / "category_tree.parquet"
    model_train_pq = splits_dir / "model_train.parquet"
    val_pq = splits_dir / "val.parquet"
    snapshot_pq = processed_dir / "item_snapshot_model_train.parquet"

    for required in [events_pq, props_pq, cat_pq, model_train_pq, val_pq, snapshot_pq]:
        if not required.exists():
            raise FileNotFoundError(
                f"Required Milestone 1 artifact not found: {required}. Run Milestone 1 first."
            )

    boundaries = compute_temporal_boundaries(
        events_parquet=events_pq,
        split_cfg=config.data.temporal_split,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )

    pop_cfg = models_config.popularity
    als_cfg = models_config.als
    cnt_cfg = models_config.content
    hyb_cfg = models_config.hybrid
    eval_cfg = models_config.evaluation

    pop_non_decayed = PopularityRecommender(
        event_weights=config.base.events.weights,
        decay_function="none",
        half_life_days=pop_cfg.half_life_days,
        exclude_unavailable=pop_cfg.exclude_unavailable,
        min_interactions=pop_cfg.min_interactions,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )
    pop_decayed = PopularityRecommender(
        event_weights=config.base.events.weights,
        decay_function=pop_cfg.decay_function,
        half_life_days=pop_cfg.half_life_days,
        exclude_unavailable=pop_cfg.exclude_unavailable,
        min_interactions=pop_cfg.min_interactions,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )
    als_model = ALSRecommender(
        factors=als_cfg.factors,
        regularization=als_cfg.regularization,
        iterations=als_cfg.iterations,
        alpha=als_cfg.alpha,
        log_scale_confidence=als_cfg.log_scale_confidence,
        use_gpu=als_cfg.use_gpu,
        random_state=als_cfg.random_state,
        event_weights=config.base.events.weights,
        half_life_days=pop_cfg.half_life_days,
        exclude_unavailable=pop_cfg.exclude_unavailable,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )
    content_model = ContentRecommender(
        svd_components=cnt_cfg.svd_components,
        max_tfidf_features=cnt_cfg.max_tfidf_features,
        min_df=cnt_cfg.min_df,
        random_state=cnt_cfg.random_state,
        event_weights=config.base.events.weights,
        half_life_days=pop_cfg.half_life_days,
        exclude_unavailable=pop_cfg.exclude_unavailable,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )

    train_times: dict[str, float] = {}

    t0 = time.perf_counter()
    pop_non_decayed.fit(
        train_events_parquet=model_train_pq,
        item_snapshot_parquet=snapshot_pq,
        cutoff_ts_ms=boundaries.model_train_end,
    )
    train_times[pop_non_decayed.name] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    pop_decayed.fit(
        train_events_parquet=model_train_pq,
        item_snapshot_parquet=snapshot_pq,
        cutoff_ts_ms=boundaries.model_train_end,
    )
    train_times[pop_decayed.name] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    als_model.fit(
        train_events_parquet=model_train_pq,
        item_snapshot_parquet=snapshot_pq,
        cutoff_ts_ms=boundaries.model_train_end,
    )
    train_times[als_model.name] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    content_model.fit(
        train_events_parquet=model_train_pq,
        item_properties_parquet=props_pq,
        category_tree_parquet=cat_pq,
        cutoff_ts_ms=boundaries.model_train_end,
        item_snapshot_parquet=snapshot_pq,
    )
    train_times[content_model.name] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    hybrid_model = WeightedHybridRecommender(
        als_model=als_model,
        content_model=content_model,
        popularity_model=pop_decayed,
        w_als=hyb_cfg.weights.als,
        w_content=hyb_cfg.weights.content,
        w_popularity=hyb_cfg.weights.popularity,
        candidate_pool_k=hyb_cfg.candidate_pool_k,
    )
    train_times[hybrid_model.name] = round(time.perf_counter() - t0, 4)

    model_results: list[dict[str, Any]] = []
    for model in [pop_non_decayed, pop_decayed, als_model, content_model, hybrid_model]:
        t_eval = time.perf_counter()
        eval_res = evaluate_recommender(
            model=model,
            prior_events_parquet=model_train_pq,
            target_events_parquet=val_pq,
            item_snapshot_parquet=snapshot_pq,
            k_values=eval_cfg.k_values,
            target_events=eval_cfg.target_events,
            exclude_seen=eval_cfg.exclude_seen,
            warm_min_events=config.data.temporal_split.user_tiers.warm_min_events,
            light_min_events=config.data.temporal_split.user_tiers.light_min_events,
            memory_limit=config.base.compute.duckdb_memory_limit,
            threads=config.base.compute.duckdb_threads,
        )
        eval_res["train_time_sec"] = train_times[model.name]
        eval_res["eval_time_sec"] = round(time.perf_counter() - t_eval, 4)
        model_results.append(eval_res)

    elapsed_sec = round(time.perf_counter() - start_time, 3)
    peak_rss_mb = _get_peak_rss_mb()

    report: dict[str, Any] = {
        "evaluation_split": "val",
        "als_active_device": als_model.active_device,
        "config": {
            "event_weights": config.base.events.weights,
            "evaluation": eval_cfg.model_dump(),
            "popularity": pop_cfg.model_dump(),
            "als": als_cfg.model_dump(),
            "content": cnt_cfg.model_dump(),
            "hybrid": hyb_cfg.model_dump(),
        },
        "models": model_results,
        "elapsed_sec": elapsed_sec,
        "peak_rss_mb": peak_rss_mb,
    }

    with (reports_dir / "milestone3_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with (reports_dir / "milestone3_benchmark.md").open("w", encoding="utf-8") as f:
        f.write(_render_milestone3_markdown(report))

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 3 Core Recommenders Benchmark")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    args = parser.parse_args()

    cfg = load_config(base_path=args.base_config, data_path=args.data_config)
    models_cfg = load_models_config(models_path=args.models_config)
    report = run_milestone3(config=cfg, models_config=models_cfg)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
