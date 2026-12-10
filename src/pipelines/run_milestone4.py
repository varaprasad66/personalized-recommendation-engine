"""Milestone 4 CLI pipeline: LightGBM LambdaRank, MMR diversification, and MLflow tracking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow

from src.config import AppConfig, ModelsConfig, load_config, load_models_config
from src.data.split import compute_temporal_boundaries
from src.evaluation.evaluate import evaluate_recommender
from src.models.collaborative import ALSRecommender
from src.models.content import ContentRecommender
from src.models.hybrid import WeightedHybridRecommender
from src.models.popularity import PopularityRecommender
from src.models.ranker import LightGBMRanker
from src.models.reranker import MMRReranker
from src.pipelines.run_milestone1 import _get_peak_rss_mb


def _render_milestone4_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Milestone 4 Benchmark Report: Two-Stage LightGBM LambdaRank & MMR",
        "",
        f"- **Evaluation Split**: `{report['evaluation_split']}` (strictly before `test`)",
        "- **Ranker Training Split**: `ranker_train` (features strictly from `model_train`)",
        f"- **MLflow Enabled**: `{report['mlflow']['enabled']}`",
        f"- **Elapsed Time**: `{report['elapsed_sec']}s`",
        f"- **Peak Memory**: `{report['peak_rss_mb']} MB`",
        "",
        "## 1. Overall Validation Metrics (K=10)",
        (
            "| Model | Hit Rate@10 | Recall@10 | NDCG@10 | Coverage@10 | "
            "Diversity (ILD) | Gini Bias | Train (s) |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    k_ref = (
        "10"
        if "10" in report["models"][0]["metrics_by_k"]
        else next(iter(report["models"][0]["metrics_by_k"].keys()))
    )
    for model_res in report["models"]:
        k_res = model_res["metrics_by_k"][k_ref]
        ov = k_res["overall"]
        lines.append(
            f"| `{model_res['model_name']}` | {ov['hit_rate']:.4f} | {ov['recall']:.4f} | "
            f"{ov['ndcg']:.4f} | {k_res['catalog_coverage']:.4f} | "
            f"{ov['diversity_category_ild']:.4f} | {k_res['popularity_bias_gini']:.4f} | "
            f"{model_res['train_time_sec']:.4f} |"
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

    lines.append("")
    return "\n".join(lines)


def _log_to_mlflow(
    report: dict[str, Any],
    models_config: ModelsConfig,
    json_path: Path,
    md_path: Path,
) -> str | None:
    mlf_cfg = models_config.mlflow
    if not mlf_cfg.enabled:
        return None

    uri = mlf_cfg.tracking_uri
    if uri.startswith("sqlite:///"):
        db_path = Path(uri.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{db_path.resolve().as_posix()}")
    else:
        mlflow.set_tracking_uri(Path(uri).resolve().as_uri())
    mlflow.set_experiment(mlf_cfg.experiment_name)

    k_ref = (
        "10"
        if "10" in report["models"][0]["metrics_by_k"]
        else next(iter(report["models"][0]["metrics_by_k"].keys()))
    )
    with mlflow.start_run(run_name="milestone4_benchmark") as run:
        mlflow.log_params(
            {
                "als_factors": models_config.als.factors,
                "als_alpha": models_config.als.alpha,
                "content_svd": models_config.content.svd_components,
                "ranker_n_estimators": models_config.ranker.n_estimators,
                "ranker_lr": models_config.ranker.learning_rate,
                "mmr_lambda": models_config.reranker.lambda_relevance,
            }
        )
        for m in report["models"]:
            prefix = m["model_name"]
            k_res = m["metrics_by_k"][k_ref]
            ov = k_res["overall"]
            mlflow.log_metrics(
                {
                    f"{prefix}.hit_rate_at_{k_ref}": ov["hit_rate"],
                    f"{prefix}.recall_at_{k_ref}": ov["recall"],
                    f"{prefix}.ndcg_at_{k_ref}": ov["ndcg"],
                    f"{prefix}.coverage_at_{k_ref}": k_res["catalog_coverage"],
                    f"{prefix}.diversity_at_{k_ref}": ov["diversity_category_ild"],
                    f"{prefix}.gini_at_{k_ref}": k_res["popularity_bias_gini"],
                }
            )
        mlflow.log_artifact(str(json_path))
        mlflow.log_artifact(str(md_path))
        return str(run.info.run_id)


def run_milestone4(
    config: AppConfig,
    models_config: ModelsConfig,
    models_dir: Path = Path("models"),
) -> dict[str, Any]:
    """Train base models, LightGBM LambdaRank, and MMR reranker; evaluate on val."""
    start_time = time.perf_counter()

    processed_dir = config.base.paths.processed_dir
    splits_dir = processed_dir / "splits"
    reports_dir = config.base.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    events_pq = processed_dir / "events.parquet"
    props_pq = processed_dir / "item_properties.parquet"
    cat_pq = processed_dir / "category_tree.parquet"
    model_train_pq = splits_dir / "model_train.parquet"
    ranker_train_pq = splits_dir / "ranker_train.parquet"
    val_pq = splits_dir / "val.parquet"
    snapshot_pq = processed_dir / "item_snapshot_model_train.parquet"

    for required in [
        events_pq,
        props_pq,
        cat_pq,
        model_train_pq,
        ranker_train_pq,
        val_pq,
        snapshot_pq,
    ]:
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
    rnk_cfg = models_config.ranker
    mmr_cfg = models_config.reranker
    eval_cfg = models_config.evaluation

    train_times: dict[str, float] = {}

    pop_non_decayed = PopularityRecommender(
        event_weights=config.base.events.weights,
        decay_function="none",
        half_life_days=pop_cfg.half_life_days,
        exclude_unavailable=pop_cfg.exclude_unavailable,
        min_interactions=pop_cfg.min_interactions,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )
    t0 = time.perf_counter()
    pop_non_decayed.fit(model_train_pq, snapshot_pq, boundaries.model_train_end)
    train_times[pop_non_decayed.name] = round(time.perf_counter() - t0, 4)

    pop_decayed = PopularityRecommender(
        event_weights=config.base.events.weights,
        decay_function=pop_cfg.decay_function,
        half_life_days=pop_cfg.half_life_days,
        exclude_unavailable=pop_cfg.exclude_unavailable,
        min_interactions=pop_cfg.min_interactions,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )
    t0 = time.perf_counter()
    pop_decayed.fit(model_train_pq, snapshot_pq, boundaries.model_train_end)
    train_times[pop_decayed.name] = round(time.perf_counter() - t0, 4)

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
    t0 = time.perf_counter()
    als_model.fit(model_train_pq, snapshot_pq, boundaries.model_train_end)
    train_times[als_model.name] = round(time.perf_counter() - t0, 4)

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
    t0 = time.perf_counter()
    content_model.fit(
        model_train_pq,
        props_pq,
        cat_pq,
        boundaries.model_train_end,
        item_snapshot_parquet=snapshot_pq,
    )
    train_times[content_model.name] = round(time.perf_counter() - t0, 4)

    hybrid_model = WeightedHybridRecommender(
        als_model=als_model,
        content_model=content_model,
        popularity_model=pop_decayed,
        w_als=hyb_cfg.weights.als,
        w_content=hyb_cfg.weights.content,
        w_popularity=hyb_cfg.weights.popularity,
        candidate_pool_k=hyb_cfg.candidate_pool_k,
    )
    train_times[hybrid_model.name] = 0.0

    ranker_model = LightGBMRanker(
        als_model=als_model,
        content_model=content_model,
        popularity_model=pop_decayed,
        candidate_pool_k=rnk_cfg.candidate_pool_k,
        max_train_users=rnk_cfg.max_train_users,
        n_estimators=rnk_cfg.n_estimators,
        learning_rate=rnk_cfg.learning_rate,
        num_leaves=rnk_cfg.num_leaves,
        min_child_samples=rnk_cfg.min_child_samples,
        subsample=rnk_cfg.subsample,
        colsample_bytree=rnk_cfg.colsample_bytree,
        random_state=rnk_cfg.random_state,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )
    t0 = time.perf_counter()
    ranker_model.fit(
        prior_events_parquet=model_train_pq,
        ranker_train_parquet=ranker_train_pq,
        item_snapshot_parquet=snapshot_pq,
    )
    train_times[ranker_model.name] = round(time.perf_counter() - t0, 4)

    item_to_cat = {iid: vals[5] for iid, vals in ranker_model._item_stats.items()}
    mmr_model = MMRReranker(
        base_model=ranker_model,
        content_model=content_model,
        item_to_category=item_to_cat,
        lambda_relevance=mmr_cfg.lambda_relevance,
    )
    train_times[mmr_model.name] = 0.0

    # Persist production models for Milestone 5 serving
    pop_decayed.save(models_dir / "popularity.json")
    als_model.save(models_dir / "als.joblib")
    content_model.save(models_dir / "content.joblib")
    hybrid_model.save(models_dir / "hybrid.joblib")
    ranker_model.save(models_dir / "lgbm_ranker.joblib")
    mmr_model.save(models_dir / "mmr_reranker.joblib")

    all_models = [
        pop_non_decayed,
        pop_decayed,
        als_model,
        content_model,
        hybrid_model,
        ranker_model,
        mmr_model,
    ]

    model_results: list[dict[str, Any]] = []
    for model in all_models:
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
        "mlflow": {"enabled": models_config.mlflow.enabled, "run_id": None},
        "config": {
            "event_weights": config.base.events.weights,
            "evaluation": eval_cfg.model_dump(),
            "ranker": rnk_cfg.model_dump(),
            "reranker": mmr_cfg.model_dump(),
        },
        "models": model_results,
        "elapsed_sec": elapsed_sec,
        "peak_rss_mb": peak_rss_mb,
    }

    json_path = reports_dir / "milestone4_benchmark.json"
    md_path = reports_dir / "milestone4_benchmark.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with md_path.open("w", encoding="utf-8") as f:
        f.write(_render_milestone4_markdown(report))

    run_id = _log_to_mlflow(report, models_config, json_path, md_path)
    report["mlflow"]["run_id"] = run_id
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 4 Ranker & MLflow Benchmark")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    cfg = load_config(base_path=args.base_config, data_path=args.data_config)
    models_cfg = load_models_config(models_path=args.models_config)
    report = run_milestone4(config=cfg, models_config=models_cfg, models_dir=args.models_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
