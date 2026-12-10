"""Milestone 1 CLI pipeline: ingestion, validation, temporal splits, as-of snapshots, and EDA."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import psutil

from src.config import AppConfig, load_config
from src.data.eda import generate_eda_report
from src.data.ingest import extract_item_snapshot_asof, ingest_raw_to_parquet
from src.data.split import (
    classify_user_tiers,
    compute_temporal_boundaries,
    create_temporal_splits,
)
from src.data.synthetic import generate_synthetic_retailrocket
from src.data.validate import validate_ingested_parquet


def _get_peak_rss_mb() -> float:
    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    if hasattr(mem, "peak_wset"):
        return round(mem.peak_wset / (1024 * 1024), 2)
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports in KiB
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(usage / divisor, 2)
    except ImportError:
        return round(mem.rss / (1024 * 1024), 2)


def run_milestone1(
    config: AppConfig,
    use_synthetic: bool = False,
    data_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Execute Milestone 1 pipeline end-to-end and return execution summary."""
    start_time = time.perf_counter()

    if use_synthetic:
        raw_dir = data_dir_override or config.base.paths.synthetic_dir
        generate_synthetic_retailrocket(
            output_dir=raw_dir,
            cfg=config.data.synthetic,
            seed=config.base.project.random_seed,
        )
        source_label = "synthetic-retailrocket-schema"
    else:
        raw_dir = data_dir_override or config.base.paths.raw_dir
        source_label = "retailrocket-raw"

    processed_dir = config.base.paths.processed_dir
    splits_dir = processed_dir / "splits"
    reports_dir = config.base.paths.reports_dir

    # 1. Ingestion -> Parquet
    ingest_res = ingest_raw_to_parquet(raw_dir=raw_dir, processed_dir=processed_dir, config=config)

    # 2. Schema & Data Quality Validation
    quality_report = validate_ingested_parquet(processed_dir=processed_dir, config=config)
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "data_quality_report.json").open("w", encoding="utf-8") as f:
        json.dump(quality_report.to_dict(), f, indent=2)

    if config.data.validation.fail_on_quality_error and not quality_report.passed:
        failed = [c.name for c in quality_report.checks if not c.passed]
        raise RuntimeError(f"Data quality validation failed: {failed}")

    # 3. 4-Way Temporal Split
    boundaries = compute_temporal_boundaries(
        events_parquet=ingest_res.events_parquet,
        split_cfg=config.data.temporal_split,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )
    split_stats = create_temporal_splits(
        events_parquet=ingest_res.events_parquet,
        splits_dir=splits_dir,
        boundaries=boundaries,
        compression=config.data.ingestion.parquet_compression,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )

    # 4. Point-in-time item_properties snapshots (strictly <= cutoff_ts)
    snap_model_train = extract_item_snapshot_asof(
        item_properties_parquet=ingest_res.item_properties_parquet,
        category_tree_parquet=ingest_res.category_tree_parquet,
        cutoff_ts_ms=boundaries.model_train_end,
        output_parquet=processed_dir / "item_snapshot_model_train.parquet",
        known_items_parquet=split_stats["model_train"].path,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
        compression=config.data.ingestion.parquet_compression,
    )

    # 5. User tiers in val strictly from model_train + ranker_train (never touching test)
    interim_dir = config.base.paths.interim_dir
    interim_dir.mkdir(parents=True, exist_ok=True)
    prior_val_pq = interim_dir / "prior_for_val.parquet"
    compression = config.data.ingestion.parquet_compression.upper()
    from src.data.ingest import _sql_path, get_duckdb_connection

    conn = get_duckdb_connection(
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )
    try:
        conn.execute(
            f"""
            COPY (
                SELECT * FROM read_parquet('{_sql_path(split_stats["model_train"].path)}')
                UNION ALL
                SELECT * FROM read_parquet('{_sql_path(split_stats["ranker_train"].path)}')
            ) TO '{_sql_path(prior_val_pq)}' (FORMAT PARQUET, COMPRESSION {compression});
            """
        )
    finally:
        conn.close()

    user_tiers_val = classify_user_tiers(
        prior_events_parquet=prior_val_pq,
        target_events_parquet=split_stats["val"].path,
        warm_min_events=config.data.temporal_split.user_tiers.warm_min_events,
        light_min_events=config.data.temporal_split.user_tiers.light_min_events,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )

    # 6. Initial EDA Report
    eda_metrics = generate_eda_report(
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        boundaries=boundaries,
        split_stats=split_stats,
        user_tiers_val=user_tiers_val,
        snapshot_parquet=snap_model_train,
        data_source_label=source_label,
        memory_limit=config.base.compute.duckdb_memory_limit,
        threads=config.base.compute.duckdb_threads,
    )

    elapsed_sec = round(time.perf_counter() - start_time, 3)
    peak_rss_mb = _get_peak_rss_mb()

    return {
        "device": config.base.compute.resolve_device(),
        "data_source": source_label,
        "events_rows": ingest_res.events_row_count,
        "item_properties_rows": ingest_res.item_properties_row_count,
        "category_tree_rows": ingest_res.category_tree_row_count,
        "quality_passed": quality_report.passed,
        "quality_checks_count": len(quality_report.checks),
        "eda_metrics": eda_metrics,
        "elapsed_sec": elapsed_sec,
        "peak_rss_mb": peak_rss_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 1 Data & EDA Pipeline")
    parser.add_argument("--synthetic", action="store_true", help="Generate & use synthetic data")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    args = parser.parse_args()

    cfg = load_config(base_path=args.base_config, data_path=args.data_config)
    summary = run_milestone1(config=cfg, use_synthetic=args.synthetic)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
