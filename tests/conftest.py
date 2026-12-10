"""Shared pytest fixtures for Milestone 1 tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.config import (
    AppConfig,
    BaseConfig,
    ComputeConfig,
    DataConfig,
    EventsWeightConfig,
    ExplicitCutoffsConfig,
    IngestionConfig,
    PathsConfig,
    ProjectConfig,
    RawFilesConfig,
    SplitRatiosConfig,
    SyntheticConfig,
    TemporalSplitConfig,
    UserTiersConfig,
    ValidationConfig,
)


@pytest.fixture()
def tmp_app_config(tmp_path: Path) -> AppConfig:
    """Create an isolated AppConfig rooted in pytest's tmp_path."""
    return AppConfig(
        base=BaseConfig(
            project=ProjectConfig(name="test-rec-engine", random_seed=42),
            paths=PathsConfig(
                raw_dir=tmp_path / "data" / "raw",
                interim_dir=tmp_path / "data" / "interim",
                processed_dir=tmp_path / "data" / "processed",
                reports_dir=tmp_path / "reports",
                synthetic_dir=tmp_path / "data" / "synthetic",
            ),
            compute=ComputeConfig(device="auto", duckdb_memory_limit="2GB", duckdb_threads=2),
            events=EventsWeightConfig(
                weights={"view": 1.0, "addtocart": 4.0, "transaction": 8.0},
                decay_half_life_days=14.0,
            ),
        ),
        data=DataConfig(
            raw_files=RawFilesConfig(
                events="events.csv",
                item_properties_parts=[
                    "item_properties_part1.csv",
                    "item_properties_part2.csv",
                ],
                category_tree="category_tree.csv",
            ),
            ingestion=IngestionConfig(parquet_compression="zstd", deduplicate_events=True),
            validation=ValidationConfig(
                allowed_events=["view", "addtocart", "transaction"],
                min_timestamp_ms=1_000_000_000_000,
                max_null_fraction_category=0.0,
                fail_on_quality_error=True,
            ),
            temporal_split=TemporalSplitConfig(
                mode="ratio",
                ratios=SplitRatiosConfig(
                    model_train=0.60,
                    ranker_train=0.15,
                    val=0.10,
                    test=0.15,
                ),
                explicit_cutoffs_ms=ExplicitCutoffsConfig(),
                user_tiers=UserTiersConfig(warm_min_events=5, light_min_events=1),
            ),
            synthetic=SyntheticConfig(
                num_visitors=150,
                num_items=60,
                num_categories=12,
                num_events=1200,
                num_property_snapshots=1500,
                start_timestamp_ms=1433116800000,
                duration_days=60,
            ),
        ),
    )
