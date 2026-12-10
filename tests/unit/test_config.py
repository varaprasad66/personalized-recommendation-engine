"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from src.config import (
    ExplicitCutoffsConfig,
    SplitRatiosConfig,
    TemporalSplitConfig,
    UserTiersConfig,
    ValidationConfig,
    load_config,
)


def test_load_repo_configs() -> None:
    cfg = load_config(Path("configs/base.yaml"), Path("configs/data.yaml"))
    assert cfg.base.project.name == "personalized-recommendation-engine"
    assert cfg.base.compute.resolve_device() == "cpu"
    assert cfg.data.temporal_split.mode == "ratio"


def test_split_ratios_must_sum_to_one() -> None:
    with pytest.raises(ValidationError, match="sum to 1.0"):
        SplitRatiosConfig(model_train=0.5, ranker_train=0.2, val=0.2, test=0.2)


def test_explicit_cutoffs_must_be_strictly_increasing() -> None:
    ratios = SplitRatiosConfig(model_train=0.6, ranker_train=0.15, val=0.10, test=0.15)
    with pytest.raises(ValidationError, match="model_train_end < ranker_train_end < val_end"):
        TemporalSplitConfig(
            mode="explicit_timestamps",
            ratios=ratios,
            explicit_cutoffs_ms=ExplicitCutoffsConfig(
                model_train_end=2000,
                ranker_train_end=1500,
                val_end=3000,
            ),
            user_tiers=UserTiersConfig(),
        )


def test_validation_config_rejects_inverted_timestamp_bounds() -> None:
    with pytest.raises(ValidationError, match="max_timestamp_ms"):
        ValidationConfig(
            allowed_events=["view"],
            min_timestamp_ms=2_000_000_000_000,
            max_timestamp_ms=1_000_000_000_000,
        )
