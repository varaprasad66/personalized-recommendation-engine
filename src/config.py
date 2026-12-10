"""Configuration loading and validation using Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ProjectConfig(BaseModel):
    name: str
    random_seed: int = 42


class PathsConfig(BaseModel):
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    reports_dir: Path
    synthetic_dir: Path


class ComputeConfig(BaseModel):
    device: Literal["auto", "cpu", "cuda"] = "auto"
    duckdb_memory_limit: str = "8GB"
    duckdb_threads: int = Field(default=4, ge=1)

    def resolve_device(self) -> str:
        """Resolve compute device with safe CPU fallback."""
        if self.device == "cpu":
            return "cpu"
        # Milestone 1 is CPU-only; later milestones can probe CUDA if requested.
        return "cpu"


class EventsWeightConfig(BaseModel):
    weights: dict[str, float]
    decay_half_life_days: float = Field(gt=0)


class BaseConfig(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    compute: ComputeConfig
    events: EventsWeightConfig


class RawFilesConfig(BaseModel):
    events: str = "events.csv"
    item_properties_parts: list[str]
    category_tree: str = "category_tree.csv"


class IngestionConfig(BaseModel):
    parquet_compression: Literal["zstd", "snappy", "gzip", "uncompressed"] = "zstd"
    deduplicate_events: bool = True


class ValidationConfig(BaseModel):
    allowed_events: list[str]
    min_timestamp_ms: int = Field(ge=0)
    max_timestamp_ms: int = Field(default=2_500_000_000_000, ge=0)
    max_null_fraction_category: float = Field(default=0.0, ge=0.0, le=1.0)
    fail_on_quality_error: bool = True

    @model_validator(mode="after")
    def check_timestamp_bounds(self) -> ValidationConfig:
        if self.max_timestamp_ms <= self.min_timestamp_ms:
            raise ValueError("max_timestamp_ms must be greater than min_timestamp_ms")
        return self


class SplitRatiosConfig(BaseModel):
    model_train: float = Field(gt=0.0, lt=1.0)
    ranker_train: float = Field(gt=0.0, lt=1.0)
    val: float = Field(gt=0.0, lt=1.0)
    test: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def check_sum_to_one(self) -> SplitRatiosConfig:
        total = self.model_train + self.ranker_train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Temporal split ratios must sum to 1.0, got {total:.6f}")
        return self


class ExplicitCutoffsConfig(BaseModel):
    model_train_end: int | None = None
    ranker_train_end: int | None = None
    val_end: int | None = None


class UserTiersConfig(BaseModel):
    warm_min_events: int = Field(default=5, ge=2)
    light_min_events: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def check_tier_order(self) -> UserTiersConfig:
        if self.light_min_events >= self.warm_min_events:
            raise ValueError("light_min_events must be strictly less than warm_min_events")
        return self


class TemporalSplitConfig(BaseModel):
    mode: Literal["ratio", "explicit_timestamps"] = "ratio"
    ratios: SplitRatiosConfig
    explicit_cutoffs_ms: ExplicitCutoffsConfig = Field(default_factory=ExplicitCutoffsConfig)
    user_tiers: UserTiersConfig = Field(default_factory=UserTiersConfig)

    @model_validator(mode="after")
    def validate_explicit_mode(self) -> TemporalSplitConfig:
        if self.mode == "explicit_timestamps":
            cutoffs = self.explicit_cutoffs_ms
            if (
                cutoffs.model_train_end is None
                or cutoffs.ranker_train_end is None
                or cutoffs.val_end is None
            ):
                raise ValueError(
                    "All explicit_cutoffs_ms fields must be set when mode == 'explicit_timestamps'"
                )
            if not (cutoffs.model_train_end < cutoffs.ranker_train_end < cutoffs.val_end):
                raise ValueError(
                    "explicit_cutoffs_ms must satisfy model_train_end < ranker_train_end < val_end"
                )
        return self


class SyntheticConfig(BaseModel):
    num_visitors: int = Field(default=1200, ge=10)
    num_items: int = Field(default=400, ge=10)
    num_categories: int = Field(default=45, ge=3)
    num_events: int = Field(default=15000, ge=100)
    num_property_snapshots: int = Field(default=25000, ge=100)
    start_timestamp_ms: int = 1433116800000
    duration_days: int = Field(default=120, ge=10)


class DataConfig(BaseModel):
    raw_files: RawFilesConfig
    ingestion: IngestionConfig
    validation: ValidationConfig
    temporal_split: TemporalSplitConfig
    synthetic: SyntheticConfig


class EvaluationConfig(BaseModel):
    k_values: list[int] = Field(default=[5, 10, 20], min_length=1)
    exclude_seen: bool = False
    target_events: list[str] = Field(default=["view", "addtocart", "transaction"], min_length=1)

    @model_validator(mode="after")
    def check_k_values_positive(self) -> EvaluationConfig:
        if any(k <= 0 for k in self.k_values):
            raise ValueError("All k_values must be positive integers")
        return self


class PopularityConfig(BaseModel):
    decay_function: Literal["exponential", "none"] = "exponential"
    half_life_days: float = Field(default=14.0, gt=0.0)
    exclude_unavailable: bool = True
    min_interactions: int = Field(default=1, ge=1)


class ALSConfig(BaseModel):
    factors: int = Field(default=64, ge=4)
    regularization: float = Field(default=0.05, ge=0.0)
    iterations: int = Field(default=15, ge=1)
    alpha: float = Field(default=40.0, gt=0.0)
    log_scale_confidence: bool = True
    use_gpu: bool = False
    random_state: int = 42


class ContentConfig(BaseModel):
    svd_components: int = Field(default=64, ge=4)
    max_tfidf_features: int = Field(default=5000, ge=50)
    min_df: int = Field(default=2, ge=1)
    random_state: int = 42


class HybridWeightsConfig(BaseModel):
    als: float = Field(default=0.50, ge=0.0)
    content: float = Field(default=0.30, ge=0.0)
    popularity: float = Field(default=0.20, ge=0.0)

    @model_validator(mode="after")
    def check_positive_sum(self) -> HybridWeightsConfig:
        total = self.als + self.content + self.popularity
        if total <= 0.0:
            raise ValueError("Hybrid weights must sum to a positive value")
        return self


class HybridConfig(BaseModel):
    weights: HybridWeightsConfig = Field(default_factory=HybridWeightsConfig)
    candidate_pool_k: int = Field(default=100, ge=10)


class RankerConfig(BaseModel):
    candidate_pool_k: int = Field(default=80, ge=10)
    max_train_users: int = Field(default=5000, ge=10)
    n_estimators: int = Field(default=120, ge=10)
    learning_rate: float = Field(default=0.05, gt=0.0)
    num_leaves: int = Field(default=31, ge=2)
    min_child_samples: int = Field(default=20, ge=1)
    subsample: float = Field(default=0.8, gt=0.0, le=1.0)
    colsample_bytree: float = Field(default=0.8, gt=0.0, le=1.0)
    random_state: int = 42


class RerankerConfig(BaseModel):
    lambda_relevance: float = Field(default=0.70, ge=0.0, le=1.0)


class MLflowConfig(BaseModel):
    enabled: bool = True
    tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    experiment_name: str = "retailrocket-recommender"


class ModelsConfig(BaseModel):
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    popularity: PopularityConfig = Field(default_factory=PopularityConfig)
    als: ALSConfig = Field(default_factory=ALSConfig)
    content: ContentConfig = Field(default_factory=ContentConfig)
    hybrid: HybridConfig = Field(default_factory=HybridConfig)
    ranker: RankerConfig = Field(default_factory=RankerConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)


class ServingAPIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    default_k: int = Field(default=10, ge=1)
    max_k: int = Field(default=50, ge=1)
    use_mmr_reranker: bool = True
    model_version: str = "milestone4-lgbm-mmr"


class ServingModelsConfig(BaseModel):
    model_dir: Path = Path("models")


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    ttl_sec: int = Field(default=3600, ge=1)
    similar_ttl_sec: int = Field(default=86400, ge=1)


class PostgresConfig(BaseModel):
    dsn: str = "postgresql://rec_user:rec_pass@localhost:5432/recommendations"
    log_recommendations: bool = True


class ServingConfig(BaseModel):
    api: ServingAPIConfig = Field(default_factory=ServingAPIConfig)
    models: ServingModelsConfig = Field(default_factory=ServingModelsConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    postgres: PostgresConfig = Field(default_factory=PostgresConfig)


class AppConfig(BaseModel):
    base: BaseConfig
    data: DataConfig


def load_yaml(path: Path) -> dict:
    """Load a YAML file into a dictionary."""
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return loaded


def load_config(
    base_path: Path = Path("configs/base.yaml"),
    data_path: Path = Path("configs/data.yaml"),
) -> AppConfig:
    """Load and validate base and data configuration files."""
    base_cfg = BaseConfig.model_validate(load_yaml(base_path))
    data_cfg = DataConfig.model_validate(load_yaml(data_path))
    return AppConfig(base=base_cfg, data=data_cfg)


def load_models_config(models_path: Path = Path("configs/models.yaml")) -> ModelsConfig:
    """Load and validate model and evaluation configuration."""
    return ModelsConfig.model_validate(load_yaml(models_path))


def load_serving_config(serving_path: Path = Path("configs/serving.yaml")) -> ServingConfig:
    """Load and validate serving configuration (with env var overrides)."""
    import os

    raw = load_yaml(serving_path)
    cfg = ServingConfig.model_validate(raw)
    if os.getenv("REDIS_URL"):
        cfg.redis.url = os.environ["REDIS_URL"]
    if os.getenv("POSTGRES_DSN"):
        cfg.postgres.dsn = os.environ["POSTGRES_DSN"]
    if os.getenv("MODEL_DIR"):
        cfg.models.model_dir = Path(os.environ["MODEL_DIR"])
    return cfg
