# Personalized Product Recommendation Engine

Production-oriented e-commerce recommendation engine built on the **Retailrocket** dataset schema, designed for **16 GB RAM** and **16 GB GPU VRAM (with full CPU fallback)**.

## Architectural Roadmap

1. **Milestone 1 (Implemented)**: Repository scaffolding, Pydantic YAML configuration, DuckDB + Parquet out-of-core ingestion, schema & data quality validation, point-in-time `item_properties` snapshots, 4-way leak-free temporal splitting (`model_train` / `ranker_train` / `val` / `test`), and initial EDA reporting.
2. **Milestone 2 (Planned)**: Leak-free evaluation harness (`Precision@K`, `Recall@K`, `NDCG@K`, `MAP@K`, `Hit Rate@K`, Popularity Bias, Catalog Coverage, Diversity, and Warm/Light/Cold user slices) + Time-Decayed Popularity baseline.
3. **Milestone 3 (Planned)**: Implicit ALS Collaborative Filtering (CPU/GPU fallback), Content-Based Filtering (TF-IDF + SVD), and Weighted Hybrid baseline.
4. **Milestone 4 (Planned)**: Two-stage LightGBM LambdaRank hybrid ranker (deferred until the first four approaches are independently benchmarked) + cold-start strategies + MMR diversification.
5. **Milestone 5–6 (Planned)**: PostgreSQL, Redis, FastAPI, MLflow, Docker Compose, Streamlit demo, Prometheus monitoring, and CI/CD.

## Hardware & Runtime Compatibility

- **Python**: Compatible with Python 3.11+ (tested on Windows).
- **Memory Budget**: DuckDB streams large CSVs (`item_properties` ~20.2M rows) out-of-core to compressed Parquet within a configurable `memory_limit` (default `8GB` for 16 GB RAM hosts).
- **Compute**: CPU-first (`device: "auto"` with full CPU fallback; no CUDA GPU required for Milestone 1).

## Dataset Policy

Raw Retailrocket CSVs are **not** included or automatically downloaded. See [docs/DATA_LICENSE.md](docs/DATA_LICENSE.md) for licensing and setup instructions.

## Running Milestone 1

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run Milestone 1 pipeline on a deterministic synthetic Retailrocket-schema dataset
python -m src.pipelines.run_milestone1 --synthetic

# Run Milestone 1 pipeline on real Retailrocket CSVs placed in data/raw/
python -m src.pipelines.run_milestone1

# Run linter and tests
ruff check src tests
pytest -v
```
