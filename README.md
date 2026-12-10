# Personalized Product Recommendation Engine

Production-oriented e-commerce recommendation engine built on the **Retailrocket** dataset schema, designed for **16 GB RAM** and **16 GB GPU VRAM (with full CPU fallback)**.

## Architecture Overview

- **Data Foundation (Milestone 1)**: DuckDB + ZSTD Parquet out-of-core ingestion, `n`-prefixed numeric parsing, 17-check data quality validation (including multi-node category cycle detection), point-in-time `item_properties` snapshots (`timestamp <= cutoff_ts_ms`), and leak-free 4-way temporal splitting (`model_train` < `ranker_train` < `val` < `test`).
- **Evaluation Harness & Popularity Baselines (Milestone 2)**: `Hit Rate@K`, `Recall@K`, `Precision@K`, `NDCG@K`, `MAP@K`, `Catalog Coverage@K`, `Category ILD@K`, `Catalog Gini Bias`, and `Tier Overlap` across `warm`, `light`, and `cold` user slices, plus Non-Decayed and Exponential Time-Decayed Popularity baselines.
- **Core Personalized Models (Milestone 3)**:
  - **Collaborative Filtering**: Implicit ALS (`implicit`) over DuckDB-aggregated sparse CSR matrices with log-scaled confidence ($1 + \alpha \log(1 + r_{ui})$) and CPU fallback.
  - **Content-Based**: Point-in-time `TfidfVectorizer` + `TruncatedSVD` + L2 normalization with item-to-item similarity and session cold-start support.
  - **Weighted Hybrid**: Min-max normalized candidate blending with popularity fallback.
- **Two-Stage Hybrid Ranker & Tracking (Milestone 4)**:
  - **LightGBM LambdaRank**: 18-feature two-stage ranker trained strictly on `ranker_train` using `model_train` prior features.
  - **MMR Reranker**: Maximal Marginal Relevance post-ranking diversification.
  - **MLflow**: SQLite-backed experiment tracking (`mlruns/mlflow.db`).
- **Serving & UI (Milestones 5–6)**:
  - **FastAPI** (`/health`, `/v1/recommendations/{visitor_id}`, `/v1/similar-items/{itemid}`, `/v1/events`, `/metrics`).
  - **PostgreSQL & Redis**: Resilient operational logging and caching with graceful degradation.
  - **Prometheus** metrics, **Docker Compose** stack, **Streamlit** demo, and **GitHub Actions** CI.

## Dataset Policy

Raw Retailrocket CSVs are **not** included or automatically downloaded. See [docs/DATA_LICENSE.md](docs/DATA_LICENSE.md) for licensing and setup instructions.

## Quickstart (Local `.venv`)

```powershell
# 1. Run Milestone 1 (synthetic Retailrocket-schema data; omit --synthetic for real data in data/raw/)
.\.venv\Scripts\python.exe -m src.pipelines.run_milestone1 --synthetic

# 2. Run Milestone 2-4 training & validation benchmarks
.\.venv\Scripts\python.exe -m src.pipelines.run_milestone2
.\.venv\Scripts\python.exe -m src.pipelines.run_milestone3
.\.venv\Scripts\python.exe -m src.pipelines.run_milestone4

# 3. Start FastAPI service & Streamlit demo
.\.venv\Scripts\uvicorn.exe src.serving.app:app --host 0.0.0.0 --port 8000
.\.venv\Scripts\streamlit.exe run src/ui/streamlit_app.py

# 4. Run linter and full test suite
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m pytest -v
```

## Docker Compose

```powershell
docker compose -f docker/docker-compose.yml up --build
```
- FastAPI: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`
- Prometheus Metrics: `http://localhost:8000/metrics`
