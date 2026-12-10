"""Streamlit interactive demo for the Personalized Product Recommendation Engine."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from src.config import load_serving_config
from src.serving.recommender_service import RecommenderService
from src.serving.schemas import EventIn


@st.cache_resource
def _load_local_service() -> RecommenderService | None:
    cfg = load_serving_config()
    if not (cfg.models.model_dir / "popularity.json").exists():
        return None
    svc = RecommenderService(cfg)
    svc.load_models()
    return svc


def fetch_recommendations(
    visitor_id: int,
    k: int,
    recent_items_str: str,
    exclude_seen: bool,
    use_api: bool,
    api_url: str,
) -> dict[str, Any]:
    """Fetch recommendations from FastAPI or local RecommenderService."""
    if use_api:
        params: dict[str, Any] = {"k": k, "exclude_seen": exclude_seen}
        if recent_items_str.strip():
            params["recent_items"] = recent_items_str.strip()
        resp = httpx.get(
            f"{api_url.rstrip('/')}/v1/recommendations/{visitor_id}",
            params=params,
            timeout=5.0,
        )
        resp.raise_for_status()
        return dict(resp.json())

    svc = _load_local_service()
    if svc is None:
        raise RuntimeError("No trained models found in models/. Run Milestone 4 first.")
    recent = (
        [int(x.strip()) for x in recent_items_str.split(",") if x.strip()]
        if recent_items_str.strip()
        else None
    )
    return svc.get_recommendations(
        visitor_id=visitor_id, k=k, recent_items=recent, exclude_seen=exclude_seen
    ).model_dump()


def fetch_similar_items(
    item_id: int,
    k: int,
    use_api: bool,
    api_url: str,
) -> dict[str, Any]:
    """Fetch item-to-item content recommendations."""
    if use_api:
        resp = httpx.get(
            f"{api_url.rstrip('/')}/v1/similar-items/{item_id}",
            params={"k": k},
            timeout=5.0,
        )
        resp.raise_for_status()
        return dict(resp.json())

    svc = _load_local_service()
    if svc is None:
        raise RuntimeError("No trained models found in models/. Run Milestone 4 first.")
    return svc.get_similar_items(item_id=item_id, k=k).model_dump()


def main() -> None:
    st.set_page_config(
        page_title="Personalized Product Recommendation Engine",
        layout="wide",
    )
    st.title("Personalized Product Recommendation Engine")
    st.caption("Retailrocket E-Commerce Architecture | Popularity, ALS, Content, LightGBM + MMR")

    default_api = os.getenv("API_URL", "http://localhost:8000")
    with st.sidebar:
        st.header("Inference Backend")
        mode = st.radio("Mode", ["Local In-Memory", "FastAPI Service"], index=0)
        use_api = mode == "FastAPI Service"
        api_url = st.text_input("FastAPI URL", value=default_api, disabled=not use_api)

    tab_recs, tab_sim, tab_reports, tab_events = st.tabs(
        ["Recommendations", "Similar Items", "Benchmarks & EDA", "Live Feedback"]
    )

    with tab_recs:
        col1, col2, col3 = st.columns(3)
        visitor_id = col1.number_input("Visitor ID (use 999999999 for cold-start)", value=999999999)
        k_val = col2.slider("Top-K", min_value=1, max_value=30, value=10)
        exclude_seen = col3.checkbox("Exclude Seen Items", value=True)
        recent_items_str = st.text_input(
            "Recent Session Item IDs (comma-separated, optional for cold-start)",
            value="",
        )

        if st.button("Get Recommendations", type="primary"):
            try:
                res = fetch_recommendations(
                    visitor_id=int(visitor_id),
                    k=int(k_val),
                    recent_items_str=recent_items_str,
                    exclude_seen=exclude_seen,
                    use_api=use_api,
                    api_url=api_url,
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Strategy", res["strategy"])
                m2.metric("Latency (ms)", f"{res['latency_ms']:.2f}")
                m3.metric("Cache Hit", str(res["cache_hit"]))
                st.dataframe(pd.DataFrame(res["items"]), use_container_width=True)
            except Exception as exc:
                st.error(f"Failed to fetch recommendations: {exc}")

    with tab_sim:
        sim_item_id = st.number_input("Source Item ID", value=100000, step=1)
        sim_k = st.slider("Similar K", min_value=1, max_value=20, value=10)
        if st.button("Find Similar Items"):
            try:
                res = fetch_similar_items(
                    item_id=int(sim_item_id),
                    k=int(sim_k),
                    use_api=use_api,
                    api_url=api_url,
                )
                st.dataframe(pd.DataFrame(res["items"]), use_container_width=True)
            except Exception as exc:
                st.error(f"Failed to fetch similar items: {exc}")

    with tab_reports:
        bench_path = Path("reports/milestone4_benchmark.md")
        eda_path = Path("reports/eda_metrics.json")
        if bench_path.exists():
            st.markdown(bench_path.read_text(encoding="utf-8"))
        else:
            st.info("Run `python -m src.pipelines.run_milestone4` to generate benchmark reports.")
        if eda_path.exists():
            with st.expander("EDA Summary JSON"):
                st.json(json.loads(eda_path.read_text(encoding="utf-8")))

    with tab_events:
        ev_vid = st.number_input("Event Visitor ID", value=1, step=1)
        ev_iid = st.number_input("Event Item ID", value=100000, step=1)
        ev_type = st.selectbox("Event Type", ["view", "addtocart", "transaction"])
        if st.button("Send Feedback Event"):
            try:
                payload = EventIn(
                    visitorid=int(ev_vid),
                    itemid=int(ev_iid),
                    event=ev_type,
                    timestamp=1_440_000_000_000,
                )
                if use_api:
                    r = httpx.post(
                        f"{api_url.rstrip('/')}/v1/events",
                        json=payload.model_dump(),
                        timeout=5.0,
                    )
                    r.raise_for_status()
                    st.success(r.json())
                else:
                    svc = _load_local_service()
                    if svc is None:
                        raise RuntimeError("No trained models found.")
                    st.success(svc.record_event(payload).model_dump())
            except Exception as exc:
                st.error(f"Event ingestion failed: {exc}")


if __name__ == "__main__":
    main()
