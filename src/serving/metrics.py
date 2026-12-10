"""Prometheus metrics for the recommendation inference service."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

RECOMMENDATION_REQUESTS = Counter(
    "recommendation_requests_total",
    "Total recommendation requests served",
    ["strategy", "status"],
)

RECOMMENDATION_LATENCY = Histogram(
    "recommendation_latency_seconds",
    "Recommendation inference latency in seconds",
    ["strategy"],
)

CACHE_HITS = Counter(
    "recommendation_cache_hits_total",
    "Total Redis cache hits",
    ["endpoint"],
)

CACHE_MISSES = Counter(
    "recommendation_cache_misses_total",
    "Total Redis cache misses",
    ["endpoint"],
)

FEEDBACK_EVENTS = Counter(
    "recommendation_feedback_events_total",
    "Total live feedback events ingested",
    ["event_type"],
)
