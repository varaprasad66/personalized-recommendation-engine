"""Resilient Redis cache and PostgreSQL operational/logging stores."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import psycopg2
import redis


class RedisCache:
    """Thin Redis wrapper with circuit-breaker cooldown when Redis is unavailable."""

    def __init__(self, url: str, cooldown_sec: float = 30.0) -> None:
        self.url = url
        self.cooldown_sec = cooldown_sec
        self._unhealthy_until: float = 0.0
        self._client = redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )

    def _in_cooldown(self) -> bool:
        return time.monotonic() < self._unhealthy_until

    def _trip_circuit(self) -> None:
        self._unhealthy_until = time.monotonic() + self.cooldown_sec

    def ping(self) -> bool:
        if self._in_cooldown():
            return False
        try:
            return bool(self._client.ping())
        except redis.RedisError:
            self._trip_circuit()
            return False

    def get_recommendations(self, visitor_id: int) -> dict[str, Any] | None:
        if self._in_cooldown():
            return None
        try:
            raw = self._client.get(f"rec:user:{visitor_id}")
            return json.loads(raw) if raw else None
        except (redis.RedisError, json.JSONDecodeError):
            self._trip_circuit()
            return None

    def set_recommendations(
        self, visitor_id: int, payload: dict[str, Any], ttl_sec: int
    ) -> bool:
        if self._in_cooldown():
            return False
        try:
            self._client.setex(f"rec:user:{visitor_id}", ttl_sec, json.dumps(payload))
            return True
        except redis.RedisError:
            self._trip_circuit()
            return False

    def invalidate_user(self, visitor_id: int) -> bool:
        if self._in_cooldown():
            return False
        try:
            self._client.delete(f"rec:user:{visitor_id}")
            return True
        except redis.RedisError:
            self._trip_circuit()
            return False

    def get_similar_items(self, item_id: int) -> list[dict[str, Any]] | None:
        if self._in_cooldown():
            return None
        try:
            raw = self._client.get(f"rec:sim:{item_id}")
            return json.loads(raw) if raw else None
        except (redis.RedisError, json.JSONDecodeError):
            self._trip_circuit()
            return None

    def set_similar_items(
        self, item_id: int, items: list[dict[str, Any]], ttl_sec: int
    ) -> bool:
        if self._in_cooldown():
            return False
        try:
            self._client.setex(f"rec:sim:{item_id}", ttl_sec, json.dumps(items))
            return True
        except redis.RedisError:
            self._trip_circuit()
            return False


class PostgresStore:
    """PostgreSQL metadata & recommendation log store with graceful fallback."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS items (
        itemid BIGINT PRIMARY KEY,
        categoryid BIGINT,
        available BOOLEAN,
        popularity_score DOUBLE PRECISION,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS categories (
        categoryid BIGINT PRIMARY KEY,
        parentid BIGINT,
        depth INT
    );
    CREATE TABLE IF NOT EXISTS user_profiles (
        visitorid BIGINT PRIMARY KEY,
        interaction_count INT,
        top_categoryid BIGINT,
        last_event_ts BIGINT
    );
    CREATE TABLE IF NOT EXISTS recommendation_logs (
        request_id UUID PRIMARY KEY,
        visitorid BIGINT NOT NULL,
        model_version VARCHAR(128) NOT NULL,
        strategy VARCHAR(64) NOT NULL,
        recommended_items JSONB NOT NULL,
        latency_ms DOUBLE PRECISION NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS feedback_events (
        id BIGSERIAL PRIMARY KEY,
        visitorid BIGINT NOT NULL,
        itemid BIGINT NOT NULL,
        event_type VARCHAR(32) NOT NULL,
        event_ts BIGINT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """

    def __init__(self, dsn: str, cooldown_sec: float = 30.0) -> None:
        self.dsn = dsn
        self.cooldown_sec = cooldown_sec
        self._unhealthy_until: float = 0.0

    def _in_cooldown(self) -> bool:
        return time.monotonic() < self._unhealthy_until

    def _trip_circuit(self) -> None:
        self._unhealthy_until = time.monotonic() + self.cooldown_sec

    def _connect(self):
        return psycopg2.connect(self.dsn, connect_timeout=1)

    def ping(self) -> bool:
        if self._in_cooldown():
            return False
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1;")
                return True
        except psycopg2.Error:
            self._trip_circuit()
            return False

    def ensure_schema(self) -> bool:
        if self._in_cooldown():
            return False
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(self.SCHEMA_SQL)
                conn.commit()
            return True
        except psycopg2.Error:
            self._trip_circuit()
            return False

    def log_recommendation(
        self,
        visitor_id: int,
        model_version: str,
        strategy: str,
        items: list[dict[str, Any]],
        latency_ms: float,
    ) -> bool:
        if self._in_cooldown():
            return False
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO recommendation_logs (
                        request_id, visitorid, model_version, strategy,
                        recommended_items, latency_ms
                    )
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        str(uuid.uuid4()),
                        visitor_id,
                        model_version,
                        strategy,
                        json.dumps(items),
                        latency_ms,
                    ),
                )
                conn.commit()
            return True
        except psycopg2.Error:
            self._trip_circuit()
            return False

    def log_feedback_event(
        self,
        visitor_id: int,
        item_id: int,
        event_type: str,
        event_ts: int,
    ) -> bool:
        if self._in_cooldown():
            return False
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO feedback_events (visitorid, itemid, event_type, event_ts)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (visitor_id, item_id, event_type, event_ts),
                )
                conn.commit()
            return True
        except psycopg2.Error:
            self._trip_circuit()
            return False
