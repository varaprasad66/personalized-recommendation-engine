"""DuckDB-backed sparse user-item interaction matrix builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from src.data.ingest import _sql_path, get_duckdb_connection

MS_PER_DAY = 86_400_000.0


@dataclass
class InteractionMatrixBundle:
    """Sparse user-item CSR matrix and bidirectional ID mappings."""

    matrix: csr_matrix
    user_to_idx: dict[int, int]
    idx_to_user: np.ndarray
    item_to_idx: dict[int, int]
    idx_to_item: np.ndarray
    unavailable_item_indices: set[int]


def build_interaction_matrix(
    train_events_parquet: Path,
    event_weights: dict[str, float] | None = None,
    half_life_days: float = 14.0,
    cutoff_ts_ms: int | None = None,
    item_snapshot_parquet: Path | None = None,
    exclude_unavailable: bool = True,
    memory_limit: str = "8GB",
    threads: int = 4,
) -> InteractionMatrixBundle:
    """Aggregate weighted time-decayed interactions in DuckDB into a sparse CSR matrix."""
    if not train_events_parquet.exists():
        raise FileNotFoundError(f"Training events file not found: {train_events_parquet}")

    weights = event_weights or {"view": 1.0, "addtocart": 4.0, "transaction": 8.0}
    conn = get_duckdb_connection(memory_limit=memory_limit, threads=threads)
    try:
        if cutoff_ts_ms is None:
            max_ts = conn.execute(
                f"SELECT MAX(timestamp) FROM read_parquet('{_sql_path(train_events_parquet)}')"
            ).fetchone()[0]
            effective_cutoff = int(max_ts) if max_ts is not None else 0
        else:
            effective_cutoff = int(cutoff_ts_ms)

        when_clauses = " ".join(f"WHEN '{ev}' THEN {float(w)}" for ev, w in weights.items())
        weight_expr = f"CASE event {when_clauses} ELSE 0.0 END"
        half_life_ms = float(half_life_days) * MS_PER_DAY
        decay_expr = (
            f"EXP(-LN(2.0) * GREATEST({effective_cutoff} - timestamp, 0) / {half_life_ms})"
        )

        rows = conn.execute(
            f"""
            SELECT
                visitorid,
                itemid,
                SUM(({weight_expr}) * ({decay_expr})) AS weight
            FROM read_parquet('{_sql_path(train_events_parquet)}')
            GROUP BY visitorid, itemid
            HAVING weight > 0
            ORDER BY visitorid ASC, itemid ASC
            """
        ).fetchall()

        unavailable_ids: set[int] = set()
        if item_snapshot_parquet is not None and exclude_unavailable:
            if not item_snapshot_parquet.exists():
                raise FileNotFoundError(f"Item snapshot file not found: {item_snapshot_parquet}")
            unavail_rows = conn.execute(
                f"""
                SELECT itemid
                FROM read_parquet('{_sql_path(item_snapshot_parquet)}')
                WHERE available IS FALSE
                """
            ).fetchall()
            unavailable_ids = {int(r[0]) for r in unavail_rows}
    finally:
        conn.close()

    if not rows:
        empty_csr = csr_matrix((0, 0), dtype=np.float32)
        return InteractionMatrixBundle(
            matrix=empty_csr,
            user_to_idx={},
            idx_to_user=np.array([], dtype=np.int64),
            item_to_idx={},
            idx_to_item=np.array([], dtype=np.int64),
            unavailable_item_indices=set(),
        )

    visitors = sorted({int(r[0]) for r in rows})
    items = sorted({int(r[1]) for r in rows})
    user_to_idx = {vid: idx for idx, vid in enumerate(visitors)}
    item_to_idx = {iid: idx for idx, iid in enumerate(items)}

    row_idx = np.fromiter((user_to_idx[int(r[0])] for r in rows), dtype=np.int32, count=len(rows))
    col_idx = np.fromiter((item_to_idx[int(r[1])] for r in rows), dtype=np.int32, count=len(rows))
    data = np.fromiter((float(r[2]) for r in rows), dtype=np.float32, count=len(rows))

    matrix = csr_matrix(
        (data, (row_idx, col_idx)),
        shape=(len(visitors), len(items)),
        dtype=np.float32,
    )
    unavailable_indices = {
        item_to_idx[iid] for iid in unavailable_ids if iid in item_to_idx
    }

    return InteractionMatrixBundle(
        matrix=matrix,
        user_to_idx=user_to_idx,
        idx_to_user=np.asarray(visitors, dtype=np.int64),
        item_to_idx=item_to_idx,
        idx_to_item=np.asarray(items, dtype=np.int64),
        unavailable_item_indices=unavailable_indices,
    )
