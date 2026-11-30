"""Tests verifying strict 70/30 chronological session splitting and zero data leakage."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

DB_PATH = Path("data/processed/tracelab.duckdb")


@pytest.mark.skipif(not DB_PATH.exists(), reason="Local DuckDB trace not built yet")
def test_chronological_split_zero_leakage():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        # 1. Train and Test session_ids must be completely disjoint
        overlap = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT session_id FROM sessions_split WHERE split = 'train'
                INTERSECT
                SELECT session_id FROM sessions_split WHERE split = 'test'
            )
            """
        ).fetchone()[0]
        assert overlap == 0

        # 2. Strict chronological boundary: max(train.session_start_ts) <= min(test.session_start_ts)
        max_train, min_test = con.execute(
            """
            SELECT
                (SELECT MAX(session_start_ts) FROM sessions_split WHERE split = 'train'),
                (SELECT MIN(session_start_ts) FROM sessions_split WHERE split = 'test')
            """
        ).fetchone()
        assert max_train <= min_test

        # 3. Exact 70% / 30% session split ratio
        n_train, n_test = con.execute(
            """
            SELECT
                SUM(CASE WHEN split = 'train' THEN 1 ELSE 0 END),
                SUM(CASE WHEN split = 'test' THEN 1 ELSE 0 END)
            FROM sessions_split
            """
        ).fetchone()
        total = n_train + n_test
        assert abs(n_train / total - 0.70) < 0.001
        assert total == 8058

        # 4. Exact token accounting invariant across all 665,453 rounds
        mismatch = con.execute(
            "SELECT COUNT(*) FROM raw_rounds WHERE prefix_tokens + newly_append_tokens != input_tokens_total"
        ).fetchone()[0]
        assert mismatch == 0
    finally:
        con.close()
