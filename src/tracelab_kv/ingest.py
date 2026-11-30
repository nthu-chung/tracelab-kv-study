"""DuckDB ingestion and chronological 70/30 split pipeline for UW SyFI TraceLab v0.0.2."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import duckdb

EXPECTED_V002_SHA256 = "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65"

DEFAULT_RAW_PATH = Path("data/raw/syfi_coding_trace.jsonl.gz")
DEFAULT_DB_PATH = Path("data/processed/tracelab.duckdb")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_duckdb(
    raw_jsonl_gz: Path = DEFAULT_RAW_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    train_fraction: float = 0.70,
    force_rebuild: bool = False,
) -> Path:
    """Ingest TraceLab JSONL.GZ into a query-ready DuckDB database with locked 70/30 split."""
    if not raw_jsonl_gz.exists():
        raise FileNotFoundError(f"Raw TraceLab dataset not found: {raw_jsonl_gz}")
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if db_path.exists() and not force_rebuild:
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
            if {"raw_rounds", "sessions_split", "rounds_clean", "tool_calls"}.issubset(tables):
                return db_path
        finally:
            con.close()

    if db_path.exists():
        db_path.unlink()

    t0 = time.time()
    con = duckdb.connect(str(db_path))
    try:
        # sample_size=-1 scans all records so provider-specific columns (e.g., Codex turn_id,
        # Claude project, extended tool fields) are inferred completely with zero dropped fields.
        raw_str = str(raw_jsonl_gz).replace("'", "''")
        con.execute(
            f"""
            CREATE TABLE raw_rounds AS
            SELECT *
            FROM read_json_auto(
                '{raw_str}',
                format='newline_delimited',
                sample_size=-1,
                maximum_object_size=67108864
            )
            """
        )

        # Extract per-round timestamps cleanly from timing_events[]
        # - arrival_ts: when all input events (user_message / tool_result) for this round are ready
        #               (fallback to min timestamp in timing_events if no input event recorded)
        # - finish_ts:  when the LLM finished emitting outputs (reasoning / text / tool_call / usage_report)
        #               (clamped >= arrival_ts to guard against minor sub-ms clock skew)
        con.execute(
            """
            CREATE TEMP TABLE round_ts_base AS
            WITH raw_ts AS (
                SELECT
                    provider,
                    session_id,
                    round_index,
                    round_id,
                    model,
                    "user" AS user_id,
                    input_tokens_total,
                    prefix_tokens,
                    newly_append_tokens,
                    output_tokens,
                    reasoning_output_tokens,
                    claude_uncached_input_tokens,
                    claude_cache_creation_input_tokens,
                    claude_cache_read_input_tokens,
                    first_input_event_type,
                    current_input_event_count,
                    current_user_message_count,
                    current_tool_result_count,
                    current_input_chars,
                    len(tools) AS n_tools,
                    tools,
                    list_min(
                        list_transform(timing_events, lambda x: try_cast(x.timestamp AS TIMESTAMPTZ))
                    ) AS min_te_ts,
                    list_max(
                        list_transform(timing_events, lambda x: try_cast(x.timestamp AS TIMESTAMPTZ))
                    ) AS max_te_ts,
                    list_max(
                        list_transform(
                            list_filter(timing_events, lambda x: x.event_type IN ('user_message', 'tool_result')),
                            lambda x: try_cast(x.timestamp AS TIMESTAMPTZ)
                        )
                    ) AS input_ready_ts,
                    list_max(
                        list_transform(
                            list_filter(timing_events, lambda x: x.event_type IN ('reasoning', 'text', 'tool_call', 'usage_report')),
                            lambda x: try_cast(x.timestamp AS TIMESTAMPTZ)
                        )
                    ) AS output_done_ts
                FROM raw_rounds
            )
            SELECT
                *,
                COALESCE(input_ready_ts, min_te_ts) AS arrival_ts,
                GREATEST(
                    COALESCE(output_done_ts, max_te_ts),
                    COALESCE(input_ready_ts, min_te_ts)
                ) AS finish_ts
            FROM raw_ts
            """
        )

        # Deterministic chronological session split: first 70% sessions -> train, last 30% -> test.
        con.execute(
            f"""
            CREATE TABLE sessions_split AS
            WITH sess_agg AS (
                SELECT
                    session_id,
                    ANY_VALUE(provider) AS provider,
                    ANY_VALUE(user_id) AS user_id,
                    MIN(arrival_ts) AS session_start_ts,
                    MAX(finish_ts) AS session_end_ts,
                    COUNT(*) AS n_rounds,
                    SUM(n_tools) AS n_tool_calls,
                    MAX(input_tokens_total) AS peak_input_tokens,
                    SUM(input_tokens_total) AS total_input_tokens,
                    SUM(prefix_tokens) AS total_prefix_tokens,
                    SUM(output_tokens) AS total_output_tokens
                FROM round_ts_base
                GROUP BY session_id
            ),
            ranked AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (ORDER BY session_start_ts ASC, session_id ASC) AS session_rank,
                    COUNT(*) OVER () AS total_sessions
                FROM sess_agg
            )
            SELECT
                *,
                CASE
                    WHEN session_rank <= CAST(FLOOR(total_sessions * {train_fraction}) AS BIGINT)
                    THEN 'train'
                    ELSE 'test'
                END AS split
            FROM ranked
            """
        )

        # Build clean round-level table with inter-round gaps, tool metadata, and logical prefix continuity
        con.execute(
            """
            CREATE TABLE rounds_clean AS
            WITH tool_summary AS (
                SELECT
                    session_id,
                    round_index,
                    CASE WHEN len(tools) > 0 THEN tools[1].tool_name ELSE NULL END AS first_tool_name,
                    CASE
                        WHEN len(tools) > 0 AND tools[1].executables IS NOT NULL AND len(tools[1].executables) > 0
                        THEN tools[1].executables[1]
                        ELSE NULL
                    END AS first_executable,
                    -- Tool with longest observed wall latency in this round (for EDA inspection only)
                    list_max(list_transform(tools, lambda t: t.tool_wall_latency_ms)) AS max_tool_wall_ms,
                    list_max(list_transform(tools, lambda t: t.tool_internal_latency_ms)) AS max_tool_internal_ms,
                    -- Strictly causal pre-execution signature known at finish_ts(r)
                    list_transform(tools, lambda t: t.tool_name) AS emitted_tool_names,
                    list_transform(
                        tools,
                        lambda t: CASE
                            WHEN t.executables IS NOT NULL AND len(t.executables) > 0
                            THEN t.executables[1]
                            ELSE NULL
                        END
                    ) AS emitted_executables
                FROM round_ts_base
            ),
            joined AS (
                SELECT
                    r.provider,
                    s.split,
                    r.session_id,
                    r.round_index,
                    r.round_id,
                    r.model,
                    r.user_id,
                    r.arrival_ts,
                    r.finish_ts,
                    EPOCH(r.arrival_ts) AS arrival_epoch_s,
                    EPOCH(r.finish_ts) AS finish_epoch_s,
                    GREATEST(0.0, (EPOCH(r.finish_ts) - EPOCH(r.arrival_ts)) * 1000.0) AS llm_turn_duration_ms,
                    r.input_tokens_total,
                    r.prefix_tokens,
                    r.newly_append_tokens,
                    r.output_tokens,
                    r.reasoning_output_tokens,
                    r.first_input_event_type,
                    r.current_user_message_count,
                    r.current_tool_result_count,
                    r.n_tools,
                    ts.first_tool_name,
                    ts.first_executable,
                    ts.max_tool_wall_ms,
                    ts.max_tool_internal_ms,
                    ts.emitted_tool_names,
                    ts.emitted_executables,
                    LAG(r.input_tokens_total) OVER (PARTITION BY r.session_id ORDER BY r.round_index) AS prev_input_tokens,
                    LAG(r.output_tokens) OVER (PARTITION BY r.session_id ORDER BY r.round_index) AS prev_output_tokens,
                    LEAD(r.arrival_ts) OVER (PARTITION BY r.session_id ORDER BY r.round_index) AS next_arrival_ts,
                    LEAD(r.first_input_event_type) OVER (PARTITION BY r.session_id ORDER BY r.round_index) AS next_first_input_type,
                    LEAD(r.current_user_message_count) OVER (PARTITION BY r.session_id ORDER BY r.round_index) AS next_user_msg_count
                FROM round_ts_base r
                JOIN sessions_split s USING (session_id)
                JOIN tool_summary ts USING (session_id, round_index)
            )
            SELECT
                *,
                CASE
                    WHEN next_arrival_ts IS NULL THEN NULL
                    ELSE GREATEST(0.0, (EPOCH(next_arrival_ts) - EPOCH(finish_ts)) * 1000.0)
                END AS next_idle_gap_ms,
                CASE
                    WHEN next_arrival_ts IS NULL THEN 'session_end'
                    WHEN n_tools > 0 AND (next_first_input_type = 'tool_result' OR COALESCE(next_user_msg_count, 0) = 0)
                        THEN 'tool_gap'
                    ELSE 'human_gap'
                END AS next_gap_type,
                CASE
                    WHEN prev_input_tokens IS NULL THEN FALSE
                    WHEN input_tokens_total < prev_input_tokens THEN TRUE
                    ELSE FALSE
                END AS ctx_shrank,
                -- Logical intra-session reusable prefix tokens on a self-hosted Radix KV server
                -- (no artificial upstream 5-min API TTL expiration):
                --   * round 0: 0 (cold session start; isolates intra-session KV retention)
                --   * growing context with upstream prefix_tokens == 0 (API TTL expiry):
                --     retains full previous context min(prev_in + prev_out, input_tokens_total)
                --   * normal continuation with prefix_tokens > 0:
                --     min(prefix_tokens, prev_in + prev_out, input_tokens_total)
                CASE
                    WHEN prev_input_tokens IS NULL THEN 0
                    WHEN prefix_tokens = 0 AND input_tokens_total >= prev_input_tokens THEN
                        LEAST(prev_input_tokens + COALESCE(prev_output_tokens, 0), input_tokens_total)
                    WHEN prefix_tokens = 0 AND input_tokens_total < prev_input_tokens THEN 0
                    ELSE
                        LEAST(prefix_tokens, prev_input_tokens + COALESCE(prev_output_tokens, 0), input_tokens_total)
                END AS logical_reusable_prefix_tokens
            FROM joined
            ORDER BY arrival_epoch_s ASC, session_id ASC, round_index ASC
            """
        )

        # Exploded tool-calls table for fast DuckDB SQL latency analytics
        con.execute(
            """
            CREATE TABLE tool_calls AS
            SELECT
                r.provider,
                s.split,
                r.session_id,
                r.round_index,
                r.model,
                r.user_id,
                t.tool_index,
                t.tool_name,
                t.tool_call_id,
                try_cast(t.emitted_at AS TIMESTAMPTZ) AS emitted_at,
                try_cast(t.result_at AS TIMESTAMPTZ) AS result_at,
                t.input_chars,
                t.result_chars,
                t.tool_wall_latency_ms,
                t.tool_internal_latency_ms,
                t.is_error,
                t.executables,
                CASE
                    WHEN t.executables IS NOT NULL AND len(t.executables) > 0
                    THEN t.executables[1]
                    ELSE NULL
                END AS primary_executable,
                t.executable_parse_status,
                t.command_skeleton
            FROM round_ts_base r
            JOIN sessions_split s USING (session_id),
            UNNEST(r.tools) AS u(t)
            """
        )

        elapsed = time.time() - t0
        print(f"[ingest] Built {db_path} in {elapsed:.2f}s")
    finally:
        con.close()

    return db_path
