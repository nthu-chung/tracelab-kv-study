"""End-to-end synthetic pipeline tests (runnable in CI without the 100 MB raw TraceLab corpus)."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tracelab_kv.eda import run_eda
from tracelab_kv.ingest import build_duckdb
from tracelab_kv.simulator import (
    NoCachePolicy,
    OracleBeladyPolicy,
    RadixLRUPolicy,
    SimConfig,
    annotate_oracle_next_uses,
    fit_stat_tool_aware_from_train,
    load_rounds_from_duckdb,
    simulate,
)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _write_synthetic_tracelab_jsonl_gz(path: Path, n_sessions: int = 10) -> None:
    """Create a realistic synthetic TraceLab v0.0.2 JSONL.GZ matching both Claude and Codex schemas."""
    t_base = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    records = []

    for s_idx in range(n_sessions):
        provider = "claude" if s_idx % 2 == 0 else "codex"
        sid = f"{provider}:sess-{s_idx:03d}"
        t_cur = t_base + timedelta(seconds=s_idx * 5)
        ctx = 1024

        for r_idx in range(4):
            arr_t = t_cur
            fin_t = arr_t + timedelta(seconds=1.0)
            is_human_next = r_idx == 2
            tool_name = "Read" if r_idx == 0 else ("Bash" if r_idx == 1 else None)
            wall_ms = 50 if tool_name == "Read" else (4000 if tool_name == "Bash" else None)

            timing_events = [
                {
                    "event_type": "user_message" if r_idx in (0, 3) else "tool_result",
                    "timestamp": _iso(arr_t),
                    "source": "user.message" if r_idx in (0, 3) else "user.content.tool_result",
                    "content_chars": 100,
                },
                {
                    "event_type": "tool_call" if tool_name else "text",
                    "timestamp": _iso(fin_t),
                    "source": "assistant.content.tool_use" if tool_name else "assistant.content.text",
                    "content_chars": 80,
                },
            ]

            tools = []
            if tool_name is not None:
                res_t = fin_t + timedelta(milliseconds=wall_ms)
                tool_obj = {
                    "tool_index": 0,
                    "tool_name": tool_name,
                    "tool_call_id": f"call_{s_idx}_{r_idx}",
                    "emitted_at": _iso(fin_t),
                    "result_at": _iso(res_t),
                    "input_chars": 64,
                    "result_chars": 256,
                    "tool_wall_latency_ms": wall_ms,
                    "tool_internal_latency_ms": wall_ms if provider == "codex" else None,
                    "is_error": False,
                    "executables": ["pytest"] if tool_name == "Bash" else None,
                    "executable_parse_status": "success" if tool_name == "Bash" else None,
                    "executable_parse_reason": None,
                    "command_skeleton": "pytest" if tool_name == "Bash" else None,
                }
                tools.append(tool_obj)
                next_gap_s = wall_ms / 1000.0
            else:
                next_gap_s = 120.0 if is_human_next else 10.0

            prefix_tok = 0 if r_idx == 0 else ctx
            append_tok = 1024 if r_idx == 0 else 256
            in_tok = prefix_tok + append_tok
            out_tok = 64

            rec = {
                "provider": provider,
                "session_id": sid,
                "round_index": r_idx,
                "round_id": f"r_{s_idx}_{r_idx}",
                "model": "claude-opus-4-8" if provider == "claude" else "gpt-5-codex",
                "input_tokens_total": in_tok,
                "prefix_tokens": prefix_tok,
                "newly_append_tokens": append_tok,
                "claude_uncached_input_tokens": 0 if provider == "claude" else None,
                "claude_cache_creation_input_tokens": append_tok if provider == "claude" else None,
                "claude_cache_read_input_tokens": prefix_tok if provider == "claude" else None,
                "output_tokens": out_tok,
                "reasoning_output_tokens": 16 if provider == "codex" else None,
                "timing_events": timing_events,
                "tools": tools,
                "current_input_event_count": 1,
                "current_user_message_count": 1 if r_idx in (0, 3) else 0,
                "current_tool_result_count": 0 if r_idx in (0, 3) else 1,
                "current_user_message_chars": 100 if r_idx in (0, 3) else 0,
                "current_tool_result_chars": 0 if r_idx in (0, 3) else 256,
                "current_input_chars": 100 if r_idx in (0, 3) else 256,
                "first_input_event_type": "user_message" if r_idx in (0, 3) else "tool_result",
                "user": f"user_{s_idx % 3}",
                "store": f".{provider}",
                "trace_key": f"{provider}:{sid}:r_{r_idx}",
            }
            if provider == "claude":
                rec["project"] = "project_test"
            else:
                rec["turn_id"] = f"turn_{r_idx}"

            records.append(rec)
            ctx = in_tok + out_tok
            t_cur = fin_t + timedelta(seconds=next_gap_s)

    with gzip.open(path, "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def test_end_to_end_ingest_eda_and_simulation_pipeline(tmp_path: Path):
    """Verify full DuckDB ingest -> 70/30 split -> EDA -> Train calibration -> Test simulation."""
    raw_gz = tmp_path / "synthetic_trace.jsonl.gz"
    db_path = tmp_path / "synthetic.duckdb"
    reports_dir = tmp_path / "reports"

    _write_synthetic_tracelab_jsonl_gz(raw_gz, n_sessions=10)

    # 1. Ingest into DuckDB with locked 70/30 chronological split
    built = build_duckdb(raw_gz, db_path, train_fraction=0.70, force_rebuild=True)
    assert built.exists()

    # 2. Run EDA report & figure generation (using low sample thresholds for 10-session fixture)
    summary = run_eda(
        db_path,
        reports_dir,
        min_tool_count=1,
        min_exec_count=1,
        min_trigger_count=1,
        min_ccdf_samples=1,
    )
    assert (reports_dir / "eda_report.md").exists()
    assert (reports_dir / "eda_summary.json").exists()
    assert (reports_dir / "figures" / "fig1_tool_latency_tails.png").exists()
    assert (reports_dir / "figures" / "fig2_idle_gaps_and_prefix.png").exists()
    assert (reports_dir / "figures" / "fig3_test_concurrency_workingset.png").exists()
    assert len(summary["split_overview"]) == 2

    # 3. Verify 70/30 session split counts and zero leakage
    train_rounds = load_rounds_from_duckdb(str(db_path), split="train")
    test_rounds = load_rounds_from_duckdb(str(db_path), split="test")
    train_sessions = {r.session_id for r in train_rounds}
    test_sessions = {r.session_id for r in test_rounds}
    assert len(train_sessions) == 7
    assert len(test_sessions) == 3
    assert train_sessions.isdisjoint(test_sessions)
    assert max(r.arrival_s for r in train_rounds if r.round_index == 0) <= min(
        r.arrival_s for r in test_rounds if r.round_index == 0
    )

    # 4. Calibrate StatToolAware strictly on Train and simulate all policies on Test
    stat_policy = fit_stat_tool_aware_from_train(str(db_path), quantile=0.50, min_samples=1)
    assert stat_policy.human_gap_s > stat_policy.default_tool_gap_s

    cfg = SimConfig(capacity_tokens=2048, block_size=16, concurrency_scale=1.0)
    nc = simulate(test_rounds, cfg, NoCachePolicy())
    lru = simulate(test_rounds, cfg, RadixLRUPolicy())
    ora = simulate(annotate_oracle_next_uses(test_rounds), cfg, OracleBeladyPolicy(), already_scaled=True)
    st = simulate(test_rounds, cfg, stat_policy)

    assert nc.total_hit_tokens == 0
    assert lru.total_hit_tokens > 0
    assert ora.total_hit_tokens >= lru.total_hit_tokens
    assert st.total_input_tokens == lru.total_input_tokens == nc.total_input_tokens
