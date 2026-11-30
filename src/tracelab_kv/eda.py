"""DuckDB SQL statistical health-check & EDA report generator for TraceLab v0.0.2."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

# Avoid Matplotlib cache warnings in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-tracelab-kv")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_eda(
    db_path: Path,
    reports_dir: Path = Path("reports"),
    min_tool_count: int = 500,
    min_exec_count: int = 300,
    min_trigger_count: int = 1000,
    min_ccdf_samples: int = 100,
) -> dict[str, Any]:
    """Run DuckDB SQL health checks on TraceLab v0.0.2 and write JSON, Markdown, and figures."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        # 1. Corpus & 70/30 Chronological Split Overview
        split_df = con.execute(
            """
            SELECT
                split,
                COUNT(*) AS n_sessions,
                SUM(n_rounds) AS n_rounds,
                SUM(n_tool_calls) AS n_tool_calls,
                MIN(session_start_ts) AS start_ts,
                MAX(session_start_ts) AS end_ts,
                ROUND(AVG(n_rounds), 2) AS avg_rounds_per_sess,
                QUANTILE_CONT(n_rounds, 0.50) AS p50_rounds,
                QUANTILE_CONT(n_rounds, 0.90) AS p90_rounds,
                ROUND(AVG(peak_input_tokens), 1) AS avg_peak_ctx,
                QUANTILE_CONT(peak_input_tokens, 0.50) AS p50_peak_ctx,
                QUANTILE_CONT(peak_input_tokens, 0.90) AS p90_peak_ctx,
                QUANTILE_CONT(peak_input_tokens, 0.99) AS p99_peak_ctx
            FROM sessions_split
            GROUP BY split
            ORDER BY split DESC
            """
        ).fetchdf()

        # 2. Prefix Reuse & Token Accounting (Full Corpus + By Provider + By Split)
        prefix_df = con.execute(
            """
            SELECT
                split,
                provider,
                COUNT(*) AS n_rounds,
                SUM(input_tokens_total) AS total_input_tokens,
                SUM(prefix_tokens) AS total_upstream_prefix_tokens,
                SUM(logical_reusable_prefix_tokens) AS total_logical_prefix_tokens,
                SUM(newly_append_tokens) AS total_append_tokens,
                SUM(output_tokens) AS total_output_tokens,
                ROUND(SUM(prefix_tokens) * 100.0 / NULLIF(SUM(input_tokens_total), 0), 2) AS upstream_prefix_hit_pct,
                ROUND(SUM(logical_reusable_prefix_tokens) * 100.0 / NULLIF(SUM(input_tokens_total), 0), 2) AS logical_intra_session_reuse_pct,
                ROUND(AVG(input_tokens_total), 1) AS avg_input_tok,
                QUANTILE_CONT(input_tokens_total, 0.50) AS p50_input_tok,
                QUANTILE_CONT(input_tokens_total, 0.90) AS p90_input_tok,
                QUANTILE_CONT(input_tokens_total, 0.99) AS p99_input_tok,
                QUANTILE_CONT(newly_append_tokens, 0.50) AS p50_append_tok,
                QUANTILE_CONT(newly_append_tokens, 0.90) AS p90_append_tok,
                QUANTILE_CONT(output_tokens, 0.50) AS p50_output_tok,
                QUANTILE_CONT(output_tokens, 0.90) AS p90_output_tok,
                ROUND(AVG(CASE WHEN ctx_shrank THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS ctx_shrink_pct
            FROM rounds_clean
            GROUP BY split, provider
            ORDER BY split DESC, provider
            """
        ).fetchdf()

        # 3. Overall Tool Call Wall Latency (Train 70% vs Test 30% + Overall)
        tool_overall_df = con.execute(
            """
            SELECT
                split,
                COUNT(*) AS n_calls,
                COUNT(tool_wall_latency_ms) AS n_valid_wall,
                ROUND(AVG(tool_wall_latency_ms), 1) AS mean_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.50), 1) AS p50_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.75), 1) AS p75_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.90), 1) AS p90_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.95), 1) AS p95_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.99), 1) AS p99_ms,
                ROUND(MAX(tool_wall_latency_ms), 1) AS max_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.99) / NULLIF(QUANTILE_CONT(tool_wall_latency_ms, 0.50), 0), 1) AS p99_over_p50
            FROM tool_calls
            WHERE tool_wall_latency_ms IS NOT NULL AND tool_wall_latency_ms >= 0
            GROUP BY split
            ORDER BY split DESC
            """
        ).fetchdf()

        # 4. Per-Tool Latency Breakdown (Strictly computed on TRAIN 70% to show zero-leakage calibration!)
        tool_by_name_df = con.execute(
            f"""
            SELECT
                tool_name,
                COUNT(*) AS n_calls,
                ROUND(AVG(tool_wall_latency_ms), 1) AS mean_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.50), 1) AS p50_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.90), 1) AS p90_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.95), 1) AS p95_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.99), 1) AS p99_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.99) / NULLIF(GREATEST(QUANTILE_CONT(tool_wall_latency_ms, 0.50), 1.0), 0), 1) AS tail_ratio_p99_p50
            FROM tool_calls
            WHERE split = 'train' AND tool_wall_latency_ms IS NOT NULL AND tool_wall_latency_ms >= 0
            GROUP BY tool_name
            HAVING COUNT(*) >= {int(min_tool_count)}
            ORDER BY n_calls DESC
            LIMIT 20
            """
        ).fetchdf()

        # 5. Bash / Shell Primary Executable Latency Breakdown (Strictly on TRAIN 70%!)
        exec_latency_df = con.execute(
            f"""
            SELECT
                primary_executable,
                COUNT(*) AS n_calls,
                ROUND(AVG(tool_wall_latency_ms), 1) AS mean_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.50), 1) AS p50_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.90), 1) AS p90_ms,
                ROUND(QUANTILE_CONT(tool_wall_latency_ms, 0.99), 1) AS p99_ms
            FROM tool_calls
            WHERE split = 'train'
              AND primary_executable IS NOT NULL
              AND tool_wall_latency_ms IS NOT NULL
              AND tool_wall_latency_ms >= 0
            GROUP BY primary_executable
            HAVING COUNT(*) >= {int(min_exec_count)}
            ORDER BY p90_ms DESC
            LIMIT 25
            """
        ).fetchdf()

        # 6. Server-Side Inter-Round KV Idle Gap by Pause Cause (tool_gap vs human_gap)
        idle_gap_df = con.execute(
            """
            SELECT
                split,
                next_gap_type,
                COUNT(*) AS n_transitions,
                ROUND(AVG(next_idle_gap_ms) / 1000.0, 2) AS mean_s,
                ROUND(QUANTILE_CONT(next_idle_gap_ms, 0.50) / 1000.0, 3) AS p50_s,
                ROUND(QUANTILE_CONT(next_idle_gap_ms, 0.75) / 1000.0, 3) AS p75_s,
                ROUND(QUANTILE_CONT(next_idle_gap_ms, 0.90) / 1000.0, 3) AS p90_s,
                ROUND(QUANTILE_CONT(next_idle_gap_ms, 0.95) / 1000.0, 3) AS p95_s,
                ROUND(QUANTILE_CONT(next_idle_gap_ms, 0.99) / 1000.0, 3) AS p99_s,
                ROUND(AVG(CASE WHEN next_idle_gap_ms > 30000 THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS pct_gt_30s,
                ROUND(AVG(CASE WHEN next_idle_gap_ms > 300000 THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS pct_gt_5m
            FROM rounds_clean
            WHERE next_gap_type != 'session_end'
            GROUP BY split, next_gap_type
            ORDER BY split DESC, next_gap_type
            """
        ).fetchdf()

        # 7. Inter-Round KV Idle Gap by Emitted First Tool (Train 70% only!)
        gap_by_tool_df = con.execute(
            f"""
            SELECT
                COALESCE(first_tool_name, '<no_tool_human_turn>') AS trigger_type,
                COUNT(*) AS n_transitions,
                ROUND(QUANTILE_CONT(next_idle_gap_ms, 0.50) / 1000.0, 3) AS p50_gap_s,
                ROUND(QUANTILE_CONT(next_idle_gap_ms, 0.90) / 1000.0, 3) AS p90_gap_s,
                ROUND(QUANTILE_CONT(next_idle_gap_ms, 0.99) / 1000.0, 3) AS p99_gap_s,
                ROUND(AVG(CASE WHEN next_gap_type = 'session_end' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS session_end_pct
            FROM rounds_clean
            WHERE split = 'train'
            GROUP BY 1
            HAVING COUNT(*) >= {int(min_trigger_count)}
            ORDER BY n_transitions DESC
            LIMIT 18
            """
        ).fetchdf()

        # 8. Test-Split Working Set & Concurrency Profile (5-min active windows)
        concurrency_df = con.execute(
            """
            WITH buckets AS (
                SELECT
                    time_bucket(INTERVAL '5 minutes', arrival_ts) AS win_5m,
                    COUNT(DISTINCT session_id) AS active_sessions,
                    COUNT(*) AS n_rounds,
                    SUM(max_sess_ctx) AS working_set_tokens
                FROM (
                    SELECT
                        arrival_ts,
                        session_id,
                        MAX(input_tokens_total) OVER (
                            PARTITION BY time_bucket(INTERVAL '5 minutes', arrival_ts), session_id
                        ) AS max_sess_ctx,
                        ROW_NUMBER() OVER (
                            PARTITION BY time_bucket(INTERVAL '5 minutes', arrival_ts), session_id
                            ORDER BY round_index DESC
                        ) AS rn
                    FROM rounds_clean
                    WHERE split = 'test'
                ) sub
                WHERE rn = 1
                GROUP BY 1
            )
            SELECT * FROM buckets ORDER BY win_5m
            """
        ).fetchdf()

        # Sample arrays for plotting smooth CCDFs (Train tool_wall_latency_ms & idle gaps)
        wall_samples = con.execute(
            """
            SELECT tool_name, tool_wall_latency_ms
            FROM tool_calls
            WHERE split = 'train'
              AND tool_wall_latency_ms IS NOT NULL
              AND tool_wall_latency_ms > 0
              AND tool_name IN ('Read', 'Edit', 'Grep', 'Bash', 'exec_command', 'shell_command', 'Agent')
            """
        ).fetchdf()

        gap_samples = con.execute(
            """
            SELECT next_gap_type, next_idle_gap_ms / 1000.0 AS gap_s
            FROM rounds_clean
            WHERE split = 'train'
              AND next_gap_type IN ('tool_gap', 'human_gap')
              AND next_idle_gap_ms > 0
            """
        ).fetchdf()
    finally:
        con.close()

    # --- Generate Figures ---
    _plot_tool_latency_tails(
        tool_by_name_df,
        exec_latency_df,
        wall_samples,
        fig_dir / "fig1_tool_latency_tails.png",
        min_ccdf_samples=min_ccdf_samples,
    )
    _plot_gap_and_prefix(gap_samples, gap_by_tool_df, prefix_df, fig_dir / "fig2_idle_gaps_and_prefix.png")
    _plot_concurrency_workingset(concurrency_df, fig_dir / "fig3_test_concurrency_workingset.png")

    # Compute concurrency summary stats
    ws = concurrency_df["working_set_tokens"].to_numpy(dtype=float)
    sess_c = concurrency_df["active_sessions"].to_numpy(dtype=float)
    concurrency_summary = {
        "n_active_5m_windows": int(len(concurrency_df)),
        "active_sessions_p50": float(np.percentile(sess_c, 50)),
        "active_sessions_p90": float(np.percentile(sess_c, 90)),
        "active_sessions_p99": float(np.percentile(sess_c, 99)),
        "active_sessions_max": int(np.max(sess_c)),
        "working_set_tokens_p50": float(np.percentile(ws, 50)),
        "working_set_tokens_p90": float(np.percentile(ws, 90)),
        "working_set_tokens_p99": float(np.percentile(ws, 99)),
        "working_set_tokens_max": float(np.max(ws)),
    }

    summary = {
        "split_overview": split_df.astype(str).to_dict(orient="records"),
        "prefix_reuse": prefix_df.to_dict(orient="records"),
        "tool_overall": tool_overall_df.to_dict(orient="records"),
        "tool_by_name_train": tool_by_name_df.to_dict(orient="records"),
        "exec_latency_train_top_p90": exec_latency_df.to_dict(orient="records"),
        "idle_gap_by_cause": idle_gap_df.to_dict(orient="records"),
        "idle_gap_by_trigger_train": gap_by_tool_df.to_dict(orient="records"),
        "test_concurrency_5m": concurrency_summary,
    }

    (reports_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _write_markdown_report(
        reports_dir / "eda_report.md",
        split_df,
        prefix_df,
        tool_overall_df,
        tool_by_name_df,
        exec_latency_df,
        idle_gap_df,
        gap_by_tool_df,
        concurrency_summary,
    )
    return summary


def _plot_tool_latency_tails(
    tool_df: pd.DataFrame,
    exec_df: pd.DataFrame,
    wall_samples: pd.DataFrame,
    out_path: Path,
    min_ccdf_samples: int = 100,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), dpi=150)

    # Panel A: Top 12 tools P50 / P90 / P99 (log scale)
    ax = axes[0]
    top12 = tool_df.head(12).iloc[::-1]
    if not top12.empty:
        y = np.arange(len(top12))
        ax.hlines(y, np.maximum(top12["p50_ms"], 1), np.maximum(top12["p99_ms"], 1), color="#94a3b8", lw=2.2, zorder=1)
        ax.scatter(np.maximum(top12["p50_ms"], 1), y, color="#2563eb", s=45, label="P50", zorder=3)
        ax.scatter(np.maximum(top12["p90_ms"], 1), y, color="#f59e0b", s=45, label="P90", zorder=3)
        ax.scatter(np.maximum(top12["p99_ms"], 1), y, color="#dc2626", s=50, label="P99", zorder=3)
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{n} (n={int(c):,})" for n, c in zip(top12["tool_name"], top12["n_calls"])], fontsize=8.5)
        ax.legend(loc="lower right", frameon=True)
    ax.set_xlabel("Tool Wall Latency (ms, log scale)")
    ax.set_title("A. Top-12 Tool Wall Latencies (Train 70%)")
    ax.grid(True, which="both", axis="x", alpha=0.25)

    # Panel B: CCDF of Wall Latency for key tool types
    ax = axes[1]
    colors = {
        "Read": "#10b981",
        "Edit": "#06b6d4",
        "Grep": "#6366f1",
        "Bash": "#f59e0b",
        "shell_command": "#f97316",
        "exec_command": "#ef4444",
        "Agent": "#7c3aed",
    }
    plotted_ccdf = False
    for name, grp in wall_samples.groupby("tool_name"):
        vals = np.sort(grp["tool_wall_latency_ms"].to_numpy(dtype=float))
        if len(vals) < min_ccdf_samples:
            continue
        idx = np.linspace(0, len(vals) - 1, min(len(vals), 1500)).astype(int)
        x_s = vals[idx]
        ccdf = 1.0 - (idx / len(vals))
        ax.plot(x_s / 1000.0, ccdf, label=f"{name} (n={len(vals):,})", lw=1.8, color=colors.get(name))
        plotted_ccdf = True
    if plotted_ccdf:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-3, 1e3)
        ax.set_ylim(1e-4, 1.05)
        ax.legend(fontsize=8, loc="lower left")
    ax.set_xlabel("Tool Wall Latency (seconds, log scale)")
    ax.set_ylabel("P(Latency > x) [CCDF]")
    ax.set_title("B. Heavy-Tail CCDF Across Tool Types")
    ax.grid(True, which="both", alpha=0.25)

    # Panel C: Top 12 Slowest Shell Executables by P90
    ax = axes[2]
    top_exec = exec_df.head(12).iloc[::-1]
    if not top_exec.empty:
        y2 = np.arange(len(top_exec))
        ax.hlines(y2, np.maximum(top_exec["p50_ms"], 1) / 1000.0, np.maximum(top_exec["p99_ms"], 1) / 1000.0, color="#cbd5e1", lw=2.2)
        ax.scatter(np.maximum(top_exec["p50_ms"], 1) / 1000.0, y2, color="#2563eb", s=40, label="P50")
        ax.scatter(np.maximum(top_exec["p90_ms"], 1) / 1000.0, y2, color="#f59e0b", s=40, label="P90")
        ax.scatter(np.maximum(top_exec["p99_ms"], 1) / 1000.0, y2, color="#dc2626", s=45, label="P99")
        ax.set_xscale("log")
        ax.set_yticks(y2)
        ax.set_yticklabels([f"{e} (n={int(c):,})" for e, c in zip(top_exec["primary_executable"], top_exec["n_calls"])], fontsize=8.5)
        ax.legend(loc="lower right")
    ax.set_xlabel("Shell Command Latency (seconds, log scale)")
    ax.set_title("C. Slowest Shell Executables by P90 (Train 70%)")
    ax.grid(True, which="both", axis="x", alpha=0.25)

    fig.suptitle("TraceLab v0.0.2 Tool-Call Latency Audit (Strict 70% Chronological Train Split)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_gap_and_prefix(
    gap_samples: pd.DataFrame,
    gap_by_tool_df: pd.DataFrame,
    prefix_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # Panel A: Server-Side Inter-Round KV Idle Gap CCDF: tool_gap vs human_gap
    ax = axes[0]
    for gtype, col, lbl in [
        ("tool_gap", "#2563eb", "Tool-Call Pause (tool_gap)"),
        ("human_gap", "#dc2626", "Human-in-the-Loop Pause (human_gap)"),
    ]:
        vals = np.sort(gap_samples.loc[gap_samples["next_gap_type"] == gtype, "gap_s"].to_numpy(dtype=float))
        if len(vals) == 0:
            continue
        idx = np.linspace(0, len(vals) - 1, min(len(vals), 2000)).astype(int)
        ax.plot(vals[idx], 1.0 - idx / len(vals), lw=2.2, color=col, label=f"{lbl} (n={len(vals):,})")
    ax.axvline(300.0, color="#64748b", ls="--", lw=1.2, label="5-min API TTL (300 s)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1e5)
    ax.set_ylim(1e-4, 1.05)
    ax.set_xlabel("Server-Side Inter-Round KV Idle Gap (seconds, log scale)")
    ax.set_ylabel("P(Idle Gap > x) [CCDF]")
    ax.set_title("A. KV Idle Gap Separation: Tool Gaps vs. Human Gaps")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel B: Next Idle Gap P50 / P90 by Emitted Trigger Type (Train 70%)
    ax = axes[1]
    top_trig = gap_by_tool_df.head(12).iloc[::-1]
    if not top_trig.empty:
        y = np.arange(len(top_trig))
        ax.hlines(y, np.maximum(top_trig["p50_gap_s"], 0.01), np.maximum(top_trig["p90_gap_s"], 0.01), color="#94a3b8", lw=2.2)
        ax.scatter(np.maximum(top_trig["p50_gap_s"], 0.01), y, color="#2563eb", s=45, label="P50 Idle Gap")
        ax.scatter(np.maximum(top_trig["p90_gap_s"], 0.01), y, color="#f59e0b", s=45, label="P90 Idle Gap")
        ax.scatter(np.maximum(top_trig["p99_gap_s"], 0.01), y, color="#dc2626", s=45, label="P99 Idle Gap")
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{t} (end={e:.0f}%)" for t, e in zip(top_trig["trigger_type"], top_trig["session_end_pct"])], fontsize=8.5)
        ax.legend(fontsize=8.5, loc="lower right")
    ax.set_xlabel("Next Inter-Round KV Idle Gap (seconds, log scale)")
    ax.set_title("B. Next KV Idle Gap & Session-End Rate by Trigger (Train 70%)")
    ax.grid(True, which="both", axis="x", alpha=0.25)

    fig.suptitle("TraceLab v0.0.2 KV Cache Idle Window Structure (Causal Pre-Pause Features)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_concurrency_workingset(concurrency_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)

    ws_k = concurrency_df["working_set_tokens"].to_numpy(dtype=float) / 1000.0
    sess = concurrency_df["active_sessions"].to_numpy(dtype=float)

    # Panel A: CDF of 5-minute active KV working set in Test 30%
    ax = axes[0]
    ws_sorted = np.sort(ws_k)
    cdf = np.arange(1, len(ws_sorted) + 1) / len(ws_sorted)
    ax.plot(ws_sorted, cdf * 100.0, lw=2.2, color="#2563eb", label="Test 30% Active KV Working Set")
    for cap_k, lbl, col in [
        (64, "64K tok (~16 GB @ 32B BF16)", "#dc2626"),
        (256, "256K tok (~64 GB / FP8 32B)", "#f59e0b"),
        (512, "512K tok (8B BF16 / Multi-GPU)", "#10b981"),
    ]:
        ax.axvline(cap_k, color=col, ls="--", lw=1.4, label=lbl)
    ax.set_xscale("log")
    ax.set_xlabel("5-Min Active KV Working Set (Thousands of Tokens, log scale)")
    ax.set_ylabel("CDF across Active 5-Min Windows (%)")
    ax.set_title("A. Active KV Working-Set Demand (30% Holdout Test Split)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Concurrent Active Sessions Distribution
    ax = axes[1]
    bins = np.arange(1, min(int(sess.max()) + 2, 25)) - 0.5
    ax.hist(np.clip(sess, 1, 23), bins=bins, color="#6366f1", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Concurrent Active Sessions per 5-Min Window (clipped at 23+)")
    ax.set_ylabel("Number of Active Windows")
    ax.set_title(
        f"B. Native Multi-Tenant Concurrency (P50={np.percentile(sess,50):.0f}, "
        f"P90={np.percentile(sess,90):.0f}, Max={int(sess.max())})"
    )
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("TraceLab v0.0.2 Test Split (30%) Multi-Tenant KV Cache Pressure", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if pd.isna(v):
                cells.append("")
            elif isinstance(v, float):
                cells.append(f"{v:,.2f}" if abs(v) >= 100 else f"{v:.3f}".rstrip("0").rstrip("."))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            else:
                cells.append(str(v).replace("|", "\\|"))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def _write_markdown_report(
    out_path: Path,
    split_df: pd.DataFrame,
    prefix_df: pd.DataFrame,
    tool_overall_df: pd.DataFrame,
    tool_by_name_df: pd.DataFrame,
    exec_latency_df: pd.DataFrame,
    idle_gap_df: pd.DataFrame,
    gap_by_tool_df: pd.DataFrame,
    concurrency_summary: dict[str, Any],
) -> None:
    lines = [
        "# TraceLab v0.0.2 Statistical Health Check (DuckDB Audit)",
        "",
        "Generated strictly from `data/raw/syfi_coding_trace.jsonl.gz` (SHA-256 verified) with locked chronological **70% Train / 30% Test** session split.",
        "",
        "## 1. Chronological 70/30 Session Split Overview",
        "",
        _df_to_markdown(split_df),
        "",
        "## 2. Token Accounting & Prefix Reuse Rates",
        "",
        _df_to_markdown(prefix_df),
        "",
        "## 3. Tool-Call Wall Latency Summary (Overall Heavy Tail)",
        "",
        _df_to_markdown(tool_overall_df),
        "",
        "## 4. Per-Tool Wall Latency Quantiles (Train 70% Only — Zero Leakage)",
        "",
        _df_to_markdown(tool_by_name_df),
        "",
        "## 5. Slowest Shell Executables by P90 Wall Latency (Train 70%, n >= 300)",
        "",
        _df_to_markdown(exec_latency_df.head(15)),
        "",
        "## 6. Server-Side Inter-Round KV Idle Gap: Tool Pause vs. Human Pause",
        "",
        _df_to_markdown(idle_gap_df),
        "",
        "## 7. Next KV Idle Gap & Session-End Probability by Causal Trigger (Train 70%)",
        "",
        _df_to_markdown(gap_by_tool_df),
        "",
        "## 8. Test Split (30%) Native 5-Minute Concurrency & Working-Set KV Footprint",
        "",
        f"- Active 5-minute windows: **{concurrency_summary['n_active_5m_windows']:,}**",
        f"- Concurrent active sessions: P50 = **{concurrency_summary['active_sessions_p50']:.1f}**, P90 = **{concurrency_summary['active_sessions_p90']:.1f}**, P99 = **{concurrency_summary['active_sessions_p99']:.1f}**, Max = **{concurrency_summary['active_sessions_max']}**",
        f"- Active KV working set: P50 = **{concurrency_summary['working_set_tokens_p50']:,.0f}** tok, P90 = **{concurrency_summary['working_set_tokens_p90']:,.0f}** tok, P99 = **{concurrency_summary['working_set_tokens_p99']:,.0f}** tok, Max = **{concurrency_summary['working_set_tokens_max']:,.0f}** tok",
        "",
        "## Figures",
        "- `reports/figures/fig1_tool_latency_tails.png`",
        "- `reports/figures/fig2_idle_gaps_and_prefix.png`",
        "- `reports/figures/fig3_test_concurrency_workingset.png`",
        "",
    ]
    out_path.write_text("\n".join(lines))
