#!/usr/bin/env python3
"""Run TraceLab v0.0.2 DuckDB ingestion and statistical health check."""

from __future__ import annotations

import argparse
from pathlib import Path

from tracelab_kv.eda import run_eda
from tracelab_kv.ingest import DEFAULT_DB_PATH, DEFAULT_RAW_PATH, EXPECTED_V002_SHA256, build_duckdb, compute_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest TraceLab v0.0.2 and run DuckDB EDA.")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--skip-checksum", action="store_true")
    args = parser.parse_args()

    if not args.skip_checksum:
        digest = compute_sha256(args.raw)
        if digest != EXPECTED_V002_SHA256:
            raise ValueError(f"SHA-256 mismatch! got={digest}, expected={EXPECTED_V002_SHA256}")
        print(f"[verify] SHA-256 matched TraceLab v0.0.2: {digest}")

    db_path = build_duckdb(args.raw, args.db, force_rebuild=args.force_rebuild)
    summary = run_eda(db_path, args.reports)
    print(f"[eda] Wrote {args.reports / 'eda_report.md'} and figures to {args.reports / 'figures'}")
    print("[eda] Test 5-min working-set summary:", summary["test_concurrency_5m"])


if __name__ == "__main__":
    main()
