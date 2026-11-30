# TraceLab KV Cache Study — Agentic LLM Serving Systems

Independent Study (10–12 Weeks, Track B): Evaluating **Tool-Latency-Aware & Hazard-Aware KV Cache Retention** for real-world coding-agent workloads on UW SyFI Lab's public **TraceLab** corpus (`uw-syfi/TraceLab`, release `v0.0.2`, arXiv:2606.30560).

See [SPEC.md](SPEC.md) for the locked falsifiable hypothesis, chronological 70/30 zero-leakage split rules, hard Week 2 Go/No-Go gate, and Phase 2 GPU instrumentation protocol.

## Quickstart (Phase 1 — Local MacBook, $0 Cost)

```bash
# 1. Create environment & install DuckDB
python3 -m venv --system-site-packages .venv
.venv/bin/pip install duckdb

# 2. Download TraceLab v0.0.2 (SHA-256 verified by scripts/run_eda.py)
mkdir -p data/raw
curl -L --fail -o data/raw/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.jsonl.gz

# 3. Run DuckDB ingestion, 70/30 chronological split, and statistical EDA
PYTHONPATH=src .venv/bin/python3 scripts/run_eda.py --force-rebuild

# 4. Run unit, differential, and zero-leakage split tests
PYTHONPATH=src .venv/bin/python3 -m pytest -v

# 5. Run the 205K-round Test-split Go/No-Go discrete-event simulation sweep
PYTHONPATH=src .venv/bin/python3 scripts/run_baseline_sim.py
```

## Project Structure

- `SPEC.md` — Locked research specification, Go/No-Go gate, and verified `v0.0.2` schema log
- `src/tracelab_kv/ingest.py` — DuckDB ingestion & deterministic 70/30 chronological session split
- `src/tracelab_kv/eda.py` — DuckDB SQL statistical health check + Matplotlib figure generation
- `src/tracelab_kv/simulator.py` — Discrete-event Compressed Radix-Tree KV cache simulator (`No-Cache`, `Radix-LRU`, `Oracle Belady MIN`, `Stat-ToolAware`)
- `scripts/run_eda.py` — CLI entry point for ingestion & EDA
- `scripts/run_baseline_sim.py` — CLI entry point for Test-split capacity sweep & Go/No-Go gate
- `tests/` — Unit, brute-force differential equivalence, synthetic E2E pipeline, and zero-leakage split tests
- `reports/` — Reproducible EDA & simulation tables (`eda_report.md`, `go_nogo_report.md`, `figures/*.png`)
- `.github/workflows/ci.yml` — Automated CI workflow running compile checks, repo hygiene verification, and `pytest` on Python 3.11 & 3.12
