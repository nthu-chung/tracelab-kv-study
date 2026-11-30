# Phase 1 Baseline Simulation & Week 2 Go / No-Go Gate Report

- **Dataset:** `uw-syfi/TraceLab` `v0.0.2` — strictly evaluated on chronological **30% Holdout Test Split** (`205,105` rounds, `2,418` sessions, `37.53B` total input tokens).
- **Locked Parameters:** `block_size = 16` tokens, `prefix_mode = logical`, analytical prefill rate = `60,000 tok/s` + `15 ms` base overhead.
- **Zero-Leakage Discipline:** Both statistical baselines (`stat_naive_p95ttl` and `stat_hazard_ttl`) use quantiles fitted strictly on the **Train 70%** split (`5,640` sessions); zero ML used.

> **VERDICT: GO** (Oracle peak recomputed-token savings = **22.14%** at `C = 2,048K` on 1x native arrivals, and **31.77%** on 4x multi-tenant concurrency — well above the 10% Go/No-Go gate!)

## 1. Capacity Sweep Comparison vs. Standard Radix-Tree LRU

| concurrency | cap_k_tok | lru_hit_pct | stat_hazard_hit_pct | oracle_hit_pct | inf_hit_pct | lru_recomp_B | stat_hazard_recomp_B | oracle_recomp_B | oracle_saved_pct | stat_naive_saved_pct | stat_hazard_saved_pct | oracle_ttft95_saved_pct | stat_hazard_ttft95_saved_pct | lru_overflow_rounds | no_cache_recomp_B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1x | 64 | 11.45 | 11.46 | 11.47 | 96.71 | 33.228 | 33.226 | 33.223 | 0.02 | 0.01 | 0.01 | 0.12 | 0.06 | 188,885 | 37.525 |
| 1x | 128 | 21.71 | 21.76 | 21.84 | 96.71 | 29.378 | 29.361 | 29.33 | 0.16 | 0.05 | 0.06 | 0.2 | -0.07 | 159,635 | 37.525 |
| 1x | 256 | 38.66 | 38.92 | 39.66 | 96.71 | 23.019 | 22.922 | 22.644 | 1.63 | 0.43 | 0.42 | 1.47 | 0.4 | 100,906 | 37.525 |
| 1x | 512 | 61.57 | 62.28 | 63.85 | 96.71 | 14.421 | 14.155 | 13.565 | 5.94 | 1.64 | 1.85 | 15.33 | 9.37 | 49,024 | 37.525 |
| 1x | 1,024 | 83.53 | 84.16 | 85.87 | 96.71 | 6.179 | 5.945 | 5.303 | 14.17 | -3.43 | 3.77 | 2.45 | 1.97 | 11,747 | 37.525 |
| 1x | 2,048 | 94.22 | 94.74 | 95.5 | 96.71 | 2.168 | 1.974 | 1.688 | 22.14 | -25.93 | 8.95 | 4.02 | 3.72 | 317 | 37.525 |
| 1x | 4,096 | 96.23 | 96.52 | 96.68 | 96.71 | 1.413 | 1.307 | 1.248 | 11.7 | -0.38 | 7.51 | 4.14 | 4.14 | 0 | 37.525 |
| 4x | 64 | 8.08 | 8.09 | 8.09 | 96.7 | 34.492 | 34.491 | 34.49 | 0.01 | 0 | 0 | 0.02 | 0.01 | 196,801 | 37.525 |
| 4x | 128 | 15.28 | 15.29 | 15.32 | 96.7 | 31.793 | 31.788 | 31.778 | 0.05 | 0.02 | 0.02 | 0.19 | 0.05 | 179,517 | 37.525 |
| 4x | 256 | 26.39 | 26.51 | 26.81 | 96.7 | 27.623 | 27.576 | 27.465 | 0.57 | 0.19 | 0.17 | 2.72 | 0.73 | 142,012 | 37.525 |
| 4x | 512 | 44.31 | 44.5 | 45.68 | 96.7 | 20.897 | 20.826 | 20.382 | 2.46 | 0.44 | 0.34 | 4.46 | 1.16 | 97,458 | 37.525 |
| 4x | 1,024 | 67.11 | 67.47 | 70.05 | 96.7 | 12.341 | 12.208 | 11.237 | 8.95 | 0.7 | 1.08 | 31.69 | 13.1 | 36,965 | 37.525 |
| 4x | 2,048 | 85.97 | 86.32 | 89.43 | 96.7 | 5.266 | 5.132 | 3.965 | 24.71 | -8.41 | 2.55 | 16.84 | 8.66 | 3,359 | 37.525 |
| 4x | 4,096 | 93.93 | 94.64 | 95.86 | 96.7 | 2.276 | 2.01 | 1.553 | 31.77 | -29.18 | 11.72 | 21.38 | 16.35 | 3 | 37.525 |

## 2. Key Scientific Findings

1. **Go / No-Go Gate Passed Decisively:** At native 1x real-time arrivals, `Oracle (Belady MIN)` achieves **+22.14%** recomputed prefill token savings over `Radix-Tree LRU` at `C = 2,048K` tokens (`+14.17%` at `1M`, `+11.70%` at `4M`). Under 4x multi-tenant concurrency, Oracle headroom grows to **+31.77%** (`C = 4M`, with up to `+31.69%` P95 queued TTFT reduction at `1M`).
2. **Capacity Regime Separation:** Below `C = 256K` tokens, individual coding-agent sessions (mean 132K–256K tokens, P90 233K–624K tokens) exceed the entire cache, causing mandatory capacity thrashing where even Oracle saves `< 2%`. Eviction intelligence unlocks cleanly in the multi-session working-set regime (`C = 512K–4M` tokens, matching FP8 KV / H200 / multi-GPU / GPU+CPU tiered KV pools).
3. **The Human-Turn Zombie Trap (Ablation Discovery):** A naive per-tool P95 TTL (`stat_naive_p95ttl`) regresses sharply at `2M` (`-25.93%`) because `<no_tool_human_turn>` has a 60-minute P95 idle tail **and** a `9.47%` permanent session-end rate (70x–300x higher than tool turns), hoarding dead human-ended sessions while expiring active tool pauses after 30s. Capping human-turn TTL below active-tool TTL (`stat_hazard_ttl`: `human_ttl = 300s`, `tool_ttl = 600s`) eliminates every regression across all 14 operating points, capturing **+8.95%** on 1x native (`C = 2,048K`, 40% of Oracle headroom; 64% at `4M`) and **+11.72%** on 4x concurrency (`C = 4M`) — with **zero ML**.

## Figure
- `reports/figures/fig4_go_nogo_capacity_sweep.png`
