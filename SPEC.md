# Research Specification: Tool-Latency-Aware KV Cache Retention for Coding Agent LLM Serving

**Project Track:** Track B — Agentic LLM Serving Systems (10–12 Week Independent Study)  
**Target Corpus:** UW SyFI Lab TraceLab (`uw-syfi/TraceLab`, Release `v0.0.2`, arXiv:2606.30560)  
**Scope Constraint:** 100% focused on real-world coding-agent LLM serving bottlenecks (no FPGA or financial modeling components).

---

## 1. Falsifiable Research Hypothesis

> **Primary Hypothesis ($H_1$):**  
> Under a fixed GPU KV Cache capacity $C$ and identical request arrival timeline, an eviction/retention policy that incorporates historical **Coding Agent tool-call latency distributions** (to estimate time-to-next-reuse across agent tool pauses) can reduce **total recomputed prefill tokens** or **P95 Time-To-First-Token (TTFT)** by **$\ge 15\%$** compared to standard **Radix-Tree LRU** prefix caching on the chronological 30% holdout test split of `uw-syfi/TraceLab` (`v0.0.2`).

> **Null / Negative-Result Hypothesis ($H_0$):**  
> Either the theoretical headroom between omniscient Belady/Oracle eviction and Radix-Tree LRU is too small ($< 10\%$), or historical tool-call latency distributions lack sufficient predictive signal to beat Radix-Tree LRU by $\ge 15\%$ on the holdout test split.

---

## 2. Experimental Controls & Research Discipline

### 2.1 Zero-Leakage Chronological Train/Test Split
- All sessions in `syfi_coding_trace` are ordered strictly by their **first event timestamp** (`session_start_ts`).
- **Train / Calibration Split (First 70% of sessions):** Exclusively used to compute tool-type / executable-level latency quantiles, idle-gap distributions, and (if warranted) train lightweight predictors.
- **Holdout Test Split (Last 30% of sessions):** Strictly frozen for simulation evaluation and Phase 2 live replay. Zero test-set statistics (including tool durations, global percentiles, or session metadata) may leak into policy calibration or model parameters.
- Boundary handling: Sessions starting before the 70% timestamp cutoff belong strictly to Train; sessions starting at or after the cutoff belong strictly to Test. Any cross-boundary active traffic is documented explicitly in the replay log.

### 2.2 Fixed Serving & Hardware Modeling Parameters
To ensure apples-to-apples comparison across policies, every comparison locks:
1. **Dataset Artifact:** `uw-syfi/TraceLab` release `v0.0.2` (`syfi_coding_trace.jsonl.gz`, SHA-256 verified).
2. **Arrival Timeline:** Exact sanitized timestamps from the trace (with optional replay rate scaling $\lambda \in \{1\times, 2\times, 4\times, \dots\}$ to sweep multi-tenant concurrency pressure while keeping relative ordering identical across policies).
3. **KV Block Granularity:** Fixed `block_size = 16` tokens (matching vLLM PagedAttention / SGLang RadixAttention page granularity).
4. **Reference Model & Precision (for Capacity & Prefill Cost Mapping):**
   - Primary reference profile: **Qwen2.5-Coder-32B / Qwen3-32B class** (64 layers, 8 GQA KV heads, `head_dim = 128`, BF16/FP16 $\Rightarrow$ 256 KB/token, i.e., **4 MB per 16-token KV block**).
   - Reference single-GPU KV pool budget (e.g., 80 GB H100/A100 after ~64 GB weights & activations $\approx$ 12–16 GB KV pool $\Rightarrow$ ~48K–64K tokens; or FP8 KV / 8B–14B models $\Rightarrow$ 128K–512K tokens).
   - Because KV pool size varies with model size and quantization, Phase 1 **always reports a full capacity sweep** (e.g., $C \in \{32\text{K}, 64\text{K}, 128\text{K}, 256\text{K}, 512\text{K}, 1\text{M}, 2\text{M}\}$ tokens, expressed in exact 16-token blocks) rather than cherry-picking a single operating point.
5. **Prefill / TTFT Analytical Model (Phase 1 Simulator):**
   - Phase 1 primarily measures exact hardware-agnostic **recomputed prefill tokens** and **prefix cache token hit rate**.
   - Phase 1 also estimates queueing + prefill TTFT under a fixed linear-plus-overhead single-GPU prefill throughput model (calibrated to published H100/A100 throughput, e.g., $T_{\text{prefill}}(n) = t_0 + n / R_{\text{prefill}}$) so P50/P95/P99 TTFT sensitivity can be screened before GPU replay.

### 2.3 Policy Ladder (No ML for ML's Sake)
Policies are evaluated in strict increasing order of complexity:
1. **`No-Cache`**: Recompute full prompt on every LLM step (worst-case upper bound on prefill tokens).
2. **`Radix-Tree LRU`** *(Primary Baseline)*: Prefix-tree KV cache with standard least-recently-used leaf-block eviction (models vLLM automatic prefix caching / SGLang RadixAttention default).
3. **`Oracle (Belady / Clairvoyant)`** *(Theoretical Upper Bound)*: Knows the exact next-reuse timestamp of every cached KV block in the trace and evicts the block with the farthest next-reuse time (or never reused again). Used specifically for the Week 2 Go/No-Go gate.
4. **`Stat-ToolAware` *(Stage 1 Heuristic — Required Before ML)***: Uses only 70%-train empirical quantiles (e.g., per-tool / per-bash-executable P50/P75/P90 latency + human-turn vs tool-turn distinction + cached-prefix length) to rank eviction priority (e.g., evict blocks expected to sit idle longest or least likely to be reused before eviction).
5. **`ML-ToolAware` *(Stage 2 — Conditional)***: Lightweight regression / quantile predictor (e.g., Ridge / LightGBM / HistGBDT) trained strictly on causal pre-tool features from the 70% split. **Acceptance criterion:** Must demonstrate clear, statistically meaningful marginal improvement over `Stat-ToolAware` without violating sub-millisecond CPU scheduling budget; otherwise explicitly rejected in favor of `Stat-ToolAware`.

---

## 3. Hard Week 2 Go / No-Go Gate

> **Decision Rule (End of Week 2):**  
> Run the verified discrete-event simulator on the 30% chronological test split across the capacity sweep (both native $1\times$ arrival rate and multi-tenant compressed arrival rates where KV cache contention occurs).  
> - **GO:** `Oracle` reduces recomputed prefill tokens by **$\ge 10\%$** relative to `Radix-Tree LRU` in realistic contention regimes (where LRU hit rate is meaningfully below infinite-cache ceiling). Proceed to `Stat-ToolAware` policy design and Phase 2 GPU implementation.  
> - **NO-GO (Immediate Pivot):** `Oracle` reduces recomputed prefill tokens by **$< 10\%$** relative to `Radix-Tree LRU` across realistic operating regimes. Immediately document the **negative result** (quantifying *why* — e.g., low concurrent working-set overlap, bimodal human-gap vs tool-gap dominance already captured by LRU, or cache invalidation via context compaction/truncation) and pivot the study to an alternative TraceLab serving bottleneck:
>   - **Pivot Option A:** Append-length-aware / context-growth-aware prefill scheduling & chunked-prefill priority under mixed short-output/long-input agent steps.
>   - **Pivot Option B:** Proactive GPU$\leftrightarrow$CPU KV offload / prefetch triggered by tool-call start & expected tool latency (overlapping PCIe transfer with slow tool execution such as `pytest`/`cargo build`/`git`).

---

## 4. Two-Phase Execution Roadmap (10–12 Weeks)

### Phase 1: Local MacBook ($0 Cost, Weeks 1–5)
- **Week 1:** Repo setup, locked `SPEC.md`, download & verify TraceLab `v0.0.2`, exact JSONL schema inspection, DuckDB SQL statistical audit (tool latency P50/P90/P99, heavy tails, inter-step gap types, prefix reuse rates), minimal discrete-event KV cache simulator (`No-Cache`, `Radix-LRU`, `Oracle`) + unit tests.
- **Week 2:** Full 70/30 chronological test evaluation across KV capacities & arrival concurrency scales; **execute Hard Go/No-Go Gate**; send preliminary findings email to UW CSE SyFI Lab.
- **Weeks 3–4:** Design & evaluate `Stat-ToolAware` (per-tool & bash-executable quantile eviction / TTL / cost-aware Belady proxy); ablation across tool vs human pauses.
- **Week 5:** Evaluate lightweight `ML-ToolAware` predictor strictly against `Stat-ToolAware` marginal gain + CPU inference latency benchmark; finalize Phase 1 technical report.

### Phase 2: UW RCC Hyak Klone / Tillicum Single-GPU Validation (Weeks 6–12)
- **Weeks 6–7:** Containerize environment (Docker / Apptainer), validate baseline `vLLM` or `SGLang` serving with NVIDIA AIPerf (`--custom-dataset-type tracelab`) on a reproducible test slice.
- **Weeks 8–9:** Implement winning Phase 1 policy (eviction hook or proactive CPU offload/pinning prototype) inside the serving engine's KV cache manager / scheduler.
- **Weeks 10–11:** Full end-to-end GPU replay benchmarks & strict latency decomposition.
- **Week 12:** Final paper-style report, reproducible scripts/Docker artifacts, and portfolio write-up.

### Mandatory Phase 2 Latency Breakdown Protocol
Every Phase 2 GPU experiment **must separately measure and report**:
1. **Prefill / Attention Kernel Time** (GPU compute + memory-bound attention, via Nsight Systems / PyTorch CUDA events)
2. **Scheduler & Eviction Policy CPU Overhead** (per-step scheduling + eviction decision latency in $\mu\text{s}$/ms)
3. **CPU Offload / PCIe Transfer Time** (D2H/H2D transfer duration and overlap ratio, if offloading is used; explicitly `0 ms` if GPU-only eviction)
4. **End-to-End Metrics** (TTFT P50/P95/P99, TPOT P50/P95/P99, throughput tok/s, and full agent session completion time)

---

## 5. Dataset Schema Verification Log

Verified directly on `data/raw/syfi_coding_trace.jsonl.gz` (`v0.0.2`, SHA-256 `11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65`):

- **Corpus Scale:** `665,453` rounds across `8,058` sessions (`5,319` Claude / `305,445` rounds; `2,739` Codex / `360,008` rounds), `52` unique pseudonymous users, `743,819` normalized tool calls, spanning `2025-09-23T21:52:39Z` to `2026-07-24T08:39:07Z`.
- **Chronological 70/30 Split (Locked):**
  - **Train (first 70% = `5,640` sessions, `460,348` rounds):** `session_start` up to `2026-06-30T21:29:45.616-07:00`.
  - **Test (last 30% = `2,418` sessions, `205,105` rounds):** `session_start` from `2026-06-30T21:29:45.617-07:00` onward.
- **Verified Top-Level Fields (27 total):**
  - Identifiers & metadata: `provider` (`claude`/`codex`), `session_id`, `round_index`, `round_id`, `model`, `user`, `store`, `trace_key`, plus `project` (Claude only) and `turn_id` (Codex only).
  - Token accounting (100.00% invariant `prefix_tokens + newly_append_tokens == input_tokens_total` across all 665,453 rows): `input_tokens_total`, `prefix_tokens`, `newly_append_tokens`, `output_tokens`, `reasoning_output_tokens` (Codex), `claude_uncached_input_tokens`, `claude_cache_creation_input_tokens`, `claude_cache_read_input_tokens` (Claude).
  - Input summaries: `first_input_event_type` (`user_message` / `tool_result` / `null`), `current_input_event_count`, `current_user_message_count`, `current_tool_result_count`, `current_user_message_chars`, `current_tool_result_chars`, `current_input_chars`.
  - Nested arrays:
    - `timing_events[]`: `{event_type, timestamp, source, content_chars, result_chars, is_error, tool_call_id, tool_name, tool_index}` with `event_type` $\in$ `{'user_message', 'tool_result', 'reasoning', 'text', 'tool_call', 'usage_report'}`. Zero records have null timestamps.
    - `tools[]`: `{tool_index, tool_name, tool_call_id, emitted_at, result_at, input_chars, result_chars, tool_wall_latency_ms, tool_internal_latency_ms, is_error, executables, executable_parse_status, executable_parse_reason, command_skeleton}` (plus Codex `command_exit_code`, `command_status`, `continuation_of_tool_call_id`).
- **Verified Modeling Nuances:**
  1. *Upstream API TTL vs. Self-Hosted Prefix Continuity:* In Claude, `4,772 / 4,954` non-first `prefix_tokens == 0` rounds occur while context continues growing (`input_tokens_total >= prev_input_tokens_total`) after a median gap of `583.9 s` (`82.7% > 300 s`), reflecting Anthropic's 5-minute server-side TTL rather than prompt divergence. The simulator models self-hosted Radix prefix continuity cleanly (tracking logical prefix depth across rounds and detecting genuine context compactions/resets when `input_tokens_total < prev_input_tokens_total`), while also logging upstream `prefix_tokens` directly for cross-check.
  2. *Tool Wall Latency vs. Server KV Idle Gap:* Because parallel tool calls emitted during one generation step overlap with LLM token streaming (`tool_wall_latency_ms = result_at - emitted_at`), the simulator derives the true server-side inter-round KV idle gap as `arrival_ts(r+1) - finish_ts(r)`, while preserving per-tool `tool_wall_latency_ms`, `tool_internal_latency_ms`, and parsed `executables` as causal predictors available at `finish_ts(r)` (when the LLM finishes emitting the tool call and the KV cache enters its idle window).

