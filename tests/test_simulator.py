"""Unit & differential tests for the Discrete-Event Compressed Radix-Tree KV Cache Simulator."""

from __future__ import annotations

import math
import random

import pytest

from tracelab_kv.simulator import (
    NoCachePolicy,
    OracleBeladyPolicy,
    RadixLRUPolicy,
    SimConfig,
    StatToolAwarePolicy,
    TraceRound,
    annotate_oracle_next_uses,
    apply_concurrency_scale,
    simulate,
)


def _brute_force_lru_blocks(rounds: list[TraceRound], capacity_blocks: int, block_size: int = 16) -> int:
    """Independent O(N * C) block-by-block Radix-Tree LRU reference simulator.

    Stores every individual block (session_id, block_idx) explicitly in a dict with
    strict leaf-only eviction (only the highest cached block_idx of a session can be evicted
    at any time, preserving causal prefix validity). Used for differential verification.
    """
    # For linear (non-branching) or prefix-truncating sessions, track cached prefix length per session
    # and individual block timestamps + pin counts.
    cached_len: dict[str, int] = {}
    last_access: dict[tuple[str, int], tuple[float, int]] = {}
    pinned: dict[tuple[str, int], int] = {}

    events: list[tuple[float, int, int]] = []
    for i, r in enumerate(rounds):
        events.append((r.arrival_s, 1, i))
    events.sort()

    import heapq
    heapq.heapify(events)

    seq = 0
    total_hit_tokens = 0
    round_pinned_blocks: dict[int, list[tuple[str, int]]] = {}

    while events:
        now_s, ev_type, ridx = heapq.heappop(events)
        r = rounds[ridx]
        sid = r.session_id

        if ev_type == 1:
            reusable = min(r.reusable_prefix_tokens, r.input_tokens) // block_size
            cur_len = cached_len.get(sid, 0)
            hit = min(reusable, cur_len)
            total_hit_tokens += min(r.input_tokens, hit * block_size)

            seq += 1
            my_pinned: list[tuple[str, int]] = []
            for b in range(hit):
                key = (sid, b)
                pinned[key] = pinned.get(key, 0) + 1
                last_access[key] = (now_s, seq)
                my_pinned.append(key)

            post = (r.input_tokens + max(0, r.output_tokens)) // block_size
            need_new = max(0, post - hit)
            # Evict individual unpinned leaf blocks (the tail block `cached_len[s] - 1` of each session)
            used = sum(cached_len.values())
            while need_new > 0 and used + need_new > capacity_blocks:
                # Find unpinned leaf with smallest (last_access_s, last_access_seq, -block_idx)
                best_s = None
                best_k = None
                for s, clen in cached_len.items():
                    if clen <= 0:
                        continue
                    bkey = (s, clen - 1)
                    if pinned.get(bkey, 0) > 0:
                        continue
                    la_t, la_seq = last_access[bkey]
                    cand = (la_t, la_seq, -clen)
                    if best_k is None or cand < best_k:
                        best_k = cand
                        best_s = s
                if best_s is None:
                    break
                b_evict = cached_len[best_s] - 1
                cached_len[best_s] = b_evict
                last_access.pop((best_s, b_evict), None)
                used -= 1

            avail = capacity_blocks - used
            alloc = min(need_new, avail)
            # Note: brute-force test restricts to non-branching traces (reusable >= cur_len or cur_len == 0)
            for b in range(hit, hit + alloc):
                key = (sid, b)
                pinned[key] = pinned.get(key, 0) + 1
                last_access[key] = (now_s, seq)
                my_pinned.append(key)
            cached_len[sid] = max(cached_len.get(sid, 0), hit + alloc)
            round_pinned_blocks[ridx] = my_pinned
            heapq.heappush(events, (max(now_s, r.finish_s), 0, ridx))
        else:
            seq += 1
            for key in round_pinned_blocks.pop(ridx, []):
                pinned[key] = max(0, pinned.get(key, 0) - 1)
                if key in last_access:
                    last_access[key] = (now_s, seq)

    return total_hit_tokens


def test_no_cache_recomputes_everything():
    rounds = [
        TraceRound("s1", 0, 0.0, 1.0, input_tokens=160, reusable_prefix_tokens=0, output_tokens=32),
        TraceRound("s1", 1, 2.0, 3.0, input_tokens=240, reusable_prefix_tokens=160, output_tokens=16),
    ]
    res = simulate(rounds, SimConfig(capacity_tokens=1024, block_size=16), NoCachePolicy())
    assert res.total_input_tokens == 400
    assert res.total_hit_tokens == 0
    assert res.total_recomputed_tokens == 400
    assert res.hit_rate == 0.0


def test_single_session_full_hit_and_partial_block_alignment():
    # block_size=16: round 0 has 100 in + 20 out = 120 tok -> 7 full blocks (112 tokens)
    # round 1 has 150 in, reusable_prefix=115 -> 7 full blocks hit = 112 tokens, recompute 38 tokens!
    rounds = [
        TraceRound("s1", 0, 0.0, 1.0, input_tokens=100, reusable_prefix_tokens=0, output_tokens=20),
        TraceRound("s1", 1, 2.0, 3.0, input_tokens=150, reusable_prefix_tokens=115, output_tokens=10),
    ]
    res = simulate(rounds, SimConfig(capacity_tokens=512, block_size=16), RadixLRUPolicy())
    assert res.total_input_tokens == 250
    assert res.total_hit_tokens == 112
    assert res.total_recomputed_tokens == 138
    assert res.evicted_blocks == 0


def test_partial_tail_eviction_preserves_prefix_hit():
    # Capacity = 10 blocks (160 tokens).
    # s1 round 0 caches 6 blocks [0..6) at t=0..1.
    # s2 round 0 arrives at t=2..3 and needs 7 blocks -> must evict 3 blocks from s1's tail!
    # s1 still keeps blocks [0..3) (3 blocks = 48 tokens)!
    # s1 round 1 arrives at t=4 with reusable_prefix=96 (6 blocks) -> MUST hit exactly 3 blocks (48 tokens)!
    rounds = [
        TraceRound("s1", 0, 0.0, 1.0, input_tokens=96, reusable_prefix_tokens=0, output_tokens=0),
        TraceRound("s2", 0, 2.0, 3.0, input_tokens=112, reusable_prefix_tokens=0, output_tokens=0),
        TraceRound("s1", 1, 4.0, 5.0, input_tokens=128, reusable_prefix_tokens=96, output_tokens=0),
    ]
    res = simulate(rounds, SimConfig(capacity_tokens=160, block_size=16), RadixLRUPolicy())
    assert res.total_hit_tokens == 48
    assert res.evicted_blocks >= 3


def test_oracle_strictly_beats_lru_on_tool_vs_human_pause():
    # Classic coding-agent scenario where LRU fails and Oracle / ToolAware win:
    # Capacity = 8 blocks (128 tokens).
    # - Session A (4 blocks) finishes at t=1.0, runs a fast `Read` tool -> returns at t=4.0!
    # - Session B (4 blocks) finishes at t=2.0, hands back to HUMAN -> returns at t=100.0!
    # - Session C (4 blocks) arrives at t=3.0 (never returns).
    # Under LRU: A (t=1.0) is older than B (t=2.0), so LRU evicts A! When A returns at t=4.0 -> MISS!
    #   Then at t=4.0 A evicts B (t=2.0), so when B returns at t=100.0 -> MISS! (LRU hits = 0!)
    # Under Oracle: At t=3.0, B's next use is t=100.0 > A's next use t=4.0, so Oracle evicts B,
    #   keeping A! At t=4.0, A HITS all 4 blocks (64 tokens)!
    # Under StatToolAware: A emitted `Read` (est gap 0.5s -> pred next_use=1.5),
    #   B emitted no tool (human gap 60s -> pred next_use=62.0) -> evicts B, keeping A -> 64 hit tokens!
    raw = [
        TraceRound("A", 0, 0.0, 1.0, 64, 0, 0, n_tools=1, first_tool_name="Read"),
        TraceRound("B", 0, 1.5, 2.0, 64, 0, 0, n_tools=0, first_tool_name=None),
        TraceRound("C", 0, 3.0, 3.5, 64, 0, 0, n_tools=0, first_tool_name=None),
        TraceRound("A", 1, 4.0, 4.5, 80, 64, 0, n_tools=0, first_tool_name=None),
        TraceRound("B", 1, 100.0, 100.5, 80, 64, 0, n_tools=0, first_tool_name=None),
    ]
    rounds = annotate_oracle_next_uses(raw)
    cfg = SimConfig(capacity_tokens=128, block_size=16)

    lru = simulate(rounds, cfg, RadixLRUPolicy())
    oracle = simulate(rounds, cfg, OracleBeladyPolicy())
    stat = simulate(
        rounds,
        cfg,
        StatToolAwarePolicy(
            tool_gap_s={"Read": 0.5},
            exec_gap_s={},
            human_gap_s=60.0,
            default_tool_gap_s=2.0,
        ),
    )

    assert lru.total_hit_tokens == 0
    assert oracle.total_hit_tokens == 64
    assert stat.total_hit_tokens == 64
    assert oracle.total_recomputed_tokens < lru.total_recomputed_tokens


def test_active_request_pinning_prevents_self_or_inflight_eviction():
    # Capacity = 8 blocks (128 tokens).
    # s1 runs [0.0, 10.0] using 6 blocks (pinned while in-flight!).
    # s2 runs [1.0, 2.0] requesting 6 blocks -> CANNOT evict s1's 6 pinned blocks!
    # s2 can only admit 2 blocks (overflowed=True), leaving s1 intact!
    # s1 round 1 at t=11.0 MUST hit all 6 blocks (96 tokens)!
    rounds = [
        TraceRound("s1", 0, 0.0, 10.0, 96, 0, 0),
        TraceRound("s2", 0, 1.0, 2.0, 96, 0, 0),
        TraceRound("s1", 1, 11.0, 12.0, 112, 96, 0),
    ]
    res = simulate(rounds, SimConfig(capacity_tokens=128, block_size=16), RadixLRUPolicy())
    assert res.overflow_rounds == 1
    assert res.total_hit_tokens == 96


def test_branching_partial_prefix_split():
    # Session s1 grows to 10 blocks [0..10) in round 0, then compacts/branches at block 4 in round 1
    # (reusable_prefix=64 -> 4 blocks, total new prompt=128 -> 8 blocks).
    # Capacity = 16 blocks (256 tokens) so both branches fit; round 2 continues from round 1 (8 blocks).
    rounds = [
        TraceRound("s1", 0, 0.0, 1.0, 160, 0, 0),
        TraceRound("s1", 1, 2.0, 3.0, 128, 64, 0),
        TraceRound("s1", 2, 4.0, 5.0, 144, 128, 0),
    ]
    res = simulate(rounds, SimConfig(capacity_tokens=256, block_size=16), RadixLRUPolicy())
    assert res.total_hit_tokens == 64 + 128


def test_differential_equivalence_against_brute_force_lru():
    """Verify Compressed Radix-Tree LRU is bit-for-bit identical to block-by-block LRU."""
    rng = random.Random(42)
    rounds: list[TraceRound] = []
    n_sessions = 12
    sess_t = {f"s{i}": rng.uniform(0, 5) for i in range(n_sessions)}
    sess_ctx = {f"s{i}": 0 for i in range(n_sessions)}
    sess_r = {f"s{i}": 0 for i in range(n_sessions)}

    for _ in range(180):
        s = f"s{rng.randrange(n_sessions)}"
        arr = sess_t[s]
        dur = rng.uniform(0.1, 1.5)
        fin = arr + dur
        prev = sess_ctx[s]
        append_tok = rng.randint(16, 128)
        inp = prev + append_tok
        out = rng.randint(0, 48)
        reusable = prev
        rounds.append(
            TraceRound(
                session_id=s,
                round_index=sess_r[s],
                arrival_s=arr,
                finish_s=fin,
                input_tokens=inp,
                reusable_prefix_tokens=reusable,
                output_tokens=out,
            )
        )
        sess_ctx[s] = inp + out
        sess_r[s] += 1
        sess_t[s] = fin + rng.expovariate(0.3)

    rounds.sort(key=lambda r: (r.arrival_s, r.session_id, r.round_index))

    for cap_blocks in [16, 32, 64, 128]:
        fast_res = simulate(rounds, SimConfig(capacity_tokens=cap_blocks * 16, block_size=16), RadixLRUPolicy())
        ref_hits = _brute_force_lru_blocks(rounds, capacity_blocks=cap_blocks, block_size=16)
        assert fast_res.total_hit_tokens == ref_hits, (
            f"Mismatch at cap_blocks={cap_blocks}: fast={fast_res.total_hit_tokens}, brute={ref_hits}"
        )


def test_oracle_never_worse_than_lru_on_random_non_overlapping_trace():
    """On sequential/non-pinned random multi-session traces, Belady Oracle >= LRU hits."""
    rng = random.Random(123)
    rounds: list[TraceRound] = []
    t = 0.0
    sess_ctx: dict[str, int] = {}
    sess_r: dict[str, int] = {}
    for _ in range(250):
        s = f"s{rng.randrange(15)}"
        prev = sess_ctx.get(s, 0)
        inp = prev + rng.randint(32, 96)
        out = rng.randint(0, 32)
        rounds.append(
            TraceRound(
                session_id=s,
                round_index=sess_r.get(s, 0),
                arrival_s=t,
                finish_s=t + 0.1,
                input_tokens=inp,
                reusable_prefix_tokens=prev,
                output_tokens=out,
            )
        )
        sess_ctx[s] = inp + out
        sess_r[s] = sess_r.get(s, 0) + 1
        t += 0.5  # non-overlapping

    annotated = annotate_oracle_next_uses(rounds)
    for cap_blocks in [32, 64, 128, 256]:
        cfg = SimConfig(capacity_tokens=cap_blocks * 16, block_size=16)
        lru = simulate(annotated, cfg, RadixLRUPolicy())
        oracle = simulate(annotated, cfg, OracleBeladyPolicy())
        assert oracle.total_hit_tokens >= lru.total_hit_tokens, (
            f"Oracle ({oracle.total_hit_tokens}) < LRU ({lru.total_hit_tokens}) at cap={cap_blocks}"
        )


def test_oracle_and_stat_not_poisoned_by_partial_splits_or_old_dead_sessions():
    """Regression test for two critical bugs:
    1) Orphaned partial-prefix split tails must be evicted immediately (never retain stale past timestamps).
    2) Dead sessions from Day 1 whose predicted deadline expired must be evicted BEFORE Day-20 live sessions.
    """
    # Day 1 (t=0..10): dead session D1 has partial split (round 0 stores 10 blocks, round 1 reuses 6 blocks)
    # and then never returns again!
    # Day 20 (t=1_700_000): live session L1 (4 blocks) runs Read (gap=1s) while L2 (4 blocks) waits for human (gap=120s),
    # and L3 (4 blocks) arrives in between. Capacity = 8 blocks (128 tokens)!
    rounds = [
        TraceRound("D1", 0, 0.0, 1.0, 160, 0, 0, n_tools=1, first_tool_name="Bash"),
        TraceRound("D1", 1, 2.0, 3.0, 128, 96, 0, n_tools=0, first_tool_name=None),  # partial split + dead afterwards!
        TraceRound("L1", 0, 1_700_000.0, 1_700_001.0, 64, 0, 0, n_tools=1, first_tool_name="Read"),
        TraceRound("L2", 0, 1_700_001.5, 1_700_002.0, 64, 0, 0, n_tools=0, first_tool_name=None),
        TraceRound("L3", 0, 1_700_002.5, 1_700_002.8, 64, 0, 0, n_tools=0, first_tool_name=None),
        TraceRound("L1", 1, 1_700_003.0, 1_700_003.5, 80, 64, 0, n_tools=0, first_tool_name=None),
        TraceRound("L2", 1, 1_700_120.0, 1_700_120.5, 80, 64, 0, n_tools=0, first_tool_name=None),
    ]
    cfg = SimConfig(capacity_tokens=128, block_size=16)
    lru = simulate(rounds, cfg, RadixLRUPolicy())
    oracle = simulate(rounds, cfg, OracleBeladyPolicy())
    stat = simulate(
        rounds,
        cfg,
        StatToolAwarePolicy(
            tool_gap_s={"Read": 0.5, "Bash": 5.0},
            exec_gap_s={},
            human_gap_s=100.0,
            default_tool_gap_s=2.0,
        ),
    )

    # D1's round 1 hits 96 tokens (before Day 20 arrives); on Day 20, D1 must be completely evicted!
    # LRU misses L1 (hit=96), whereas BOTH Oracle and StatToolAware evict D1 & L2 and hit L1 (hit=96+64=160)!
    assert lru.total_hit_tokens == 96
    assert oracle.total_hit_tokens == 160
    assert stat.total_hit_tokens == 160


def test_concurrency_scale_preserves_intra_session_gaps():
    rounds = [
        TraceRound("s1", 0, 100.0, 102.0, 64, 0, 0),
        TraceRound("s1", 1, 105.0, 106.0, 80, 64, 0),  # 3s gap after s1 r0 finish
        TraceRound("s2", 0, 200.0, 202.0, 64, 0, 0),  # starts 100s after s1
    ]
    scaled = apply_concurrency_scale(rounds, concurrency_scale=4.0)
    assert math.isclose(scaled[0].arrival_s, 0.0)
    assert math.isclose(scaled[0].finish_s, 2.0)
    assert math.isclose(scaled[1].arrival_s - scaled[0].finish_s, 3.0)  # intra-session gap preserved!
    assert math.isclose(scaled[2].arrival_s, 25.0)  # inter-session start offset compressed 100/4 = 25s!
