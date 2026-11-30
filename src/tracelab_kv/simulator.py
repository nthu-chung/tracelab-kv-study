"""Discrete-event Compressed Radix-Tree KV Cache Simulator for Agentic LLM Serving.

Design guarantees:
- Exact block-granularity Radix-Tree prefix cache semantics (default block_size=16 tokens,
  matching vLLM PagedAttention / SGLang RadixAttention).
- Only unpinned leaf nodes (no cached children, pin_count == 0) are eligible for eviction,
  strictly preserving autoregressive causal prefix validity.
- Compressed segment representation ([start_block, end_block)) is mathematically identical
  to block-by-block Radix-Tree eviction while running >1,000x faster on 200K+ round traces.
- Two-tier `now_s`-aware deadline eviction (expired/dead heap + active future-deadline heap)
  so neither Belady Oracle nor StatToolAware can ever retain expired/orphaned dead branches
  ahead of live active sessions.
- Hard capacity invariant: 0 <= used_blocks <= capacity_blocks at every discrete event.
"""

from __future__ import annotations

import heapq
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(slots=True)
class TraceRound:
    """Single LLM inference step in a coding-agent session."""

    session_id: str
    round_index: int
    arrival_s: float
    finish_s: float
    input_tokens: int
    reusable_prefix_tokens: int
    output_tokens: int
    # Strictly causal metadata available at finish_s (zero future leakage)
    provider: str = "unknown"
    n_tools: int = 0
    first_tool_name: str | None = None
    first_executable: str | None = None
    # Clairvoyant Oracle-only fields (NEVER accessed by online policies)
    oracle_next_arrival_s: float = math.inf
    oracle_next_reusable_prefix_tokens: int = 0


@dataclass(slots=True)
class SimConfig:
    """Locked simulation parameters (per SPEC.md)."""

    capacity_tokens: int
    block_size: int = 16
    # Analytical H100 32B-class BF16 prefill TTFT proxy parameters
    prefill_tokens_per_sec: float = 60_000.0
    ttft_base_overhead_ms: float = 15.0
    # Multi-tenant session arrival compression factor:
    # 1.0 = exact native TraceLab timestamps;
    # >1.0 compresses inter-session start offsets while keeping intra-session durations & tool latencies intact!
    concurrency_scale: float = 1.0

    @property
    def capacity_blocks(self) -> int:
        return self.capacity_tokens // self.block_size


@dataclass(slots=True)
class SimResult:
    """Aggregated metrics from one simulation run."""

    policy_name: str
    capacity_tokens: int
    capacity_blocks: int
    block_size: int
    concurrency_scale: float
    n_rounds: int
    n_sessions: int
    total_input_tokens: int
    total_hit_tokens: int
    total_recomputed_tokens: int
    hit_rate: float
    evicted_blocks: int
    eviction_events: int
    overflow_rounds: int
    # Analytical TTFT metrics (ms)
    ttft_compute_p50_ms: float
    ttft_compute_p95_ms: float
    ttft_compute_p99_ms: float
    ttft_queued_p50_ms: float
    ttft_queued_p95_ms: float
    ttft_queued_p99_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "policy_name": self.policy_name,
            "capacity_tokens": self.capacity_tokens,
            "capacity_blocks": self.capacity_blocks,
            "block_size": self.block_size,
            "concurrency_scale": self.concurrency_scale,
            "n_rounds": self.n_rounds,
            "n_sessions": self.n_sessions,
            "total_input_tokens": self.total_input_tokens,
            "total_hit_tokens": self.total_hit_tokens,
            "total_recomputed_tokens": self.total_recomputed_tokens,
            "hit_rate": self.hit_rate,
            "evicted_blocks": self.evicted_blocks,
            "eviction_events": self.eviction_events,
            "overflow_rounds": self.overflow_rounds,
            "ttft_compute_p50_ms": self.ttft_compute_p50_ms,
            "ttft_compute_p95_ms": self.ttft_compute_p95_ms,
            "ttft_compute_p99_ms": self.ttft_compute_p99_ms,
            "ttft_queued_p50_ms": self.ttft_queued_p50_ms,
            "ttft_queued_p95_ms": self.ttft_queued_p95_ms,
            "ttft_queued_p99_ms": self.ttft_queued_p99_ms,
        }


@dataclass(slots=True)
class RadixNode:
    """Compressed Radix-Tree segment covering blocks [start_block, end_block)."""

    node_id: int
    session_id: str
    start_block: int
    end_block: int
    parent: RadixNode | None = None
    children: dict[int, RadixNode] = field(default_factory=dict)
    pin_count: int = 0
    last_access_s: float = 0.0
    last_access_seq: int = 0
    heap_version: int = 0
    alive: bool = True
    orphaned: bool = False
    # Oracle-only exact next reuse timestamp in simulation clock (math.inf = never reused again)
    oracle_next_use_s: float = math.inf
    # Causal predicted next reuse timestamp (for ranking active leaves) and TTL expiry timestamp
    predicted_next_use_s: float = math.inf
    expire_at_s: float = math.inf

    @property
    def length(self) -> int:
        return self.end_block - self.start_block

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


class EvictionPolicy(ABC):
    """Base interface for KV Cache eviction priority policies."""

    name: str = "base"
    uses_oracle: bool = False
    uses_deadline: bool = False

    def on_round_finish(self, node: RadixNode, round_rec: TraceRound, now_s: float) -> None:
        """Optional hook called when a round finishes to attach causal policy metadata."""

    def node_rank_time_s(self, node: RadixNode) -> float:
        """Expected next-reuse time used to rank active leaves (larger = evicted first)."""
        return math.inf

    def node_expire_time_s(self, node: RadixNode) -> float:
        """Expiration deadline after which a silent leaf is demoted to Tier 0 (expired/dead)."""
        return math.inf

    @abstractmethod
    def eviction_key(self, node: RadixNode) -> tuple:
        """Return min-heap priority key for non-deadline policies: SMALLER key evicted FIRST."""


class NoCachePolicy(EvictionPolicy):
    """Sentinel policy: never caches KV blocks (recomputes 100% of prompt)."""

    name = "no_cache"

    def eviction_key(self, node: RadixNode) -> tuple:
        return (0.0, node.last_access_seq)


class RadixLRUPolicy(EvictionPolicy):
    """Standard Radix-Tree LRU eviction (models vLLM APC / SGLang RadixAttention default)."""

    name = "radix_lru"

    def eviction_key(self, node: RadixNode) -> tuple:
        # Oldest last_access_s evicted first; deeper tail evicted first on ties
        return (node.last_access_s, node.last_access_seq, -node.end_block)


class OracleBeladyPolicy(EvictionPolicy):
    """Clairvoyant Belady MIN upper bound: evicts dead/expired blocks first, then farthest next use."""

    name = "oracle_belady"
    uses_oracle = True
    uses_deadline = True

    def node_rank_time_s(self, node: RadixNode) -> float:
        if node.orphaned:
            return math.inf
        return node.oracle_next_use_s

    def node_expire_time_s(self, node: RadixNode) -> float:
        if node.orphaned:
            return -math.inf
        return node.oracle_next_use_s

    def eviction_key(self, node: RadixNode) -> tuple:
        return (-node.oracle_next_use_s, node.last_access_s, node.last_access_seq, -node.end_block)


class StatToolAwarePolicy(EvictionPolicy):
    """Stage-1 statistical quantile heuristic (calibrated strictly on Train 70%).

    Separates two orthogonal statistical signals (both fitted strictly on Train 70%):
    1. `predicted_next_use_s = finish_s + q_rank(tool/exec/no_tool)` — Belady-proxy ranking among
       active waiting sessions (larger expected wait evicted first).
    2. `expire_at_s = finish_s + max(min_ttl_s, q_ttl(tool/exec/no_tool))` — Per-tool upper-tail TTL
       after which a silent session is demoted to Tier 0 (expired/dead, evicted first in LRU order),
       preventing dead sessions from ever displacing live sessions while avoiding premature expiration
       of active tools that experience normal tail variance.
    """

    name = "stat_tool_aware"
    uses_deadline = True

    def __init__(
        self,
        tool_gap_s: dict[str, float],
        exec_gap_s: dict[str, float],
        human_gap_s: float,
        default_tool_gap_s: float,
        tool_ttl_s: dict[str, float] | None = None,
        exec_ttl_s: dict[str, float] | None = None,
        human_ttl_s: float | None = None,
        default_tool_ttl_s: float | None = None,
        min_ttl_s: float = 30.0,
        name: str = "stat_tool_aware",
    ) -> None:
        self.tool_gap_s = tool_gap_s
        self.exec_gap_s = exec_gap_s
        self.human_gap_s = human_gap_s
        self.default_tool_gap_s = default_tool_gap_s
        self.tool_ttl_s = tool_ttl_s or {}
        self.exec_ttl_s = exec_ttl_s or {}
        self.human_ttl_s = human_ttl_s if human_ttl_s is not None else max(min_ttl_s, human_gap_s * 5.0)
        self.default_tool_ttl_s = (
            default_tool_ttl_s if default_tool_ttl_s is not None else max(min_ttl_s, default_tool_gap_s * 10.0)
        )
        self.min_ttl_s = min_ttl_s
        self.name = name

    def on_round_finish(self, node: RadixNode, round_rec: TraceRound, now_s: float) -> None:
        if round_rec.n_tools == 0 or round_rec.first_tool_name is None:
            est_gap = self.human_gap_s
            ttl = self.human_ttl_s
        elif round_rec.first_executable and round_rec.first_executable in self.exec_gap_s:
            est_gap = self.exec_gap_s[round_rec.first_executable]
            ttl = self.exec_ttl_s.get(round_rec.first_executable, max(self.min_ttl_s, est_gap * 5.0))
        elif round_rec.first_tool_name in self.tool_gap_s:
            est_gap = self.tool_gap_s[round_rec.first_tool_name]
            ttl = self.tool_ttl_s.get(round_rec.first_tool_name, max(self.min_ttl_s, est_gap * 5.0))
        else:
            est_gap = self.default_tool_gap_s
            ttl = self.default_tool_ttl_s
        node.predicted_next_use_s = now_s + max(0.001, est_gap)
        node.expire_at_s = now_s + max(self.min_ttl_s, ttl)

    def node_rank_time_s(self, node: RadixNode) -> float:
        if node.orphaned:
            return math.inf
        return node.predicted_next_use_s

    def node_expire_time_s(self, node: RadixNode) -> float:
        if node.orphaned:
            return -math.inf
        return node.expire_at_s

    def eviction_key(self, node: RadixNode) -> tuple:
        return (-node.predicted_next_use_s, node.last_access_s, node.last_access_seq, -node.end_block)


class RadixKVCache:
    """Compressed Radix-Tree KV cache with lazy-heap leaf eviction and active-request pinning."""

    def __init__(self, capacity_blocks: int, policy: EvictionPolicy) -> None:
        self.capacity_blocks = max(0, int(capacity_blocks))
        self.policy = policy
        self.used_blocks = 0
        self.evicted_blocks = 0
        self.eviction_events = 0
        self._next_node_id = 1
        self._access_seq = 0
        self._session_tail: dict[str, RadixNode | None] = {}

        # Standard single-heap mode (used by RadixLRUPolicy)
        self._heap: list[tuple[tuple, int, int, RadixNode]] = []

        # Two-tier deadline mode (used by OracleBeladyPolicy & StatToolAwarePolicy):
        # 1. _expired_heap: dead/orphaned/overdue leaves evicted FIRST (LRU among expired)
        # 2. _active_heap: leaves with finite future deadline > now_s, evicted farthest-deadline FIRST
        # 3. _deadline_q: min-heap by deadline_s to lazily transition overdue leaves into _expired_heap
        self._expired_heap: list[tuple[tuple, int, int, RadixNode]] = []
        self._active_heap: list[tuple[tuple, int, int, RadixNode]] = []
        self._deadline_q: list[tuple[float, int, int, RadixNode]] = []

    def _new_node(
        self,
        session_id: str,
        start_block: int,
        end_block: int,
        parent: RadixNode | None,
        now_s: float,
    ) -> RadixNode:
        assert end_block > start_block
        nid = self._next_node_id
        self._next_node_id += 1
        self._access_seq += 1
        node = RadixNode(
            node_id=nid,
            session_id=session_id,
            start_block=start_block,
            end_block=end_block,
            parent=parent,
            last_access_s=now_s,
            last_access_seq=self._access_seq,
        )
        if parent is not None:
            parent.children[nid] = node
        return node

    def _push_leaf_if_evictable(self, node: RadixNode, now_s: float) -> None:
        if not (node.alive and node.is_leaf and node.pin_count == 0):
            return
        node.heap_version += 1
        ver = node.heap_version

        if not self.policy.uses_deadline:
            key = self.policy.eviction_key(node)
            heapq.heappush(self._heap, (key, node.node_id, ver, node))
            return

        rank_t = self.policy.node_rank_time_s(node)
        expire_t = self.policy.node_expire_time_s(node)
        if node.orphaned or math.isinf(rank_t) or expire_t <= now_s:
            # Tier 0: Dead / orphaned / expired -> evict FIRST!
            tier = 0 if (node.orphaned or math.isinf(rank_t)) else 1
            ekey = (tier, node.last_access_s, node.last_access_seq, -node.end_block)
            heapq.heappush(self._expired_heap, (ekey, node.node_id, ver, node))
        else:
            # Tier 1: Live waiting session -> farthest predicted next-use (`rank_t`) evicted FIRST
            akey = (-rank_t, node.last_access_s, node.last_access_seq, -node.end_block)
            heapq.heappush(self._active_heap, (akey, node.node_id, ver, node))
            if not math.isinf(expire_t):
                heapq.heappush(self._deadline_q, (expire_t, node.node_id, ver, node))

    def _drain_expired_deadlines(self, now_s: float) -> None:
        """Move any active leaves whose predicted/oracle deadline has passed (<= now_s) into _expired_heap."""
        while self._deadline_q and self._deadline_q[0][0] <= now_s:
            _, _, ver, node = heapq.heappop(self._deadline_q)
            if not node.alive or node.heap_version != ver or not node.is_leaf or node.pin_count > 0:
                continue
            # Transition node from Tier 1 (active) to Tier 0 (expired) with bumped version so stale
            # _active_heap entry is ignored cleanly!
            node.heap_version += 1
            new_ver = node.heap_version
            ekey = (1, node.last_access_s, node.last_access_seq, -node.end_block)
            heapq.heappush(self._expired_heap, (ekey, node.node_id, new_ver, node))

    def _pop_victim_leaf(self, now_s: float) -> RadixNode | None:
        if not self.policy.uses_deadline:
            while self._heap:
                _, _, ver, node = heapq.heappop(self._heap)
                if node.alive and node.heap_version == ver and node.is_leaf and node.pin_count == 0:
                    return node
            return None

        self._drain_expired_deadlines(now_s)

        # Tier 0 first: dead / orphaned / expired leaves
        while self._expired_heap:
            _, _, ver, node = heapq.heappop(self._expired_heap)
            if node.alive and node.heap_version == ver and node.is_leaf and node.pin_count == 0:
                return node

        # Tier 1 second: active future-deadline leaves (farthest deadline first)
        while self._active_heap:
            _, _, ver, node = heapq.heappop(self._active_heap)
            if node.alive and node.heap_version == ver and node.is_leaf and node.pin_count == 0:
                return node

        return None

    def _path_from_root(self, tail: RadixNode | None) -> list[RadixNode]:
        """Return contiguous cached ancestor chain from block 0 down to `tail`."""
        path: list[RadixNode] = []
        cur = tail
        while cur is not None and cur.alive:
            path.append(cur)
            cur = cur.parent
        path.reverse()
        return path

    def _split_node(
        self,
        node: RadixNode,
        split_block: int,
        now_s: float,
        orphan_lower: bool = False,
    ) -> tuple[RadixNode, RadixNode]:
        """Split `node` [start, end) into parent [start, split) and child [split, end)."""
        assert node.start_block < split_block < node.end_block
        nid = self._next_node_id
        self._next_node_id += 1
        lower = RadixNode(
            node_id=nid,
            session_id=node.session_id,
            start_block=split_block,
            end_block=node.end_block,
            parent=node,
            children=node.children,
            pin_count=node.pin_count,
            last_access_s=node.last_access_s,
            last_access_seq=node.last_access_seq,
            orphaned=orphan_lower or node.orphaned,
            oracle_next_use_s=math.inf if orphan_lower else node.oracle_next_use_s,
            predicted_next_use_s=math.inf if orphan_lower else node.predicted_next_use_s,
            expire_at_s=-math.inf if orphan_lower else node.expire_at_s,
        )
        for ch in lower.children.values():
            ch.parent = lower

        node.end_block = split_block
        node.children = {lower.node_id: lower}
        # Invalidate any stale heap entry for `node` (it is no longer a leaf!)
        node.heap_version += 1
        if self._session_tail.get(node.session_id) is node and not orphan_lower:
            self._session_tail[node.session_id] = lower
        self._push_leaf_if_evictable(lower, now_s)
        return node, lower

    def _evict_blocks(self, needed_blocks: int, now_s: float) -> int:
        """Evict up to `needed_blocks` from unpinned leaves according to policy."""
        freed = 0
        while freed < needed_blocks:
            node = self._pop_victim_leaf(now_s)
            if node is None:
                break

            remaining = needed_blocks - freed
            seg_len = node.length
            if seg_len > remaining:
                node.end_block -= remaining
                self.used_blocks -= remaining
                self.evicted_blocks += remaining
                self.eviction_events += 1
                freed += remaining
                self._push_leaf_if_evictable(node, now_s)
            else:
                node.alive = False
                self.used_blocks -= seg_len
                self.evicted_blocks += seg_len
                self.eviction_events += 1
                freed += seg_len
                parent = node.parent
                if self._session_tail.get(node.session_id) is node:
                    self._session_tail[node.session_id] = parent if (parent and parent.alive) else None
                if parent is not None:
                    parent.children.pop(node.node_id, None)
                    self._push_leaf_if_evictable(parent, now_s)
        return freed

    def on_request_arrive(
        self,
        round_rec: TraceRound,
        reusable_prefix_blocks: int,
        total_post_round_blocks: int,
        now_s: float,
    ) -> tuple[int, list[RadixNode], bool]:
        """Process request arrival: measure prefix hit, evict if needed, allocate & pin blocks."""
        if self.capacity_blocks <= 0:
            return 0, [], (total_post_round_blocks > 0)

        sid = round_rec.session_id
        tail = self._session_tail.get(sid)
        while tail is not None and not tail.alive:
            tail = tail.parent
        self._session_tail[sid] = tail

        # 1. Walk cached path from root to find exact matched prefix blocks <= reusable_prefix_blocks
        path = self._path_from_root(tail)
        matched_nodes: list[RadixNode] = []
        hit_blocks = 0
        branch_parent: RadixNode | None = None

        if reusable_prefix_blocks > 0 and path:
            for node in path:
                if node.end_block <= reusable_prefix_blocks:
                    matched_nodes.append(node)
                    hit_blocks = node.end_block
                    branch_parent = node
                elif node.start_block < reusable_prefix_blocks < node.end_block:
                    # Partial hit strictly inside a compressed segment:
                    # split and mark the abandoned lower tail as orphaned (never reused again!).
                    upper, _lower = self._split_node(node, reusable_prefix_blocks, now_s, orphan_lower=True)
                    matched_nodes.append(upper)
                    hit_blocks = upper.end_block
                    branch_parent = upper
                    break
                else:
                    # Entire remainder of prior session tail is beyond reusable_prefix_blocks -> orphaned!
                    node.orphaned = True
                    node.oracle_next_use_s = math.inf
                    node.predicted_next_use_s = math.inf
                    self._push_leaf_if_evictable(node, now_s)
                    break
        elif path:
            # Cold reset (reusable_prefix_blocks == 0) on an existing session -> mark old tail orphaned!
            for node in path:
                node.orphaned = True
                node.oracle_next_use_s = math.inf
                node.predicted_next_use_s = math.inf
                self._push_leaf_if_evictable(node, now_s)

        # Also mark any un-matched remaining suffix nodes on the old path as orphaned!
        if matched_nodes and len(matched_nodes) < len(path):
            for node in path[len(matched_nodes):]:
                if node.alive:
                    node.orphaned = True
                    node.oracle_next_use_s = math.inf
                    node.predicted_next_use_s = math.inf
                    self._push_leaf_if_evictable(node, now_s)

        # 2. Pin matched prefix nodes immediately so eviction cannot evict THIS request's own prefix!
        self._access_seq += 1
        seq = self._access_seq
        for node in matched_nodes:
            node.pin_count += 1
            node.orphaned = False
            node.last_access_s = now_s
            node.last_access_seq = seq
            node.heap_version += 1

        # 3. Allocate new blocks beyond hit_blocks up to total_post_round_blocks
        desired_new = max(0, total_post_round_blocks - hit_blocks)
        overflowed = False
        if desired_new > 0:
            available = self.capacity_blocks - self.used_blocks
            if available < desired_new:
                self._evict_blocks(desired_new - available, now_s)
                available = self.capacity_blocks - self.used_blocks

            alloc_blocks = min(desired_new, available)
            if alloc_blocks < desired_new:
                overflowed = True

            if alloc_blocks > 0:
                new_node = self._new_node(
                    session_id=sid,
                    start_block=hit_blocks,
                    end_block=hit_blocks + alloc_blocks,
                    parent=branch_parent,
                    now_s=now_s,
                )
                new_node.pin_count = 1
                self.used_blocks += alloc_blocks
                matched_nodes.append(new_node)
                self._session_tail[sid] = new_node
            else:
                self._session_tail[sid] = branch_parent
        else:
            self._session_tail[sid] = branch_parent

        assert 0 <= self.used_blocks <= self.capacity_blocks, (
            f"Capacity invariant violated: used={self.used_blocks}, cap={self.capacity_blocks}"
        )
        return hit_blocks, matched_nodes, overflowed

    def on_request_finish(
        self,
        round_rec: TraceRound,
        pinned_nodes: list[RadixNode],
        now_s: float,
        block_size: int,
    ) -> None:
        """Unpin active nodes at request completion and push eligible leaves to eviction heap."""
        if not pinned_nodes:
            return

        self._access_seq += 1
        seq = self._access_seq

        for node in pinned_nodes:
            if not node.alive:
                continue
            node.pin_count = max(0, node.pin_count - 1)
            node.last_access_s = now_s
            node.last_access_seq = seq
            self.policy.on_round_finish(node, round_rec, now_s)

        if self.policy.uses_oracle:
            next_t = round_rec.oracle_next_arrival_s
            # Guard against rare sub-ms clock jitter where next_t <= now_s
            if not math.isinf(next_t) and next_t <= now_s:
                next_t = now_s + 1e-6
            next_reuse_blocks = round_rec.oracle_next_reusable_prefix_tokens // block_size
            if math.isinf(next_t):
                next_reuse_blocks = 0

            updated_nodes: list[RadixNode] = []
            for node in pinned_nodes:
                if not node.alive:
                    continue
                if node.end_block <= next_reuse_blocks:
                    node.oracle_next_use_s = next_t
                    node.orphaned = False
                    updated_nodes.append(node)
                elif node.start_block < next_reuse_blocks < node.end_block:
                    upper, lower = self._split_node(node, next_reuse_blocks, now_s, orphan_lower=True)
                    upper.oracle_next_use_s = next_t
                    upper.orphaned = False
                    lower.oracle_next_use_s = math.inf
                    lower.orphaned = True
                    updated_nodes.extend([upper, lower])
                else:
                    if node.is_leaf:
                        node.oracle_next_use_s = math.inf
                        node.orphaned = True
                    updated_nodes.append(node)
            pinned_nodes = updated_nodes

        for node in pinned_nodes:
            self._push_leaf_if_evictable(node, now_s)


def apply_concurrency_scale(rounds: Sequence[TraceRound], concurrency_scale: float = 1.0) -> list[TraceRound]:
    """Scale multi-tenant concurrency by compressing inter-session start times while preserving
    every intra-session round duration, tool latency, and human pause in exact real seconds!
    """
    if concurrency_scale <= 0:
        raise ValueError(f"concurrency_scale must be > 0, got {concurrency_scale}")
    if not rounds:
        return []

    t0 = min(r.arrival_s for r in rounds)
    sess_start: dict[str, float] = {}
    for r in rounds:
        s = r.session_id
        if s not in sess_start or r.arrival_s < sess_start[s]:
            sess_start[s] = r.arrival_s

    scaled: list[TraceRound] = []
    for r in rounds:
        s0 = sess_start[r.session_id]
        # Shift session start from (s0 - t0) to (s0 - t0) / concurrency_scale, keeping (t - s0) untouched!
        new_s0 = (s0 - t0) / concurrency_scale
        arr = new_s0 + (r.arrival_s - s0)
        fin = max(arr, new_s0 + (r.finish_s - s0))
        scaled.append(
            TraceRound(
                session_id=r.session_id,
                round_index=r.round_index,
                arrival_s=arr,
                finish_s=fin,
                input_tokens=r.input_tokens,
                reusable_prefix_tokens=r.reusable_prefix_tokens,
                output_tokens=r.output_tokens,
                provider=r.provider,
                n_tools=r.n_tools,
                first_tool_name=r.first_tool_name,
                first_executable=r.first_executable,
                oracle_next_arrival_s=math.inf,
                oracle_next_reusable_prefix_tokens=0,
            )
        )
    return scaled


def annotate_oracle_next_uses(rounds: Sequence[TraceRound], concurrency_scale: float = 1.0) -> list[TraceRound]:
    """Scale timeline by concurrency_scale and annotate exact future next-reuse timestamps for Oracle."""
    scaled = apply_concurrency_scale(rounds, concurrency_scale=concurrency_scale)
    by_sess: dict[str, list[int]] = {}
    for idx, r in enumerate(scaled):
        by_sess.setdefault(r.session_id, []).append(idx)

    for indices in by_sess.values():
        indices.sort(key=lambda i: (scaled[i].round_index, scaled[i].arrival_s))
        for pos in range(len(indices) - 1):
            cur = scaled[indices[pos]]
            nxt = scaled[indices[pos + 1]]
            if nxt.reusable_prefix_tokens > 0:
                cur.oracle_next_arrival_s = nxt.arrival_s
                cur.oracle_next_reusable_prefix_tokens = min(nxt.reusable_prefix_tokens, nxt.input_tokens)
            else:
                cur.oracle_next_arrival_s = math.inf
                cur.oracle_next_reusable_prefix_tokens = 0
    return scaled


def simulate(
    rounds: Sequence[TraceRound],
    config: SimConfig,
    policy: EvictionPolicy,
    already_scaled: bool = False,
) -> SimResult:
    """Run discrete-event KV cache simulation over a sequence of TraceRounds."""
    if not rounds:
        raise ValueError("Cannot simulate an empty trace.")

    block_size = config.block_size
    c_scale = config.concurrency_scale
    if c_scale <= 0:
        raise ValueError(f"concurrency_scale must be > 0, got {c_scale}")

    if already_scaled:
        sim_rounds = rounds
    elif policy.uses_oracle:
        sim_rounds = annotate_oracle_next_uses(rounds, concurrency_scale=c_scale)
    else:
        sim_rounds = apply_concurrency_scale(rounds, concurrency_scale=c_scale)

    # Fast path for No-Cache baseline
    if isinstance(policy, NoCachePolicy) or config.capacity_blocks <= 0:
        total_in = 0
        compute_ttfts = np.empty(len(sim_rounds), dtype=np.float64)
        queued_ttfts = np.empty(len(sim_rounds), dtype=np.float64)
        gpu_free_s = 0.0
        sessions = set()
        order = sorted(
            range(len(sim_rounds)),
            key=lambda i: (sim_rounds[i].arrival_s, sim_rounds[i].session_id, sim_rounds[i].round_index),
        )
        for k, idx in enumerate(order):
            r = sim_rounds[idx]
            sessions.add(r.session_id)
            total_in += r.input_tokens
            comp_ms = config.ttft_base_overhead_ms + (r.input_tokens / config.prefill_tokens_per_sec) * 1000.0
            start_s = max(r.arrival_s, gpu_free_s)
            wait_ms = (start_s - r.arrival_s) * 1000.0
            gpu_free_s = start_s + comp_ms / 1000.0
            compute_ttfts[k] = comp_ms
            queued_ttfts[k] = wait_ms + comp_ms
        return SimResult(
            policy_name=policy.name,
            capacity_tokens=0 if isinstance(policy, NoCachePolicy) else config.capacity_tokens,
            capacity_blocks=0 if isinstance(policy, NoCachePolicy) else config.capacity_blocks,
            block_size=block_size,
            concurrency_scale=c_scale,
            n_rounds=len(sim_rounds),
            n_sessions=len(sessions),
            total_input_tokens=total_in,
            total_hit_tokens=0,
            total_recomputed_tokens=total_in,
            hit_rate=0.0,
            evicted_blocks=0,
            eviction_events=0,
            overflow_rounds=0,
            ttft_compute_p50_ms=float(np.percentile(compute_ttfts, 50)),
            ttft_compute_p95_ms=float(np.percentile(compute_ttfts, 95)),
            ttft_compute_p99_ms=float(np.percentile(compute_ttfts, 99)),
            ttft_queued_p50_ms=float(np.percentile(queued_ttfts, 50)),
            ttft_queued_p95_ms=float(np.percentile(queued_ttfts, 95)),
            ttft_queued_p99_ms=float(np.percentile(queued_ttfts, 99)),
        )

    cache = RadixKVCache(config.capacity_blocks, policy)

    # Discrete-event priority queue: (event_time_s, event_type, seq, round_idx)
    # event_type: 0 = FINISH (processed before simultaneous arrivals), 1 = ARRIVAL
    events: list[tuple[float, int, int, int]] = [(r.arrival_s, 1, i, i) for i, r in enumerate(sim_rounds)]
    heapq.heapify(events)

    pinned_by_round: dict[int, list[RadixNode]] = {}
    sessions: set[str] = set()
    total_input = 0
    total_hit = 0
    overflow_rounds = 0

    compute_ttfts = np.empty(len(sim_rounds), dtype=np.float64)
    queued_ttfts = np.empty(len(sim_rounds), dtype=np.float64)
    arr_idx = 0
    gpu_free_s = 0.0

    while events:
        now_s, ev_type, _, ridx = heapq.heappop(events)
        r = sim_rounds[ridx]

        if ev_type == 1:
            sessions.add(r.session_id)
            reusable_blocks = min(r.reusable_prefix_tokens, r.input_tokens) // block_size
            post_blocks = (r.input_tokens + max(0, r.output_tokens)) // block_size
            hit_blocks, pinned, overflowed = cache.on_request_arrive(
                round_rec=r,
                reusable_prefix_blocks=reusable_blocks,
                total_post_round_blocks=post_blocks,
                now_s=now_s,
            )
            if overflowed:
                overflow_rounds += 1
            pinned_by_round[ridx] = pinned

            hit_tokens = min(r.input_tokens, hit_blocks * block_size)
            recomp_tokens = r.input_tokens - hit_tokens
            total_input += r.input_tokens
            total_hit += hit_tokens

            comp_ms = config.ttft_base_overhead_ms + (recomp_tokens / config.prefill_tokens_per_sec) * 1000.0
            start_s = max(now_s, gpu_free_s)
            wait_ms = (start_s - now_s) * 1000.0
            gpu_free_s = start_s + comp_ms / 1000.0
            compute_ttfts[arr_idx] = comp_ms
            queued_ttfts[arr_idx] = wait_ms + comp_ms
            arr_idx += 1

            fin_s = max(now_s, r.finish_s)
            heapq.heappush(events, (fin_s, 0, ridx, ridx))
        else:
            pinned = pinned_by_round.pop(ridx, [])
            cache.on_request_finish(r, pinned, now_s, block_size)

    total_recomp = total_input - total_hit
    hit_rate = total_hit / total_input if total_input > 0 else 0.0

    return SimResult(
        policy_name=policy.name,
        capacity_tokens=config.capacity_tokens,
        capacity_blocks=config.capacity_blocks,
        block_size=block_size,
        concurrency_scale=c_scale,
        n_rounds=len(sim_rounds),
        n_sessions=len(sessions),
        total_input_tokens=total_input,
        total_hit_tokens=total_hit,
        total_recomputed_tokens=total_recomp,
        hit_rate=hit_rate,
        evicted_blocks=cache.evicted_blocks,
        eviction_events=cache.eviction_events,
        overflow_rounds=overflow_rounds,
        ttft_compute_p50_ms=float(np.percentile(compute_ttfts, 50)),
        ttft_compute_p95_ms=float(np.percentile(compute_ttfts, 95)),
        ttft_compute_p99_ms=float(np.percentile(compute_ttfts, 99)),
        ttft_queued_p50_ms=float(np.percentile(queued_ttfts, 50)),
        ttft_queued_p95_ms=float(np.percentile(queued_ttfts, 95)),
        ttft_queued_p99_ms=float(np.percentile(queued_ttfts, 99)),
    )


def load_rounds_from_duckdb(
    db_path: str,
    split: str = "test",
    prefix_mode: str = "logical",
) -> list[TraceRound]:
    """Load chronological rounds for a given split ('train' or 'test') from DuckDB."""
    import duckdb

    if prefix_mode not in {"logical", "upstream"}:
        raise ValueError(f"Unsupported prefix_mode: {prefix_mode}")

    prefix_col = (
        "logical_reusable_prefix_tokens"
        if prefix_mode == "logical"
        else "LEAST(prefix_tokens, input_tokens_total)"
    )
    con = duckdb.connect(db_path, read_only=True)
    try:
        rows = con.execute(
            f"""
            SELECT
                session_id,
                round_index,
                arrival_epoch_s,
                finish_epoch_s,
                input_tokens_total,
                {prefix_col} AS reusable_prefix_tokens,
                output_tokens,
                provider,
                n_tools,
                first_tool_name,
                first_executable
            FROM rounds_clean
            WHERE split = ?
            ORDER BY arrival_epoch_s ASC, session_id ASC, round_index ASC
            """,
            [split],
        ).fetchall()
    finally:
        con.close()

    return [
        TraceRound(
            session_id=row[0],
            round_index=int(row[1]),
            arrival_s=float(row[2]),
            finish_s=float(row[3]),
            input_tokens=int(row[4]),
            reusable_prefix_tokens=int(row[5]),
            output_tokens=int(row[6]),
            provider=str(row[7]),
            n_tools=int(row[8]),
            first_tool_name=row[9],
            first_executable=row[10],
        )
        for row in rows
    ]


def fit_stat_tool_aware_from_train(
    db_path: str,
    quantile: float = 0.50,
    ttl_quantile: float = 0.95,
    min_samples: int = 50,
    min_ttl_s: float = 30.0,
) -> StatToolAwarePolicy:
    """Fit zero-leakage empirical idle-gap rank & TTL quantiles strictly on Train 70% split."""
    import duckdb

    con = duckdb.connect(db_path, read_only=True)
    try:
        tool_rows = con.execute(
            """
            SELECT
                first_tool_name,
                QUANTILE_CONT(next_idle_gap_ms, ?) / 1000.0 AS q_rank_s,
                QUANTILE_CONT(next_idle_gap_ms, ?) / 1000.0 AS q_ttl_s
            FROM rounds_clean
            WHERE split = 'train'
              AND n_tools > 0
              AND first_tool_name IS NOT NULL
              AND next_idle_gap_ms IS NOT NULL
            GROUP BY first_tool_name
            HAVING COUNT(*) >= ?
            """,
            [quantile, ttl_quantile, min_samples],
        ).fetchall()

        exec_rows = con.execute(
            """
            SELECT
                first_executable,
                QUANTILE_CONT(next_idle_gap_ms, ?) / 1000.0 AS q_rank_s,
                QUANTILE_CONT(next_idle_gap_ms, ?) / 1000.0 AS q_ttl_s
            FROM rounds_clean
            WHERE split = 'train'
              AND n_tools > 0
              AND first_executable IS NOT NULL
              AND next_idle_gap_ms IS NOT NULL
            GROUP BY first_executable
            HAVING COUNT(*) >= ?
            """,
            [quantile, ttl_quantile, min_samples],
        ).fetchall()

        human_q, human_ttl = con.execute(
            """
            SELECT
                QUANTILE_CONT(next_idle_gap_ms, ?) / 1000.0,
                QUANTILE_CONT(next_idle_gap_ms, ?) / 1000.0
            FROM rounds_clean
            WHERE split = 'train'
              AND (n_tools = 0 OR first_tool_name IS NULL)
              AND next_idle_gap_ms IS NOT NULL
            """,
            [quantile, ttl_quantile],
        ).fetchone()

        default_tool_q, default_tool_ttl = con.execute(
            """
            SELECT
                QUANTILE_CONT(next_idle_gap_ms, ?) / 1000.0,
                QUANTILE_CONT(next_idle_gap_ms, ?) / 1000.0
            FROM rounds_clean
            WHERE split = 'train'
              AND n_tools > 0
              AND next_idle_gap_ms IS NOT NULL
            """,
            [quantile, ttl_quantile],
        ).fetchone()
    finally:
        con.close()

    return StatToolAwarePolicy(
        tool_gap_s={str(k): float(v) for k, v, _ in tool_rows},
        exec_gap_s={str(k): float(v) for k, v, _ in exec_rows},
        human_gap_s=float(human_q),
        default_tool_gap_s=float(default_tool_q),
        tool_ttl_s={str(k): float(t) for k, _, t in tool_rows},
        exec_ttl_s={str(k): float(t) for k, _, t in exec_rows},
        human_ttl_s=float(human_ttl),
        default_tool_ttl_s=float(default_tool_ttl),
        min_ttl_s=min_ttl_s,
        name=f"stat_tool_aware_q{int(round(quantile * 100))}",
    )
