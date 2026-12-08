"""Learned victim choice for the decode slot cache (EXP526).

The default decode path evicts the least-recently-used slots (flashlib ``lru_ensure``). With a
``LearnedEvict`` attached to the cache, ``ensure_experts`` runs ``learned_ensure`` instead. It is
the victim rule of the EXP522-EXP525 replay (exp522_replay/native_multi.cpp), which produced
every learned-eviction number in the log:

1. Stamp every hit of this layer event with the new clock. A slot touched in this event is
   never evicted.
2. Pair the missing ids, sorted ascending, with the oldest evictable slots, ordered by
   (usage, slot). This global LRU batch is fixed before any target decision.
3. For each target layer m that owns q > 0 slots of the batch, and only when its keep scores are
   published: choose q slots among all evictable slots of layer m, lowest keep score first, then
   (usage, slot). They take the batch positions of m's slots in the order of those positions.
   Empty slots are LRU candidates, never target candidates.
4. Clock swap: a slot of m that LRU would evict but the rule keeps ("rescued") takes the usage of
   a slot that the rule evicts but LRU would keep ("donor"); both lists are sorted by pre-swap
   (usage, slot) and paired in order. The surviving slots of m then hold the same usage values as
   under LRU, so the rule does not make layer m look younger to later LRU batches.
5. Install the incoming ids into the batch slots, as lru_ensure does.

Keep scores are P(next use of the expert within 8 tokens) for the next token. The hook writes them
once per token and sets ``valid``; ``gate`` is 0 for the layers that run before the scores are
guaranteed to exist, and those events use plain LRU (the replay's missing-score fallback).
With no target owning a batch slot, or with ``valid == 0``, the result equals ``lru_ensure`` slot
for slot (tested).

``global_rule`` (research, FREETOKEN_SPEC_EVICT_GLOBAL=1) replaces steps 2 to 4 for the scored
events: the victims are the evictable slots with the lowest keep score over all layers, then
(usage, slot). No layer has a quota and no clock is swapped. An empty slot, or a slot of a layer
without scores, goes first.

Contracts the caller keeps (the kernel does not check them on the device):
- ``keep`` is finite whenever ``valid == 1``. A NaN never compares equal to the row minimum, so
  the selection would read the sentinel key and return a slot outside the cache. The decode
  hooks publish ``valid = 0`` for a token whose scores are not all finite.
- A slot whose usage is in (protect[0], protect[1]] is never evicted, by LRU or by the rule.
  Decode hooks that copy experts ahead of the layer that uses them publish the clock range of
  those installs there. Such a copy can still be in flight when an earlier layer picks victims;
  the earlier layer's own copy into the same slot would race with it. The default range is empty.
- The usage clock stays below 2**(63 - SLOT_BITS): (usage, slot) is packed into one int64 key
  (2**51 at 4096 lanes, about 10**13 decode tokens at 40 layer events per token).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

# Columns of LearnedEvict.counters (cumulative; zeroed by the hook per request).
COUNTERS = ('events_scored', 'target_batches_reranked', 'slots_rescued')


@dataclass
class LearnedEvict:
    """Device state of the learned victim rule, owned by the decode hooks.

    keep: (M, E) float32, keep score of every expert of target m for the next token.
    valid: (1,) int32, 1 when ``keep`` holds this token's published scores, else 0.
    target_of_layer: (L,) int32, the row m of ``keep`` for a target layer, -1 otherwise.
    start_layer: events of layers below it use LRU (the scores may not exist yet there).
    counters: (len(COUNTERS),) int64.
    protect: (2,) int64, see the module text. Created empty when not given.
    """

    keep: torch.Tensor
    valid: torch.Tensor
    target_of_layer: torch.Tensor
    start_layer: int
    counters: torch.Tensor
    protect: torch.Tensor | None = None
    global_rule: bool = False
    admit_gate: bool = True
    admit_margin: float = 0.0
    use_victim_queue: bool = True
    # Track 1 Upgrade 2: row-aware bus_by_rows + non-evicting fetch_scratch + adaptive fetch fraction
    row_weight: float = 0.0
    scratch_slots: int = 0
    scratch_min_rows: int = 2
    fetch_frac: float = 0.0
    max_fetch_override: int = 0
    # Per-pool pre-ranked victim queue (populated by bind_cache + refresh_victims)
    victim_slots: list[torch.Tensor] | None = None
    victim_scores: list[torch.Tensor] | None = None
    victim_cursor: list[torch.Tensor] | None = None
    _pool_first_layer: list[int] | None = None
    _slot_arange: list[torch.Tensor] | None = None
    _pool_of_layer: list[int] | None = None
    _usable_slots: list[int] | None = None
    _zero_f: torch.Tensor | None = None
    _zero_i64: torch.Tensor | None = None
    _key_max: torch.Tensor | None = None

    def bind_cache(self, cache, queue_size: int = 128) -> None:
        """Allocate per-pool pre-ranked victim queues for O(1) eviction in learned_ensure_hybrid."""
        dev = self.keep.device
        num_pools = len(cache.pool_sizes)
        pool_of_layer = list(getattr(cache, "pool_of_layer", [0] * cache.num_layers))
        first_layer = [-1] * num_pools
        for p in range(num_pools):
            for l_idx, lp in enumerate(pool_of_layer):
                if lp == p:
                    first_layer[p] = l_idx
                    break
        self._pool_of_layer = pool_of_layer
        self._pool_first_layer = first_layer
        self.victim_slots = []
        self.victim_scores = []
        self.victim_cursor = []
        self._slot_arange = []
        self._usable_slots = []
        for p, sz in enumerate(cache.pool_sizes):
            sc = min(max(0, int(self.scratch_slots)), max(0, int(sz) - 16))
            usable = int(sz) - sc
            self._usable_slots.append(usable)
            q = min(queue_size, max(1, usable))
            self.victim_slots.append(torch.full((q,), -1, dtype=torch.int32, device=dev))
            self.victim_scores.append(torch.zeros((q,), dtype=torch.float32, device=dev))
            # Start cursor at Q so before first refresh_victims() it falls back cleanly to full scan
            self.victim_cursor.append(torch.full((1,), q, dtype=torch.int32, device=dev))
            self._slot_arange.append(torch.arange(usable, dtype=torch.int64, device=dev))
        self._zero_f = torch.zeros((), dtype=torch.float32, device=dev)
        self._zero_i64 = torch.zeros((), dtype=torch.int64, device=dev)
        self._key_max = torch.tensor(0x7FFFFFFFFFFFFFFF, dtype=torch.int64, device=dev)

    def refresh_victims(self, cache) -> None:
        """Compute top-Q coldest evictable slots per pool once per verify step (CUDA-graph safe)."""
        if not self.use_victim_queue or self.victim_slots is None or self._pool_first_layer is None:
            return
        E = int(self.keep.shape[1])
        keep_flat = self.keep.view(-1)
        p0, p1 = self.protect[0], self.protect[1]
        for p, fl in enumerate(self._pool_first_layer):
            if fl < 0:
                continue
            owner, u0 = cache.pool_state(fl)
            usable = self._usable_slots[p] if self._usable_slots is not None else int(owner.numel())
            owner = owner[:usable]
            u0 = u0[:usable]
            Q = int(self.victim_slots[p].numel())
            owned = owner >= 0
            safe_owner = owner.clamp_min(0)
            owner_layer = safe_owner // E
            owner_expert = safe_owner % E
            target = self.target_of_layer[owner_layer]
            scored = owned & (target >= 0)
            flat_idx = (target.clamp_min(0) * E + owner_expert).long()
            score = torch.where(scored, keep_flat[flat_idx], self._zero_f)
            score_q = torch.where(scored, (score.clamp(0.0, 1.0) * 32766.0 + 1.0).to(torch.int64), self._zero_i64)
            u_low = (u0 & 0xFFFFFFFF).to(torch.int64)
            prot = (u0 > p0) & (u0 <= p1)
            key = torch.where(prot, self._key_max, (score_q << 47) | (u_low << 15) | self._slot_arange[p])
            _, top_idx = torch.topk(key, k=Q, largest=False, sorted=True)
            self.victim_slots[p].copy_(top_idx.to(torch.int32))
            self.victim_scores[p].copy_(score[top_idx])
            self.victim_cursor[p].zero_()

    def __post_init__(self) -> None:
        M, E = self.keep.shape
        problems = []
        if self.keep.dtype != torch.float32 or not self.keep.is_contiguous():
            problems.append(f'keep must be contiguous float32, got {self.keep.dtype}')
        if self.valid.dtype != torch.int32 or self.valid.numel() != 1:
            problems.append('valid must be one int32')
        if self.target_of_layer.dtype != torch.int32:
            problems.append('target_of_layer must be int32')
        rows = sorted(r for r in self.target_of_layer.tolist() if r >= 0)
        if rows != list(range(M)):
            problems.append(f'target_of_layer must map each keep row 0..{M - 1} exactly once, got {rows}')
        if self.start_layer < 0:
            problems.append(f'start_layer {self.start_layer} < 0')
        if self.counters.dtype != torch.int64 or self.counters.numel() != len(COUNTERS):
            problems.append(f'counters must be {len(COUNTERS)} int64')
        if self.protect is None:
            self.protect = torch.zeros(2, dtype=torch.int64, device=self.keep.device)
        if self.protect.dtype != torch.int64 or self.protect.numel() != 2:
            problems.append('protect must be two int64')
        if problems:
            raise ValueError('learned eviction: ' + '; '.join(problems))


@triton.jit
def _gather(vec, idx, lanes):
    """vec[idx] for a small register vector: one lane matches, the others add 0."""
    return tl.sum(tl.where(lanes == idx, vec, 0))


@triton.jit(do_not_specialize=['K', 'num_cached', 'id_base', 'gate', 'E', 'M'])
def _learned_ensure_kernel(
    query_ptr, slot_of_id_ptr, id_of_slot_ptr, usage_ptr, step_ptr,
    out_ptr, src_ptr, dst_ptr, num_copy_ptr, stats_ptr,
    keep_ptr, valid_ptr, target_of_layer_ptr, counters_ptr, protect_ptr,
    K, num_cached, id_base, gate, E, M,
    BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr, SLOT_BITS: tl.constexpr,
    USAGE_MAX: tl.constexpr, COLLECT_STATS: tl.constexpr, GLOBAL: tl.constexpr = False,
):
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)

    # Phase 1, as flashlib lru_ensure._phase1: dedup the query, stamp hits, rank the misses by id.
    k = tl.arange(0, BLOCK_K)
    kmask = k < K
    q = tl.load(query_ptr + k, mask=kmask, other=-1) + id_base
    s = tl.load(slot_of_id_ptr + q, mask=kmask, other=-1)
    hit = kmask & (s >= 0)
    miss = kmask & (s == -1)
    same = (q[:, None] == q[None, :]) & (k[:, None] > k[None, :]) & kmask[:, None] & kmask[None, :]
    first = kmask & (tl.sum(same.to(tl.int32), axis=1) == 0)
    first_miss = miss & first
    rank = tl.sum(((q[None, :] < q[:, None]) & first_miss[None, :]).to(tl.int32), axis=1)
    num_missing = tl.sum(first_miss.to(tl.int32))
    tl.store(num_copy_ptr, num_missing.to(tl.int64))
    tl.store(usage_ptr + s, step, mask=hit)
    out = tl.where(hit, s, -1)

    if num_missing > 0:
        # The hit stamp above is a scatter store; the bulk load below must see it (see the same
        # fence in flashlib _lru_ensure_kernel: without it a just-hit slot can be evicted).
        tl.debug_barrier()
        c = tl.arange(0, BLOCK_C)
        cmask = c < num_cached
        u0 = tl.load(usage_ptr + c, mask=cmask, other=USAGE_MAX)
        evictable = cmask & (u0 != step) & ~((u0 > tl.load(protect_ptr)) & (u0 <= tl.load(protect_ptr + 1)))
        umax = tl.full([BLOCK_C], USAGE_MAX, u0.dtype)
        u = tl.where(evictable, u0, umax)

        use_scores = gate != 0
        if use_scores:
            use_scores = tl.load(valid_ptr) != 0
        batch = tl.full([BLOCK_K], -1, tl.int32)
        if use_scores and GLOBAL:
            # Single-pass packed (score_q [15b], usage [32b], slot [15b]) argmin: 3x fewer reductions than LRU + 2x min.
            owner = tl.load(id_of_slot_ptr + c, mask=cmask, other=-1)
            owned = cmask & (owner >= 0)
            target = tl.load(target_of_layer_ptr + tl.where(owned, owner // E, 0), mask=owned, other=-1)
            scored = evictable & (target >= 0)
            score = tl.load(keep_ptr + target * E + tl.where(owned, owner % E, 0), mask=scored, other=0.0)
            score_q = tl.where(scored, (tl.minimum(tl.maximum(score, 0.0), 1.0) * 32766.0 + 1.0).to(tl.int64), 0)
            u_low = (u0 & 0xFFFFFFFF).to(tl.int64)
            key = tl.where(evictable, (score_q << 47) | (u_low << 15) | c.to(tl.int64), 0x7FFFFFFFFFFFFFFF)
            for i in tl.range(num_missing):
                v = tl.argmin(key, axis=0).to(tl.int32)
                batch = tl.where(k == i, v, batch)
                key = tl.where(c == v, 0x7FFFFFFFFFFFFFFF, key)
            tl.atomic_add(counters_ptr, tl.full((), 1, tl.int64))
            tl.debug_barrier()
        else:
            # Step 2: the global LRU batch. tl.argmin returns the lowest index among equal minima,
            # so the order is (usage, slot), as in lru_ensure and the replay.
            for i in tl.range(num_missing):
                v = tl.argmin(u, axis=0).to(tl.int32)
                batch = tl.where(k == i, v, batch)
                u = tl.where(c == v, umax, u)

            if use_scores:
                in_batch = k < num_missing
                owner = tl.load(id_of_slot_ptr + c, mask=cmask, other=-1)
                # Integer division truncates toward zero, so an empty slot (-1) needs its own branch.
                owner_layer = tl.where(owner >= 0, owner // E, -1)
                owner_expert = tl.where(owner >= 0, owner % E, 0)
                b_owner = tl.load(id_of_slot_ptr + batch, mask=in_batch, other=-1)
                b_layer = tl.where(b_owner >= 0, b_owner // E, -1)
                b_target = tl.load(target_of_layer_ptr + b_layer, mask=in_batch & (b_layer >= 0), other=-1)
                packed = (u0.to(tl.int64) << SLOT_BITS) | c.to(tl.int64)
                KEY_MAX: tl.constexpr = 0x7FFFFFFFFFFFFFFF
                # Loop-carried values must be tensors in Triton, not Python ints.
                reranked = tl.full((), 0, tl.int32)
                rescued_total = tl.full((), 0, tl.int32)
                new_batch = batch
                for m in tl.range(M):
                    is_t = in_batch & (b_target == m)
                    quota = tl.sum(is_t.to(tl.int32))
                    if quota > 0:
                        t_layer = tl.max(tl.where(is_t, b_layer, -1))
                        cand = evictable & (owner_layer == t_layer)
                        score = tl.load(keep_ptr + m * E + owner_expert, mask=cand, other=0.0)
                        # Step 3: quota slots by (keep score, usage, slot).
                        sel = tl.full([BLOCK_K], -1, tl.int32)
                        for j in tl.range(quota):
                            sc = tl.where(cand, score, float('inf'))
                            low = tl.min(sc)
                            best = tl.min(tl.where(cand & (sc == low), packed, KEY_MAX))
                            v = (best & ((1 << SLOT_BITS) - 1)).to(tl.int32)
                            sel = tl.where(k == j, v, sel)
                            cand = cand & (c != v)
                        # The j-th batch position owned by m (in position order) takes sel[j].
                        before = tl.sum((is_t[None, :] & (k[None, :] < k[:, None])).to(tl.int32), axis=1)
                        taken = tl.sum(tl.where(before[:, None] == k[None, :], sel[None, :], 0), axis=1)
                        new_batch = tl.where(is_t, taken, new_batch)
                        # Step 4: clock swap between rescued and donor slots.
                        sel_ok = k < quota
                        ord_slots = tl.where(is_t, batch, -1)
                        ord_in_sel = tl.sum(((ord_slots[:, None] == sel[None, :]) & sel_ok[None, :]).to(tl.int32), 1) > 0
                        sel_in_ord = tl.sum(((sel[:, None] == ord_slots[None, :]) & is_t[None, :]).to(tl.int32), 1) > 0
                        rescued = is_t & ~ord_in_sel
                        donor = sel_ok & ~sel_in_ord
                        r_slot = tl.where(rescued, batch, 0)
                        d_slot = tl.where(donor, sel, 0)
                        r_use = tl.load(usage_ptr + r_slot, mask=rescued, other=0)
                        d_use = tl.load(usage_ptr + d_slot, mask=donor, other=0)
                        r_key = tl.where(rescued, (r_use.to(tl.int64) << SLOT_BITS) | r_slot.to(tl.int64), KEY_MAX)
                        d_key = tl.where(donor, (d_use.to(tl.int64) << SLOT_BITS) | d_slot.to(tl.int64), KEY_MAX)
                        r_rank = tl.sum((r_key[None, :] < r_key[:, None]).to(tl.int32), axis=1)
                        d_rank = tl.sum((d_key[None, :] < d_key[:, None]).to(tl.int32), axis=1)
                        # Rescued i takes the usage of the donor with the same rank.
                        swap_use = tl.sum(tl.where((d_rank[None, :] == r_rank[:, None]) & donor[None, :],
                                                   d_use[None, :], 0), axis=1)
                        # Every donor is read above before any rescued slot is written (disjoint slots).
                        tl.debug_barrier()
                        tl.store(usage_ptr + r_slot, swap_use.to(u0.dtype), mask=rescued)
                        reranked += 1
                        rescued_total += tl.sum(rescued.to(tl.int32))
                batch = new_batch
                ci = tl.arange(0, 4)
                cv = tl.where(ci == 0, 1, tl.where(ci == 1, reranked, rescued_total))
                tl.atomic_add(counters_ptr + ci, cv.to(tl.int64), mask=ci < 3)
                tl.debug_barrier()

        # Step 5: install, exactly as the lru_ensure sequential loop does.
        for i in tl.range(num_missing):
            victim = _gather(batch, i, k)
            old = tl.load(id_of_slot_ptr + victim)
            if old >= 0:
                tl.store(slot_of_id_ptr + old, -1)
            e = tl.sum(tl.where((rank == i) & first_miss, q, 0))
            tl.store(id_of_slot_ptr + victim, e)
            tl.store(slot_of_id_ptr + e, victim)
            tl.store(usage_ptr + victim, step)
            tl.store(dst_ptr + i, victim)
            tl.store(src_ptr + i, e - id_base)
            out = tl.where((rank == i) & miss, victim, out)

    tl.store(out_ptr + k, out, mask=kmask)
    if COLLECT_STATS:
        si = tl.arange(0, 4)
        sv = tl.where(si == 0, tl.sum(first.to(tl.int32)), tl.where(si == 1, num_missing, 1))
        tl.atomic_add(stats_ptr + si, sv.to(tl.int64), mask=si < 3)


def learned_ensure(cache, layer_id: int, expert_ids: torch.Tensor, rule: LearnedEvict) -> None:
    """Drop-in for ``lru_ensure`` in ``ensure_experts``: same maps, plan and in-place rewrite."""
    query = expert_ids.view(-1)
    k = query.numel()
    id_of_slot, usage = cache.pool_state(layer_id)
    num_cached = id_of_slot.numel()
    assert query.dtype == torch.int32 and query.is_contiguous()
    assert usage.dtype == cache.step.dtype == torch.int64
    block_c = max(2, triton.next_power_of_2(num_cached))
    slot_bits = block_c.bit_length() - 1
    stats = cache.lru_stats[layer_id] if cache.collect_stats else None
    _learned_ensure_kernel[(1,)](
        query, cache.slot_for_id.view(-1), id_of_slot, usage, cache.step,
        query, cache.src_indices, cache.evict_slots, cache.num_indices,
        stats if stats is not None else cache.num_indices,
        rule.keep, rule.valid, rule.target_of_layer, rule.counters, rule.protect,
        k, num_cached, layer_id * cache.num_experts, int(layer_id >= rule.start_layer),
        cache.num_experts, rule.keep.shape[0],
        BLOCK_K=max(2, triton.next_power_of_2(k)), BLOCK_C=block_c, SLOT_BITS=slot_bits,
        USAGE_MAX=torch.iinfo(torch.int64).max, COLLECT_STATS=stats is not None, GLOBAL=rule.global_rule,
        num_warps=8 if block_c >= 2048 else 4,
    )


@triton.jit(do_not_specialize=['K', 'num_cached', 'id_base', 'layer_id', 'gate', 'E', 'M', 'max_fetch', 'Q', 'admit_margin', 'row_weight', 'scratch_slots', 'scratch_min_rows', 'fetch_frac'])
def _learned_ensure_hybrid_kernel(
    query_ptr, weights_ptr, slot_of_id_ptr, id_of_slot_ptr, usage_ptr, step_ptr,
    out_ptr, gpu_w_ptr, cpu_ids_ptr, src_ptr, dst_ptr, num_copy_ptr,
    keep_ptr, valid_ptr, target_of_layer_ptr, counters_ptr, protect_ptr,
    v_slots_ptr, v_scores_ptr, v_cursor_ptr,
    K, num_cached, id_base, layer_id, gate, E, M, max_fetch, Q, admit_margin,
    row_weight, scratch_slots, scratch_min_rows, fetch_frac,
    BLOCK_K: tl.constexpr, BLOCK_C: tl.constexpr, SLOT_BITS: tl.constexpr,
    USAGE_MAX: tl.constexpr, USE_QUEUE: tl.constexpr = False, ADMIT_GATE: tl.constexpr = True,
    CLAMP: tl.constexpr = True,
):
    """3-way learned-hybrid ensure with O(1) victim queue, row-aware priority, and non-evicting fetch_scratch:
    - Ranks up to `eff_fetch` misses by `(row_cnt - 1) * row_weight + keep_score` (bus_by_rows + Belady).
    - Hot misses passing ADMIT_GATE evict the coldest permanent victim slot in O(1).
    - Cold multi-row misses (`row_cnt >= scratch_min_rows`) rejected by ADMIT_GATE stage into
      non-evicting tail scratch slots `[num_cached .. num_cached + scratch_slots - 1]` so the GPU
      computes all their rows over 1 PCIe transfer without evicting any learned-cache resident.
    - Remaining cold misses stay on the CPU lane with zero PCIe copy and zero eviction.
    """
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)

    k = tl.arange(0, BLOCK_K)
    kmask = k < K
    q = tl.load(query_ptr + k, mask=kmask, other=-1) + id_base
    w = tl.load(weights_ptr + k, mask=kmask, other=0.0)
    s = tl.load(slot_of_id_ptr + q, mask=kmask, other=-1)
    hit = kmask & (s >= 0)
    miss = kmask & (s == -1)
    eq_all = (q[:, None] == q[None, :]) & kmask[:, None] & kmask[None, :]
    same = eq_all & (k[:, None] > k[None, :])
    first = kmask & (tl.sum(same.to(tl.int32), axis=1) == 0)
    first_miss = miss & first
    row_cnt = tl.sum(eq_all.to(tl.int32), axis=1)
    tl.store(usage_ptr + s, step, mask=hit)
    out = tl.where(hit, s, -1)

    use_scores = gate != 0
    if use_scores:
        use_scores = tl.load(valid_ptr) != 0

    n_unique_miss = tl.sum(first_miss.to(tl.int32))
    eff_fetch = max_fetch
    if fetch_frac > 0.0:
        dyn = (n_unique_miss.to(tl.float32) * fetch_frac + 0.5).to(tl.int32)
        eff_fetch = tl.where(n_unique_miss > 0, tl.minimum(max_fetch, tl.maximum(1, dyn)), 0)

    # Rank up to eff_fetch highest-priority unique misses into pick_rank (0..num_cand-1).
    pick_rank = tl.full([BLOCK_K], -1, tl.int32)
    num_cand = tl.full((), 0, tl.int32)
    m_score = tl.full([BLOCK_K], 1.0, tl.float32)
    has_layer_scores = tl.full((), 0, tl.int32)

    if eff_fetch > 0:
        cand_k = first_miss
        if use_scores:
            t_m = tl.load(target_of_layer_ptr + layer_id)
            if t_m >= 0:
                has_layer_scores = tl.full((), 1, tl.int32)
                local_e = tl.where(first_miss, q - id_base, 0)
                m_score = tl.load(keep_ptr + t_m * E + local_e, mask=first_miss, other=-1.0)
                prio = m_score + (row_cnt - 1).to(tl.float32) * row_weight
                for i in tl.range(max_fetch):
                    if (i < eff_fetch) & (tl.sum(cand_k.to(tl.int32)) > 0):
                        sc = tl.where(cand_k, prio, -float('inf'))
                        hi = tl.max(sc)
                        best_q = tl.min(tl.where(cand_k & (sc == hi), q, 0x7FFFFFFF))
                        pick = cand_k & (q == best_q)
                        pick_rank = tl.where(pick, i, pick_rank)
                        cand_k = cand_k & ~pick
                        num_cand += 1
            else:
                prio = (row_cnt - 1).to(tl.float32) * row_weight
                for i in tl.range(max_fetch):
                    if (i < eff_fetch) & (tl.sum(cand_k.to(tl.int32)) > 0):
                        sc = tl.where(cand_k, prio, -float('inf'))
                        hi = tl.max(sc)
                        best_q = tl.min(tl.where(cand_k & (sc == hi), q, 0x7FFFFFFF))
                        pick = cand_k & (q == best_q)
                        pick_rank = tl.where(pick, i, pick_rank)
                        cand_k = cand_k & ~pick
                        num_cand += 1
        else:
            prio = (row_cnt - 1).to(tl.float32) * row_weight
            for i in tl.range(max_fetch):
                if (i < eff_fetch) & (tl.sum(cand_k.to(tl.int32)) > 0):
                    sc = tl.where(cand_k, prio, -float('inf'))
                    hi = tl.max(sc)
                    best_q = tl.min(tl.where(cand_k & (sc == hi), q, 0x7FFFFFFF))
                    pick = cand_k & (q == best_q)
                    pick_rank = tl.where(pick, i, pick_rank)
                    cand_k = cand_k & ~pick
                    num_cand += 1

    admitted_mask = tl.zeros([BLOCK_K], dtype=tl.int1)
    num_gpu_miss = tl.full((), 0, tl.int32)
    scratch_used = tl.full((), 0, tl.int32)

    if num_cand > 0:
        tl.debug_barrier()
        p0 = tl.load(protect_ptr)
        p1 = tl.load(protect_ptr + 1)
        used_fast = tl.full((), 0, tl.int32)
        can_stop_early = (row_weight == 0.0) & (scratch_slots <= 0)

        if USE_QUEUE and use_scores:
            cur = tl.load(v_cursor_ptr)
            if cur + 16 <= Q:
                used_fast = tl.full((), 1, tl.int32)
                vi = tl.arange(0, 16)
                v_slot = tl.load(v_slots_ptr + cur + vi)
                v_sc = tl.load(v_scores_ptr + cur + vi)
                v_u = tl.load(usage_ptr + v_slot, mask=(v_slot >= 0), other=USAGE_MAX)
                v_ok = (v_slot >= 0) & (v_u != step) & ~((v_u > p0) & (v_u <= p1))
                cur_adv = tl.full((), 0, tl.int32)
                stopped = tl.full((), 0, tl.int32)
                for i in tl.range(max_fetch):
                    if (i < num_cand) & (stopped == 0):
                        miss_q = tl.sum(tl.where(pick_rank == i, q, 0))
                        miss_sc = tl.sum(tl.where(pick_rank == i, m_score, 0.0))
                        miss_rows = tl.sum(tl.where(pick_rank == i, row_cnt, 0))
                        v_idx = tl.min(tl.where(v_ok, vi, 999))
                        allow = tl.full((), False, tl.int1)
                        cand_slot = tl.full((), -1, tl.int32)
                        if v_idx < 16:
                            cand_slot = tl.sum(tl.where(vi == v_idx, v_slot, 0))
                            cand_vsc = tl.sum(tl.where(vi == v_idx, v_sc, 0.0))
                            allow = (not ADMIT_GATE) | (has_layer_scores == 0) | (cand_vsc <= 0.0) | (miss_sc + admit_margin > cand_vsc)
                        if allow:
                            old = tl.load(id_of_slot_ptr + cand_slot)
                            if old >= 0:
                                tl.store(slot_of_id_ptr + old, -1)
                            tl.store(id_of_slot_ptr + cand_slot, miss_q)
                            tl.store(slot_of_id_ptr + miss_q, cand_slot)
                            tl.store(usage_ptr + cand_slot, step)
                            tl.store(dst_ptr + num_gpu_miss, cand_slot)
                            tl.store(src_ptr + num_gpu_miss, miss_q - id_base)
                            out = tl.where((q == miss_q) & miss, cand_slot, out)
                            admitted_mask = admitted_mask | (pick_rank == i)
                            num_gpu_miss += 1
                            v_ok = v_ok & (vi > v_idx)
                            cur_adv = v_idx + 1
                        elif (scratch_used < scratch_slots) & (miss_rows >= scratch_min_rows):
                            s_dst = num_cached + scratch_used
                            tl.store(dst_ptr + num_gpu_miss, s_dst)
                            tl.store(src_ptr + num_gpu_miss, miss_q - id_base)
                            out = tl.where((q == miss_q) & miss, s_dst, out)
                            admitted_mask = admitted_mask | (pick_rank == i)
                            num_gpu_miss += 1
                            scratch_used += 1
                        elif can_stop_early | (v_idx >= 16):
                            if scratch_slots <= 0:
                                stopped = tl.full((), 1, tl.int32)
                tl.store(v_cursor_ptr, cur + cur_adv)
                tl.atomic_add(counters_ptr, tl.full((), 1, tl.int64))
                tl.debug_barrier()

        if used_fast == 0:
            c = tl.arange(0, BLOCK_C)
            cmask = c < num_cached
            u0 = tl.load(usage_ptr + c, mask=cmask, other=USAGE_MAX)
            evictable = cmask & (u0 != step) & ~((u0 > p0) & (u0 <= p1))
            if use_scores:
                owner = tl.load(id_of_slot_ptr + c, mask=cmask, other=-1)
                owned = cmask & (owner >= 0)
                target = tl.load(target_of_layer_ptr + tl.where(owned, owner // E, 0), mask=owned, other=-1)
                scored = evictable & (target >= 0)
                score = tl.load(keep_ptr + target * E + tl.where(owned, owner % E, 0), mask=scored, other=0.0)
                score_q = tl.where(scored, (tl.minimum(tl.maximum(score, 0.0), 1.0) * 32766.0 + 1.0).to(tl.int64), 0)
                u_low = (u0 & 0xFFFFFFFF).to(tl.int64)
                key = tl.where(evictable, (score_q << 47) | (u_low << 15) | c.to(tl.int64), 0x7FFFFFFFFFFFFFFF)
                stopped = tl.full((), 0, tl.int32)
                for i in tl.range(max_fetch):
                    if (i < num_cand) & (stopped == 0):
                        miss_q = tl.sum(tl.where(pick_rank == i, q, 0))
                        miss_sc = tl.sum(tl.where(pick_rank == i, m_score, 0.0))
                        miss_rows = tl.sum(tl.where(pick_rank == i, row_cnt, 0))
                        v = tl.argmin(key, axis=0).to(tl.int32)
                        cand_vsc = tl.sum(tl.where(c == v, score, 0.0))
                        allow = (not ADMIT_GATE) | (has_layer_scores == 0) | (cand_vsc <= 0.0) | (miss_sc + admit_margin > cand_vsc)
                        if allow:
                            old = tl.load(id_of_slot_ptr + v)
                            if old >= 0:
                                tl.store(slot_of_id_ptr + old, -1)
                            tl.store(id_of_slot_ptr + v, miss_q)
                            tl.store(slot_of_id_ptr + miss_q, v)
                            tl.store(usage_ptr + v, step)
                            tl.store(dst_ptr + num_gpu_miss, v)
                            tl.store(src_ptr + num_gpu_miss, miss_q - id_base)
                            out = tl.where((q == miss_q) & miss, v, out)
                            admitted_mask = admitted_mask | (pick_rank == i)
                            num_gpu_miss += 1
                            key = tl.where(c == v, 0x7FFFFFFFFFFFFFFF, key)
                        elif (scratch_used < scratch_slots) & (miss_rows >= scratch_min_rows):
                            s_dst = num_cached + scratch_used
                            tl.store(dst_ptr + num_gpu_miss, s_dst)
                            tl.store(src_ptr + num_gpu_miss, miss_q - id_base)
                            out = tl.where((q == miss_q) & miss, s_dst, out)
                            admitted_mask = admitted_mask | (pick_rank == i)
                            num_gpu_miss += 1
                            scratch_used += 1
                        elif can_stop_early:
                            stopped = tl.full((), 1, tl.int32)
                tl.atomic_add(counters_ptr, tl.full((), 1, tl.int64))
                tl.debug_barrier()
            else:
                umax = tl.full([BLOCK_C], USAGE_MAX, u0.dtype)
                u = tl.where(evictable, u0, umax)
                for i in tl.range(max_fetch):
                    if i < num_cand:
                        v = tl.argmin(u, axis=0).to(tl.int32)
                        miss_q = tl.sum(tl.where(pick_rank == i, q, 0))
                        old = tl.load(id_of_slot_ptr + v)
                        if old >= 0:
                            tl.store(slot_of_id_ptr + old, -1)
                        tl.store(id_of_slot_ptr + v, miss_q)
                        tl.store(slot_of_id_ptr + miss_q, v)
                        tl.store(usage_ptr + v, step)
                        tl.store(dst_ptr + num_gpu_miss, v)
                        tl.store(src_ptr + num_gpu_miss, miss_q - id_base)
                        out = tl.where((q == miss_q) & miss, v, out)
                        admitted_mask = admitted_mask | (pick_rank == i)
                        num_gpu_miss += 1
                        u = tl.where(c == v, umax, u)

    tl.store(num_copy_ptr, num_gpu_miss.to(tl.int64))
    gpu_miss = miss & (tl.sum(((q[:, None] == q[None, :]) & admitted_mask[None, :]).to(tl.int32), axis=1) > 0)
    is_cpu_route = miss & ~gpu_miss
    tl.store(cpu_ids_ptr + k, tl.where(is_cpu_route, q - id_base, -1), mask=kmask)
    tl.store(gpu_w_ptr + k, tl.where(is_cpu_route, 0.0, w), mask=kmask)
    tl.store(out_ptr + k, tl.where(is_cpu_route, 0 if CLAMP else -1, out), mask=kmask)


def learned_ensure_hybrid(
    cache, layer_id: int, expert_ids: torch.Tensor, weights: torch.Tensor, rule: LearnedEvict,
    max_fetch: int = 2, clamp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """3-way learned-hybrid ensure: O(1) victim queue, row-aware priority, and non-evicting fetch_scratch."""
    query = expert_ids.view(-1)
    w_flat = weights.contiguous().view(-1)
    k = query.numel()
    id_of_slot, usage = cache.pool_state(layer_id)
    total_slots = int(id_of_slot.numel())
    use_q = bool(rule.use_victim_queue and rule.victim_slots is not None and rule._pool_of_layer is not None)
    if rule._usable_slots is not None and rule._pool_of_layer is not None:
        p_idx = rule._pool_of_layer[layer_id]
        num_cached = int(rule._usable_slots[p_idx])
        scratch_slots = total_slots - num_cached
    else:
        scratch_slots = min(max(0, int(rule.scratch_slots)), max(0, total_slots - 16))
        num_cached = total_slots - scratch_slots
    if rule.max_fetch_override > 0:
        max_fetch = int(rule.max_fetch_override)
    assert query.dtype == torch.int32 and query.is_contiguous()
    gpu_w = torch.empty_like(w_flat)
    cpu_ids = torch.empty_like(query)
    block_c = max(2, triton.next_power_of_2(num_cached))
    slot_bits = block_c.bit_length() - 1
    if use_q:
        p_idx = rule._pool_of_layer[layer_id]
        v_slots = rule.victim_slots[p_idx]
        v_scores = rule.victim_scores[p_idx]
        v_cursor = rule.victim_cursor[p_idx]
        q_len = int(v_slots.numel())
    else:
        v_slots = cache.src_indices
        v_scores = rule.keep
        v_cursor = rule.valid
        q_len = 0
    _learned_ensure_hybrid_kernel[(1,)](
        query, w_flat, cache.slot_for_id.view(-1), id_of_slot, usage, cache.step,
        query, gpu_w, cpu_ids, cache.src_indices, cache.evict_slots, cache.num_indices,
        rule.keep, rule.valid, rule.target_of_layer, rule.counters, rule.protect,
        v_slots, v_scores, v_cursor,
        k, num_cached, layer_id * cache.num_experts, layer_id, int(layer_id >= rule.start_layer),
        cache.num_experts, rule.keep.shape[0], int(max_fetch), q_len, float(rule.admit_margin),
        float(rule.row_weight), int(scratch_slots), int(rule.scratch_min_rows), float(rule.fetch_frac),
        BLOCK_K=max(2, triton.next_power_of_2(k)), BLOCK_C=block_c, SLOT_BITS=slot_bits,
        USAGE_MAX=torch.iinfo(torch.int64).max,
        USE_QUEUE=use_q, ADMIT_GATE=bool(rule.admit_gate), CLAMP=bool(clamp),
        num_warps=4 if use_q else (8 if block_c >= 2048 else 4),
    )
    return expert_ids, gpu_w.view_as(weights), cpu_ids.view_as(expert_ids)
