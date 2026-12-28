"""Unit tests for Patch E: Auto-Calibrated Deadline-Aware CPU/PCIe Split."""
from __future__ import annotations

import pytest
import torch

from freetoken.moe.auto_split import (
    build_auto_split_table,
    build_pcie_lut,
    fit_cpu_cost_model,
    robust_trim_median,
)
from freetoken.moe.learned_evict import LearnedEvict, learned_ensure_hybrid

_NEED_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class _DummyHybridCache:
    def __init__(self, L: int, E: int, pool_size: int, dev: torch.device):
        self.num_layers = L
        self.num_experts = E
        self.pool_sizes = [pool_size]
        self.pool_of_layer = [0] * L
        self.slot_for_id = torch.full((L, E), -1, dtype=torch.int32, device=dev)
        self.id_of_slot = torch.full((pool_size,), -1, dtype=torch.int32, device=dev)
        self.usage = torch.zeros((pool_size,), dtype=torch.int64, device=dev)
        self.step = torch.zeros((), dtype=torch.int64, device=dev)
        self.src_indices = torch.zeros((E,), dtype=torch.int32, device=dev)
        self.evict_slots = torch.zeros((E,), dtype=torch.int32, device=dev)
        self.num_indices = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.collect_stats = False
        self.hybrid_fetch_fraction = None

    def pool_state(self, layer_id: int):
        return self.id_of_slot, self.usage


def _assert_invariants(
    cache: _DummyHybridCache,
    rule: LearnedEvict,
    orig_q: torch.Tensor,
    orig_w: torch.Tensor,
    gpu_slots: torch.Tensor,
    gpu_w: torch.Tensor,
    cpu_ids: torch.Tensor,
    *,
    num_cached: int,
    clamp: bool = False,
    active_rows: int | None = None,
) -> list[int]:
    L, E = cache.num_layers, cache.num_experts
    slot_for_id = cache.slot_for_id.cpu()
    id_of_slot = cache.id_of_slot.cpu()

    # Scratch tail never registered in maps.
    assert (id_of_slot[num_cached:] == -1).all()
    assert (slot_for_id < num_cached).all()

    # Exact bijective inverse between slot_for_id and id_of_slot[:num_cached].
    for s in range(num_cached):
        gid = int(id_of_slot[s].item())
        if gid >= 0:
            l, e = divmod(gid, E)
            assert int(slot_for_id[l, e].item()) == s
    for l in range(L):
        for e in range(E):
            s = int(slot_for_id[l, e].item())
            if s >= 0:
                assert 0 <= s < num_cached
                assert int(id_of_slot[s].item()) == l * E + e

    # Exactly one copy per fetched unique expert ID.
    n_copy = int(cache.num_indices.item())
    fetched_src = cache.src_indices[:n_copy].cpu().tolist()
    assert len(fetched_src) == len(set(fetched_src)), f"duplicate copies: {fetched_src}"

    # Partition invariant: every active route runs on exactly one lane (GPU XOR CPU).
    oq = orig_q.cpu()
    ow = orig_w.cpu()
    gs = gpu_slots.cpu()
    gw = gpu_w.cpu()
    ci = cpu_ids.cpu()
    rows, top_k = oq.shape
    for r in range(rows):
        row_active = active_rows is None or r < active_rows
        for c in range(top_k):
            eid = int(oq[r, c].item())
            if eid < 0 or not row_active:
                assert int(ci[r, c].item()) == -1
                assert float(gw[r, c].item()) == 0.0
                assert int(gs[r, c].item()) == (0 if clamp else -1)
                continue
            on_cpu = int(ci[r, c].item()) >= 0
            on_gpu = (int(gs[r, c].item()) >= 0) if not clamp else (float(gw[r, c].item()) > 0.0)
            assert on_cpu ^ on_gpu, f"route ({r},{c}) eid={eid}: on_cpu={on_cpu}, on_gpu={on_gpu}"
            if on_cpu:
                assert int(ci[r, c].item()) == eid
                assert float(gw[r, c].item()) == 0.0
                assert int(gs[r, c].item()) == (0 if clamp else -1)
            else:
                assert int(ci[r, c].item()) == -1
                assert float(gw[r, c].item()) == pytest.approx(float(ow[r, c].item()))
                assert 0 <= int(gs[r, c].item()) < cache.pool_sizes[0]
    return fetched_src


def _make_setup(
    *,
    use_queue: bool = True,
    admit_gate: bool = True,
    scratch_slots: int = 4,
    valid: int = 1,
    p_per_f: int = 25,
    c_per_r: int = 10,
    max_f: int = 16,
    max_u: int = 32,
    max_r: int = 32,
):
    dev = torch.device("cuda")
    L, E = 2, 32
    POOL = 16 + scratch_slots
    cache = _DummyHybridCache(L, E, POOL, dev)
    # Seed all 16 permanent slots: 8 in layer 0 (ids 0..7) and 8 in layer 1 (ids 0..7).
    for s in range(8):
        cache.id_of_slot[s] = s
        cache.slot_for_id[0, s] = s
        cache.usage[s] = 10 + s
        cache.id_of_slot[8 + s] = E + s
        cache.slot_for_id[1, s] = 8 + s
        cache.usage[8 + s] = 10 + s

    keep = torch.full((L, E), 0.80, dtype=torch.float32, device=dev)
    keep[0, 0] = 0.50  # coldest resident in layer 0
    keep[0, 1] = 0.55

    p_lut = [p_per_f * f for f in range(max_f + 1)]
    table = build_auto_split_table(
        p_lut,
        lambda u, r: float(c_per_r * r) if u > 0 else 0.0,
        max_u=max_u,
        max_r=max_r,
        device=dev,
    )
    rule = LearnedEvict(
        keep=keep,
        valid=torch.tensor([valid], dtype=torch.int32, device=dev),
        target_of_layer=torch.arange(L, dtype=torch.int32, device=dev),
        start_layer=0,
        counters=torch.zeros((3,), dtype=torch.int64, device=dev),
        global_rule=True,
        admit_gate=admit_gate,
        admit_margin=0.0,
        use_victim_queue=use_queue,
        row_weight=0.0,
        scratch_slots=scratch_slots,
        scratch_min_rows=2,
        fetch_frac=0.0,
        max_fetch_override=0,
        auto_split_tables=[table, table],
    )
    rule.bind_cache(cache, queue_size=16)
    rule.refresh_victims(cache)
    num_cached = int(rule._usable_slots[0])
    return cache, rule, num_cached


def test_fit_cpu_cost_model_and_pcie_lut():
    # Exact recovery of C(U, R) = 5000 + 20000*U + 4000*(R - U)
    samples = [
        (1, 1, 25000.0),
        (4, 4, 85000.0),
        (8, 8, 165000.0),
        (1, 5, 41000.0),
        (4, 20, 149000.0),
    ]
    fit = fit_cpu_cost_model(samples)
    assert fit is not None
    b, a, d = fit
    assert b == pytest.approx(5000.0, rel=1e-4)
    assert a == pytest.approx(20000.0, rel=1e-4)
    assert d == pytest.approx(4000.0, rel=1e-4)

    # Nonnegative active-set boundary: true d=0 with slight negative noise should clamp d=0 cleanly.
    fit_b = fit_cpu_cost_model([(1, 1, 10000.0), (4, 4, 40000.0), (1, 4, 9900.0), (4, 16, 39900.0)])
    assert fit_b is not None
    assert all(v >= 0.0 for v in fit_b)
    assert fit_b[2] == 0.0

    # Degenerate inputs return None.
    assert fit_cpu_cost_model([]) is None
    assert fit_cpu_cost_model([(1, 1, -5.0)]) is None
    assert fit_cpu_cost_model([(2, 1, 100.0)]) is None

    # PCIe LUT subtracts f=0 baseline, enforces monotonicity, interpolates, and extrapolates.
    lut = build_pcie_lut({0: 1000.0, 1: 3500.0, 2: 6000.0, 4: 11000.0}, max_f=6)
    assert lut == [0, 2500, 5000, 7500, 10000, 12500, 15000]
    assert build_pcie_lut({1: 3500.0}, max_f=4) is None
    assert build_pcie_lut({0: 1000.0, 1: 1000.0}, max_f=4) is None


@_NEED_CUDA
@pytest.mark.parametrize("use_queue", [True, False])
@pytest.mark.parametrize("valid", [1, 0])
def test_auto_split_deadline_cases(use_queue: bool, valid: int):
    """Exact Astra test matrix under C(U, R)=10*R, P(f)=25*f across queue, scan, and unscored."""
    dev = torch.device("cuda")

    # 1) [3, 1]: miss 10 appears 3x, miss 11 appears 1x -> fetch triple (10) ONLY.
    cache, rule, num_cached = _make_setup(use_queue=use_queue, valid=valid)
    q = torch.tensor([[10, 1], [10, 11], [10, 2], [3, 4]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == [10]

    # 2) [1, 1]: two single-row misses -> C=20 < P[1]=25 -> fetch ZERO.
    cache, rule, num_cached = _make_setup(use_queue=use_queue, valid=valid)
    q = torch.tensor([[10, 1], [11, 2]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == []

    # 3) [2, 1]: one double (12) + one single (13) -> max(25,10)=25 < 30 -> fetch ONE (12).
    cache, rule, num_cached = _make_setup(use_queue=use_queue, valid=valid)
    q = torch.tensor([[12, 1], [12, 13]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == [12]

    # 4) [5]: one 5-row miss -> max(25,0)=25 < 50 -> fetch ONE (14).
    cache, rule, num_cached = _make_setup(use_queue=use_queue, valid=valid)
    q = torch.tensor([[14, 1], [14, 2], [14, 3], [14, 4], [14, 5]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == [14]

    # 5) All hits -> fetch ZERO.
    cache, rule, num_cached = _make_setup(use_queue=use_queue, valid=valid)
    q = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == []

    # 6) Exact tied singleton: C(1, 1) == P[1] == 25 -> strict `<` must fetch ZERO and keep on CPU.
    cache, rule, num_cached = _make_setup(use_queue=use_queue, valid=valid, p_per_f=25, c_per_r=25)
    q = torch.tensor([[10, 1]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == []
    assert int(ci[0, 0].item()) == 10


@_NEED_CUDA
def test_auto_split_ties_and_keep_ordering():
    dev = torch.device("cuda")
    # Two doubles [2, 2]: total R=4, C=40. Fetching 1 drops R to 2 -> max(25, 20)=25 < 40.
    # Fetching 2 would have P[2]=50 >= 25 -> fetches exactly ONE (highest keep, tie -> smaller ID).
    cache, rule, num_cached = _make_setup(use_queue=True)
    rule.keep[0, 15] = 0.70
    rule.keep[0, 12] = 0.90
    q = torch.tensor([[15, 12], [15, 12]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == [12]

    # Exact tie on (r=2, keep=0.80): smaller expert ID (11 < 18) must win.
    cache, rule, num_cached = _make_setup(use_queue=True)
    rule.keep[0, 18] = 0.80
    rule.keep[0, 11] = 0.80
    q = torch.tensor([[18, 11], [18, 11]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == [11]


@_NEED_CUDA
def test_auto_split_inactive_duplicates_and_neg_lanes():
    dev = torch.device("cuda")
    # CONF_STOP scenario: row 0 has misses [10, 11], duplicated into inactive rows 1..3 while active_rows=1.
    # Without active_rows awareness, [10, 11] would look like [4, 4] and fetch!
    # With active_rows=1, true active misses are [1, 1] (C=20 < P[1]=25) -> MUST fetch ZERO!
    cache, rule, num_cached = _make_setup(use_queue=True)
    rule.active_rows = torch.tensor([1], dtype=torch.int64, device=dev)
    rule.verify_rows = 4
    q = torch.tensor([[10, 11], [10, 11], [10, 11], [10, 11]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached, active_rows=1)
    assert fetched == []
    assert (ci[1:] == -1).all()

    # Now set active_rows=3: misses [10, 11] become [3, 3] (R=6, C=60 -> fetching 1 gives max(25,30)=30 < 60,
    # fetching 2 gives max(50,0)=50 >= 30) -> MUST fetch exactly ONE (smaller ID 10).
    rule.active_rows.fill_(3)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached, active_rows=3)
    assert fetched == [10]
    assert (ci[3:] == -1).all()

    # Explicit -1 inactive entries mixed with valid routes.
    cache, rule, num_cached = _make_setup(use_queue=True)
    q2 = torch.tensor([[10, -1], [10, -1], [-1, 1]], dtype=torch.int32, device=dev)
    w2 = torch.full_like(q2, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q2.clone(), w2, rule, max_fetch=8, clamp=False)
    # Only active miss is 10 with r=2 (C=20 < P[1]=25) -> fetch ZERO, -1 lanes untouched!
    fetched = _assert_invariants(cache, rule, q2, w2, gs, gw, ci, num_cached=num_cached)
    assert fetched == []


@_NEED_CUDA
@pytest.mark.parametrize("use_queue", [True, False])
def test_auto_split_gate_rejection_then_later_admission(use_queue: bool):
    dev = torch.device("cuda")
    # scratch_slots=0 so cold candidate 10 (r=3, keep=0.10) is rejected by ADMIT_GATE (victim keep=0.50),
    # consumes NO victim, and later candidate 11 (r=2, keep=0.95) is admitted cleanly!
    cache, rule, num_cached = _make_setup(use_queue=use_queue, admit_gate=True, scratch_slots=0)
    rule.keep[0, 10] = 0.10
    rule.keep[0, 11] = 0.95
    rule.refresh_victims(cache)
    q = torch.tensor([[10, 11], [10, 11], [10, 1]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == [11]
    # Coldest victim (slot 0, expert 0) was evicted for expert 11, not consumed by rejected 10.
    assert cache.slot_for_id[0, 11].item() == 0
    assert cache.slot_for_id[0, 0].item() == -1
    assert cache.slot_for_id[0, 10].item() == -1


@_NEED_CUDA
@pytest.mark.parametrize("use_queue", [True, False])
@pytest.mark.parametrize("valid", [1, 0])
def test_auto_split_exhausted_scratch_and_all_protected_victims(use_queue: bool, valid: int):
    dev = torch.device("cuda")
    # All permanent slots protected (usage in 10..17, protect=[0, 100]), scratch_slots=1.
    # Two triples [3, 3] with C=10R, P=15f -> deadline wants BOTH fetched (60 -> 30 -> 30? Wait: P[1]=15, C=30 -> 30; P[2]=30 -> 30 not < 30).
    # Use P=10*f so deadline wants BOTH fetched (60 -> max(10,30)=30 -> max(20,0)=20 < 30).
    # Only 1 scratch slot exists and 0 unprotected victims -> exactly 1 goes to scratch, 2nd goes to CPU!
    cache, rule, num_cached = _make_setup(use_queue=use_queue, valid=valid, scratch_slots=1, p_per_f=10, c_per_r=10)
    rule.protect[0].fill_(0)
    rule.protect[1].fill_(1000)
    rule.refresh_victims(cache)
    snap_slot = cache.slot_for_id.clone()
    snap_id = cache.id_of_slot.clone()

    q = torch.tensor([[10, 11], [10, 11], [10, 11]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=8, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == [10]
    # Zero permanent evictions happened; expert 10 ran in scratch slot num_cached, expert 11 ran on CPU.
    assert torch.equal(cache.slot_for_id, snap_slot)
    assert torch.equal(cache.id_of_slot, snap_id)
    assert gs[:, 0].tolist() == [num_cached, num_cached, num_cached]
    assert ci[:, 1].tolist() == [11, 11, 11]


@_NEED_CUDA
def test_auto_split_cap_zero_and_physical_bounds():
    dev = torch.device("cuda")
    # Explicit cap 0 must fetch ZERO even when max_fetch_override=4 is set.
    cache, rule, num_cached = _make_setup(use_queue=True)
    rule.max_fetch_override = 4
    q = torch.tensor([[14, 1], [14, 2], [14, 3], [14, 4], [14, 5]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=0, clamp=False)
    fetched = _assert_invariants(cache, rule, q, w, gs, gw, ci, num_cached=num_cached)
    assert fetched == []

    # CLI-auto (--moe-hybrid-max-fetch -1) without a bw profile (hybrid_fetch_fraction=None, max_fetch=1)
    # must still use table.max_f instead of capping at engine fallback 1.
    cache, rule, num_cached = _make_setup(use_queue=True, p_per_f=10, c_per_r=10)
    rule.hybrid_cli_auto = True
    cache.hybrid_fetch_fraction = None
    q_auto = torch.tensor([[10, 11], [10, 11], [10, 11]], dtype=torch.int32, device=dev)
    w_auto = torch.full_like(q_auto, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q_auto.clone(), w_auto, rule, max_fetch=1, clamp=False)
    fetched = _assert_invariants(cache, rule, q_auto, w_auto, gs, gw, ci, num_cached=num_cached)
    assert len(fetched) == 2

    # Physical fetch_cap=1 must override max_fetch_override=4.
    cache, rule, num_cached = _make_setup(use_queue=True, p_per_f=10, c_per_r=10)
    rule.max_fetch_override = 4
    q2 = torch.tensor([[10, 11], [10, 11], [10, 11]], dtype=torch.int32, device=dev)
    w2 = torch.full_like(q2, 0.5, dtype=torch.float32)
    gs, gw, ci = learned_ensure_hybrid(cache, 0, q2.clone(), w2, rule, max_fetch=4, clamp=False, fetch_cap=1)
    fetched = _assert_invariants(cache, rule, q2, w2, gs, gw, ci, num_cached=num_cached)
    assert len(fetched) == 1


@_NEED_CUDA
def test_auto_split_cuda_graph_replay_with_changing_counts():
    dev = torch.device("cuda")
    cache, rule, num_cached = _make_setup(use_queue=True, scratch_slots=4, p_per_f=25, c_per_r=10)
    rule.active_rows = torch.tensor([5], dtype=torch.int64, device=dev)
    rule.verify_rows = 5

    q_in = torch.zeros((5, 2), dtype=torch.int32, device=dev)
    q_work = torch.zeros_like(q_in)
    w_in = torch.full((5, 2), 0.5, dtype=torch.float32, device=dev)
    out_slots = torch.empty_like(q_in)
    out_w = torch.empty_like(w_in)
    out_cpu = torch.empty_like(q_in)

    # Warmup on side stream before CUDA graph capture.
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        q_work.copy_(q_in)
        gs, gw, ci = learned_ensure_hybrid(cache, 0, q_work, w_in, rule, max_fetch=8, clamp=False)
        out_slots.copy_(gs)
        out_w.copy_(gw)
        out_cpu.copy_(ci)
    torch.cuda.current_stream(dev).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_work.copy_(q_in)
        gs, gw, ci = learned_ensure_hybrid(cache, 0, q_work, w_in, rule, max_fetch=8, clamp=False)
        out_slots.copy_(gs)
        out_w.copy_(gw)
        out_cpu.copy_(ci)

    # Replay 1: [5] miss (expert 14) -> fetches 14 (1 copy).
    rule.active_rows.fill_(5)
    rule.refresh_victims(cache)
    p1 = torch.tensor([[14, 1], [14, 2], [14, 3], [14, 4], [14, 5]], dtype=torch.int32, device=dev)
    q_in.copy_(p1)
    graph.replay()
    fetched = _assert_invariants(cache, rule, p1, w_in, out_slots, out_w, out_cpu, num_cached=num_cached, active_rows=5)
    assert fetched == [14]

    # Replay 2: [1, 1] active (active_rows=2, experts 15, 16) -> fetches ZERO.
    rule.active_rows.fill_(2)
    rule.refresh_victims(cache)
    p2 = torch.tensor([[15, 1], [16, 2], [15, 1], [15, 1], [15, 1]], dtype=torch.int32, device=dev)
    q_in.copy_(p2)
    graph.replay()
    fetched = _assert_invariants(cache, rule, p2, w_in, out_slots, out_w, out_cpu, num_cached=num_cached, active_rows=2)
    assert fetched == []

    # Replay 3: [3, 1] active (active_rows=4, expert 17 x3, expert 18 x1) -> fetches ONLY 17.
    rule.active_rows.fill_(4)
    rule.refresh_victims(cache)
    p3 = torch.tensor([[17, 1], [17, 18], [17, 2], [3, 4], [17, 1]], dtype=torch.int32, device=dev)
    q_in.copy_(p3)
    graph.replay()
    fetched = _assert_invariants(cache, rule, p3, w_in, out_slots, out_w, out_cpu, num_cached=num_cached, active_rows=4)
    assert fetched == [17]


@_NEED_CUDA
def test_calibrate_auto_split_orchestration_and_state_restore():
    """Verify startup calibration skips locked/unpinned layers, restores all state, and handles budget expiry."""
    import time
    from types import SimpleNamespace
    from freetoken.moe.auto_split import calibrate_auto_split

    dev = torch.device("cuda")
    L, E, POOL = 3, 32, 32
    rows, top_k = 4, 4
    cache = _DummyHybridCache(L, E, POOL, dev)
    cache.device = dev
    cache.decode_target = "hybrid"
    cache._copy_fused_ok = True
    cache._copy_feat_bytes = [torch.tensor([64, 64], dtype=torch.int64, device=dev)]
    cache.layer_layout = [0, 0, 0]
    cache.quant_format = "fp8_block"
    cache._unpinned_layers = frozenset({2})
    cache.locked_hybrid = frozenset({1})
    cache._pending_src_layer = 99
    cache._pending_whole_layer = True
    cache.evict_slots[:16].fill_(77)
    cache.src_indices[:16].fill_(55)
    cache.num_indices.fill_(3)

    # Lightweight fake CPU executor with deterministic timing proportional to U + R.
    io = {
        "x": torch.full((rows, 16), 1.25, dtype=torch.bfloat16),
        "w": torch.full((rows, top_k), 0.25, dtype=torch.float32),
        "ids": torch.full((rows, top_k), -2, dtype=torch.int32),
        "y": torch.full((rows, 16), 2.5, dtype=torch.bfloat16),
    }

    class _FakeExt:
        def run(self, layer_id: int, bs: int) -> None:
            valid = io["ids"][:bs] >= 0
            r = int(valid.sum().item())
            # Tiny busy-wait (~5 us per route) so perf_counter_ns measures a positive monotone curve.
            target = time.perf_counter_ns() + (10_000 + 5_000 * r)
            while time.perf_counter_ns() < target:
                pass

    cache.cpu_executor = SimpleNamespace(_io=io, _ext=_FakeExt(), num_threads=6)

    # Lightweight fake striped demand copy executing strictly on demand.stream without host sync,
    # with GPU duration genuinely proportional to the device scalar c.num_indices.
    import triton
    import triton.language as tl

    @triton.jit
    def _proportional_work_kernel(num_ptr, out_ptr):
        n = tl.load(num_ptr).to(tl.int32)
        acc = tl.full((128,), 0.5, dtype=tl.float32)
        # Non-foldable math scaling strictly with n (~25 us * n on RTX 4080; 0 iterations when n == 0).
        for _ in range(n * 2048):
            acc = tl.cos(acc) * 0.99 + 0.01
        tl.store(out_ptr + tl.arange(0, 128), acc)

    work_out = torch.zeros((128,), dtype=torch.float32, device=dev)
    demand = SimpleNamespace(
        stream=torch.cuda.Stream(device=dev),
        counters=torch.full((L, 3), 7, dtype=torch.int64, device=dev),
        choices=torch.full((L * E,), 11, dtype=torch.int64, device=dev),
    )
    observed_stream_ids: list[int] = []
    # Device-side scratch tensor to snapshot descriptors asynchronously on demand.stream.
    snap_num = torch.zeros((1,), dtype=torch.int64, device=dev)

    def _fake_launch(c, layer_id: int) -> None:
        observed_stream_ids.append(torch.cuda.current_stream(dev).cuda_stream)
        snap_num.copy_(c.num_indices)
        _proportional_work_kernel[(1,)](c.num_indices, work_out)
        demand.counters[layer_id, 1].add_(c.num_indices.squeeze())
        demand.choices[layer_id * E : (layer_id + 1) * E].add_(1)

    demand.launch = _fake_launch
    hooks = SimpleNamespace(
        rows=rows,
        top_k=top_k,
        demand=demand,
        learned=SimpleNamespace(hybrid_3way=True),
    )
    engine = SimpleNamespace()

    tables = calibrate_auto_split(engine, cache, hooks, budget_ms=2000.0)
    assert tables is not None
    assert len(tables) == L
    assert tables[0] is not None  # eligible pinned layer calibrated
    assert tables[1] is None  # locked_hybrid skipped
    assert tables[2] is None  # unpinned skipped
    assert observed_stream_ids and all(sid == demand.stream.cuda_stream for sid in observed_stream_ids)
    assert tables[0].p_ns[0].item() == 0
    assert tables[0].p_ns[-1].item() > 0
    assert tables[0].c_ns[0, 0].item() == 0
    assert tables[0].c_ns[4, 16].item() >= tables[0].c_ns[1, 1].item() > 0

    # Verify exact state restoration on executor._io, cache descriptors, and demand counters/choices.
    assert (io["ids"] == -2).all()
    assert (io["x"] == 1.25).all()
    assert (io["w"] == 0.25).all()
    assert (io["y"] == 2.5).all()
    assert (cache.evict_slots[:16] == 77).all()
    assert (cache.src_indices[:16] == 55).all()
    assert cache.num_indices.item() == 3
    assert cache._pending_src_layer == 99
    assert cache._pending_whole_layer is True
    assert (demand.counters == 7).all()
    assert (demand.choices == 11).all()

    # Forced tight budget timeout must cleanly return None AND still restore all state.
    # Use a slightly slower CPU probe so the 10ms floor is exceeded before CPU probe finishes.
    class _SlowExt:
        def run(self, layer_id: int, bs: int) -> None:
            time.sleep(0.008)

    cache.cpu_executor = SimpleNamespace(_io=io, _ext=_SlowExt(), num_threads=6)
    timed_out = calibrate_auto_split(engine, cache, hooks, budget_ms=10.0)
    assert timed_out is None
    assert (io["ids"] == -2).all()
    assert (cache.evict_slots[:16] == 77).all()
    assert (cache.src_indices[:16] == 55).all()
    assert cache.num_indices.item() == 3
    assert (demand.counters == 7).all()
    assert (demand.choices == 11).all()


def test_fit_cpu_cost_model_scale_invariance_and_high_r_outlier():
    # Exact ns vs us equivalence under normalized relative weights (no 1e-12 pivot collapse).
    samples_us = [
        (1, 1, 84.8),
        (4, 4, 246.5),
        (8, 8, 462.1),
        (1, 5, 116.8),
        (4, 20, 374.5),
    ]
    samples_ns = [(u, r, y * 1000.0) for u, r, y in samples_us]
    fit_us = fit_cpu_cost_model(samples_us)
    fit_ns = fit_cpu_cost_model(samples_ns)
    assert fit_us is not None and fit_ns is not None
    for v_us, v_ns in zip(fit_us, fit_ns):
        assert v_ns == pytest.approx(v_us * 1000.0, rel=1e-6)

    # High-R outlier (+60 us at (4, 20)) must perturb C(1, 1) far less under relative weights than unweighted SSE.
    noisy_ns = [
        (1, 1, 85_000.0),
        (4, 4, 247_000.0),
        (8, 8, 463_000.0),
        (1, 5, 117_000.0),
        (4, 20, 435_000.0),  # +60 us outlier on largest knot
    ]
    fit_rel = fit_cpu_cost_model(noisy_ns, relative_weights=True)
    fit_unw = fit_cpu_cost_model(noisy_ns, relative_weights=False)
    assert fit_rel is not None and fit_unw is not None
    err_rel = abs((fit_rel[0] + fit_rel[1]) - 85_000.0)
    err_unw = abs((fit_unw[0] + fit_unw[1]) - 85_000.0)
    assert err_rel < err_unw


def test_auto_split_table_preserves_zero_and_tied_threshold():
    dev = torch.device("cpu")
    p_lut = [0, 100_000, 200_000]
    table = build_auto_split_table(p_lut, (40_000.0, 60_000.0, 5_000.0), max_u=4, max_r=8, device=dev)
    assert table.c_ns[0, 0].item() == 0
    assert (table.c_ns[0, :] == 0).all()
    assert (table.c_ns[:, 0] == 0).all()
    # Exact tie: C(1, 1) == P[1] == 100_000 ns -> strict `<` keeps on CPU (does not fetch).
    assert table.c_ns[1, 1].item() == table.p_ns[1].item() == 100_000
    assert not (max(table.p_ns[1].item(), table.c_ns[0, 0].item()) < max(table.p_ns[0].item(), table.c_ns[1, 1].item()))


def test_probe_cpu_kind_tiny_geometry_and_interleaved_order_and_restore(monkeypatch):
    import time
    from types import SimpleNamespace
    from freetoken.moe import auto_split as mod

    # Tiny geometry (E=1, rows=1, top_k=1) has <2 distinct knots -> returns None cleanly without mutating IO.
    io_tiny = {
        "x": torch.full((1, 4), 3.0),
        "w": torch.full((1, 1), 0.5),
        "ids": torch.full((1, 1), -3, dtype=torch.int32),
        "y": torch.full((1, 4), 9.0),
    }
    exec_tiny = SimpleNamespace(_io=io_tiny, _ext=SimpleNamespace(run=lambda l, r: None))
    assert mod._probe_cpu_kind(exec_tiny, 0, rows=1, top_k=1, E=1, deadline_ns=time.perf_counter_ns() + 5_000_000_000) is None
    assert (io_tiny["ids"] == -3).all()

    # Interleaved forward + reverse passes + global prewarm + MAD stats + exact IO restoration.
    rows, top_k, E = 4, 4, 16
    io = {
        "x": torch.full((rows, 8), 1.5),
        "w": torch.full((rows, top_k), 0.25),
        "ids": torch.full((rows, top_k), -5, dtype=torch.int32),
        "y": torch.full((rows, 8), 2.5),
    }
    observed_ur: list[tuple[int, int]] = []
    fake_clock = [1_000_000]

    class _FakeExt:
        def run(self, layer_id: int, bs: int) -> None:
            valid = io["ids"][:bs]
            mask = valid >= 0
            u = int(torch.unique(valid[mask]).numel()) if mask.any() else 0
            r = int(mask.sum().item())
            observed_ur.append((u, r))
            fake_clock[0] += 30_000 + 50_000 * u + 8_000 * max(r - u, 0)

    monkeypatch.setattr(mod.time, "perf_counter_ns", lambda: fake_clock[0])
    stats: dict[tuple[int, int], tuple[float, float, int]] = {}
    res = mod._probe_cpu_kind(
        SimpleNamespace(_io=io, _ext=_FakeExt()),
        0,
        rows=rows,
        top_k=top_k,
        E=E,
        deadline_ns=10**18,
        prewarm=4,
        warmups=1,
        iters=3,
        out_stats=stats,
    )
    assert res is not None
    # 4 prewarm calls at (4, 4) + 5 knots forward + 5 knots reverse, each (1 warmup + 3 iters) = 4 + 40 = 44 calls.
    assert len(observed_ur) == 44
    assert observed_ur[:4] == [(4, 4)] * 4
    # First measured knot is (1,1), last measured knot is also (1,1) (reversed pass).
    assert observed_ur[4] == (1, 1)
    assert observed_ur[-1] == (1, 1)
    assert stats[(1, 1)] == (80_000.0, 0.0, 0)
    fit = fit_cpu_cost_model(res)
    assert fit is not None
    assert fit[0] == pytest.approx(30_000.0, rel=1e-5)
    assert fit[1] == pytest.approx(50_000.0, rel=1e-5)
    assert fit[2] == pytest.approx(8_000.0, rel=1e-5)
    assert (io["ids"] == -5).all()
    assert (io["x"] == 1.5).all()
    assert (io["w"] == 0.25).all()
    assert (io["y"] == 2.5).all()

    # Fake-clock timeout mid-probe with mutated y must return None and restore all IO tensors exactly.
    class _MutatingExt:
        def run(self, layer_id: int, bs: int) -> None:
            io["y"][:bs].fill_(-999.0)
            fake_clock[0] += 500_000

    fake_clock[0] = 0
    timed_out = mod._probe_cpu_kind(
        SimpleNamespace(_io=io, _ext=_MutatingExt()),
        0,
        rows=rows,
        top_k=top_k,
        E=E,
        deadline_ns=3_000_000,
        prewarm=4,
        warmups=1,
        iters=3,
    )
    assert timed_out is None
    assert (io["ids"] == -5).all()
    assert (io["x"] == 1.5).all()
    assert (io["w"] == 0.25).all()
    assert (io["y"] == 2.5).all()


def test_robust_trim_median_rejects_16x_wddm_jitter_burst():
    # Exact Elja RTX 5090 WSL2 failure mode: 16x cold WDDM stall burst (983.1 us vs 59.4 us).
    clean_ns = [58_800.0, 59_100.0, 59_400.0, 59_600.0, 59_900.0, 60_200.0]
    spiky_10 = clean_ns + [983_100.0, 991_000.0, 978_500.0, 1_010_000.0]
    rob = robust_trim_median(spiky_10)
    assert rob is not None
    med, mad, n_rej = rob
    assert n_rej == 4
    assert 58_800.0 <= med <= 60_200.0
    assert mad < 1_000.0

    # Clean normal jitter must retain all samples (0 rejected).
    normal = [58_900.0, 59_200.0, 59_400.0, 59_500.0, 59_700.0, 60_100.0, 60_300.0, 59_600.0]
    rob_n = robust_trim_median(normal)
    assert rob_n is not None
    assert rob_n[2] == 0
    assert rob_n[0] == pytest.approx(59_550.0, rel=1e-4)

    # Single moderate MAD outlier (below 2.5x q25 but > 3.5*1.4826*MAD) is still rejected in pass 2.
    mad_spike = [59_000.0, 59_200.0, 59_400.0, 59_500.0, 59_600.0, 59_700.0, 59_800.0, 88_000.0]
    rob_m = robust_trim_median(mad_spike)
    assert rob_m is not None
    assert rob_m[2] == 1
    assert rob_m[0] == pytest.approx(59_500.0, rel=1e-4)

    # Edge cases: allow_zero=True for f=0 baseline, non-finite ignored, empty returns None.
    assert robust_trim_median([0.0, 0.0, 0.0], allow_zero=False) is None
    rob_z = robust_trim_median([0.0, 0.0, 0.0, float("nan"), float("inf")], allow_zero=True)
    assert rob_z == (0.0, 0.0, 0)
    assert robust_trim_median([]) is None


def test_probe_cpu_kind_rejects_injected_16x_stall_burst(monkeypatch):
    from types import SimpleNamespace
    from freetoken.moe import auto_split as mod

    rows, top_k, E = 4, 4, 16
    io = {
        "x": torch.full((rows, 8), 1.5),
        "w": torch.full((rows, top_k), 0.25),
        "ids": torch.full((rows, top_k), -5, dtype=torch.int32),
        "y": torch.full((rows, 8), 2.5),
    }
    fake_clock = [1_000_000]
    call_idx = [0]

    class _SpikyExt:
        def run(self, layer_id: int, bs: int) -> None:
            call_idx[0] += 1
            valid = io["ids"][:bs]
            mask = valid >= 0
            u = int(torch.unique(valid[mask]).numel()) if mask.any() else 0
            r = int(mask.sum().item())
            base_ns = 30_000 + 50_000 * u + 8_000 * max(r - u, 0)
            # Inject 16x stalls on every 5th call (affecting ~20% of timed samples).
            if call_idx[0] % 5 == 0:
                base_ns *= 16
            fake_clock[0] += base_ns

    monkeypatch.setattr(mod.time, "perf_counter_ns", lambda: fake_clock[0])
    stats: dict[tuple[int, int], tuple[float, float, int]] = {}
    res = mod._probe_cpu_kind(
        SimpleNamespace(_io=io, _ext=_SpikyExt()),
        0,
        rows=rows,
        top_k=top_k,
        E=E,
        deadline_ns=10**18,
        prewarm=2,
        warmups=1,
        iters=5,
        out_stats=stats,
    )
    assert res is not None
    assert sum(v[2] for v in stats.values()) > 0
    fit = fit_cpu_cost_model(res)
    assert fit is not None
    assert fit[0] == pytest.approx(30_000.0, rel=1e-4)
    assert fit[1] == pytest.approx(50_000.0, rel=1e-4)
    assert fit[2] == pytest.approx(8_000.0, rel=1e-4)
