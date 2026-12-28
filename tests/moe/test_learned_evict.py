"""The live learned victim rule (learned_evict.learned_ensure) against the replay rule.

Every learned-eviction number of EXP522-EXP525 comes from the replay in
experiments/exp522_replay/native_multi.cpp. The live kernel must make the same decision on the
same state, slot for slot, and with ``valid == 0`` (or below ``start_layer``) it must equal
flashlib's ``lru_ensure``. Three references:

* ``ReplayRef``: a line-by-line NumPy port of native_multi.cpp's event loop, plus the live
  ``start_layer`` gate (the replay's ``score_start_layer``; layers below it use LRU). It is
  compared event by event: maps, usage, clock, plan and the rescued-slot count.
* the compiled replay (native_multi_timed.cpp, which is native_multi.cpp plus the start-layer
  gate; when its source is present): per-event miss counts and hit flags, final owners, ages and
  clock over a whole sequence, also at the release shapes and from a captured CUDA graph.
* flashlib ``lru_ensure`` for the identity cases.

Fixtures are small (tens of slots) so that every branch is hit often: full and partial target
quotas, empty slots, keep-score ties, hits inside a batch, and slots that the swap rescues.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from freetoken.moe.learned_evict import COUNTERS, HYBRID_COUNTERS, LearnedEvict, learned_ensure, learned_ensure_hybrid

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel needs a GPU")

REPLAY_SRC = Path(os.environ.get(
    "EXP522_REPLAY_DIR",
    "/mnt/e/CommoditizeTeraModel/commitmoe_modeling_bundle/commitmoe_export/.worktrees/codex-exp520/"
    "commitmoe_modeling_bundle/commitmoe_export/experiments/exp522_replay",
)) / "native_multi_timed.cpp"  # native_multi.cpp plus the start-layer gate; J=0 is the original rule


class ReplayRef:
    """native_multi.cpp, one layer event at a time (clock_swap on, as in every EXP523+ replay)."""

    def __init__(self, S: int, L: int, E: int, targets: list[int]):
        self.S, self.L, self.E, self.targets = S, L, E, targets
        self.owners = np.full(S, -1, np.int64)
        self.ages = np.zeros(S, np.int64)
        self.slot_of = np.full(L * E, -1, np.int64)
        self.clock = 0

    def event(self, layer: int, experts: list[int], keep: np.ndarray | None, start_layer: int):
        """Returns (victims in install order, incoming gids, rescued count)."""
        owners, ages, E = self.owners, self.ages, self.E
        self.clock += 1
        clock = self.clock
        missing = []
        for e in experts:
            gid = layer * E + e
            s = self.slot_of[gid]
            if s >= 0:
                ages[s] = clock
            else:
                missing.append(gid)
        if not missing:
            return [], [], 0
        missing.sort()
        older = lambda s: (ages[s], s)  # noqa: E731
        cands = sorted((s for s in range(self.S) if ages[s] != clock), key=older)
        ordinary = cands[:len(missing)]
        victims = list(ordinary)
        rescued_total = 0
        scored = keep is not None and layer >= start_layer
        for m, target in enumerate(self.targets):
            ord_t = [s for s in ordinary if owners[s] >= 0 and owners[s] // E == target]
            if not scored or not ord_t:
                continue
            tc = [s for s in range(self.S) if owners[s] >= 0 and owners[s] // E == target and ages[s] != clock]
            tc.sort(key=lambda s: (keep[m][owners[s] % E], ages[s], s))
            sel = tc[:len(ord_t)]
            rescued = sorted((s for s in ord_t if s not in sel), key=older)
            donors = sorted((s for s in sel if s not in ord_t), key=older)
            assert len(rescued) == len(donors)
            for r, d in zip(rescued, donors):
                ages[r] = ages[d]
            rescued_total += len(rescued)
            nxt = 0
            for i, s in enumerate(ordinary):
                if owners[s] >= 0 and owners[s] // E == target:
                    victims[i] = tc[nxt]
                    nxt += 1
        for victim, incoming in zip(victims, missing):
            old = owners[victim]
            if old >= 0:
                self.slot_of[old] = -1
            owners[victim] = incoming
            self.slot_of[incoming] = victim
            ages[victim] = clock
        return victims, missing, rescued_total


def make_cache(S: int, L: int, E: int, dev) -> SimpleNamespace:
    """The fields of OffloadMoeCache that ensure_experts reads, with the same dtypes and shapes."""
    plan = max(E, S)
    id_of_slot = torch.full((S,), -1, dtype=torch.int32, device=dev)
    usage = torch.zeros((S,), dtype=torch.int64, device=dev)
    return SimpleNamespace(
        slot_for_id=torch.full((L, E), -1, dtype=torch.int32, device=dev),
        id_of_slot=id_of_slot,
        usage=usage,
        pool_state=lambda _layer_id, _ids=id_of_slot, _u=usage: (_ids, _u),
        step=torch.zeros((), dtype=torch.int64, device=dev),
        src_indices=torch.empty((plan,), dtype=torch.int32, device=dev),
        evict_slots=torch.empty((plan,), dtype=torch.int32, device=dev),
        num_indices=torch.zeros((1,), dtype=torch.int64, device=dev),
        collect_stats=False, lru_stats=None, num_experts=E,
    )


def make_rule(targets: list[int], L: int, E: int, start_layer: int, dev) -> LearnedEvict:
    tol = torch.full((L,), -1, dtype=torch.int32)
    tol[targets] = torch.arange(len(targets), dtype=torch.int32)
    return LearnedEvict(keep=torch.zeros(len(targets), E, dtype=torch.float32, device=dev),
                        valid=torch.zeros(1, dtype=torch.int32, device=dev),
                        target_of_layer=tol.to(dev), start_layer=start_layer,
                        counters=torch.zeros(len(COUNTERS), dtype=torch.int64, device=dev))


def make_routes(rng, T: int, L: int, E: int, K: int, hot: int) -> np.ndarray:
    """(T, L, K) distinct experts per event; a hot subset per layer makes hits and reuse common."""
    routes = np.empty((T, L, K), np.int32)
    for t in range(T):
        for layer in range(L):
            pool = E if rng.random() < 0.3 else hot
            routes[t, layer] = rng.choice(pool, K, replace=False)
    return routes


def make_keep(rng, T: int, M: int, E: int, ties: bool) -> np.ndarray:
    """(T, M, E) float32 keep scores; with ties, values come from 4 levels so (usage, slot) decides."""
    if ties:
        return rng.integers(0, 4, (T, M, E)).astype(np.float32) / 4
    return rng.random((T, M, E), dtype=np.float32)


CASES = [
    # S, L, E, K, targets, start_layer, hot, ties, available fraction
    (24, 4, 16, 4, [1, 3], 0, 6, False, 1.0),
    (24, 4, 16, 4, [1, 3], 0, 6, True, 1.0),
    (40, 6, 16, 4, [0, 2, 5], 3, 8, False, 0.7),
    (64, 6, 32, 8, [2, 3], 0, 12, True, 0.5),
    (17, 5, 8, 3, [4], 2, 4, False, 1.0),  # S not a power of two, one target
]


def run_live(case, seed: int, T: int = 40):
    S, L, E, K, targets, start, hot, ties, avail = case
    rng = np.random.default_rng(seed)
    routes = make_routes(rng, T, L, E, K, hot)
    keep = make_keep(rng, T, len(targets), E, ties)
    available = rng.random(T) < avail
    dev = torch.device("cuda")
    cache, rule = make_cache(S, L, E, dev), make_rule(targets, L, E, start, dev)
    ref = ReplayRef(S, L, E, targets)
    rescued_total = 0
    for t in range(T):
        # Scores of row t-1 serve token t (the replay's convention); token 0 has none.
        scored = t > 0 and bool(available[t - 1])
        rule.keep.copy_(torch.from_numpy(keep[t - 1] if t > 0 else keep[0]))
        rule.valid.fill_(int(scored))
        for layer in range(L):
            ids = torch.from_numpy(routes[t, layer].copy()).to(dev)
            learned_ensure(cache, layer, ids, rule)
            victims, incoming, rescued = ref.event(layer, list(routes[t, layer]), keep[t - 1] if scored else None,
                                                   start)
            rescued_total += rescued
            n = int(cache.num_indices.item())
            assert n == len(incoming), (t, layer)
            assert cache.evict_slots[:n].tolist() == victims, (t, layer)
            assert (cache.src_indices[:n] + layer * E).tolist() == incoming, (t, layer)
            assert cache.id_of_slot.tolist() == ref.owners.tolist(), (t, layer)
            assert cache.usage.tolist() == ref.ages.tolist(), (t, layer)
            assert int(cache.step) == ref.clock
            # ids were rewritten in place to the slot of each routed expert
            assert cache.id_of_slot[ids.long()].tolist() == [layer * E + e for e in routes[t, layer]]
    assert int(rule.counters[2]) == rescued_total
    return routes, keep, available, cache, rule, rescued_total


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_replay_port(case, seed):
    _, _, _, _, rule, rescued = run_live(case, seed)
    if case[7] is False and case[8] == 1.0:
        # These fixtures are meant to exercise the swap; a zero would mean the test is vacuous.
        assert rescued > 0 and int(rule.counters[1]) > 0


def test_no_scores_equals_lru():
    """valid == 0 for every token: the learned kernel must equal flashlib lru_ensure exactly."""
    from flashlib.kernels.slot_cache.triton.lru_ensure import lru_ensure

    S, L, E, K, T = 40, 6, 16, 4, 40
    rng = np.random.default_rng(7)
    routes = make_routes(rng, T, L, E, K, 8)
    dev = torch.device("cuda")
    a, b = make_cache(S, L, E, dev), make_cache(S, L, E, dev)
    rule = make_rule([1, 4], L, E, 0, dev)
    rule.keep.copy_(torch.rand(2, E))
    for t in range(T):
        for layer in range(L):
            ida = torch.from_numpy(routes[t, layer].copy()).to(dev)
            idb = ida.clone()
            learned_ensure(a, layer, ida, rule)
            lru_ensure(idb, b.slot_for_id.view(-1), b.id_of_slot, b.usage, b.step, idb, b.src_indices,
                       b.evict_slots, b.num_indices, stats=None, id_base=layer * E)
            n = int(b.num_indices.item())
            assert int(a.num_indices.item()) == n
            assert torch.equal(ida, idb)
            assert torch.equal(a.evict_slots[:n], b.evict_slots[:n])
            assert torch.equal(a.src_indices[:n], b.src_indices[:n])
            for name in ("slot_for_id", "id_of_slot", "usage", "step"):
                assert torch.equal(getattr(a, name), getattr(b, name)), (t, layer, name)
    assert rule.counters.tolist() == [0, 0, 0]


def test_duplicate_query_ids_match_lru():
    """Prefill can route one expert twice in a batch; with no scores the result equals lru_ensure."""
    from flashlib.kernels.slot_cache.triton.lru_ensure import lru_ensure

    S, L, E = 24, 3, 16
    dev = torch.device("cuda")
    a, b = make_cache(S, L, E, dev), make_cache(S, L, E, dev)
    rule = make_rule([2], L, E, 0, dev)
    rng = np.random.default_rng(3)
    for layer in (0, 1, 2, 0, 2):
        ids = torch.from_numpy(rng.integers(0, E, 20).astype(np.int32)).to(dev)
        idb = ids.clone()
        learned_ensure(a, layer, ids, rule)
        lru_ensure(idb, b.slot_for_id.view(-1), b.id_of_slot, b.usage, b.step, idb, b.src_indices,
                   b.evict_slots, b.num_indices, stats=None, id_base=layer * E)
        assert torch.equal(ids, idb)
        for name in ("slot_for_id", "id_of_slot", "usage", "step"):
            assert torch.equal(getattr(a, name), getattr(b, name))


@pytest.mark.parametrize("protected", [False, True])
def test_protected_clock_range_is_never_evicted(protected):
    """Slots installed ahead of their layer (a prefetch) must survive the victim choice of other layers.

    Two experts of layer 2 are installed early and get the lowest keep scores. Without the
    protected range the rule evicts exactly them; with it, it takes other slots of layer 2.
    """
    S, L, E = 12, 3, 16
    dev = torch.device("cuda")
    cache = make_cache(S, L, E, dev)
    rule = make_rule([0, 1, 2], L, E, 0, dev)
    ids = lambda *experts: torch.tensor(experts, dtype=torch.int32, device=dev)  # noqa: E731
    learned_ensure(cache, 2, ids(0, 1, 2, 3, 4, 5), rule)
    learned_ensure(cache, 0, ids(0, 1, 2, 3, 4, 5), rule)
    low = cache.step.clone()
    learned_ensure(cache, 2, ids(6, 7), rule)  # the early install; evicts experts 0 and 1 of layer 2
    early = cache.slot_for_id[2, [6, 7]].tolist()
    assert min(early) >= 0
    if protected:
        rule.protect.copy_(torch.stack([low, cache.step]))
    rule.keep.fill_(1.0)
    rule.keep[2, [6, 7]] = 0.0
    rule.valid.fill_(1)
    learned_ensure(cache, 1, ids(0, 1), rule)  # LRU takes two slots of layer 2, so the rule reranks layer 2
    survived = (cache.slot_for_id[2, [6, 7]] >= 0).tolist()
    assert survived == [protected, protected]
    if protected:
        assert cache.slot_for_id[2, [6, 7]].tolist() == early
        assert int((cache.slot_for_id[2] >= 0).sum()) == 4


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    if not REPLAY_SRC.is_file():
        pytest.skip(f"replay source not found: {REPLAY_SRC}")
    lib = tmp_path_factory.mktemp("native") / "native_multi_timed.so"
    subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", str(REPLAY_SRC), "-o", str(lib)], check=True)
    return ctypes.CDLL(str(lib))


def native_replay(native, routes, keep, available, targets, S, start_layer):
    """Whole-sequence replay_multi_timed from an empty cache: (owners, ages, clock, counts, hits)."""
    T, L, K = routes.shape
    E = keep.shape[2]
    M = len(targets)
    owners = np.full(S, -1, np.int32)
    ages = np.zeros(S, np.int64)
    clock = np.zeros(1, np.int64)
    scores = np.ascontiguousarray(keep.transpose(1, 0, 2))  # (M, T, E): row t-1 serves token t
    avail = np.ascontiguousarray(np.broadcast_to(available, (M, T)).astype(np.uint8))
    tg = np.asarray(targets, np.int32)
    ev = T * L
    counts = np.zeros(ev, np.int16)
    hits = np.zeros(ev * K, np.uint8)
    tv, ob, oa = (np.zeros(M * ev, np.int16) for _ in range(3))
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    rc = native.replay_multi_timed(p(np.ascontiguousarray(routes)), T, L, E, K, S, p(owners), p(ages), p(clock),
                                   p(scores), p(avail), p(tg), M, 1, 1, start_layer, p(counts), p(hits), p(tv),
                                   p(ob), p(oa))
    assert rc == 0
    return owners, ages, int(clock[0]), counts.reshape(T, L), hits.reshape(T, L, K).astype(bool)


def drive(cache, rule, routes, keep, available, graph: bool = False):
    """Run the kernel over every token, publishing row t-1 for token t as the hooks do.

    Returns per-event miss counts and per-route hit flags (resident before the event) for the
    comparison with the native replay. With graph=True one token's layer events are captured once
    in a CUDA graph and replayed, as the decode graph does."""
    T, L, K = routes.shape
    dev = cache.id_of_slot.device
    ids = torch.zeros(L, K, dtype=torch.int32, device=dev)
    counts = torch.zeros(L, dtype=torch.int64, device=dev)
    hits = torch.zeros(L, K, dtype=torch.bool, device=dev)

    def token():
        for layer in range(L):
            hits[layer].copy_(cache.slot_for_id[layer].index_select(0, ids[layer].long()) >= 0)
            learned_ensure(cache, layer, ids[layer], rule)
            counts[layer].copy_(cache.num_indices[0])

    g = None
    out_counts, out_hits = np.zeros((T, L), np.int64), np.zeros((T, L, K), bool)
    for t in range(T):
        rule.keep.copy_(torch.from_numpy(keep[t - 1] if t > 0 else keep[0]))
        rule.valid.fill_(int(t > 0 and bool(available[t - 1])))
        ids.copy_(torch.from_numpy(routes[t]))
        if graph and g is None:
            # Capture needs one eager token first (Triton compiles on the first launch); that token
            # runs on a scratch copy of the maps so that the real cache sees every token once.
            scratch = {n: getattr(cache, n).clone() for n in ("slot_for_id", "id_of_slot", "usage", "step")}
            counters = rule.counters.clone()
            token()
            for n, v in scratch.items():
                getattr(cache, n).copy_(v)
            rule.counters.copy_(counters)
            ids.copy_(torch.from_numpy(routes[t]))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                token()
        if g is not None:
            g.replay()
        else:
            token()
        torch.cuda.synchronize()
        out_counts[t], out_hits[t] = counts.cpu().numpy(), hits.cpu().numpy()
    return out_counts, out_hits


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_compiled_replay(native, case, seed):
    S, L, E, K, targets, start, hot, ties, avail = case
    T = 40
    rng = np.random.default_rng(seed)
    routes = make_routes(rng, T, L, E, K, hot)
    keep = make_keep(rng, T, len(targets), E, ties)
    available = rng.random(T) < avail
    dev = torch.device("cuda")
    cache, rule = make_cache(S, L, E, dev), make_rule(targets, L, E, start, dev)
    counts, hits = drive(cache, rule, routes, keep, available)
    owners, ages, clock, n_counts, n_hits = native_replay(native, routes, keep, available, targets, S, start)
    assert np.array_equal(counts, n_counts)
    assert np.array_equal(hits, n_hits)
    assert cache.id_of_slot.cpu().numpy().tolist() == owners.tolist()
    assert cache.usage.cpu().numpy().tolist() == ages.tolist()
    assert int(cache.step) == clock


# Release shapes: 40 layers x 256 experts, top 8, the nine EXP525 joint target layers, and the two
# slot counts of the replays (3237: no-predictor auto size; 2615: the reference attach). BLOCK_C is
# 4096 and the launch uses eight warps, as in serving.
RELEASE_TARGETS = [18, 20, 22, 25, 27, 28, 30, 35, 36]


@pytest.mark.slow
@pytest.mark.parametrize("S", [2615, 3237])
@pytest.mark.parametrize("start", [0, 8])
@pytest.mark.parametrize("graph", [False, True])
def test_release_shapes_match_compiled_replay(native, S, start, graph):
    L, E, K, T = 40, 256, 8, 24
    rng = np.random.default_rng(S + start)
    # A hot set of 64 experts per layer fills 3237 slots within about 12 tokens; the 30% cold
    # events then keep every layer's batch share, so the target re-rank and the swap run often.
    routes = make_routes(rng, T, L, E, K, 64)
    keep = make_keep(rng, T, len(RELEASE_TARGETS), E, ties=True)
    available = rng.random(T) < 0.9
    dev = torch.device("cuda")
    cache, rule = make_cache(S, L, E, dev), make_rule(RELEASE_TARGETS, L, E, start, dev)
    counts, hits = drive(cache, rule, routes, keep, available, graph=graph)
    owners, ages, clock, n_counts, n_hits = native_replay(native, routes, keep, available, RELEASE_TARGETS, S, start)
    assert np.array_equal(counts, n_counts)
    assert np.array_equal(hits, n_hits)
    assert cache.id_of_slot.cpu().numpy().tolist() == owners.tolist()
    assert cache.usage.cpu().numpy().tolist() == ages.tolist()
    assert int(cache.step) == clock
    events, reranked, rescued = rule.counters.tolist()
    assert reranked > 0 and rescued > 0, rule.counters  # the swap path ran at release shape


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("seed", [0, 1])
def test_global_rule_matches_reference(case, seed):
    """global_rule: the victims are the evictable slots with the lowest (keep score, usage, slot) over all layers."""
    S, L, E, K, targets, start, hot, ties, avail = case
    rng = np.random.default_rng(seed)
    T = 40
    routes = make_routes(rng, T, L, E, K, hot)
    keep = make_keep(rng, T, len(targets), E, ties)
    available = rng.random(T) < avail
    dev = torch.device("cuda")
    cache, rule = make_cache(S, L, E, dev), make_rule(targets, L, E, start, dev)
    rule.global_rule = True
    row = {layer: m for m, layer in enumerate(targets)}
    owners, ages, clock, other_layer = [-1] * S, [0] * S, 0, 0
    for t in range(T):
        scored = bool(available[t])
        rule.keep.copy_(torch.from_numpy(keep[t]))
        rule.valid.fill_(int(scored))
        for layer in range(L):
            clock += 1
            gids = [layer * E + int(e) for e in routes[t, layer]]
            for gid in gids:
                if gid in owners:
                    ages[owners.index(gid)] = clock
            missing = sorted(gid for gid in gids if gid not in owners)

            def key(slot: int) -> tuple:
                owner = owners[slot]
                if not (scored and layer >= start):
                    return (0.0, ages[slot], slot)
                known = owner >= 0 and owner // E in row
                return (float(keep[t][row[owner // E], owner % E]) if known else -1.0, ages[slot], slot)

            victims = sorted((slot for slot in range(S) if ages[slot] != clock), key=key)[: len(missing)]
            other_layer += sum(1 for slot in victims if owners[slot] >= 0 and owners[slot] // E != layer)
            for slot, gid in zip(victims, missing):
                owners[slot], ages[slot] = gid, clock
            learned_ensure(cache, layer, torch.from_numpy(routes[t, layer].copy()).to(dev), rule)
            n = int(cache.num_indices.item())
            assert cache.evict_slots[:n].tolist() == victims, (t, layer)
            assert cache.id_of_slot.tolist() == owners, (t, layer)
            assert cache.usage.tolist() == ages, (t, layer)
    assert other_layer > 0


@pytest.mark.parametrize("use_queue", [True, False])
def test_hybrid_scan_all_misses_and_diagnostic_counters(use_queue: bool):
    """Verify SCAN_ALL_MISSES unlocks blocked fetch slots behind rejected 2-row misses and counters match exact ground truth.

    Scenario (fixed-cap max_fetch=2, scratch_slots=1, scratch_min_rows=2, row_weight=1.0, admit_gate=True):
      - Resident victims in layer 0 all have keep >= 0.60 (coldest victim = 0.60).
      - Misses in layer 0:
          * e=10: 2 rows, keep=0.10 -> prio=1.10 (rank 1: fails perm_ok, takes the ONLY scratch slot -> scratch_admit)
          * e=11: 2 rows, keep=0.05 -> prio=1.05 (rank 2: fails perm_ok, scratch full -> rejected_mrow_miss)
          * e=12: 1 row,  keep=0.95 -> prio=0.95 (rank 3: PASSES perm_ok > 0.60!)
          * e=13: 1 row,  keep=0.10 -> prio=0.10 (rank 4: fails perm_ok & scratch_min_rows -> rejected_1row_miss)
    With scan_all_misses=False:
      - Fixed-cap loop stops after ranking top 2 misses (e=10, e=11), leaving 1 fetch slot unused (unused_fetch_slots=1),
        sending e=12 and e=13 to CPU (cpu_overflow_misses=2)!
    With scan_all_misses=True (max_fetch=2):
      - Scans past rejected e=11 to admit hot 1-row miss e=12 into permanent slot (perm_admits=1, scratch_admits=1),
        using both fetch slots (unused_fetch_slots=0, num_indices=2 <= eff_fetch), rejecting e=11 (rejected_mrow_misses=1),
        and leaving e=13 as cap overflow (cpu_overflow_misses=1, rejected_1row_misses=0).
    With scan_all_misses=True (max_fetch=3):
      - Also evaluates cold 1-row miss e=13 and records rejected_1row_misses=1, cpu_overflow_misses=0, unused_fetch_slots=1.
    """
    dev = torch.device("cuda")
    L, E = 2, 32
    scratch_slots = 1
    num_cached = 16
    pool_size = num_cached + scratch_slots

    def _run(scan_all: bool, max_fetch: int = 2):
        cache = SimpleNamespace(
            num_layers=L,
            num_experts=E,
            pool_sizes=[pool_size],
            pool_of_layer=[0] * L,
            slot_for_id=torch.full((L, E), -1, dtype=torch.int32, device=dev),
            id_of_slot=torch.full((pool_size,), -1, dtype=torch.int32, device=dev),
            usage=torch.zeros((pool_size,), dtype=torch.int64, device=dev),
            step=torch.zeros((), dtype=torch.int64, device=dev),
            src_indices=torch.zeros((E,), dtype=torch.int32, device=dev),
            evict_slots=torch.zeros((E,), dtype=torch.int32, device=dev),
            num_indices=torch.zeros((1,), dtype=torch.int64, device=dev),
            collect_stats=False,
            hybrid_fetch_fraction=None,
        )
        cache.pool_state = lambda layer_id: (cache.id_of_slot, cache.usage)
        for s in range(8):
            cache.id_of_slot[s] = s
            cache.slot_for_id[0, s] = s
            cache.usage[s] = 10 + s
            cache.id_of_slot[8 + s] = E + s
            cache.slot_for_id[1, s] = 8 + s
            cache.usage[8 + s] = 10 + s

        keep = torch.full((L, E), 0.70, dtype=torch.float32, device=dev)
        keep[0, 0] = 0.60  # coldest resident victim
        keep[0, 10] = 0.10
        keep[0, 11] = 0.05
        keep[0, 12] = 0.95
        keep[0, 13] = 0.10

        hc = torch.zeros((len(HYBRID_COUNTERS),), dtype=torch.int64, device=dev)
        rule = LearnedEvict(
            keep=keep,
            valid=torch.tensor([1], dtype=torch.int32, device=dev),
            target_of_layer=torch.arange(L, dtype=torch.int32, device=dev),
            start_layer=0,
            counters=torch.zeros((len(COUNTERS),), dtype=torch.int64, device=dev),
            global_rule=True,
            admit_gate=True,
            admit_margin=0.0,
            use_victim_queue=use_queue,
            row_weight=1.0,
            scratch_slots=scratch_slots,
            scratch_min_rows=2,
            fetch_frac=0.0,
            max_fetch_override=0,
            scan_all_misses=scan_all,
            hybrid_counters=hc,
        )
        rule.bind_cache(cache, queue_size=16)
        rule.refresh_victims(cache)

        q = torch.tensor([[10, 11], [10, 11], [12, 13]], dtype=torch.int32, device=dev)
        w = torch.full_like(q, 0.5, dtype=torch.float32)
        gs, gw, ci = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=max_fetch, clamp=False)
        n_copy = int(cache.num_indices.item())
        fetched = sorted(cache.src_indices[:n_copy].cpu().tolist())
        counts = dict(zip(HYBRID_COUNTERS, hc.cpu().tolist()))
        return fetched, counts, gs.cpu(), ci.cpu(), cache

    fetched_off, cnt_off, gs_off, ci_off, cache_off = _run(scan_all=False, max_fetch=2)
    assert fetched_off == [10]
    assert cnt_off == {
        "perm_admits": 0,
        "scratch_admits": 1,
        "rejected_1row_misses": 0,
        "rejected_mrow_misses": 1,
        "cpu_overflow_misses": 2,
        "unused_fetch_slots": 1,
    }
    # Expert 12 was left on CPU despite being hotter than victim 0 (0.95 > 0.60).
    assert int(ci_off[2, 0].item()) == 12
    assert int(cache_off.slot_for_id[0, 12].item()) == -1

    fetched_on, cnt_on, gs_on, ci_on, cache_on = _run(scan_all=True, max_fetch=2)
    assert fetched_on == [10, 12]
    assert cnt_on == {
        "perm_admits": 1,
        "scratch_admits": 1,
        "rejected_1row_misses": 0,
        "rejected_mrow_misses": 1,
        "cpu_overflow_misses": 1,
        "unused_fetch_slots": 0,
    }
    # Expert 12 evicted coldest victim 0 (slot 0) and ran on GPU; e=11 (rejected) and e=13 (cap overflow) ran on CPU.
    assert int(cache_on.slot_for_id[0, 12].item()) == 0
    assert int(cache_on.slot_for_id[0, 0].item()) == -1
    assert int(gs_on[2, 0].item()) == 0
    assert int(ci_on[2, 0].item()) == -1
    assert int(ci_on[2, 1].item()) == 13
    assert ci_on[:2, 1].tolist() == [11, 11]

    # At max_fetch=3, scan_all=True also evaluates cold 1-row miss e=13 and records rejected_1row_misses=1.
    fetched_mf3, cnt_mf3, _, _, _ = _run(scan_all=True, max_fetch=3)
    assert fetched_mf3 == [10, 12]
    assert cnt_mf3 == {
        "perm_admits": 1,
        "scratch_admits": 1,
        "rejected_1row_misses": 1,
        "rejected_mrow_misses": 1,
        "cpu_overflow_misses": 0,
        "unused_fetch_slots": 1,
    }


def test_hybrid_diagnostic_counters_unscored_protected_victims_scratch_exhausted():
    """Verify valid=0 unscored LRU branch mirrors rejection counters when all victims are protected and scratch fills."""
    dev = torch.device("cuda")
    L, E = 2, 32
    scratch_slots = 1
    num_cached = 16
    pool_size = num_cached + scratch_slots
    cache = SimpleNamespace(
        num_layers=L,
        num_experts=E,
        pool_sizes=[pool_size],
        pool_of_layer=[0] * L,
        slot_for_id=torch.full((L, E), -1, dtype=torch.int32, device=dev),
        id_of_slot=torch.full((pool_size,), -1, dtype=torch.int32, device=dev),
        usage=torch.zeros((pool_size,), dtype=torch.int64, device=dev),
        step=torch.zeros((), dtype=torch.int64, device=dev),
        src_indices=torch.zeros((E,), dtype=torch.int32, device=dev),
        evict_slots=torch.zeros((E,), dtype=torch.int32, device=dev),
        num_indices=torch.zeros((1,), dtype=torch.int64, device=dev),
        collect_stats=False,
        hybrid_fetch_fraction=None,
    )
    cache.pool_state = lambda layer_id: (cache.id_of_slot, cache.usage)
    for s in range(8):
        cache.id_of_slot[s] = s
        cache.slot_for_id[0, s] = s
        cache.usage[s] = 10 + s
        cache.id_of_slot[8 + s] = E + s
        cache.slot_for_id[1, s] = 8 + s
        cache.usage[8 + s] = 10 + s

    hc = torch.zeros((len(HYBRID_COUNTERS),), dtype=torch.int64, device=dev)
    rule = LearnedEvict(
        keep=torch.full((L, E), 0.70, dtype=torch.float32, device=dev),
        valid=torch.tensor([0], dtype=torch.int32, device=dev),
        target_of_layer=torch.arange(L, dtype=torch.int32, device=dev),
        start_layer=0,
        counters=torch.zeros((len(COUNTERS),), dtype=torch.int64, device=dev),
        global_rule=True,
        admit_gate=True,
        use_victim_queue=False,
        row_weight=1.0,
        scratch_slots=scratch_slots,
        scratch_min_rows=2,
        scan_all_misses=True,
        hybrid_counters=hc,
    )
    rule.bind_cache(cache, queue_size=16)
    # Protect every permanent resident slot (usage in 10..17 -> inside (0, 1000]).
    rule.protect[0].fill_(0)
    rule.protect[1].fill_(1000)

    # Three unique misses: e=10 (2 rows -> takes only scratch slot), e=11 (2 rows -> scratch full -> rejected_mrow),
    # e=12 (1 row -> fails perm & scratch_min_rows -> rejected_1row).
    q = torch.tensor([[10, 11], [10, 11], [12, 0]], dtype=torch.int32, device=dev)
    w = torch.full_like(q, 0.5, dtype=torch.float32)
    learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=3, clamp=False)
    n_copy = int(cache.num_indices.item())
    assert cache.src_indices[:n_copy].cpu().tolist() == [10]
    counts = dict(zip(HYBRID_COUNTERS, hc.cpu().tolist()))
    assert counts == {
        "perm_admits": 0,
        "scratch_admits": 1,
        "rejected_1row_misses": 1,
        "rejected_mrow_misses": 1,
        "cpu_overflow_misses": 0,
        "unused_fetch_slots": 2,
    }
