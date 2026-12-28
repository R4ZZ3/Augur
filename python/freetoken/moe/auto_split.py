"""Auto-calibrated deadline-aware CPU/PCIe split for learned 3-way hybrid MoE decode.

Replaces hand-tuned ``fetch_frac`` / ``max_fetch`` heuristics with measured startup latency
tables ``P[f]`` (PCIe copy of ``f`` experts) and ``C[U, R]`` (CPU compute of ``U`` unique
experts across ``R`` active routes) for each eligible layer kind.

At decode time, ``_learned_ensure_hybrid_kernel`` ranks active missing experts by
``(descending multiplicity r, descending keep score, ascending expert id)`` and moves a
candidate expert from CPU to GPU (permanent slot if ``ADMIT_GATE`` passes, else
non-evicting ``fetch_scratch``) iff:

    max(P[f + 1], C[U - 1, R - r]) < max(P[f], C[U, R])

All tables live in fixed-shape device int32 nanosecond buffers bound before CUDA graph
capture, with zero host synchronization during decode replay.
"""
from __future__ import annotations

import itertools
import math
import os
import statistics
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)

_INT32_MAX_NS = 2_000_000_000
_DEFAULT_BUDGET_MS = 350.0
_DEFAULT_MAX_F = 16


def robust_trim_median(
    samples: Sequence[float],
    *,
    allow_zero: bool = False,
    mad_k: float = 3.5,
    spike_factor: float = 2.5,
) -> tuple[float, float, int] | None:
    """Compute a jitter-resistant location estimate ``(median, mad, n_rejected)`` for timing samples.

    Rejects transient OS / WDDM boot stalls (e.g. 16x spikes on cold Windows/WSL2 transfers)
    using two conservative passes while always retaining at least 3 samples when available:
    1. Upper-spike filter against the lower-quartile baseline ``q25`` (catches burst stalls
       affecting up to ~45% of samples without needing the overall median to stay uncorrupted).
    2. Symmetric MAD filter (``|x - med| <= mad_k * 1.4826 * mad``) on remaining samples.
    """
    clean = [float(x) for x in samples if math.isfinite(float(x)) and (float(x) >= 0.0 if allow_zero else float(x) > 0.0)]
    if not clean:
        return None
    clean.sort()
    n = len(clean)
    if n < 4:
        med = statistics.median(clean)
        mad = statistics.median([abs(x - med) for x in clean])
        return med, mad, 0

    kept = clean
    # Pass 1: lower-quartile upper-spike rejection (immune to multi-sample cold WDDM stall bursts).
    if n >= 5:
        q25 = clean[n // 4]
        if q25 > 0.0:
            cap = q25 * spike_factor
            no_spikes = [x for x in clean if x <= cap]
            if len(no_spikes) >= 3:
                kept = no_spikes

    # Pass 2: MAD-based symmetric outlier trim on remaining samples.
    med0 = statistics.median(kept)
    mad0 = statistics.median([abs(x - med0) for x in kept])
    if mad0 > 0.0:
        band = mad_k * 1.4826 * mad0
        inliers = [x for x in kept if abs(x - med0) <= band]
        if len(inliers) >= 3:
            kept = inliers

    med = statistics.median(kept)
    mad = statistics.median([abs(x - med) for x in kept])
    n_rejected = n - len(kept)
    return med, mad, n_rejected


@dataclass(frozen=True)
class AutoSplitTable:
    """Fixed-shape device nanosecond LUTs for one layer kind."""

    p_ns: torch.Tensor  # [max_f + 1] int32 CUDA
    c_ns: torch.Tensor  # [max_u + 1, max_r + 1] int32 CUDA
    max_f: int
    max_u: int
    max_r: int
    cpu_fit: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pcie_samples_ns: tuple[tuple[int, float], ...] = ()


def _solve_linear(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Solve a small (<= 3x3) dense linear system with partial pivoting; None if singular."""
    n = len(b)
    if n == 0:
        return []
    m = [list(row) + [rhs] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return None
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
        inv = 1.0 / m[col][col]
        for j in range(col, n + 1):
            m[col][j] *= inv
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
    return [m[i][n] for i in range(n)]


def fit_cpu_cost_model(
    samples: list[tuple[int, int, float]],
    *,
    relative_weights: bool = True,
) -> tuple[float, float, float] | None:
    """Fit nonnegative ``C(U, R) = b + a * U + d * (R - U)`` (ns) by exact active-set NNLS.

    ``samples`` is a sequence of ``(U, R, time_ns)`` with ``U >= 1`` and ``R >= U``.
    When ``relative_weights`` is True (default), applies scale-normalized weights
    ``w_i = (median(y) / y_i)^2`` to BOTH the normal equations and the active-set SSE so
    small-U knots (e.g., ``(1, 1)``) and large-R knots receive balanced relative accuracy
    with unit-independent weights.
    Returns ``(b, a, d)`` or ``None`` if samples are empty, non-finite, or degenerate.
    """
    clean: list[tuple[float, float, float, float]] = []
    for u, r, y in samples:
        if u < 1 or r < u or not math.isfinite(y) or y <= 0.0:
            return None
        clean.append((1.0, float(u), float(r - u), float(y)))
    if not clean:
        return None

    y_scale = statistics.median(row[3] for row in clean)
    if not math.isfinite(y_scale) or y_scale <= 0.0:
        return None
    weights = [((y_scale / row[3]) ** 2 if relative_weights else 1.0) for row in clean]

    # Build 3x3 weighted normal equations X^T W X and X^T W y.
    xtx = [[0.0] * 3 for _ in range(3)]
    xty = [0.0] * 3
    for (x0, x1, x2, y), w in zip(clean, weights):
        xs = (x0, x1, x2)
        for i in range(3):
            xty[i] += w * xs[i] * y
            for j in range(3):
                xtx[i][j] += w * xs[i] * xs[j]

    best_sse = float("inf")
    best_theta: tuple[float, float, float] | None = None

    for mask in range(1, 8):
        active = [i for i in range(3) if (mask >> i) & 1]
        sub_a = [[xtx[i][j] for j in active] for i in active]
        sub_b = [xty[i] for i in active]
        sol = _solve_linear(sub_a, sub_b)
        if sol is None:
            continue
        if any(not math.isfinite(v) or v < -1e-6 for v in sol):
            continue
        theta = [0.0, 0.0, 0.0]
        for idx, val in zip(active, sol):
            theta[idx] = max(0.0, val)
        sse = sum(
            w * ((theta[0] * x0 + theta[1] * x1 + theta[2] * x2 - y) ** 2)
            for (x0, x1, x2, y), w in zip(clean, weights)
        )
        if sse < best_sse:
            best_sse = sse
            best_theta = (theta[0], theta[1], theta[2])

    if best_theta is None:
        return None
    b, a, d = best_theta
    if b + a <= 0.0:
        return None
    return (b, a, d)


def build_pcie_lut(samples: dict[int, float], max_f: int) -> list[int] | None:
    """Build a monotone int32 ns LUT ``P[0..max_f]`` minus the ``f=0`` launch baseline."""
    if max_f < 0 or 0 not in samples:
        return None
    t0 = float(samples[0])
    if not math.isfinite(t0) or t0 < 0.0:
        return None
    pts = sorted((int(f), float(t)) for f, t in samples.items() if int(f) >= 0)
    if len(pts) < 2:
        return None
    xs: list[int] = []
    ys: list[float] = []
    prev = 0.0
    for f, t in pts:
        if not math.isfinite(t) or t < 0.0:
            return None
        val = 0.0 if f == 0 else max(prev, t - t0)
        xs.append(f)
        ys.append(val)
        prev = val
    if ys[-1] <= 0.0:
        return None

    # Tail slope for extrapolation above the largest measured f.
    tail_slope = 0.0
    for i in range(len(xs) - 1, 0, -1):
        df = xs[i] - xs[i - 1]
        dy = ys[i] - ys[i - 1]
        if df > 0 and dy > 0.0:
            tail_slope = dy / df
            break
    if tail_slope <= 0.0 and xs[-1] > 0:
        tail_slope = ys[-1] / xs[-1]

    lut = [0] * (max_f + 1)
    seg = 0
    for f in range(1, max_f + 1):
        while seg + 1 < len(xs) and xs[seg + 1] < f:
            seg += 1
        if f <= xs[-1]:
            x0, x1 = xs[seg], xs[seg + 1]
            y0, y1 = ys[seg], ys[seg + 1]
            if x1 == x0:
                val = y1
            else:
                val = y0 + (y1 - y0) * ((f - x0) / (x1 - x0))
        else:
            val = ys[-1] + tail_slope * (f - xs[-1])
        lut[f] = max(lut[f - 1], min(_INT32_MAX_NS, int(round(val))))
    return lut


def build_auto_split_table(
    p_lut_ns: list[int],
    cpu_fn_or_params: tuple[float, float, float] | Callable[[int, int], float],
    max_u: int,
    max_r: int,
    device: torch.device,
    *,
    pcie_samples_ns: dict[int, float] | None = None,
) -> AutoSplitTable:
    """Materialize fixed-shape int32 ns LUT tensors on ``device``."""
    max_f = len(p_lut_ns) - 1
    assert max_f >= 0 and max_u >= 0 and max_r >= 0
    p_clamped = [0] + [max(0, min(_INT32_MAX_NS, int(v))) for v in p_lut_ns[1:]]
    for i in range(1, len(p_clamped)):
        if p_clamped[i] < p_clamped[i - 1]:
            p_clamped[i] = p_clamped[i - 1]

    if callable(cpu_fn_or_params):
        cpu_fn = cpu_fn_or_params
        fit_tuple = (0.0, 0.0, 0.0)
    else:
        b, a, d = cpu_fn_or_params
        fit_tuple = (float(b), float(a), float(d))

        def cpu_fn(u: int, r: int) -> float:
            if u <= 0 or r <= 0:
                return 0.0
            eff_r = max(u, r)
            return b + a * u + d * (eff_r - u)

    c_rows: list[list[int]] = [[0] * (max_r + 1) for _ in range(max_u + 1)]
    for u in range(1, max_u + 1):
        for r in range(1, max_r + 1):
            val = int(round(cpu_fn(u, max(u, r))))
            c_rows[u][r] = max(0, min(_INT32_MAX_NS, val))

    p_t = torch.tensor(p_clamped, dtype=torch.int32, device=device).contiguous()
    c_t = torch.tensor(c_rows, dtype=torch.int32, device=device).contiguous()
    sample_items = tuple(sorted((int(k), float(v)) for k, v in (pcie_samples_ns or {}).items()))
    return AutoSplitTable(
        p_ns=p_t,
        c_ns=c_t,
        max_f=max_f,
        max_u=max_u,
        max_r=max_r,
        cpu_fit=fit_tuple,
        pcie_samples_ns=sample_items,
    )


def _fill_cpu_probe_ids(ids_buf: torch.Tensor, rows: int, top_k: int, u: int, r: int, E: int, step_idx: int) -> None:
    """Populate ``ids_buf[:rows, :top_k]`` with ``u`` rotating disjoint experts over ``r`` active routes."""
    ids_buf[:rows].fill_(-1)
    base = (step_idx * max(u, top_k, 1)) % E
    experts = [(base + j) % E for j in range(u)]
    if r == u:
        # Spread singles round-robin across rows (matching sparse verify batches).
        row_pos = [0] * rows
        for idx, eid in enumerate(experts):
            row = idx % rows
            col = row_pos[row]
            if col < top_k:
                ids_buf[row, col] = eid
                row_pos[row] = col + 1
    elif r == u * rows and u <= top_k:
        for row in range(rows):
            for col, eid in enumerate(experts):
                ids_buf[row, col] = eid
    else:
        # General fallback: place each unique expert once, then repeat across rows until r routes placed.
        placed = 0
        row_pos = [0] * rows
        for eid in experts:
            for row in range(rows):
                if row_pos[row] < top_k:
                    ids_buf[row, row_pos[row]] = eid
                    row_pos[row] += 1
                    placed += 1
                    break
        for eid in itertools.cycle(experts):
            if placed >= r:
                break
            added = False
            for row in range(rows):
                if row_pos[row] < top_k and eid not in ids_buf[row, :row_pos[row]].tolist():
                    ids_buf[row, row_pos[row]] = eid
                    row_pos[row] += 1
                    placed += 1
                    added = True
                    break
            if not added:
                break


def _probe_cpu_kind(
    executor,
    layer_id: int,
    rows: int,
    top_k: int,
    E: int,
    deadline_ns: int,
    *,
    prewarm: int = 8,
    warmups: int = 2,
    iters: int = 7,
    out_stats: dict[tuple[int, int], tuple[float, float, int]] | None = None,
) -> list[tuple[int, int, float]] | None:
    """Measure pooled-median CPU MoE latency (ns) over interleaved forward/reverse (U, R) passes."""
    io = executor._io
    max_routes = rows * top_k
    max_single = min(E, max_routes)
    raw_pts = [
        (1, 1),
        (min(4, max_single), min(4, max_single)),
        (min(8, max_single), min(8, max_single)),
        (1, min(rows, max_routes)),
        (min(4, top_k, E), min(4, top_k, E) * rows),
    ]
    pts: list[tuple[int, int]] = []
    for u, r in raw_pts:
        if 1 <= u <= E and u <= r <= max_routes and (u, r) not in pts:
            pts.append((u, r))
    if len(pts) < 2:
        return None

    saved_x = io["x"][:rows].clone()
    saved_w = io["w"][:rows].clone()
    saved_ids = io["ids"][:rows].clone()
    saved_y = io["y"][:rows].clone()
    try:
        io["x"][:rows].fill_(0.0625)
        io["w"][:rows].fill_(1.0 / max(1, top_k))
        step_idx = 0
        # Global pool pre-warmup so turbo/P-states and thread spin-wait stabilize before timing (1, 1).
        pw_u, pw_r = pts[min(1, len(pts) - 1)]
        for _ in range(max(0, prewarm)):
            if time.perf_counter_ns() >= deadline_ns:
                return None
            _fill_cpu_probe_ids(io["ids"], rows, top_k, pw_u, pw_r, E, step_idx)
            step_idx += 1
            executor._ext.run(layer_id, rows)

        # Interleave forward and reverse knot order and pool samples by median to reduce order bias.
        pooled: dict[tuple[int, int], list[float]] = {pt: [] for pt in pts}
        schedule = list(pts) + list(reversed(pts))
        for u, r in schedule:
            for _ in range(warmups):
                if time.perf_counter_ns() >= deadline_ns:
                    return None
                _fill_cpu_probe_ids(io["ids"], rows, top_k, u, r, E, step_idx)
                step_idx += 1
                executor._ext.run(layer_id, rows)
            for _ in range(iters):
                if time.perf_counter_ns() >= deadline_ns:
                    return None
                _fill_cpu_probe_ids(io["ids"], rows, top_k, u, r, E, step_idx)
                step_idx += 1
                t0 = time.perf_counter_ns()
                executor._ext.run(layer_id, rows)
                pooled[(u, r)].append(float(time.perf_counter_ns() - t0))

        results: list[tuple[int, int, float]] = []
        for pt in pts:
            samps = pooled[pt]
            rob = robust_trim_median(samps, allow_zero=False)
            if rob is None:
                return None
            med, mad, n_rej = rob
            if not math.isfinite(med) or med <= 0.0:
                return None
            if out_stats is not None:
                out_stats[pt] = (med, mad, n_rej)
            results.append((pt[0], pt[1], med))
        return results
    finally:
        io["x"][:rows].copy_(saved_x)
        io["w"][:rows].copy_(saved_w)
        io["ids"][:rows].copy_(saved_ids)
        io["y"][:rows].copy_(saved_y)


def _probe_pcie_kind(
    cache,
    hooks,
    layer_id: int,
    max_f: int,
    use_striped: bool,
    deadline_ns: int,
    *,
    prewarm: int = 4,
    warmups: int = 2,
    iters: int = 5,
    out_stats: dict[int, tuple[float, float, int]] | None = None,
) -> dict[int, float] | None:
    """Measure jitter-filtered PCIe gather latency (ns) over interleaved forward/reverse passes."""
    if max_f < 1:
        return None
    dev = cache.device
    E = int(cache.num_experts)
    # Pick unused destination slots so resident slots (if any) are never overwritten.
    id_of_slot, _ = cache.pool_state(layer_id)
    free_slots = torch.nonzero(id_of_slot < 0, as_tuple=False).view(-1)
    if int(free_slots.numel()) < max_f:
        return None
    dst_slots = free_slots[:max_f].to(torch.int32).contiguous()

    knots = sorted({f for f in (0, 1, 2, 4, 8, max_f) if 0 <= f <= max_f})
    if len(knots) < 2:
        return None

    saved_evict = cache.evict_slots[:max_f].clone()
    saved_src = cache.src_indices[:max_f].clone()
    saved_num = cache.num_indices.clone()
    saved_layer = cache._pending_src_layer
    saved_whole = cache._pending_whole_layer
    saved_counters = hooks.demand.counters[layer_id].clone() if use_striped else None
    saved_choices = hooks.demand.choices[layer_id * E : (layer_id + 1) * E].clone() if use_striped else None

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    stream = hooks.demand.stream if use_striped else torch.cuda.current_stream(dev)

    def setup_desc(f: int, rot: int) -> None:
        if f > 0:
            src_ids = ((torch.arange(f, dtype=torch.int32, device=dev) + rot) % E).to(torch.int32)
            cache.evict_slots[:f].copy_(dst_slots[:f])
            cache.src_indices[:f].copy_(src_ids)
        cache.num_indices.fill_(f)
        cache._pending_src_layer = layer_id
        cache._pending_whole_layer = False

    def run_copy() -> None:
        if use_striped:
            hooks.demand.launch(cache, layer_id)
        else:
            cache.copy_missing()

    try:
        torch.cuda.synchronize(dev)
        out: dict[int, float] = {}
        rot = 0
        # Keep ALL descriptor writes, warmups, events, and launches serialized on `stream`
        # so consecutive gathers can never race with descriptor updates across streams.
        with torch.cuda.stream(stream):
            # One untimed JIT/cache warmup launch + real-transfer pre-warmup touching pinned host banks
            # so WDDM page tables and PCIe link power states wake up before timed sampling starts.
            t_jit0 = time.perf_counter_ns()
            setup_desc(0, 0)
            run_copy()
            pw_f = min(4, max_f)
            for _ in range(max(0, prewarm)):
                setup_desc(pw_f, rot)
                rot = (rot + max(1, pw_f)) % E
                run_copy()
            stream.synchronize()
            jit_ns = time.perf_counter_ns() - t_jit0
            eff_deadline_ns = deadline_ns + min(jit_ns, 2_000_000_000)

            # Interleave forward and reverse knot passes and pool samples with robust outlier trimming.
            pooled: dict[int, list[float]] = {f: [] for f in knots}
            schedule = list(knots) + list(reversed(knots))
            for f in schedule:
                for _ in range(warmups):
                    if time.perf_counter_ns() >= eff_deadline_ns:
                        logger.warning("auto-split: PCIe probe timed out at f=%d (warmup)", f)
                        return None
                    setup_desc(f, rot)
                    rot = (rot + max(1, f)) % E
                    run_copy()
                stream.synchronize()
                for _ in range(iters):
                    if time.perf_counter_ns() >= eff_deadline_ns:
                        logger.warning("auto-split: PCIe probe timed out at f=%d", f)
                        return None
                    setup_desc(f, rot)
                    rot = (rot + max(1, f)) % E
                    start.record(stream)
                    run_copy()
                    end.record(stream)
                    end.synchronize()
                    pooled[f].append(float(start.elapsed_time(end)) * 1e6)

            for f in knots:
                rob = robust_trim_median(pooled[f], allow_zero=(f == 0))
                if rob is None:
                    return None
                med, mad, n_rej = rob
                if not math.isfinite(med) or med < 0.0:
                    return None
                if out_stats is not None:
                    out_stats[f] = (med, mad, n_rej)
                out[f] = med
        return out
    finally:
        torch.cuda.synchronize(dev)
        cache.evict_slots[:max_f].copy_(saved_evict)
        cache.src_indices[:max_f].copy_(saved_src)
        cache.num_indices.copy_(saved_num)
        cache._pending_src_layer = saved_layer
        cache._pending_whole_layer = saved_whole
        if use_striped and saved_counters is not None and saved_choices is not None:
            hooks.demand.counters[layer_id].copy_(saved_counters)
            hooks.demand.choices[layer_id * E : (layer_id + 1) * E].copy_(saved_choices)
        torch.cuda.synchronize(dev)


def calibrate_auto_split(
    engine,
    cache,
    hooks,
    *,
    budget_ms: float | None = None,
) -> list[AutoSplitTable | None] | None:
    """Measure per-kind CPU and PCIe curves on the live model and return per-layer LUTs.

    Returns ``None`` if hybrid 3-way auto-split is inapplicable or no layer kind completed
    cleanly within the time budget (preserving the baseline path with zero behavior change).
    """
    if getattr(cache, "decode_target", None) != "hybrid":
        return None
    executor = getattr(cache, "cpu_executor", None)
    learned = getattr(hooks, "learned", None)
    if executor is None or learned is None or not getattr(learned, "hybrid_3way", False):
        return None
    if cache.device.type != "cuda":
        return None

    if budget_ms is None:
        budget_ms = float(os.environ.get("FREETOKEN_SPEC_AUTO_SPLIT_BUDGET_MS", str(_DEFAULT_BUDGET_MS)))
    t_start_ns = time.perf_counter_ns()
    deadline_ns = t_start_ns + int(max(10.0, budget_ms) * 1e6)

    L = int(cache.num_layers)
    E = int(cache.num_experts)
    rows = int(hooks.rows)
    top_k = int(hooks.top_k)
    max_routes = rows * top_k
    max_u = min(E, max_routes)
    plan_cap = int(cache.src_indices.numel())

    unpinned = set(getattr(cache, "_unpinned_layers", ()))
    locked = set(getattr(cache, "locked_hybrid", ()))
    striped_ok = (
        getattr(hooks, "demand", None) is not None
        and len(cache.pool_sizes) == 1
        and bool(getattr(cache, "_copy_fused_ok", False))
        and not any(bool((sizes % 8 != 0).any()) for sizes in getattr(cache, "_copy_feat_bytes", ()))
    )

    profile_keys: list | None = None
    profile_labels: list[str] | None = None
    if hasattr(engine, "_profile_layer_rows"):
        try:
            row_info = engine._profile_layer_rows()
            if row_info is not None:
                profile_keys, profile_labels, _ = row_info
        except Exception:  # noqa: BLE001
            profile_keys = None

    groups: dict[tuple, list[int]] = {}
    group_labels: dict[tuple, str] = {}
    for layer_id in range(L):
        if layer_id in unpinned or layer_id in locked:
            continue
        if not bool(getattr(cache, "_copy_fused_ok", False)) and not striped_ok:
            continue
        pool_idx = int(cache.pool_of_layer[layer_id])
        pool_cap = int(cache.pool_sizes[pool_idx])
        f_cap = min(_DEFAULT_MAX_F, plan_cap, pool_cap, E, max_routes)
        if f_cap < 1:
            continue
        kind_key = profile_keys[layer_id] if profile_keys is not None else (cache.layer_layout[layer_id], getattr(cache, "quant_format", ""))
        label = profile_labels[layer_id] if profile_labels is not None else str(kind_key)
        copy_backend = "striped" if striped_ok else "fused"
        gkey = (kind_key, int(executor.num_threads), rows, copy_backend, pool_idx, f_cap)
        groups.setdefault(gkey, []).append(layer_id)
        group_labels[gkey] = label

    if not groups:
        return None

    torch.cuda.synchronize(cache.device)
    tables: list[AutoSplitTable | None] = [None] * L
    calibrated = 0

    for gkey, layer_ids in groups.items():
        if time.perf_counter_ns() >= deadline_ns:
            logger.warning("auto-split: budget %.0f ms exhausted before calibrating %s; keeping baseline for %d layers",
                           budget_ms, group_labels[gkey], len(layer_ids))
            break
        rep_layer = layer_ids[0]
        _, _, _, copy_backend, _, f_cap = gkey
        use_striped = copy_backend == "striped"
        cpu_stats: dict[tuple[int, int], tuple[float, float, int]] = {}
        pcie_stats: dict[int, tuple[float, float, int]] = {}
        try:
            cpu_samples = _probe_cpu_kind(executor, rep_layer, rows, top_k, E, deadline_ns, out_stats=cpu_stats)
            if cpu_samples is None:
                logger.warning("auto-split: CPU probe incomplete for %s; falling back to baseline", group_labels[gkey])
                continue
            cpu_fit = fit_cpu_cost_model(cpu_samples)
            if cpu_fit is None:
                logger.warning("auto-split: CPU fit degenerate for %s; falling back to baseline", group_labels[gkey])
                continue
            pcie_samples = _probe_pcie_kind(cache, hooks, rep_layer, f_cap, use_striped, deadline_ns, out_stats=pcie_stats)
            if pcie_samples is None:
                logger.warning("auto-split: PCIe probe incomplete for %s; falling back to baseline", group_labels[gkey])
                continue
            p_lut = build_pcie_lut(pcie_samples, f_cap)
            if p_lut is None:
                logger.warning("auto-split: PCIe LUT degenerate for %s; falling back to baseline", group_labels[gkey])
                continue
            table = build_auto_split_table(
                p_lut, cpu_fit, max_u, max_routes, cache.device, pcie_samples_ns=pcie_samples,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("auto-split: calibration failed for %s (%s); falling back to baseline", group_labels[gkey], exc)
            continue

        for l_id in layer_ids:
            tables[l_id] = table
        calibrated += len(layer_ids)
        b_us, a_us, d_us = (v / 1e3 for v in cpu_fit)
        p1_us = p_lut[min(1, f_cap)] / 1e3
        p4_us = p_lut[min(4, f_cap)] / 1e3
        pf_us = p_lut[f_cap] / 1e3
        c11_fit_us = b_us + a_us
        c11_raw_us = (cpu_stats[(1, 1)][0] / 1e3) if (1, 1) in cpu_stats else float("nan")
        cpu_rej = sum(v[2] for v in cpu_stats.values())
        pcie_rej = sum(v[2] for v in pcie_stats.values())
        knots_str = " ".join(
            f"({u},{r})={med/1e3:.1f}+-{mad/1e3:.1f}us"
            for (u, r), (med, mad, _) in cpu_stats.items()
        )
        elapsed_ms = (time.perf_counter_ns() - t_start_ns) / 1e6
        logger.info(
            "auto-split: %d %s layers (%s, rows=%d, threads=%d, F=%d): "
            "CPU b=%.1fus a=%.1fus d=%.1fus | C11 fit=%.1fus raw=%.1fus (fit-P1=%+.1fus raw-P1=%+.1fus) | "
            "PCIe P[1]=%.1fus P[4]=%.1fus P[%d]=%.1fus | outliers_rej=(cpu=%d,pcie=%d) | knots=[%s] (%.1fms)",
            len(layer_ids), group_labels[gkey], copy_backend, rows, executor.num_threads, f_cap,
            b_us, a_us, d_us, c11_fit_us, c11_raw_us, c11_fit_us - p1_us, c11_raw_us - p1_us,
            p1_us, p4_us, f_cap, pf_us, cpu_rej, pcie_rej, knots_str, elapsed_ms,
        )

    if calibrated == 0:
        return None
    return tables
