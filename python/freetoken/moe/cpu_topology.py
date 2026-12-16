"""Torch-free CPU topology detection and worker-pool affinity layout helpers."""
from __future__ import annotations

import os
import sys


def _process_allowed_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        return list(range(os.cpu_count() or 1))


def _win_physical_core_cpus() -> list[int]:
    """Return one logical CPU index per physical core on Windows via GetLogicalProcessorInformationEx."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    RelationProcessorCore = 0
    buf_len = wintypes.DWORD(0)
    kernel32.GetLogicalProcessorInformationEx(RelationProcessorCore, None, ctypes.byref(buf_len))
    if buf_len.value == 0:
        return []
    buf = (ctypes.c_ubyte * buf_len.value)()
    if not kernel32.GetLogicalProcessorInformationEx(RelationProcessorCore, buf, ctypes.byref(buf_len)):
        return []
    # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX header: DWORD Relationship, DWORD Size;
    # PROCESSOR_RELATIONSHIP (offset 8): BYTE Flags, BYTE EfficiencyClass, BYTE Reserved[20],
    # WORD GroupCount (offset 30), GROUP_AFFINITY GroupMask[1] (offset 32: KAFFINITY Mask [8B], WORD Group, WORD Res[3])
    reps: list[int] = []
    off = 0
    raw = bytes(buf)
    while off + 8 <= buf_len.value:
        rel = int.from_bytes(raw[off : off + 4], "little")
        size = int.from_bytes(raw[off + 4 : off + 8], "little")
        if size < 48 or off + size > buf_len.value:
            break
        if rel == RelationProcessorCore:
            mask = int.from_bytes(raw[off + 32 : off + 40], "little")
            group = int.from_bytes(raw[off + 40 : off + 42], "little")
            if mask:
                lsb = (mask & -mask).bit_length() - 1
                reps.append(group * 64 + lsb)
        off += size
    return sorted(set(reps))


def physical_core_cpus() -> list[int]:
    """One logical CPU per physical core, restricted to this process's affinity.

    MoE decode is memory-bandwidth-bound, so SMT siblings only contend for the
    same core's load ports without adding bandwidth. Picking one logical CPU per
    physical core (and pinning to it) gives the best, most stable bandwidth.
    Falls back to the full affinity set when topology is unavailable.
    """
    allowed = _process_allowed_cpus()
    if sys.platform == "win32":
        reps = [c for c in _win_physical_core_cpus() if c in set(allowed)]
        return reps or allowed or [0]
    reps: list[int] = []
    seen: set[str] = set()
    for cpu in allowed:
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
                key = f.read().strip()
        except OSError:
            reps.append(cpu)
            continue
        if key not in seen:
            seen.add(key)
            reps.append(cpu)
    return reps or allowed or [0]


def resolve_threads_and_affinity(requested: int) -> tuple[int, list[int]]:
    """Return (num_threads, core_ids) for the worker pool.

    ``requested == 0`` -> one thread per physical core, pinned to it (best for the
    bandwidth-bound GEMV: SMT siblings only contend for a core's load ports and the
    spin-barrier degrades badly when oversubscribed). An explicit count is honored,
    spreading first across physical cores, then across the remaining logical CPUs
    (so distinct hardware threads are used before any core is doubled up).
    """
    reps = physical_core_cpus()
    if requested and requested > 0:
        n = int(requested)
        allowed = _process_allowed_cpus()
        order = reps + [c for c in allowed if c not in set(reps)]
        if not order:
            order = [0]
        core_ids = [order[i % len(order)] for i in range(n)]
        return n, core_ids
    return len(reps), list(reps)


def resolve_auto_pool_layout(
    requested: int,
    *,
    flag_sync: bool,
    reserve_host_cores: int = 0,
    pin_coord_explicit: bool = False,
) -> tuple[int, list[int], int]:
    """Resolve ``(num_workers, worker_core_ids, coord_core)`` cleanly across CPU topologies.

    - ``requested == 0`` (auto): starts from physical cores, optionally leaves ``reserve_host_cores``
      physical cores unused by the CPU MoE pool (while keeping >= 2 workers when available),
      and assigns the last remaining physical core to the flag coordinator when ``flag_sync`` is True.
    - ``requested > 0`` (explicit): honors explicit worker count; leaves ``coord_core = -1`` unless
      ``pin_coord_explicit`` is True and a spare physical core exists.
    """
    nthreads, core_ids = resolve_threads_and_affinity(requested)
    coord_core = -1
    if requested == 0:
        r_host = max(0, int(reserve_host_cores))
        min_keep = 3 if flag_sync else 2
        if r_host > 0 and nthreads > min_keep:
            drop = min(r_host, nthreads - min_keep)
            nthreads -= drop
            core_ids = core_ids[:-drop]
        if flag_sync and nthreads > 2:
            coord_core = core_ids[-1]
            nthreads -= 1
            core_ids = core_ids[:-1]
    elif flag_sync and pin_coord_explicit:
        spare_phys = [c for c in physical_core_cpus() if c not in set(core_ids)]
        if spare_phys:
            coord_core = spare_phys[0]
    return nthreads, core_ids, coord_core
