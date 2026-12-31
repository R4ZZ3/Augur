"""Torch-free, zero-VRAM hardware probe and auto-configuration recommender (``ft probe``).

Inspects GPU VRAM (total and live free), compute capability, CUDA nvcc version,
OS/WDDM status, physical CPU cores, live host RAM, and free disk space, then computes
estimated hardware-adaptive model and launch recommendations for consumer NVIDIA GPUs
(8 GB to 48+ GB) across Native Windows, WSL2, and Linux.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

_OS_HEADROOM_GIB = 8.0
_EMBED_OVERHEAD_GIB = 1.0


@dataclass(frozen=True)
class HardwareInfo:
    platform_name: str
    is_wddm: bool
    gpu_name: str
    vram_total_mib: int
    vram_free_mib: int
    compute_cap: str
    compute_major: int
    compute_minor: int
    nvcc_version: str | None
    nvcc_ok: bool
    phys_cores: int
    logical_cpus: int
    ram_total_gib: float
    ram_avail_gib: float
    disk_free_gib: float
    pcie_gen: int | None = None


@dataclass(frozen=True)
class ModelTierSpec:
    preset: str
    repo_id: str
    display_name: str
    disk_gb: float
    min_vram_gib: float
    min_free_vram_gib: float
    fits_in_vram_gib: float
    min_compute: tuple[int, int]
    est_banks_gib: float
    est_ple_gib: float
    is_qwen4: bool
    is_fp8_qwen4: bool
    requires_draft: bool
    default_k: int


MODEL_CATALOG: dict[str, ModelTierSpec] = {
    "inkling2": ModelTierSpec(
        preset="inkling2",
        repo_id="thinkingmachines/Inkling-2-Mini",
        display_name="Inkling 2 Mini (SF4+MX8)",
        disk_gb=25.0,
        min_vram_gib=7.5,
        min_free_vram_gib=6.0,
        fits_in_vram_gib=22.0,
        min_compute=(8, 0),
        est_banks_gib=14.0,
        est_ple_gib=0.0,
        is_qwen4=False,
        is_fp8_qwen4=False,
        requires_draft=False,
        default_k=7,
    ),
    "qwen4-mtp": ModelTierSpec(
        preset="qwen4-mtp",
        repo_id="RadixArk/Qwen4-35B-A3B-NVFP4",
        display_name="Qwen4-35B-A3B-NVFP4 (1207 MTP)",
        disk_gb=45.0,
        min_vram_gib=11.0,
        min_free_vram_gib=9.5,
        fits_in_vram_gib=30.0,
        min_compute=(8, 0),
        est_banks_gib=18.5,
        est_ple_gib=19.1,
        is_qwen4=True,
        is_fp8_qwen4=False,
        requires_draft=False,
        default_k=4,
    ),
    "qwen4-fp8": ModelTierSpec(
        preset="qwen4-fp8",
        repo_id="Qwen/Qwen4-35B-A3B-FP8",
        display_name="Qwen4-35B-A3B-FP8 (1207 MTP)",
        disk_gb=60.0,
        min_vram_gib=15.0,
        min_free_vram_gib=13.0,
        fits_in_vram_gib=60.0,
        min_compute=(8, 9),
        est_banks_gib=33.5,
        est_ple_gib=19.1,
        is_qwen4=True,
        is_fp8_qwen4=True,
        requires_draft=False,
        default_k=3,
    ),
    "qwen4-swift-fp8": ModelTierSpec(
        preset="qwen4-swift-fp8",
        repo_id="ukisai/Swift-Qwen4-35B-A3B-FP8",
        display_name="Swift-Qwen4-35B-A3B-FP8 (1207 MTP)",
        disk_gb=60.0,
        min_vram_gib=15.0,
        min_free_vram_gib=13.0,
        fits_in_vram_gib=60.0,
        min_compute=(8, 9),
        est_banks_gib=33.5,
        est_ple_gib=19.1,
        is_qwen4=True,
        is_fp8_qwen4=True,
        requires_draft=False,
        default_k=3,
    ),
    "thinkingcap-nvfp4": ModelTierSpec(
        preset="thinkingcap-nvfp4",
        repo_id="bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4",
        display_name="ThinkingCap-Qwen4-35B-A3B-NVFP4 (NVFP4 MTP)",
        disk_gb=45.0,
        min_vram_gib=11.0,
        min_free_vram_gib=9.5,
        fits_in_vram_gib=30.0,
        min_compute=(8, 0),
        est_banks_gib=18.5,
        est_ple_gib=19.1,
        is_qwen4=True,
        is_fp8_qwen4=False,
        requires_draft=False,
        default_k=4,
    ),
    "qwen36": ModelTierSpec(
        preset="qwen36",
        repo_id="Qwen/Qwen3.6-35B-A3B-FP8",
        display_name="Qwen3.6-35B-A3B-FP8",
        disk_gb=40.0,
        min_vram_gib=7.5,
        min_free_vram_gib=6.5,
        fits_in_vram_gib=38.0,
        min_compute=(8, 9),
        est_banks_gib=31.0,
        est_ple_gib=0.0,
        is_qwen4=False,
        is_fp8_qwen4=False,
        requires_draft=True,
        default_k=7,
    ),
    "nemochonk-nano-95b": ModelTierSpec(
        preset="nemochonk-nano-95b",
        repo_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        display_name="NemoChonk-Nano-95B-A7B-Preview (MXFP4 + MTP)",
        disk_gb=62.0,
        min_vram_gib=15.0,
        min_free_vram_gib=13.5,
        fits_in_vram_gib=64.0,
        min_compute=(8, 9),
        est_banks_gib=44.6,
        est_ple_gib=0.0,
        is_qwen4=False,
        is_fp8_qwen4=False,
        requires_draft=False,
        default_k=3,
    ),
}


def detect_platform() -> tuple[str, bool]:
    if sys.platform == "win32":
        return "Windows Native", True
    if "microsoft" in platform.release().lower():
        return "WSL2", True
    return "Linux", False


def _query_gpu() -> tuple[str, int, int, str, int, int, int | None]:
    def _parse_pcie_gen(raw: str) -> int | None:
        s = raw.strip()
        if s.isdigit():
            val = int(s)
            return val if val > 0 else None
        return None

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,compute_cap,pcie.link.gen.max",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip().splitlines()[0]
        parts_csv = [x.strip() for x in out.split(",")]
        name, tot, free, cc = parts_csv[:4]
        pcie_gen = _parse_pcie_gen(parts_csv[4]) if len(parts_csv) > 4 else None
        parts = cc.split(".")
        maj = int(parts[0]) if parts and parts[0].isdigit() else 0
        min_ = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        return name, int(tot), int(free), f"sm_{maj}{min_}", maj, min_, pcie_gen
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip().splitlines()[0]
        name, tot, free, cc = [x.strip() for x in out.split(",")]
        parts = cc.split(".")
        maj = int(parts[0]) if parts and parts[0].isdigit() else 0
        min_ = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        return name, int(tot), int(free), f"sm_{maj}{min_}", maj, min_, None
    except Exception:
        return "Unknown GPU", 0, 0, "sm_00", 0, 0, None


def _query_nvcc() -> tuple[str | None, bool]:
    candidates = []
    if cuda_home := os.environ.get("CUDA_HOME"):
        candidates.append(str(Path(cuda_home) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")))
    if found := shutil.which("nvcc"):
        candidates.append(found)
    for exe in candidates:
        if not Path(exe).exists():
            continue
        try:
            out = subprocess.check_output([exe, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10)
            m = re.search(r"release\s+(\d+)\.(\d+)", out)
            if m:
                maj, min_ = int(m.group(1)), int(m.group(2))
                return f"{maj}.{min_}", maj >= 13
        except Exception:
            continue
    return None, False


def _query_ram_gib() -> tuple[float, float]:
    if sys.platform == "win32":
        try:
            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemStatusEx(dwLength=ctypes.sizeof(_MemStatusEx))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return round(ms.ullTotalPhys / (1 << 30), 2), round(ms.ullAvailPhys / (1 << 30), 2)
        except Exception:
            pass
        return 0.0, 0.0
    try:
        tot = avail = 0.0
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemTotal:"):
                tot = int(ln.split()[1]) / (1024 * 1024)
            elif ln.startswith("MemAvailable:"):
                avail = int(ln.split()[1]) / (1024 * 1024)
        return round(tot, 2), round(avail, 2)
    except Exception:
        return 0.0, 0.0


def _query_phys_cores() -> tuple[int, int]:
    logical = os.cpu_count() or 1
    try:
        from freetoken.moe.cpu_topology import physical_core_cpus

        phys = max(1, len(physical_core_cpus()))
        return phys, logical
    except Exception:
        return max(1, logical // 2), logical


def probe_hardware(path_for_disk: str | None = None) -> HardwareInfo:
    plat, is_wddm = detect_platform()
    gname, vtot, vfree, cc, cmaj, cmin, pcie_gen = _query_gpu()
    nvcc_v, nvcc_ok = _query_nvcc()
    phys, logical = _query_phys_cores()
    rtot, ravail = _query_ram_gib()
    disk_target = path_for_disk or os.environ.get("HF_HUB_CACHE") or os.getcwd()
    try:
        disk_free = round(shutil.disk_usage(disk_target).free / (1 << 30), 1)
    except Exception:
        disk_free = 0.0
    return HardwareInfo(
        platform_name=plat,
        is_wddm=is_wddm,
        gpu_name=gname,
        vram_total_mib=vtot,
        vram_free_mib=vfree,
        compute_cap=cc,
        compute_major=cmaj,
        compute_minor=cmin,
        nvcc_version=nvcc_v,
        nvcc_ok=nvcc_ok,
        phys_cores=phys,
        logical_cpus=logical,
        ram_total_gib=rtot,
        ram_avail_gib=ravail,
        disk_free_gib=disk_free,
        pcie_gen=pcie_gen,
    )


def safe_memory_ratio(hw: HardwareInfo) -> float:
    vram_gib = hw.vram_total_mib / 1024.0
    if hw.is_wddm:
        return 0.84 if vram_gib <= 12.5 else 0.86
    return 0.86 if vram_gib <= 12.5 else 0.88


def _host_pin_caps_gib(hw: HardwareInfo) -> tuple[float | None, float | None]:
    """Return ``(engine_default_pin_cap_gib, safe_override_pin_cap_gib)`` for this host.

    Matches ``engine.py:_pin_budget_bytes()`` defaults (55% Windows Native, 40% WSL2,
    uncapped plain Linux). Explicit ``FREETOKEN_PIN_BUDGET_GB`` overrides are bounded
    by both a conservative platform share (70% Windows Native, 45% WSL2) and live
    available RAM minus 8 GiB OS headroom.
    """
    if hw.ram_total_gib <= 0 or hw.ram_avail_gib <= 0:
        return None, None
    avail_headroom = max(0.0, hw.ram_avail_gib - _OS_HEADROOM_GIB)
    if not hw.is_wddm:
        return None, None
    if hw.platform_name == "Windows Native":
        default_cap = hw.ram_total_gib * 0.55
        override_cap = min(hw.ram_total_gib * 0.70, avail_headroom)
        return round(default_cap, 2), round(override_cap, 2)
    # WSL2
    default_cap = hw.ram_total_gib * 0.40
    override_cap = min(hw.ram_total_gib * 0.45, avail_headroom)
    return round(default_cap, 2), round(override_cap, 2)


def _mode_requirements_gib(spec: ModelTierSpec, *, ple_backend: str) -> tuple[float, float]:
    """Return estimated ``(pin_need_gib, avail_ram_need_gib)`` for ``spec`` and ``ple_backend``."""
    ple = spec.est_ple_gib if (spec.is_qwen4 and ple_backend == "pinned") else 0.0
    pin_need = spec.est_banks_gib + ple
    ram_need = pin_need + _EMBED_OVERHEAD_GIB + _OS_HEADROOM_GIB
    return pin_need, ram_need


def _mode_fits(hw: HardwareInfo, spec: ModelTierSpec, *, ple_backend: str) -> tuple[bool, int | None, str | None]:
    """Check whether ``spec`` fits host RAM and platform pin limits under ``ple_backend``.

    Returns ``(fits, recommended_pin_budget_gb, reason_if_not)``.
    """
    if hw.ram_total_gib <= 0 or hw.ram_avail_gib <= 0:
        return False, None, "Host RAM could not be detected."
    if spec.preset == "nemochonk-nano-95b":
        from freetoken.moe.nemochonk_config import resolve_nemochonk_launch

        plan = resolve_nemochonk_launch(
            platform_name=hw.platform_name,
            is_wddm=hw.is_wddm,
            vram_gib=hw.vram_total_mib / 1024.0 if hw.vram_total_mib > 0 else 16.0,
            ram_total_gib=hw.ram_total_gib,
            ram_avail_gib=hw.ram_avail_gib,
            pcie_gen=hw.pcie_gen,
            compute_major=hw.compute_major if hw.compute_major > 0 else None,
        )
        if not plan.full_pin_ok:
            reason = " ".join(plan.blocking) if plan.blocking else "NemoChonk full-pin host budget infeasible."
            return False, None, reason
        pin_int = int(round(plan.pin_budget_gb)) if plan.pin_budget_gb is not None else None
        return True, pin_int, None
    pin_need, ram_need = _mode_requirements_gib(spec, ple_backend=ple_backend)
    if hw.ram_avail_gib < ram_need:
        return (
            False,
            None,
            f"Available host RAM ({hw.ram_avail_gib:.1f} GiB) is below estimated {ram_need:.1f} GiB needed "
            f"for {spec.display_name} ({ple_backend} PLE: ~{pin_need:.1f} GiB pinned + {_EMBED_OVERHEAD_GIB:.0f} GiB embed + {_OS_HEADROOM_GIB:.0f} GiB OS headroom).",
        )
    default_cap, override_cap = _host_pin_caps_gib(hw)
    if not hw.is_wddm:
        return True, None, None
    assert override_cap is not None and default_cap is not None
    if override_cap < pin_need:
        return (
            False,
            None,
            f"Safe {hw.platform_name} pin ceiling ({override_cap:.1f} GiB, engine default {default_cap:.1f} GiB) "
            f"is below estimated ~{pin_need:.1f} GiB pinned requirement for {spec.display_name} ({ple_backend} PLE).",
        )
    if spec.is_fp8_qwen4:
        target = 58.0 if ple_backend == "pinned" else (35.0 if hw.platform_name == "Windows Native" else 38.0)
    elif spec.is_qwen4:
        target = 44.0 if ple_backend == "pinned" else 24.0
    elif spec.preset == "inkling2":
        target = 18.0 if hw.ram_total_gib <= 36.0 else 32.0
    else:
        target = 36.0
    # Never exceed override_cap, and ensure integer budget still covers estimated pin_need.
    max_int = int(math.floor(override_cap))
    min_int = int(math.ceil(pin_need))
    if max_int < min_int:
        return (
            False,
            None,
            f"Integer {hw.platform_name} pin ceiling ({max_int} GiB) is below estimated ~{pin_need:.1f} GiB pinned requirement.",
        )
    pin_gb = max(min_int, min(int(target), max_int))
    return True, pin_gb, None


def safe_pin_budget_gib(hw: HardwareInfo, *, ple_backend: str, spec: ModelTierSpec) -> int | None:
    """Estimated host pin budget in GiB for ``(hw, spec, ple_backend)``, or ``None`` if uncapped or infeasible."""
    fits, pin_gb, _ = _mode_fits(hw, spec, ple_backend=ple_backend)
    return pin_gb if fits else None


def select_best_preset(hw: HardwareInfo) -> tuple[str, list[str]]:
    """Choose the best offloaded MoE preset for this machine and collect honest hardware notes."""
    vram_gib = hw.vram_total_mib / 1024.0
    cc = (hw.compute_major, hw.compute_minor)
    notes: list[str] = []

    if vram_gib <= 0 or hw.ram_total_gib <= 0:
        notes.append("Could not detect GPU VRAM or host RAM; verify NVIDIA driver / nvidia-smi and OS memory visibility.")
        return "inkling2", notes

    if vram_gib >= 30.0:
        notes.append(
            "Qwen4-35B-A3B-NVFP4 (~25 GiB active weights) fits 100% in 32+ GB VRAM with zero MoE offload; "
            "recommending Qwen4-35B-A3B-FP8 (56.0 GiB) or NemoChonk-Nano-95B (58.9 GiB, --preset nemochonk-nano-95b) "
            "where real MoE offloading occurs."
        )
        fp8_spec = MODEL_CATALOG["qwen4-fp8"]
        if cc >= fp8_spec.min_compute and (
            _mode_fits(hw, fp8_spec, ple_backend="pinned")[0] or _mode_fits(hw, fp8_spec, ple_backend="disk")[0]
        ):
            return "qwen4-fp8", notes
        q36_spec = MODEL_CATALOG["qwen36"]
        if cc >= q36_spec.min_compute and _mode_fits(hw, q36_spec, ple_backend="n/a")[0]:
            return "qwen36", notes

    mtp_spec = MODEL_CATALOG["qwen4-mtp"]
    if vram_gib >= mtp_spec.min_vram_gib and (
        _mode_fits(hw, mtp_spec, ple_backend="pinned")[0] or _mode_fits(hw, mtp_spec, ple_backend="disk")[0]
    ):
        return "qwen4-mtp", notes

    ink_spec = MODEL_CATALOG["inkling2"]
    if vram_gib >= ink_spec.min_vram_gib and _mode_fits(hw, ink_spec, ple_backend="n/a")[0]:
        if vram_gib < mtp_spec.min_vram_gib:
            notes.append("8 GB GPU tier: Inkling-2-Mini is the recommended default (Qwen4 has a ~6.2 GiB non-cache GPU base).")
        return "inkling2", notes

    notes.append("Machine falls below estimated RAM/VRAM requirements for MoE offload presets; see warnings below.")
    return "inkling2", notes


def recommend_profile(
    hw: HardwareInfo,
    preset: str | None = None,
    *,
    draft: str | None = None,
    profile: str | None = None,
    embed_weights: str | None = None,
    pin_budget_gb: float | None = None,
    pcie_gen: int | None = None,
) -> dict[str, Any]:
    """Compute a complete, hardware-adaptive configuration dictionary for ``hw``."""
    from freetoken.moe.model_registry import resolve_model_spec, resolve_profile
    from freetoken.moe.nemochonk_config import _format_pin_budget, resolve_nemochonk_launch

    effective_profile = resolve_profile(profile)
    vram_gib = hw.vram_total_mib / 1024.0
    vram_free_gib = hw.vram_free_mib / 1024.0
    cc = (hw.compute_major, hw.compute_minor)
    if preset and preset in MODEL_CATALOG:
        chosen_key = preset
        notes: list[str] = []
    else:
        chosen_key, notes = select_best_preset(hw)
    spec = MODEL_CATALOG[chosen_key]

    warnings: list[str] = list(notes)
    blocking: list[str] = []

    hw_unknown = hw.vram_total_mib <= 0 or hw.ram_total_gib <= 0 or hw.ram_avail_gib <= 0 or cc == (0, 0)
    if hw_unknown:
        blocking.append("Hardware probe incomplete (GPU VRAM, compute capability, or host RAM unavailable).")

    if hw.nvcc_version is None or not hw.nvcc_ok:
        msg = f"nvcc >= 13.0 is required for JIT CUDA kernels (detected: {hw.nvcc_version or 'missing'})."
        warnings.append(msg)
        blocking.append(msg)

    if not hw_unknown and vram_gib < spec.min_vram_gib:
        msg = f"{spec.display_name} requires >= {spec.min_vram_gib:.1f} GiB total VRAM (detected: {vram_gib:.1f} GiB)."
        warnings.append(msg)
        blocking.append(msg)
    elif not hw_unknown and vram_gib >= spec.fits_in_vram_gib:
        warnings.append(f"{spec.display_name} fits largely or fully inside {vram_gib:.1f} GiB VRAM; MoE offload benefits will be minimal.")

    if not hw_unknown and vram_free_gib < spec.min_free_vram_gib:
        msg = (
            f"Live free VRAM ({vram_free_gib:.1f} GiB of {vram_gib:.1f} GiB) is below estimated "
            f"~{spec.min_free_vram_gib:.1f} GiB free VRAM needed for {spec.display_name}; close other GPU processes."
        )
        warnings.append(msg)
        blocking.append(msg)

    if not hw_unknown and cc < spec.min_compute:
        msg = f"{spec.display_name} requires sm_{spec.min_compute[0]}{spec.min_compute[1]}+ (detected: {hw.compute_cap})."
        warnings.append(msg)
        blocking.append(msg)

    if hw.disk_free_gib > 0 and hw.disk_free_gib < spec.disk_gb:
        warnings.append(f"Low free disk ({hw.disk_free_gib:.1f} GiB < ~{spec.disk_gb:.0f} GiB); point HF_HUB_CACHE to a larger drive.")

    mem_ratio = safe_memory_ratio(hw)

    # Resolve PLE mode and host pin budget with explicit feasibility checks.
    ple_est: str
    ple_cache_mb = 0
    pin_gb: int | float | None = None
    ram_fits = False
    nemo_plan = None
    fallback_lru_env: dict[str, str] | None = None
    fallback_lru_argv: list[str] | None = None
    fallback_lru_cmd: str | None = None
    # Non-pin hardware blockers (missing nvcc, insufficient VRAM/free VRAM, compute cap) preclude ANY fallback launch.
    hw_prereqs_ok = len(blocking) == 0
    if not hw_unknown:
        if spec.preset == "nemochonk-nano-95b":
            eff_pcie_gen = pcie_gen if pcie_gen is not None else hw.pcie_gen
            nemo_plan = resolve_nemochonk_launch(
                platform_name=hw.platform_name,
                is_wddm=hw.is_wddm,
                vram_gib=vram_gib,
                ram_total_gib=hw.ram_total_gib,
                ram_avail_gib=hw.ram_avail_gib,
                model_ref=spec.repo_id,
                cli_embed_weights=embed_weights,
                cli_pin_budget_gb=pin_budget_gb,
                cli_memory_ratio=mem_ratio,
                pcie_gen=eff_pcie_gen,
                compute_major=hw.compute_major if hw.compute_major > 0 else None,
            )
            ple_est = "n/a"
            warnings.extend(nemo_plan.notes)
            if nemo_plan.full_pin_ok:
                ram_fits = True
                if nemo_plan.pin_budget_gb is not None:
                    pin_gb = int(round(nemo_plan.pin_budget_gb)) if abs(nemo_plan.pin_budget_gb - round(nemo_plan.pin_budget_gb)) < 1e-6 else nemo_plan.pin_budget_gb
            else:
                warnings.extend(nemo_plan.blocking)
                blocking.extend(nemo_plan.blocking)
                if hw_prereqs_ok and nemo_plan.host_ram_viable:
                    fallback_lru_env = nemo_plan.fallback_lru_env
                    fallback_lru_argv = nemo_plan.fallback_lru_argv
                    fallback_lru_cmd = nemo_plan.fallback_lru_command
        elif spec.is_qwen4:
            fits_pinned, pin_pinned, _ = _mode_fits(hw, spec, ple_backend="pinned")
            fits_disk, pin_disk, disk_reason = _mode_fits(hw, spec, ple_backend="disk")
            if fits_pinned:
                ram_fits = True
                ple_est = "pinned"
                pin_gb = pin_pinned
                ple_cache_mb = 0
            elif fits_disk:
                ram_fits = True
                ple_est = "disk"
                pin_gb = pin_disk
                # Enable 2048 MiB (~1.1 GiB active) Hot-PLE cache on NVFP4 disk when RAM headroom covers it.
                ple_cache_mb = (
                    2048
                    if (not spec.is_fp8_qwen4 and hw.ram_total_gib >= 30.0 and hw.ram_avail_gib >= 26.0)
                    else 0
                )
            else:
                ple_est = "insufficient"
                if disk_reason:
                    warnings.append(disk_reason)
                    blocking.append(disk_reason)
        else:
            fits_host, pin_host, host_reason = _mode_fits(hw, spec, ple_backend="n/a")
            ple_est = "n/a"
            if fits_host:
                ram_fits = True
                pin_gb = pin_host
            elif host_reason:
                warnings.append(host_reason)
                blocking.append(host_reason)
    else:
        ple_est = "unknown" if spec.is_qwen4 else "n/a"

    if hw_unknown:
        status = "unknown"
    elif blocking or not ram_fits:
        status = "insufficient"
    else:
        status = "ok"

    recommended_env: dict[str, str] = {}
    if status == "ok":
        if spec.preset == "nemochonk-nano-95b" and nemo_plan is not None:
            recommended_env = {**nemo_plan.common_env, **nemo_plan.track1_env}
        else:
            if pin_gb is not None:
                recommended_env["FREETOKEN_PIN_BUDGET_GB"] = str(pin_gb)
            if ple_cache_mb > 0:
                recommended_env["FREETOKEN_PLE_CACHE_MB"] = str(ple_cache_mb)

    # Context sizing by VRAM tier
    if spec.is_qwen4:
        if vram_gib >= 22.0:
            num_pages, max_seq_len = 1024, 65536
        else:
            num_pages, max_seq_len = 384, 24576
    elif spec.preset == "inkling2":
        if vram_gib >= 11.0:
            num_pages, max_seq_len = 65536, 65536
        else:
            num_pages, max_seq_len = 16384, 16384
    elif spec.preset == "nemochonk-nano-95b":
        if nemo_plan is not None:
            num_pages, max_seq_len = nemo_plan.num_pages, nemo_plan.max_seq_len
        elif vram_gib >= 30.0:
            num_pages, max_seq_len = 65536, 65536
        elif vram_gib >= 22.0:
            num_pages, max_seq_len = 32768, 32768
        else:
            num_pages, max_seq_len = 16384, 16384
    else:
        if vram_gib >= 22.0:
            num_pages, max_seq_len = 65536, 65536
        elif vram_gib >= 11.0:
            num_pages, max_seq_len = 24448, 24448
        else:
            num_pages, max_seq_len = 8448, 8448

    resolved_embed = nemo_plan.embed_weights if nemo_plan is not None else "host"

    bench_argv: list[str] | None = None
    if status == "ok":
        if spec.requires_draft and not draft:
            warnings.append(
                f"Preset '{spec.preset}' requires a draft model (--draft <path_or_hf_repo>); "
                "bench_command withheld until --draft is supplied."
            )
        else:
            bench_argv = [
                "python", "scripts/bench_ab.py",
                "--preset", spec.preset,
                "--model", spec.repo_id,
                "--memory-ratio", f"{mem_ratio:.2f}",
                "--num-pages", str(num_pages),
                "--max-seq-len", str(max_seq_len),
            ]
            if spec.is_qwen4:
                bench_argv += ["--ple-backend", ple_est, "--ple-cache-mb", str(ple_cache_mb)]
            if pin_gb is not None:
                pin_arg = _format_pin_budget(float(pin_gb))
                if pin_arg is not None:
                    bench_argv += ["--pin-budget-gb", pin_arg]
            if spec.preset == "nemochonk-nano-95b":
                # Always forward resolved --embed-weights (even 'host') so conflicting env/presets never override it on round-trip.
                bench_argv += ["--embed-weights", resolved_embed]
                if nemo_plan is not None and not nemo_plan.moe_cache_auto and nemo_plan.moe_cache_size is not None:
                    bench_argv += ["--slots", str(nemo_plan.moe_cache_size)]
                elif vram_gib < 22.0:
                    bench_argv += ["--slots", "1152" if hw.platform_name == "Windows Native" else "1216"]
                if nemo_plan is not None and nemo_plan.is_gen5_32g:
                    bench_argv += ["--pcie-gen", str(eff_pcie_gen if eff_pcie_gen is not None else 5)]
                    bench_argv += ["--max-fetch", str(nemo_plan.max_fetch)]
                elif pcie_gen is not None:
                    bench_argv += ["--pcie-gen", str(pcie_gen)]
                default_tmap = "auto" if (vram_gib < 22.0 and hw.platform_name == "Windows Native") else None
                env_tmap = (os.environ.get("FREETOKEN_SPEC_TOKEN_MAP") or "").strip()
                if nemo_plan is not None and (nemo_plan.speculative_token_map != default_tmap or env_tmap):
                    bench_argv += ["--speculative-token-map", nemo_plan.speculative_token_map or "none"]
            if draft:
                bench_argv += ["--draft", draft]
            env_profile = (os.environ.get("FREETOKEN_PROFILE") or "").strip().lower()
            if effective_profile != "default" or (profile is not None and env_profile not in ("", "default")):
                bench_argv += ["--profile", effective_profile]

    reg_spec = resolve_model_spec(spec.preset)
    predictor_file = reg_spec.predictor_file_for_profile(effective_profile)
    default_pin_cap, override_pin_cap = _host_pin_caps_gib(hw)
    return {
        "status": status,
        "hardware": asdict(hw),
        "recommended_preset": spec.preset,
        "model_repo": spec.repo_id,
        "model_display": spec.display_name,
        "settings": {
            "profile": effective_profile,
            "predictor_file": predictor_file,
            "memory_ratio": mem_ratio,
            "ple_backend_flag": "auto" if spec.is_qwen4 else None,
            "ple_backend_expected": ple_est,
            "ple_cache_mb": ple_cache_mb,
            "pin_budget_gb": pin_gb,
            "engine_default_pin_cap_gib": default_pin_cap,
            "safe_override_pin_cap_gib": override_pin_cap,
            "recommended_env": recommended_env,
            "num_pages": num_pages,
            "max_seq_len": max_seq_len,
            "speculative_num_steps": spec.default_k,
            "moe_cache_auto": (nemo_plan.moe_cache_auto if nemo_plan is not None else not (spec.preset == "nemochonk-nano-95b" and vram_gib < 22.0)),
            "embed_weights": resolved_embed,
            "moe_demand_copy_stripes": 16,
            **(
                {
                    "moe_cache_size": (
                        nemo_plan.moe_cache_size
                        if nemo_plan is not None
                        else ((1152 if hw.platform_name == "Windows Native" else 1216) if vram_gib < 22.0 else None)
                    ),
                    "speculative_token_map": (
                        nemo_plan.speculative_token_map
                        if nemo_plan is not None
                        else ("auto" if (vram_gib < 22.0 and hw.platform_name == "Windows Native") else None)
                    ),
                    "disable_moe_prefill_overlap": False,
                    "moe_strategy": "hybrid",
                    "moe_hybrid_max_fetch": (nemo_plan.max_fetch if nemo_plan is not None else (2 if vram_gib < 22.0 else 3)),
                    "max_prefill_length": (nemo_plan.max_prefill_length if nemo_plan is not None else (1536 if vram_gib < 22.0 else 4096)),
                    "is_gen5_32g": (nemo_plan.is_gen5_32g if nemo_plan is not None else False),
                    "pcie_gen_source": (nemo_plan.pcie_gen_source if nemo_plan is not None else "unknown"),
                    "mm_disable": "vision",
                }
                if spec.preset == "nemochonk-nano-95b"
                else {}
            ),
            "opt_in_auto_split_env": (
                None
                if spec.preset == "nemochonk-nano-95b"
                else {
                    "FREETOKEN_SPEC_AUTO_SPLIT": "1",
                    "FREETOKEN_SPEC_MAX_FETCH": "16",
                }
            ),
        },
        "bench_argv": bench_argv,
        "bench_command": (shlex.join(bench_argv) if bench_argv else None),
        "fallback_lru_env": fallback_lru_env,
        "fallback_lru_argv": fallback_lru_argv,
        "fallback_lru_command": fallback_lru_cmd,
        "warnings": warnings,
    }


def _format_human(doc: dict[str, Any]) -> str:
    hw = doc["hardware"]
    s = doc["settings"]
    cache_flag = "--moe-cache-auto" if s["moe_cache_auto"] else f"--moe-cache-size {s['moe_cache_size']}"
    extra_flag = "  --disable-moe-prefill-overlap" if s.get("disable_moe_prefill_overlap") else ""
    pcie_note = f", PCIe Gen{hw['pcie_gen']}" if hw.get("pcie_gen") else ""
    lines = [
        f"Augur Hardware Probe & Auto-Configuration [status={doc['status']}]",
        f"  Platform:     {hw['platform_name']} (WDDM={hw['is_wddm']})",
        f"  GPU:          {hw['gpu_name']} ({hw['vram_total_mib']} MiB total, {hw['vram_free_mib']} MiB free, {hw['compute_cap']}{pcie_note})",
        f"  CUDA nvcc:    {hw['nvcc_version'] or 'NOT FOUND'} ({'OK >= 13.0' if hw['nvcc_ok'] else 'REQUIRED >= 13.0'})",
        f"  CPU:          {hw['phys_cores']} physical cores / {hw['logical_cpus']} logical CPUs",
        f"  Host RAM:     {hw['ram_avail_gib']:.1f} GiB available / {hw['ram_total_gib']:.1f} GiB total",
        f"  Free Disk:    {hw['disk_free_gib']:.1f} GiB",
        "",
        f"Selected Offload Tier: {doc['model_display']} (--preset {doc['recommended_preset']})",
        f"  --memory-ratio {s['memory_ratio']}  {cache_flag}  --embed-weights {s['embed_weights']}{extra_flag}",
        f"  Context:      --num-pages {s['num_pages']} --max-seq-len-override {s['max_seq_len']}  (k={s['speculative_num_steps']})",
    ]
    if s.get("profile") and s["profile"] != "default":
        lines.append(f"  Profile:      {s['profile']} (predictor={s.get('predictor_file', '')})")
    if s["ple_backend_flag"]:
        pin_label = s["pin_budget_gb"] if s["pin_budget_gb"] is not None else ("uncapped" if not hw["is_wddm"] else "insufficient")
        lines.append(
            f"  PLE Policy:   --ple-backend auto (estimated with recommended env: {s['ple_backend_expected']}, "
            f"pin_budget_gb={pin_label}, ple_cache_mb={s['ple_cache_mb']})"
        )
    if s["recommended_env"]:
        env_str = " ".join(f"{k}={v}" for k, v in s["recommended_env"].items())
        lines.append(f"  Env:          {env_str}")
    if doc["bench_command"]:
        lines.append(f"  Benchmark:    {doc['bench_command']}")
        from freetoken.moe.model_registry import resolve_model_spec

        preset_key = doc["recommended_preset"]
        cat_spec = MODEL_CATALOG.get(preset_key)
        if cat_spec is None or not cat_spec.requires_draft:
            vram_gib = hw["vram_total_mib"] / 1024.0
            if preset_key == "nemochonk-nano-95b":
                from freetoken.moe.nemochonk_config import _format_pin_budget, _ps_quote

                tier_gb = 32 if vram_gib >= 30.0 else (24 if vram_gib >= 22.0 else 16)
                q_fn = _ps_quote if hw["platform_name"] == "Windows Native" else shlex.quote
                tmap_arg = s.get("speculative_token_map") or "none"
                sc_cmd = (
                    f"python tools/predictor_cli.py serve-config "
                    f"--model {preset_key} --vram {tier_gb} "
                    f"--embed-weights {s['embed_weights']} "
                    f"--speculative-token-map {q_fn(tmap_arg)}"
                )
                if s.get("is_gen5_32g"):
                    sc_cmd += " --pcie-gen 5"
                if s.get("pin_budget_gb") is not None:
                    pin_arg = _format_pin_budget(float(s["pin_budget_gb"]))
                    if pin_arg is not None:
                        sc_cmd += f" --pin-budget-gb {pin_arg}"
                lines.append(f"  Serve Config: {sc_cmd}")
            else:
                tiers = sorted(resolve_model_spec(preset_key).vram_tiers)
                eligible = [t for t in tiers if t <= vram_gib + 1.0]
                if eligible:
                    lines.append(
                        f"  Serve Config: python tools/predictor_cli.py serve-config "
                        f"--model {preset_key} --vram {eligible[-1]}"
                    )
        if s.get("opt_in_auto_split_env"):
            split_str = " ".join(f"{k}={v}" for k, v in s["opt_in_auto_split_env"].items())
            lines.append(f"  Opt-in Adaptive PCIe/CPU Split: {split_str}")
    else:
        lines.append("  Benchmark:    (withheld; resolve warnings/requirements below first)")
        if doc.get("fallback_lru_command"):
            lines.append(f"  Plain LRU Fallback (hooks off): {doc['fallback_lru_command']}")
    if doc["warnings"]:
        lines.append("")
        lines.append("Notes / Warnings:")
        for w in doc["warnings"]:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, *, prog: str = "ft probe") -> int:
    from freetoken.moe.model_registry import SUPPORTED_PROFILES

    ap = argparse.ArgumentParser(prog=prog, description="Probe local GPU/CPU/RAM and print recommended Augur settings.")
    ap.add_argument("--preset", choices=sorted(MODEL_CATALOG.keys()), default=None, help="Evaluate a specific model preset instead of auto-selecting")
    ap.add_argument("--draft", default=None, help="Optional draft model path/repo (required to emit bench_command for qwen36)")
    ap.add_argument(
        "--profile",
        choices=list(SUPPORTED_PROFILES),
        default=None,
        help="Opt-in workload profile ('default' or 'gnomon'; falls back to FREETOKEN_PROFILE, default 'default')",
    )
    ap.add_argument(
        "--embed-weights",
        choices=("host", "gpu"),
        default=None,
        help="Optional NemoChonk embedding placement override ('host' or 'gpu')",
    )
    ap.add_argument(
        "--pin-budget-gb",
        type=float,
        default=None,
        help="Optional explicit host pinned-RAM budget override in GiB (NemoChonk)",
    )
    ap.add_argument(
        "--pcie-gen",
        type=int,
        default=None,
        help="Optional PCIe link generation override (e.g. 4 or 5 for NemoChonk 32 GB+ tier)",
    )
    ap.add_argument("--disk-path", default=None, help="Directory to check free disk space (default: HF_HUB_CACHE or cwd)")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON for coding agents")
    args = ap.parse_args(list(argv) if argv is not None else None)
    hw = probe_hardware(path_for_disk=args.disk_path)
    doc = recommend_profile(
        hw,
        preset=args.preset,
        draft=args.draft,
        profile=args.profile,
        embed_weights=args.embed_weights,
        pin_budget_gb=args.pin_budget_gb,
        pcie_gen=args.pcie_gen,
    )
    if args.as_json:
        print(json.dumps(doc, indent=2))
    else:
        print(_format_human(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
