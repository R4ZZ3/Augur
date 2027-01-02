#!/usr/bin/env python3
"""One-command lossless A/B benchmark for Augur (Windows Native, WSL2, and Linux).

Compares Plain LRU (Engine Only) against Augur (Learned Eviction + Track 1 Lossless)
at matched VRAM / MoE slot budgets on a built-in 12-prompt coding, math, and reasoning
suite (greedy temperature=0.0, ~5 minutes end-to-end).

Examples:
    python scripts/bench_ab.py --preset qwen4-mtp --model RadixArk/Qwen4-35B-A3B-NVFP4
    python scripts/bench_ab.py --preset qwen4 --model /path/to/Qwen4-35B-A3B-NVFP4 --draft /path/to/Qwen4-35B-A3B-DFlash
    python scripts/bench_ab.py --preset qwen4-fp8 --model Qwen/Qwen4-35B-A3B-FP8
    python scripts/bench_ab.py --preset qwen4-swift-fp8 --model ukisai/Swift-Qwen4-35B-A3B-FP8
    python scripts/bench_ab.py --preset thinkingcap-nvfp4 --model bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4
    python scripts/bench_ab.py --preset inkling2 --model thinkingmachines/Inkling-2-Mini
    python scripts/bench_ab.py --preset qwen36 --model Qwen/Qwen3.6-35B-A3B-FP8 --draft /path/to/Qwen3.6-DFlash
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PROMPTS: list[tuple[str, str, int]] = [
    ("code_lru", "Write a thread-safe generic LRU cache in Python with O(1) get/put and TTL expiration. Keep it clean and complete.", 384),
    ("code_sql", "Write a single SQL query using CTEs and window functions to compute a 7-day rolling revenue average and MoM growth per region from an orders(id, region, created_at, amount) table.", 320),
    ("code_ts", "Implement a TypeScript async rate limiter (token bucket) with burst capacity, AbortSignal support, and zero external dependencies.", 384),
    ("code_rust", "Write a Rust function that parses a CSV line handling quoted fields, escaped quotes, and embedded commas without external crates.", 384),
    ("code_debug", "Explain why an async Python worker pool sharing a single aiohttp session can deadlock on shutdown if tasks are cancelled mid-await, and show the exact fix using asyncio.TaskGroup.", 320),
    ("code_algo", "Implement Dijkstra's shortest path algorithm in C++20 using std::priority_queue with path reconstruction and unreachable node handling.", 384),
    ("math_comb", "How many 5-digit positive integers have strictly increasing digits from left to right? Show the combinatorial proof cleanly.", 256),
    ("math_prob", "Two fair dice are rolled repeatedly until the sum is either 7 or 9. What is the exact probability that a sum of 9 appears before a sum of 7? Derive step by step.", 256),
    ("math_nt", "Find the remainder when 3^2026 is divided by 17. Show each step using Fermat's Little Theorem.", 256),
    ("math_geo", "A right triangle has legs of length 9 and 12. Find the exact radius of its inscribed circle and circumscribed circle.", 256),
    ("sys_arch", "Compare ring-buffer SPSC queues vs lock-free MPSC queues for low-latency telemetry. Cover cache-line false sharing, memory ordering, and backpressure.", 320),
    ("reason_logic", "Three boxes are labeled Apples, Oranges, and Mixed, and every label is wrong. You may pick one fruit from one box. Which box do you pick from and how do you relabel all three? Prove it.", 256),
]

OFF_TRACK1_ENV = {
    "FREETOKEN_PROFILE": "default",
    "FREETOKEN_SPEC_PREDICTOR": "",
    "FREETOKEN_SPEC_ACCEPT_HEAD": "",
    "FREETOKEN_SPEC_RECORD_DIR": "",
    "FREETOKEN_SPEC_LOG_STATS": "0",
    "FREETOKEN_SPEC_PREFETCH": "0",
    "FREETOKEN_SPEC_STAGE": "0",
    "FREETOKEN_SPEC_EVICT": "0",
    "FREETOKEN_SPEC_EMA_ONLY": "0",
    "FREETOKEN_SPEC_HYBRID_3WAY": "0",
    "FREETOKEN_SPEC_ADMIT_GATE": "0",
    "FREETOKEN_SPEC_ADMIT_MARGIN": "0.0",
    "FREETOKEN_SPEC_VICTIM_QUEUE": "0",
    "FREETOKEN_SPEC_AUTO_SPLIT": "0",
    "FREETOKEN_MTP_OFFLOAD_SLOTS": "0",
    "FREETOKEN_NVFP4_SKIP_INACTIVE": "0",
    "FREETOKEN_OVERLAP_RESIDENT": "0",
    "FREETOKEN_SPEC_ROW_WEIGHT": "0",
    "FREETOKEN_SPEC_FETCH_SCRATCH": "0",
    "FREETOKEN_SPEC_SCRATCH_MIN_ROWS": "0",
    "FREETOKEN_SPEC_SCAN_ALL_MISSES": "0",
    "FREETOKEN_SPEC_MAX_FETCH": "0",
    "FREETOKEN_SPEC_FETCH_FRAC": "0",
    "FREETOKEN_DFLASH_PRUNE_VOCAB": "0",
    "FREETOKEN_DFLASH_MLP_FP8": "0",
    "FREETOKEN_DSPARK_PRUNE_VOCAB": "0",
    "FREETOKEN_DSPARK_MLP_FP8": "0",
}


def detect_platform() -> str:
    if sys.platform == "win32":
        return "Windows Native"
    if "microsoft" in platform.release().lower():
        return "WSL2"
    return "Linux"


def query_gpu() -> tuple[str, int, int, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,compute_cap", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip().splitlines()[0]
        name, tot, used, cc = [x.strip() for x in out.split(",")]
        return name, int(tot), int(used), f"sm_{cc.replace('.', '')}"
    except Exception:
        return "Unknown GPU", 0, 0, "sm_??"


def query_gpu_pcie_gen() -> int | None:
    """Query max supported PCIe link generation (never current ASPM idle gen)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pcie.link.gen.max", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip().splitlines()[0].strip()
        if out.isdigit():
            val = int(out)
            return val if val > 0 else None
    except Exception:
        pass
    return None


def _parse_sm_major(sm: str) -> int | None:
    m = re.match(r"^sm_(\d+)$", (sm or "").strip())
    if not m:
        return None
    digits = m.group(1)
    if len(digits) >= 2:
        return int(digits[:-1])
    return int(digits)


def query_host_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) cross-platform without external deps."""
    if sys.platform == "win32":
        try:
            import ctypes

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
                return ms.ullTotalPhys / (1 << 30), ms.ullAvailPhys / (1 << 30)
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
        return tot, avail
    except Exception:
        return 0.0, 0.0


def _auto_ple_backend(explicit: str | None, *, is_fp8: bool) -> tuple[str, str]:
    """Auto-select 'pinned' (RAM) when host RAM fits experts + PLE + OS headroom, else 'disk'."""
    tot_gb, avail_gb = query_host_ram_gb()
    if explicit:
        if is_fp8:
            pin = "58" if explicit == "pinned" else ("35" if sys.platform == "win32" else "38")
        else:
            pin = "24" if explicit == "disk" else "44"
        return explicit, pin
    if is_fp8:
        # Qwen4-FP8 needs ~34 GiB experts + ~19.1 GiB PLE = ~53.1 GiB (+OS headroom -> >=88 GB total & >=62 GB avail)
        if tot_gb >= 88.0 and avail_gb >= 62.0:
            return "pinned", "58"
        return "disk", ("35" if sys.platform == "win32" else "38")
    # Qwen4-NVFP4 needs ~20 GiB experts + ~19.1 GiB PLE = ~39.1 GiB (+OS headroom -> >=58 GB total & >=44 GB avail)
    if tot_gb >= 58.0 and avail_gb >= 44.0:
        return "pinned", "44"
    return "disk", "24"


def _auto_ple_cache_mb(explicit_mb: int | None, *, ple: str, is_fp8: bool) -> int:
    """Enable 2048 MiB (~1.1 GiB active) Hot-PLE RAM cache on NVFP4 disk mode when host RAM allows."""
    if explicit_mb is not None:
        return max(0, int(explicit_mb))
    if ple != "disk" or is_fp8:
        return 0
    tot_gb, avail_gb = query_host_ram_gb()
    if tot_gb >= 30.0 and avail_gb >= 26.0:
        return 2048
    return 0


def _import_model_registry():
    py_dir = str(Path(__file__).resolve().parents[1] / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from freetoken.moe import model_registry

    return model_registry


def _import_nemochonk_config():
    py_dir = str(Path(__file__).resolve().parents[1] / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from freetoken.moe import nemochonk_config

    return nemochonk_config


def build_preset(
    args: argparse.Namespace,
    gpu_mib: int,
    *,
    ram_gib: tuple[float, float] | None = None,
    pcie_gen: int | None = None,
    compute_major: int | None = None,
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    req_mf = getattr(args, "max_fetch", None)
    if req_mf is not None:
        if args.preset != "nemochonk-nano-95b":
            raise SystemExit(
                f"--max-fetch is only supported with --preset nemochonk-nano-95b (got --preset {args.preset})"
            )
        if req_mf < 0:
            raise SystemExit(
                f"--max-fetch must be >= 0 (got {req_mf}; -1 bandwidth auto is unsupported in bench_ab "
                "because Arm B learned 3-way hybrid uses a fixed fetch cap when FREETOKEN_SPEC_AUTO_SPLIT=0)"
            )
    req_mpl = getattr(args, "max_prefill_length", None)
    if req_mpl is not None:
        if args.preset != "nemochonk-nano-95b":
            raise SystemExit(
                f"--max-prefill-length is only supported with --preset nemochonk-nano-95b (got --preset {args.preset})"
            )
        if req_mpl <= 0:
            raise SystemExit(f"--max-prefill-length must be > 0 (got {req_mpl})")
    req_embed = getattr(args, "embed_weights", None)
    if req_embed is not None and args.preset != "nemochonk-nano-95b":
        raise SystemExit(
            f"--embed-weights is only supported with --preset nemochonk-nano-95b (got --preset {args.preset})"
        )
    req_tmap = getattr(args, "speculative_token_map", None)
    if req_tmap is not None and args.preset != "nemochonk-nano-95b":
        raise SystemExit(
            f"--speculative-token-map is only supported with --preset nemochonk-nano-95b (got --preset {args.preset})"
        )
    req_pcie_gen = getattr(args, "pcie_gen", None)
    if req_pcie_gen is not None:
        if args.preset != "nemochonk-nano-95b":
            raise SystemExit(
                f"--pcie-gen is only supported with --preset nemochonk-nano-95b (got --preset {args.preset})"
            )
        if req_pcie_gen < 1:
            raise SystemExit(f"--pcie-gen must be >= 1 (got {req_pcie_gen})")
    reg = _import_model_registry()
    effective_profile = reg.resolve_profile(getattr(args, "profile", None))
    ratio = args.memory_ratio
    if ratio is None:
        if detect_platform() in ("Windows Native", "WSL2"):
            ratio = 0.84 if gpu_mib and gpu_mib <= 12800 else 0.86
        else:
            ratio = 0.88

    common_env: dict[str, str] = {}
    if args.pin_budget_gb is not None:
        common_env["FREETOKEN_PIN_BUDGET_GB"] = str(args.pin_budget_gb)

    if args.preset == "qwen4":
        if not args.draft:
            raise SystemExit("--preset qwen4 requires --draft <path_or_hf_repo_for_DFlash2>")
        ple, default_pin = _auto_ple_backend(args.ple_backend, is_fp8=False)
        if args.pin_budget_gb is None:
            common_env["FREETOKEN_PIN_BUDGET_GB"] = default_pin
        ple_cache = _auto_ple_cache_mb(getattr(args, "ple_cache_mb", None), ple=ple, is_fp8=False)
        common_env["FREETOKEN_PLE_CACHE_MB"] = str(ple_cache)
        base_cmd = [
            sys.executable, "-m", "freetoken.cli", "serve",
            "--model", args.model,
            "--host", "127.0.0.1", "--port", "{port}",
            "--text-model-only", "--cache-type", "radix",
            "--kv-cache-dtype", "nvfp4", "--qsa-indexer-dtype", "fp8",
            "--memory-ratio", f"{ratio:.2f}",
            "--num-pages", str(args.num_pages or 384),
            "--max-seq-len-override", str(args.max_seq_len or 24576),
            "--ple-backend", ple, "--embed-weights", "host",
            "--moe-strategy", "hybrid", "--moe-hybrid-max-fetch", "2",
            "--expert-load", "bounded", "--pretouch-host-banks",
            "--moe-cache-scope", "unified",
            "--max-running-requests", "1", "--cuda-graph-max-bs", "1",
            "--speculative-algorithm", "dflash", "--speculative-num-steps", "7",
            "--speculative-draft-model-path", args.draft,
        ]
        augur_env = {
            "FREETOKEN_SPEC_PREDICTOR": args.predictor or "auto",
            "FREETOKEN_SPEC_PREFETCH": "0",
            "FREETOKEN_SPEC_EVICT": "1",
            "FREETOKEN_SPEC_EVICT_GLOBAL": "1",
            "FREETOKEN_SPEC_PREDICT_GRAPH": "1",
            "FREETOKEN_SPEC_AFTER_GRAPH": "1",
            "FREETOKEN_SPEC_TOKEN_GPU_TOPK": "2048",
            "FREETOKEN_SPEC_HYBRID_3WAY": "1",
            "FREETOKEN_SPEC_ADMIT_GATE": "1",
            "FREETOKEN_SPEC_ADMIT_MARGIN": "0.0",
            "FREETOKEN_SPEC_VICTIM_QUEUE": "1",
            "FREETOKEN_SPEC_CONF_STOP": "0.0",
            "FREETOKEN_SPEC_CONF_MIN_ROWS": "1",
            "FREETOKEN_NVFP4_SKIP_INACTIVE": "1",
            "FREETOKEN_OVERLAP_RESIDENT": "1",
            "FREETOKEN_SPEC_ROW_WEIGHT": "1.0",
            "FREETOKEN_SPEC_FETCH_SCRATCH": "4",
            "FREETOKEN_SPEC_SCRATCH_MIN_ROWS": "2",
            "FREETOKEN_SPEC_MAX_FETCH": "4",
            "FREETOKEN_SPEC_FETCH_FRAC": "0.30",
            "FREETOKEN_DFLASH_PRUNE_VOCAB": "1",
            "FREETOKEN_DFLASH_MLP_FP8": "1",
        }
    elif args.preset in ("qwen4-mtp", "thinkingcap-nvfp4"):
        # Single-repo NVFP4 Qwen4 variants: bundled MTP (k=4) + Track 1
        # Stock NVFP4 quantizes BF16 MTP experts on the fly to FP8; ThinkingCap already ships native NVFP4 MTP experts.
        ple, default_pin = _auto_ple_backend(args.ple_backend, is_fp8=False)
        if args.pin_budget_gb is None:
            common_env["FREETOKEN_PIN_BUDGET_GB"] = default_pin
        ple_cache = _auto_ple_cache_mb(getattr(args, "ple_cache_mb", None), ple=ple, is_fp8=False)
        common_env["FREETOKEN_PLE_CACHE_MB"] = str(ple_cache)
        if args.preset == "qwen4-mtp":
            common_env["FREETOKEN_MTP_FP8"] = "1"
        base_cmd = [
            sys.executable, "-m", "freetoken.cli", "serve",
            "--model", args.model,
            "--host", "127.0.0.1", "--port", "{port}",
            "--text-model-only", "--cache-type", "radix",
            "--kv-cache-dtype", "nvfp4", "--qsa-indexer-dtype", "fp8",
            "--memory-ratio", f"{ratio:.2f}",
            "--num-pages", str(args.num_pages or 384),
            "--max-seq-len-override", str(args.max_seq_len or 24576),
            "--ple-backend", ple, "--embed-weights", "host",
            "--moe-strategy", "hybrid", "--moe-hybrid-max-fetch", "2",
            "--expert-load", "bounded", "--pretouch-host-banks",
            "--moe-cache-scope", "unified",
            "--max-running-requests", "1", "--cuda-graph-max-bs", "1",
            "--speculative-algorithm", "mtp", "--speculative-num-steps", "4",
            *(["--speculative-draft-model-path", args.draft] if args.draft else []),
            "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
        ]
        default_mtp_pred = reg.resolve_predictor_uri(
            args.predictor,
            model_hint=args.preset,
            profile=effective_profile,
        )
        augur_env = {
            "FREETOKEN_SPEC_PREDICTOR": default_mtp_pred,
            "FREETOKEN_SPEC_PREFETCH": "0",
            "FREETOKEN_SPEC_EVICT": "1",
            "FREETOKEN_SPEC_EVICT_GLOBAL": "1",
            "FREETOKEN_SPEC_PREDICT_GRAPH": "1",
            "FREETOKEN_SPEC_AFTER_GRAPH": "1",
            "FREETOKEN_SPEC_TOKEN_GPU_TOPK": "2048",
            "FREETOKEN_SPEC_HYBRID_3WAY": "1",
            "FREETOKEN_SPEC_ADMIT_GATE": "1",
            "FREETOKEN_SPEC_ADMIT_MARGIN": "0.0",
            "FREETOKEN_SPEC_VICTIM_QUEUE": "1",
            "FREETOKEN_SPEC_CONF_STOP": "0.0",
            "FREETOKEN_SPEC_CONF_MIN_ROWS": "1",
            "FREETOKEN_NVFP4_SKIP_INACTIVE": "1",
            "FREETOKEN_OVERLAP_RESIDENT": "1",
            "FREETOKEN_SPEC_ROW_WEIGHT": "1.0",
            "FREETOKEN_SPEC_FETCH_SCRATCH": "4",
            "FREETOKEN_SPEC_SCRATCH_MIN_ROWS": "2",
            "FREETOKEN_SPEC_MAX_FETCH": "4",
            "FREETOKEN_SPEC_FETCH_FRAC": "0.30",
            "FREETOKEN_SPEC_EMA_BLEND": "0.0",
        }
    elif args.preset in ("qwen4-fp8", "qwen4-swift-fp8"):
        # Qwen4-35B-A3B-FP8 & Swift-Qwen4-35B-A3B-FP8: bundled 1207 MTP (870 MiB FP8, k=3) + native predictor + Track 1 FP8 overlap
        ple, default_pin = _auto_ple_backend(args.ple_backend, is_fp8=True)
        if args.pin_budget_gb is None:
            common_env["FREETOKEN_PIN_BUDGET_GB"] = default_pin
        ple_cache = _auto_ple_cache_mb(getattr(args, "ple_cache_mb", None), ple=ple, is_fp8=True)
        common_env["FREETOKEN_PLE_CACHE_MB"] = str(ple_cache)
        base_cmd = [
            sys.executable, "-m", "freetoken.cli", "serve",
            "--model", args.model,
            "--host", "127.0.0.1", "--port", "{port}",
            "--text-model-only", "--cache-type", "radix",
            "--kv-cache-dtype", "nvfp4", "--qsa-indexer-dtype", "fp8",
            "--memory-ratio", f"{ratio:.2f}",
            "--num-pages", str(args.num_pages or 384),
            "--max-seq-len-override", str(args.max_seq_len or 24576),
            "--ple-backend", ple, "--embed-weights", "host",
            "--moe-strategy", "hybrid", "--moe-hybrid-max-fetch", "2",
            "--expert-load", "bounded", "--pretouch-host-banks",
            "--moe-cache-scope", "unified",
            "--max-running-requests", "1", "--cuda-graph-max-bs", "1",
            "--speculative-algorithm", "mtp", "--speculative-num-steps", "3",
            "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
        ]
        default_fp8_pred = reg.resolve_predictor_uri(
            args.predictor,
            model_hint=args.preset,
            profile=effective_profile,
        )
        augur_env = {
            "FREETOKEN_SPEC_PREDICTOR": default_fp8_pred,
            "FREETOKEN_SPEC_PREFETCH": "0",
            "FREETOKEN_SPEC_EVICT": "1",
            "FREETOKEN_SPEC_EVICT_GLOBAL": "1",
            "FREETOKEN_SPEC_PREDICT_GRAPH": "1",
            "FREETOKEN_SPEC_AFTER_GRAPH": "1",
            "FREETOKEN_SPEC_TOKEN_GPU_TOPK": "2048",
            "FREETOKEN_SPEC_HYBRID_3WAY": "1",
            "FREETOKEN_SPEC_ADMIT_GATE": "1",
            "FREETOKEN_SPEC_ADMIT_MARGIN": "0.0",
            "FREETOKEN_SPEC_VICTIM_QUEUE": "1",
            "FREETOKEN_SPEC_CONF_STOP": "0.0",
            "FREETOKEN_SPEC_CONF_MIN_ROWS": "1",
            "FREETOKEN_OVERLAP_RESIDENT": "1",
            "FREETOKEN_SPEC_ROW_WEIGHT": "1.0",
            "FREETOKEN_SPEC_FETCH_SCRATCH": "4",
            "FREETOKEN_SPEC_SCRATCH_MIN_ROWS": "2",
            "FREETOKEN_SPEC_MAX_FETCH": "4",
            "FREETOKEN_SPEC_FETCH_FRAC": "0.30",
            "FREETOKEN_SPEC_EMA_BLEND": "0.0",
        }
    elif args.preset == "inkling2":
        common_env["FREETOKEN_DSPARK_CUDAGRAPH"] = "1"
        pages = args.num_pages or (24284 if gpu_mib and gpu_mib <= 12800 else 65536)
        base_cmd = [
            sys.executable, "-m", "freetoken.cli", "serve",
            "--model", args.model,
            "--host", "127.0.0.1", "--port", "{port}",
            "--text-model-only", "--cache-type", "radix",
            "--kv-cache-dtype", "fp8_per_token_head",
            "--memory-ratio", f"{ratio:.2f}",
            "--num-pages", str(pages),
            "--max-seq-len-override", str(args.max_seq_len or pages),
            "--expert-load", "bounded", "--pretouch-host-banks",
            "--moe-strategy", "hybrid", "--moe-hybrid-max-fetch", "2",
            "--moe-cache-scope", "unified", "--embed-weights", "host",
            "--max-running-requests", "1", "--cuda-graph-max-bs", "1",
            "--speculative-algorithm", "dspark", "--speculative-num-steps", "7",
        ]
        augur_env = {
            "FREETOKEN_SPEC_PREDICTOR": args.predictor or "auto",
            "FREETOKEN_SPEC_ACCEPT_HEAD": "auto",
            "FREETOKEN_SPEC_PREFETCH": "0",
            "FREETOKEN_SPEC_EVICT": "1",
            "FREETOKEN_SPEC_EVICT_GLOBAL": "1",
            "FREETOKEN_SPEC_PREDICT_GRAPH": "1",
            "FREETOKEN_SPEC_AFTER_GRAPH": "1",
            "FREETOKEN_SPEC_TOKEN_GPU_TOPK": "2048",
            "FREETOKEN_SPEC_HYBRID_3WAY": "1",
            "FREETOKEN_SPEC_ADMIT_GATE": "1",
            "FREETOKEN_SPEC_ADMIT_MARGIN": "0.0",
            "FREETOKEN_SPEC_VICTIM_QUEUE": "1",
            "FREETOKEN_SPEC_CONF_STOP": "0.25",
            "FREETOKEN_SPEC_CONF_MIN_ROWS": "2",
            "FREETOKEN_NVFP4_SKIP_INACTIVE": "1",
            "FREETOKEN_OVERLAP_RESIDENT": "1",
            "FREETOKEN_SPEC_ROW_WEIGHT": "1.0",
            "FREETOKEN_SPEC_FETCH_SCRATCH": "4",
            "FREETOKEN_SPEC_SCRATCH_MIN_ROWS": "2",
            "FREETOKEN_SPEC_MAX_FETCH": "4",
            "FREETOKEN_SPEC_FETCH_FRAC": "0.30",
            "FREETOKEN_DSPARK_PRUNE_VOCAB": "1",
            "FREETOKEN_DSPARK_MLP_FP8": "1",
        }
    elif args.preset == "nemochonk-nano-95b":
        nc_cfg = _import_nemochonk_config()
        plat = detect_platform()
        is_wddm = plat in ("Windows Native", "WSL2")
        vram_gib = (gpu_mib / 1024.0) if gpu_mib else 16.0
        ram_tot = ram_gib[0] if ram_gib is not None else None
        ram_avail = ram_gib[1] if ram_gib is not None else None
        try:
            plan = nc_cfg.resolve_nemochonk_launch(
                platform_name=plat,
                is_wddm=is_wddm,
                vram_gib=vram_gib,
                ram_total_gib=ram_tot,
                ram_avail_gib=ram_avail,
                env=os.environ,
                model_ref=args.model,
                cli_embed_weights=req_embed,
                cli_pin_budget_gb=args.pin_budget_gb,
                cli_max_fetch=req_mf,
                cli_max_prefill_length=req_mpl,
                cli_num_pages=args.num_pages,
                cli_max_seq_len=args.max_seq_len,
                cli_slots=getattr(args, "slots", 0) or None,
                cli_memory_ratio=ratio,
                cli_speculative_token_map=req_tmap,
                pcie_gen=(req_pcie_gen if req_pcie_gen is not None else pcie_gen),
                compute_major=compute_major,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if not plan.full_pin_ok:
            msg = " ".join(plan.blocking) if plan.blocking else "NemoChonk full-pin Track 1 budget infeasible."
            if plan.fallback_lru_command:
                msg += f"\nPlain LRU fallback (hooks off, --moe-cpu-layers auto):\n  {plan.fallback_lru_command}"
            raise SystemExit(msg)
        # Clear any explicit-arg pre-population so resolver owns pin_budget_gb precedence cleanly.
        common_env = dict(plan.common_env)
        base_cmd = [
            sys.executable, "-m", "freetoken.cli", "serve",
            "--model", args.model,
            "--host", "127.0.0.1", "--port", "{port}",
            "--text-model-only", "--cache-type", "radix",
            "--memory-ratio", f"{plan.memory_ratio:.2f}",
            "--num-pages", str(plan.num_pages),
            "--max-seq-len-override", str(plan.max_seq_len),
            "--max-prefill-length", str(plan.max_prefill_length),
            "--embed-weights", plan.embed_weights,
            "--expert-load", "bounded", "--pretouch-host-banks",
            "--moe-strategy", "hybrid", "--moe-hybrid-max-fetch", str(plan.max_fetch),
            "--moe-cache-scope", "unified",
            "--max-running-requests", "1", "--cuda-graph-max-bs", "1",
            "--speculative-algorithm", "mtp", "--speculative-num-steps", "3",
            *(["--speculative-token-map", plan.speculative_token_map] if plan.speculative_token_map else []),
            "--tool-call-parser", "mistral_large5", "--reasoning-parser", "mistral",
        ]
        default_nc_pred = reg.resolve_predictor_uri(
            args.predictor,
            model_hint=args.preset,
            profile=effective_profile,
        )
        augur_env = {
            "FREETOKEN_SPEC_PREDICTOR": default_nc_pred,
            **plan.track1_env,
        }
    else:  # qwen36
        if not args.draft:
            raise SystemExit("--preset qwen36 requires --draft <path_or_hf_repo_for_DFlash2>")
        pages = args.num_pages or (16384 if gpu_mib and gpu_mib <= 10000 else 24448)
        base_cmd = [
            sys.executable, "-m", "freetoken.cli", "serve",
            "--model", args.model,
            "--host", "127.0.0.1", "--port", "{port}",
            "--text-model-only", "--cache-type", "radix",
            "--memory-ratio", f"{ratio:.2f}",
            "--num-pages", str(pages),
            "--max-seq-len-override", str(args.max_seq_len or pages),
            "--expert-load", "bounded", "--pretouch-host-banks",
            "--moe-strategy", "hybrid", "--moe-hybrid-max-fetch", "2",
            "--moe-cache-scope", "unified", "--embed-weights", "host",
            "--max-running-requests", "1", "--cuda-graph-max-bs", "1",
            "--speculative-algorithm", "dflash", "--speculative-num-steps", "7",
            "--speculative-draft-model-path", args.draft,
        ]
        augur_env = {
            "FREETOKEN_SPEC_PREDICTOR": args.predictor or "auto",
            "FREETOKEN_SPEC_PREFETCH": "1",
            "FREETOKEN_SPEC_EVICT": "1",
            "FREETOKEN_SPEC_EVICT_GLOBAL": "1",
            "FREETOKEN_SPEC_PREDICT_GRAPH": "1",
            "FREETOKEN_SPEC_AFTER_GRAPH": "1",
            "FREETOKEN_SPEC_TOKEN_GPU_TOPK": "2048",
            "FREETOKEN_SPEC_HYBRID_3WAY": "1",
        }
    augur_env.setdefault("FREETOKEN_SPEC_EMA_ONLY", "0")
    if effective_profile != "default" or getattr(args, "profile", None) is not None:
        augur_env["FREETOKEN_PROFILE"] = effective_profile
    return base_cmd, common_env, augur_env


def _normalize_tool_calls(tool_deltas: list[Any]) -> list[dict[str, str]]:
    """Reassemble streamed OpenAI tool_call deltas by index, omitting random server-generated call IDs."""
    by_idx: dict[int, dict[str, Any]] = {}
    for batch in tool_deltas:
        if not isinstance(batch, list):
            continue
        for item in batch:
            if not isinstance(item, dict):
                continue
            idx = int(item.get("index", 0))
            slot = by_idx.setdefault(idx, {"type": "", "name": [], "arguments": []})
            if item.get("type"):
                slot["type"] = str(item["type"])
            fn = item.get("function") or {}
            if fn.get("name"):
                slot["name"].append(str(fn["name"]))
            if fn.get("arguments"):
                slot["arguments"].append(str(fn["arguments"]))
    return [
        {
            "index": idx,
            "type": by_idx[idx]["type"],
            "name": "".join(by_idx[idx]["name"]),
            "arguments": "".join(by_idx[idx]["arguments"]),
        }
        for idx in sorted(by_idx)
    ]


def _canonical_output_hash(
    content: str,
    reasoning: str,
    norm_tools: list[dict[str, Any]],
    finish_reason: str | None,
) -> str:
    canonical = json.dumps(
        {
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": norm_tools,
            "finish_reason": finish_reason,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def stream_one(port: int, model_id: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = last_t = None
    comp = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_deltas: list[Any] = []
    finish_reason: str | None = None
    stream_complete = False
    err_str = ""
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    stream_complete = True
                    break
                obj = json.loads(ds)
                now = time.perf_counter()
                u = obj.get("usage") or {}
                if u.get("completion_tokens") is not None:
                    comp = int(u["completion_tokens"])
                ch = obj.get("choices") or []
                if ch:
                    if ch[0].get("finish_reason") is not None:
                        finish_reason = str(ch[0]["finish_reason"])
                    d = ch[0].get("delta") or {}
                    c = d.get("content") or ""
                    r = d.get("reasoning_content") or ""
                    tc = d.get("tool_calls")
                    if c or r or tc:
                        if first_t is None:
                            first_t = now
                        last_t = now
                        if c:
                            content_parts.append(c)
                        if r:
                            reasoning_parts.append(r)
                        if tc:
                            tool_deltas.append(tc)
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}"
    wall = time.perf_counter() - t0
    dec = (last_t - first_t) if (first_t and last_t and last_t > first_t) else max(wall, 1e-3)
    ttft = (first_t - t0) if first_t else wall
    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    norm_tools = _normalize_tool_calls(tool_deltas)
    head_src = full_content if full_content else full_reasoning
    return {
        "tokens": comp,
        "dec_s": dec,
        "wall_s": wall,
        "ttft_s": ttft,
        "got_first_delta": first_t is not None,
        "decode_tps": comp / max(dec, 1e-6) if comp > 0 and not err_str else 0.0,
        "head": head_src[:120],
        "output_chars": len(full_content) + len(full_reasoning),
        "tool_calls": norm_tools,
        "finish_reason": finish_reason,
        "stream_complete": stream_complete,
        "error": err_str,
        "output_sha256": _canonical_output_hash(full_content, full_reasoning, norm_tools, finish_reason),
    }


def stop_proc(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            proc.wait(timeout=15)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    # Give Windows WDDM time to release large pinned allocations cleanly before the next cold boot.
    time.sleep(10 if sys.platform == "win32" else 3)


def run_arm(name: str, cmd: list[str], port: int, env_extra: dict[str, str], log_path: Path, prompts: list[tuple[str, str, int]]) -> dict[str, Any]:
    full_cmd = [c.format(port=port) for c in cmd]
    env = {**os.environ, **env_extra}
    print(f"\n=== [{name}] starting on port {port} ===", flush=True)
    t_boot = time.perf_counter()
    popen_kw: dict[str, Any] = {"env": env, "stderr": subprocess.STDOUT}
    if sys.platform != "win32":
        popen_kw["start_new_session"] = True
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(full_cmd, stdout=log, **popen_kw)
        try:
            deadline = time.monotonic() + 600
            ready = False
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                        if json.loads(r.read()).get("status") in ("ok", "healthy", "ready"):
                            ready = True
                            break
                except Exception:
                    time.sleep(2)
            if not ready:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                raise RuntimeError(f"{name} failed to start (rc={proc.poll()}):\n{tail}")
            boot_s = round(time.perf_counter() - t_boot, 1)
            log_txt = log_path.read_text(encoding="utf-8", errors="replace")
            m_slots = re.search(r"resolved moe_cache_size=(\d+)", log_txt)
            m_fixed = re.search(r"moe_cache_size=(\d+)", log_txt)
            slots = int(m_slots.group(1)) if m_slots else (int(m_fixed.group(1)) if m_fixed else 0)
            _, _, vram_used, _ = query_gpu()
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
                model_id = json.loads(r.read())["data"][0]["id"]
            # Warmup (excluded from timing)
            stream_one(port, model_id, "Say ok.", 8)
            rows = []
            for i, (pid, text, max_tok) in enumerate(prompts, 1):
                r = stream_one(port, model_id, text, max_tok)
                r["id"] = pid
                rows.append(r)
                print(f"  [{name}] {i:2d}/{len(prompts)} {pid:12s}: {r['decode_tps']:6.1f} tok/s (ttft {r['ttft_s']:.2f}s, {r['tokens']} tok)", flush=True)
            tot_tok = sum(r["tokens"] for r in rows)
            tot_dec = sum(r["dec_s"] for r in rows)
            tot_wall = sum(r["wall_s"] for r in rows)
            return {
                "arm": name,
                "boot_s": boot_s,
                "slots": slots,
                "vram_mib": vram_used,
                "med_decode_tps": round(statistics.median(r["decode_tps"] for r in rows), 2),
                "tot_decode_tps": round(tot_tok / max(tot_dec, 1e-6), 2),
                "e2e_tps": round(tot_tok / max(tot_wall, 1e-6), 2),
                "wall_s": round(tot_wall, 1),
                "med_ttft_s": round(statistics.median(r["ttft_s"] for r in rows), 3),
                "rows": rows,
            }
        finally:
            stop_proc(proc)


def paired_ci(
    rows_b: list[dict[str, Any]],
    rows_a: list[dict[str, Any]],
    n_boot: int = 4000,
    expected_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Paired bootstrap CI on aggregate throughput sum(tokens)/sum(dec_s) + strict text/tool/finish/count parity."""
    ids_a = [r["id"] for r in rows_a]
    ids_b = [r["id"] for r in rows_b]
    all_ids = list(expected_ids) if expected_ids is not None else list(dict.fromkeys(ids_a + ids_b))
    ma = {r["id"]: r for r in rows_a}
    mb = {r["id"]: r for r in rows_b}
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    invalid_ids: list[str] = []
    mismatch_ids: list[str] = []
    wins = exact_head = exact_hash = exact_tok = 0
    for pid in all_ids:
        ra = ma.get(pid)
        rb = mb.get(pid)
        valid_a = (
            ra is not None
            and not ra.get("error")
            and ra.get("stream_complete", True)
            and ra.get("finish_reason") is not None
            and ra.get("tokens", 0) > 0
            and ra.get("dec_s", 0.0) > 0.0
        )
        valid_b = (
            rb is not None
            and not rb.get("error")
            and rb.get("stream_complete", True)
            and rb.get("finish_reason") is not None
            and rb.get("tokens", 0) > 0
            and rb.get("dec_s", 0.0) > 0.0
        )
        if not (valid_a and valid_b):
            invalid_ids.append(pid)
            continue
        assert ra is not None and rb is not None
        pairs.append((ra, rb))
        if rb["decode_tps"] > ra["decode_tps"]:
            wins += 1
        if ra.get("head") and rb.get("head") == ra.get("head"):
            exact_head += 1
        same_hash = (
            bool(ra.get("output_sha256"))
            and rb.get("output_sha256") == ra.get("output_sha256")
            and rb.get("finish_reason") == ra.get("finish_reason")
        )
        same_tok = rb.get("tokens") == ra.get("tokens")
        if same_hash:
            exact_hash += 1
        if same_tok:
            exact_tok += 1
        if not (same_hash and same_tok):
            mismatch_ids.append(pid)
    n_expected = len(all_ids)
    n = len(pairs)
    dup_ids = len(ids_a) != len(set(ids_a)) or len(ids_b) != len(set(ids_b))
    complete_ok = (not dup_ids) and len(invalid_ids) == 0 and n == n_expected and n_expected > 0
    parity_ok = complete_ok and exact_hash == n_expected and exact_tok == n_expected
    if n == 0:
        return {
            "delta_pct": 0.0,
            "ci95": [0.0, 0.0],
            "med_delta_pct": 0.0,
            "wins": f"0/{n_expected}",
            "valid_pairs": f"0/{n_expected}",
            "exact_full_hash": f"0/{n_expected}",
            "exact_tokens": f"0/{n_expected}",
            "exact_head": f"0/{n_expected}",
            "invalid_ids": invalid_ids,
            "mismatch_ids": mismatch_ids,
            "complete_ok": False,
            "parity_ok": False,
        }
    tot_a = sum(ra["tokens"] for ra, _ in pairs) / max(sum(ra["dec_s"] for ra, _ in pairs), 1e-6)
    tot_b = sum(rb["tokens"] for _, rb in pairs) / max(sum(rb["dec_s"] for _, rb in pairs), 1e-6)
    med_a = statistics.median(ra["decode_tps"] for ra, _ in pairs)
    med_b = statistics.median(rb["decode_tps"] for _, rb in pairs)
    rng = random.Random(42)
    boots: list[float] = []
    for _ in range(n_boot):
        ta = da = tb = db = 0.0
        for _ in range(n):
            ra, rb = pairs[rng.randrange(n)]
            ta += ra["tokens"]
            da += ra["dec_s"]
            tb += rb["tokens"]
            db += rb["dec_s"]
        ra_tps = ta / max(da, 1e-6)
        rb_tps = tb / max(db, 1e-6)
        boots.append(((rb_tps / max(ra_tps, 1e-6)) - 1.0) * 100.0)
    boots.sort()
    return {
        "delta_pct": round(((tot_b / max(tot_a, 1e-6)) - 1.0) * 100.0, 2),
        "ci95": [round(boots[int(0.025 * n_boot)], 2), round(boots[int(0.975 * n_boot)], 2)],
        "med_delta_pct": round(((med_b / max(med_a, 1e-6)) - 1.0) * 100.0, 2),
        "wins": f"{wins}/{n_expected}",
        "valid_pairs": f"{n}/{n_expected}",
        "exact_full_hash": f"{exact_hash}/{n_expected}",
        "exact_tokens": f"{exact_tok}/{n_expected}",
        "exact_head": f"{exact_head}/{n_expected}",
        "invalid_ids": invalid_ids,
        "mismatch_ids": mismatch_ids,
        "complete_ok": complete_ok,
        "parity_ok": parity_ok,
    }


def _redact_model_label(model_arg: str) -> str:
    """Keep HF repo IDs readable while stripping local filesystem paths for shareable cards."""
    if os.path.exists(model_arg) or ":\\" in model_arg or model_arg.startswith(("/", "~", ".")):
        return Path(model_arg).name
    return model_arg


def _resolve_effective_slots(preset: str, requested_slots: int, gpu_mib: int, *, has_token_map: bool = True) -> int:
    if requested_slots > 0:
        if preset == "nemochonk-nano-95b" and requested_slots < 512:
            raise SystemExit(
                f"--preset nemochonk-nano-95b requires --slots >= 512 (got {requested_slots}; "
                "each layer has 512 routed experts)"
            )
        return requested_slots
    if preset == "nemochonk-nano-95b" and gpu_mib and gpu_mib < 22528:
        return 1152 if has_token_map else 1216
    return 0


def _build_arm_cmd(base_cmd: list[str], preset: str, slots: int) -> list[str]:
    cmd = list(base_cmd)
    if slots > 0:
        if preset == "nemochonk-nano-95b" and slots < 512:
            raise SystemExit(
                f"--preset nemochonk-nano-95b requires --slots >= 512 (got {slots}; "
                "each layer has 512 routed experts)"
            )
        cmd.extend(["--moe-cache-size", str(slots)])
        if preset == "nemochonk-nano-95b" and slots < 1024 and "--disable-moe-prefill-overlap" not in cmd:
            cmd.append("--disable-moe-prefill-overlap")
    else:
        cmd.append("--moe-cache-auto")
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description="One-command Augur lossless A/B benchmark (Plain LRU vs. Augur).")
    ap.add_argument("--preset", choices=("qwen4", "qwen4-mtp", "qwen4-fp8", "qwen4-swift-fp8", "thinkingcap-nvfp4", "inkling2", "qwen36", "nemochonk-nano-95b"), required=True)
    ap.add_argument("--model", required=True, help="Local checkpoint path or Hugging Face repo ID")
    ap.add_argument("--draft", default=None, help="DFlash2 draft path/repo (required for qwen4 and qwen36)")
    ap.add_argument("--predictor", default="auto", help="Predictor checkpoint path or 'auto' (default: auto)")
    ap.add_argument(
        "--profile",
        choices=("default", "gnomon"),
        default=None,
        help="Opt-in workload profile ('default' or 'gnomon'; falls back to FREETOKEN_PROFILE, default 'default')",
    )
    ap.add_argument("--slots", type=int, default=0, help="Pin explicit MoE cache slots (0 = auto-size Arm A and match Arm B)")
    ap.add_argument("--auto-slots-b", action="store_true", help="Let Arm B also use --moe-cache-auto (captures Track 1 freed VRAM)")
    ap.add_argument("--memory-ratio", type=float, default=None, help="Override --memory-ratio")
    ap.add_argument("--num-pages", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--max-fetch", type=int, default=None, help="NemoChonk only: override --moe-hybrid-max-fetch (>= 0; e.g. 6 or 8 experimental on PCIe Gen5)")
    ap.add_argument("--max-prefill-length", type=int, default=None, help="NemoChonk only: override --max-prefill-length (> 0; default 1536 on 16 GB, 4096 on 24/32 GB+)")
    ap.add_argument("--embed-weights", choices=("host", "gpu"), default=None, help="NemoChonk only: override --embed-weights ('host' or 'gpu', applied equally to both arms)")
    ap.add_argument("--speculative-token-map", default=None, help="NemoChonk only: draft vocab map path, 'auto' (default 24K v3 map), 'hf://...', or 'none'/'off'")
    ap.add_argument("--pcie-gen", type=int, default=None, help="NemoChonk only: override detected PCIe link generation (e.g. 4 or 5 on 32 GB+ GPUs)")
    ap.add_argument("--pin-budget-gb", type=float, default=None)
    ap.add_argument("--ple-backend", choices=("pinned", "disk"), default=None, help="Override PLE backend (use 'disk' on 32 GB RAM PCs)")
    ap.add_argument("--ple-cache-mb", type=int, default=None, help="Override Hot-PLE RAM cache in MiB (auto: 2048 on NVFP4 disk with >=30 GB RAM, else 0)")
    ap.add_argument("--num-prompts", type=int, default=len(PROMPTS), help="Number of built-in prompts to run (1..12)")
    ap.add_argument("--require-exact-hash", action="store_true", help="Exit non-zero unless 100%% of outputs match SHA-256 (recommended only for GPU-only offload)")
    ap.add_argument("--port", type=int, default=30850)
    ap.add_argument("--out-dir", type=Path, default=Path("bench_ab_results"))
    args = ap.parse_args()

    gpu_name, gpu_tot, _, sm = query_gpu()
    pcie_gen = query_gpu_pcie_gen()
    sm_major = _parse_sm_major(sm)
    plat = detect_platform()
    ram_tot, ram_avail = query_host_ram_gb()
    pcie_lbl = f", PCIe Gen{pcie_gen}" if pcie_gen else ""
    print(f"[Augur A/B] {gpu_name} ({gpu_tot} MiB, {sm}{pcie_lbl}) | {plat} | preset={args.preset}", flush=True)
    ram_arg = (ram_tot, ram_avail) if (ram_tot > 0 and ram_avail > 0) else None
    base_cmd, common_env, augur_env = build_preset(
        args, gpu_tot, ram_gib=ram_arg, pcie_gen=pcie_gen, compute_major=sm_major
    )
    prompts = PROMPTS[: max(1, min(args.num_prompts, len(PROMPTS)))]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    effective_slots = _resolve_effective_slots(
        args.preset, args.slots, gpu_tot, has_token_map=("--speculative-token-map" in base_cmd)
    )

    env_a = {**common_env, **OFF_TRACK1_ENV}
    env_b = {**common_env, **augur_env}
    cmd_a = _build_arm_cmd(base_cmd, args.preset, effective_slots)
    arm_a = run_arm("plain_lru", cmd_a, args.port, env_a, args.out_dir / "arm_a_lru.log", prompts)

    matched_slots = effective_slots if effective_slots > 0 else arm_a["slots"]
    b_slots = 0 if (args.auto_slots_b or matched_slots <= 0) else matched_slots
    cmd_b = _build_arm_cmd(base_cmd, args.preset, b_slots)
    arm_b = run_arm("augur_track1", cmd_b, args.port + 10, env_b, args.out_dir / "arm_b_augur.log", prompts)

    ci = paired_ci(arm_b["rows"], arm_a["rows"], expected_ids=[p[0] for p in prompts])
    summary = {
        "platform": plat,
        "gpu": gpu_name,
        "gpu_mib": gpu_tot,
        "sm": sm,
        "pcie_gen": pcie_gen,
        "preset": args.preset,
        "effective_config": {
            "common_env": common_env,
            "arm_a_env": env_a,
            "arm_b_env": env_b,
            "cmd_a": cmd_a,
            "cmd_b": cmd_b,
        },
        "arm_a": arm_a,
        "arm_b": arm_b,
        "paired": ci,
    }
    out_json = args.out_dir / f"bench_ab_{args.preset}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    model_label = _redact_model_label(args.model)
    failed = (not ci["complete_ok"]) or (args.require_exact_hash and not ci["parity_ok"])
    if failed:
        print("\n[FAIL] Augur A/B completion or strict hash gate FAILED!")
        print(f"  valid_pairs={ci['valid_pairs']} | exact_full_hash={ci['exact_full_hash']} | exact_tokens={ci['exact_tokens']}")
        if ci["invalid_ids"]:
            print(f"  invalid_ids={ci['invalid_ids']}")
        if ci["mismatch_ids"]:
            print(f"  mismatch_ids={ci['mismatch_ids']}")
        print(f"Saved diagnostic JSON -> {out_json}")
        return 1
    print("\n### Augur Local Benchmark Share Card")
    print(f"- **GPU / OS:** {gpu_name} ({gpu_tot / 1024:.1f} GB, {sm}) | {plat}")
    print(f"- **Model / Preset:** `{model_label}` (`{args.preset}`) | Workload: {len(prompts)} prompts, greedy `temperature=0.0`")
    if args.preset == "nemochonk-nano-95b":
        ew = base_cmd[base_cmd.index("--embed-weights") + 1] if "--embed-weights" in base_cmd else "host"
        mpl = base_cmd[base_cmd.index("--max-prefill-length") + 1] if "--max-prefill-length" in base_cmd else "?"
        mf = base_cmd[base_cmd.index("--moe-hybrid-max-fetch") + 1] if "--moe-hybrid-max-fetch" in base_cmd else "?"
        raw_tmap = base_cmd[base_cmd.index("--speculative-token-map") + 1] if "--speculative-token-map" in base_cmd else "none"
        tmap = raw_tmap if raw_tmap in ("auto", "none") else _redact_model_label(raw_tmap)
        print(
            f"- **Resolved Config:** `embed={ew}`, `max_prefill={mpl}`, `max_fetch={mf}`, `token_map={tmap}`, "
            f"`PREMIXER={common_env.get('FREETOKEN_ML5_PREMIXER_OVERLAP', '0')}`, "
            f"`SPARSE_WDOWN={common_env.get('FREETOKEN_CPU_MOE_SPARSE_WDOWN', '0')}`, "
            f"`ROW_SELECT={common_env.get('FREETOKEN_MTP_ROW_SELECT', '0')}`, "
            f"`GP={common_env.get('FREETOKEN_CRELU2_GROUPED_PREFILL', '0')}`, "
            f"`TILE={common_env.get('FREETOKEN_ML5_PREFILL_TILE', '0')}` | "
            f"Arm B: `OVERLAP_RES={augur_env.get('FREETOKEN_OVERLAP_RESIDENT', '0')}`, "
            f"`SCRATCH={augur_env.get('FREETOKEN_SPEC_FETCH_SCRATCH', '4')}`, "
            f"`ADMIT_MARGIN={augur_env.get('FREETOKEN_SPEC_ADMIT_MARGIN', '0.0')}`, "
            f"`MIN_ROWS={augur_env.get('FREETOKEN_SPEC_SCRATCH_MIN_ROWS', '2')}`, "
            f"`SCAN_ALL={augur_env.get('FREETOKEN_SPEC_SCAN_ALL_MISSES', '0')}`, "
            f"`AUTO_SPLIT={augur_env.get('FREETOKEN_SPEC_AUTO_SPLIT', '0')}`"
        )
    print(f"- **Completion & Agreement:** valid pairs `{ci['valid_pairs']}` | text+tool+finish SHA-256 `{ci['exact_full_hash']}` | exact token count `{ci['exact_tokens']}`")
    print()
    print("| Arm | Slots | VRAM (MiB) | Med Decode (tok/s) | Tot Decode (tok/s) | E2E (tok/s) | Wall (s) | Aggregate Delta vs. LRU |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    print(f"| Plain LRU (Engine Only) | {arm_a['slots']} | {arm_a['vram_mib']} | {arm_a['med_decode_tps']} | {arm_a['tot_decode_tps']} | {arm_a['e2e_tps']} | {arm_a['wall_s']} | baseline |")
    print(f"| **Augur Track 1** | {arm_b['slots']} | {arm_b['vram_mib']} | **{arm_b['med_decode_tps']}** | **{arm_b['tot_decode_tps']}** | **{arm_b['e2e_tps']}** | **{arm_b['wall_s']}** | **{ci['delta_pct']:+.2f}%** `[{ci['ci95'][0]:+.2f}, {ci['ci95'][1]:+.2f}]` ({ci['wins']} wins) |")
    print("\n*Uses checkpoint expert weights without additional expert quantization or expert dropping (KV/indexer dtypes set by preset). Under hybrid CPU+GPU MoE offload, greedy outputs can differ across cache or split policies (rounding is plausible; cause under investigation).*")
    print(f"\nSaved JSON -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
