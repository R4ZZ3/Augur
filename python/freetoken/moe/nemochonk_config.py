"""Shared, torch-free launch and pin-feasibility resolver for NemoChonk-Nano-95B.

Single source of truth used by ``ft probe``, ``scripts/bench_ab.py``, and
``tools/predictor_cli.py serve-config`` so platform pin budgets, embedding
placement, VRAM-tier defaults, environment validation, and Plain-LRU fallback
commands never drift across launchers.

Precedence: explicit CLI argument > validated environment variable > preset default.
"""
from __future__ import annotations

import math
import os
import platform
import shlex
import sys
from dataclasses import dataclass
from typing import Mapping

NEMO_REPO_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"

# Host memory and pin-budget physics for NemoChonk-Nano-95B-A7B-Preview (28 MoE layers x 512 MXFP4 experts).
NEMO_BANKS_GIB = 44.63
NEMO_HOST_EMBED_GIB = 1.50  # BF16 embed_tokens (~1.07 GiB) + pinned host tables / staging overhead
NEMO_GPU_STAGING_GIB = 0.25  # Small pinned staging headroom when embed_tokens stays on GPU
NEMO_OS_HEADROOM_GIB = 5.0   # Minimum live available RAM headroom above required pinned bytes

NEMO_WIN_PIN_DEFAULT_GIB = 47
NEMO_WSL2_GPU_PIN_DEFAULT_GIB = 45
NEMO_MIN_HOST_RAM_TOTAL_GIB = 54.0  # Rejects 32 GB hosts / unconfigured WSL2 caps while allowing .wslconfig memory=56GB (~54.9 GiB MemTotal)
NEMO_MIN_HOST_RAM_AVAIL_GIB = 46.5  # Minimum live RAM to even hold 44.63 GiB banks + host buffers (Plain LRU)

NEMO_VRAM_24_CUTOFF_GIB = 22.0
NEMO_VRAM_32_CUTOFF_GIB = 30.0


def _ps_quote(value: str) -> str:
    """Safely single-quote a PowerShell literal so $, &, spaces, and quotes never expand."""
    if value and all(ch.isalnum() or ch in "_./:=+-" for ch in value):
        return value
    return "'" + value.replace("'", "''") + "'"


def format_env_command(platform_name: str, env_vars: Mapping[str, str], argv: list[str]) -> str:
    """Render an ``env + argv`` command string in child-scoped PowerShell (Windows Native) or POSIX (Linux/WSL2) syntax.

    Structured ``(fallback_lru_env, fallback_lru_argv)`` remains the preferred programmatic interface.
    """
    if platform_name == "Windows Native":
        cmd_str = "& " + " ".join(_ps_quote(a) for a in argv)
        if not env_vars:
            return cmd_str
        save_and_set = [
            f"$__old['{k.replace(chr(39), chr(39) * 2)}']=[Environment]::GetEnvironmentVariable('{k.replace(chr(39), chr(39) * 2)}'); "
            f"$env:{k}='{v.replace(chr(39), chr(39) * 2)}'"
            for k, v in env_vars.items()
        ]
        restore = (
            "$__old.GetEnumerator() | ForEach-Object { "
            "[Environment]::SetEnvironmentVariable($_.Key,$_.Value) }"
        )
        body = "; ".join([*save_and_set, cmd_str])
        return f"$__old=@{{}}; try {{ {body} }} finally {{ {restore} }}"
    env_parts = [f"{k}={shlex.quote(v)}" for k, v in env_vars.items()]
    return f"{' '.join(env_parts)} {shlex.join(argv)}" if env_parts else shlex.join(argv)


def detect_host_platform() -> tuple[str, bool]:
    """Return ``(platform_name, is_wddm)`` matching ``freetoken.probe.detect_platform``."""
    if sys.platform == "win32":
        return "Windows Native", True
    if "microsoft" in platform.release().lower():
        return "WSL2", True
    return "Linux", False


def _parse_bool_flag(name: str, raw: str | None, default: str) -> str:
    if raw is None or raw.strip() == "":
        return default
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return "1"
    if v in ("0", "false", "no", "off"):
        return "0"
    raise ValueError(f"{name} must be 0 or 1 (got {raw!r})")


def _parse_int_flag(
    name: str,
    raw: str | None,
    default: int,
    *,
    min_val: int = 0,
    max_val: int | None = None,
    multiple_of: int | None = None,
) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer (got {raw!r})") from exc
    if val < min_val or (max_val is not None and val > max_val):
        hi = f"..{max_val}" if max_val is not None else "+"
        raise ValueError(f"{name} must be in {min_val}{hi} (got {val})")
    if multiple_of is not None and val > 0 and (val % multiple_of) != 0:
        raise ValueError(f"{name} must be 0 or a positive multiple of {multiple_of} (got {val})")
    return val


def _parse_float_range(
    name: str,
    raw: str | None,
    default: float,
    *,
    min_val: float,
    max_val: float,
) -> str:
    if raw is None or raw.strip() == "":
        return "0.0" if default == 0.0 else str(default)
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite float in [{min_val:g}, {max_val:g}] (got {raw!r})") from exc
    if not (math.isfinite(val) and min_val <= val <= max_val):
        raise ValueError(f"{name} must be a finite float in [{min_val:g}, {max_val:g}] (got {raw!r})")
    if val == 0.0:
        return "0.0"
    return str(val)


def _parse_float_positive(name: str, raw: str | float | int | None) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            val = float(s)
        except ValueError as exc:
            raise ValueError(f"{name} must be a positive finite number (got {raw!r})") from exc
    else:
        val = float(raw)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} must be a positive finite number (got {raw!r})")
    return val


def _parse_embed_weights(
    cli_embed: str | None,
    env: Mapping[str, str],
    *,
    default_embed: str,
) -> tuple[str, bool]:
    """Return ``(embed_weights, was_explicit)`` with precedence CLI > env > preset."""
    if cli_embed is not None and cli_embed.strip() != "":
        val = cli_embed.strip().lower()
        if val not in ("host", "gpu"):
            raise ValueError(f"--embed-weights must be 'host' or 'gpu' (got {cli_embed!r})")
        return val, True
    raw_env = env.get("FREETOKEN_EMBED_WEIGHTS")
    if raw_env is not None and raw_env.strip() != "":
        val = raw_env.strip().lower()
        if val not in ("host", "gpu"):
            raise ValueError(f"FREETOKEN_EMBED_WEIGHTS must be 'host' or 'gpu' (got {raw_env!r})")
        return val, True
    return default_embed, False


def _parse_mtp_cpu(raw: str | None, default: str) -> str:
    if raw is None or raw.strip() == "":
        return default
    v = raw.strip().lower()
    if v in ("0", "1", "auto"):
        return v
    raise ValueError(f"FREETOKEN_MTP_EXPERTS_CPU must be 0, 1, or auto (got {raw!r})")


def _format_pin_budget(val: float | None) -> str | None:
    if val is None:
        return None
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:g}"


@dataclass(frozen=True)
class NemoChonkLaunchPlan:
    platform_name: str
    is_wddm: bool
    vram_gib: float
    tier_gb: int
    is_16g: bool
    is_gen5_32g: bool
    pcie_gen_source: str
    memory_ratio: float
    embed_weights: str
    required_pin_gib: float
    required_ram_avail_gib: float
    pin_budget_gb: float | None
    full_pin_ok: bool
    ram_ok: bool
    host_ram_viable: bool
    ram_checked: bool
    num_pages: int
    max_seq_len: int
    max_prefill_length: int
    max_fetch: int
    moe_cache_auto: bool
    moe_cache_size: int | None
    speculative_token_map: str | None
    common_env: dict[str, str]
    track1_env: dict[str, str]
    notes: list[str]
    blocking: list[str]
    fallback_lru_env: dict[str, str] | None
    fallback_lru_argv: list[str] | None
    fallback_lru_command: str | None


def resolve_nemochonk_launch(
    *,
    platform_name: str,
    is_wddm: bool,
    vram_gib: float,
    ram_total_gib: float | None = None,
    ram_avail_gib: float | None = None,
    env: Mapping[str, str] | None = None,
    model_ref: str = NEMO_REPO_ID,
    port: int | None = None,
    cli_embed_weights: str | None = None,
    cli_pin_budget_gb: float | None = None,
    cli_max_fetch: int | None = None,
    cli_max_prefill_length: int | None = None,
    cli_num_pages: int | None = None,
    cli_max_seq_len: int | None = None,
    cli_slots: int | None = None,
    cli_memory_ratio: float | None = None,
    cli_speculative_token_map: str | None = None,
    pcie_gen: int | None = None,
    compute_major: int | None = None,
) -> NemoChonkLaunchPlan:
    """Resolve NemoChonk-Nano-95B launch settings and full-pin feasibility across OS and VRAM tiers."""
    src_env = os.environ if env is None else env
    notes: list[str] = []
    blocking: list[str] = []

    if pcie_gen is not None and pcie_gen < 1:
        raise ValueError(f"pcie_gen must be >= 1 (got {pcie_gen})")

    # 1. VRAM tier & geometry
    if vram_gib >= NEMO_VRAM_32_CUTOFF_GIB:
        tier_gb = 32
        is_16g = False
        default_pages = 65536
        default_mf = 3
        default_mpl = 4096
        default_mtp_cpu = "0"
    elif vram_gib >= NEMO_VRAM_24_CUTOFF_GIB:
        tier_gb = 24
        is_16g = False
        default_pages = 32768
        default_mf = 3
        default_mpl = 4096
        default_mtp_cpu = "0"
    else:
        tier_gb = 16
        is_16g = True
        default_pages = 16384
        default_mf = 2
        default_mpl = 1536
        default_mtp_cpu = "1"

    is_32g = tier_gb >= 32
    # Detect 32 GB+ PCIe Gen5 hosts (e.g. RTX 5090). When link generation is absent
    # (for example [N/A] inside WSL2), fall back heuristically to compute_major >= 12
    # (sm_120); explicit pcie_gen < 5 (e.g. Gen4 riser or --pcie-gen 4) is always honored.
    if pcie_gen is not None:
        pcie_gen_source = "queried"
        is_gen5_32g = bool(is_32g and pcie_gen >= 5)
    elif is_32g and compute_major is not None and compute_major >= 12:
        pcie_gen_source = "inferred_sm120"
        is_gen5_32g = True
    else:
        pcie_gen_source = "unknown"
        is_gen5_32g = False
    if is_gen5_32g:
        default_mf = 10
    elif is_32g and pcie_gen is None and compute_major is None:
        notes.append(
            "Static 32 GB config uses conservative PCIe Gen4 defaults (max_fetch=3); "
            "pass --pcie-gen 5 (or run `ft probe --preset nemochonk-nano-95b`) on PCIe Gen5 GPUs such as RTX 5090."
        )

    if cli_max_fetch is not None and cli_max_fetch < 0:
        raise ValueError(
            f"--max-fetch must be >= 0 (got {cli_max_fetch}; -1 bandwidth auto is unsupported "
            "with fixed-cap Track 1 A/B)"
        )
    if cli_max_prefill_length is not None and cli_max_prefill_length <= 0:
        raise ValueError(f"--max-prefill-length must be > 0 (got {cli_max_prefill_length})")

    max_fetch = default_mf if cli_max_fetch is None else int(cli_max_fetch)
    max_prefill_length = default_mpl if cli_max_prefill_length is None else int(cli_max_prefill_length)
    num_pages = default_pages if cli_num_pages is None else int(cli_num_pages)
    max_seq_len = num_pages if cli_max_seq_len is None else int(cli_max_seq_len)

    if cli_memory_ratio is not None:
        memory_ratio = float(cli_memory_ratio)
    elif is_wddm:
        memory_ratio = 0.84 if vram_gib <= 12.5 else 0.86
    else:
        memory_ratio = 0.86 if vram_gib <= 12.5 else 0.88

    # Scope the promoted 16 GB Native Windows turbo bundle (PREMIXER_OVERLAP=1, SPARSE_WDOWN=1,
    # ROW_SELECT=1, OVERLAP_RESIDENT=0, --speculative-token-map auto, 1,152 slots) to the directly
    # verified 16 GB Native Windows CPU-MTP tier, and scope the 32 GB PCIe Gen5 Arm 6 recipe
    # (PREMIXER_OVERLAP=1, ROW_SELECT=1, GROUPED_PREFILL=1, SPARSE_WDOWN=0, OVERLAP_RESIDENT=0,
    # --speculative-token-map auto, mf=10, SCRATCH=10, MIN_ROWS=1, SCAN_ALL_MISSES=1) to verified
    # 32 GB+ Gen5 hosts; keep 24 GB / 32 GB Gen4 / 16 GB Linux opt-in via explicit CLI/env flags.
    turbo_bundle_default = bool(is_16g and platform_name == "Windows Native")
    default_tmap: str | None = "auto" if (turbo_bundle_default or is_gen5_32g) else None

    # Draft vocab token-map precedence: CLI > FREETOKEN_SPEC_TOKEN_MAP > tier/platform default.
    raw_tmap = (
        cli_speculative_token_map
        if cli_speculative_token_map is not None
        else src_env.get("FREETOKEN_SPEC_TOKEN_MAP")
    )
    if raw_tmap is None:
        speculative_token_map: str | None = default_tmap
    else:
        tmap_s = raw_tmap.strip()
        if not tmap_s or tmap_s.lower() in ("none", "off", "0", "false"):
            speculative_token_map = None
        else:
            speculative_token_map = tmap_s

    if cli_slots is not None and cli_slots > 0:
        if cli_slots < 512:
            raise ValueError(
                f"nemochonk-nano-95b requires --slots >= 512 (got {cli_slots}; "
                "each layer has 512 routed experts)"
            )
        moe_cache_auto = False
        moe_cache_size: int | None = int(cli_slots)
    elif is_16g:
        moe_cache_auto = False
        # Reserve 64 slots (~204 MiB) for the 144 MiB BF16 24K draft LM-head copy on 16 GB GPUs
        # (custom larger maps may require explicit --slots sizing or --moe-cache-auto).
        moe_cache_size = 1152 if speculative_token_map is not None else 1216
    else:
        moe_cache_auto = True
        moe_cache_size = None

    # 2. Embedding placement: WSL2 >=30 GiB offers Elja's tested GPU-embed recipe; never infer at 22 GiB or 16 GiB.
    default_embed = "gpu" if (platform_name == "WSL2" and vram_gib >= NEMO_VRAM_32_CUTOFF_GIB) else "host"
    embed_weights, embed_explicit = _parse_embed_weights(cli_embed_weights, src_env, default_embed=default_embed)

    if embed_weights == "host":
        required_pin_gib = round(NEMO_BANKS_GIB + NEMO_HOST_EMBED_GIB, 2)  # 46.13 GiB
    else:
        required_pin_gib = round(NEMO_BANKS_GIB + NEMO_GPU_STAGING_GIB, 2)  # 44.88 GiB
    required_ram_avail_gib = round(required_pin_gib + NEMO_OS_HEADROOM_GIB, 2)

    if platform_name == "WSL2" and vram_gib >= NEMO_VRAM_32_CUTOFF_GIB and embed_weights == "gpu" and not embed_explicit:
        notes.append(
            "WSL2 32 GB+ tier selects --embed-weights gpu + FREETOKEN_PIN_BUDGET_GB=45 (Elja's tested RTX 5090 WSL2 recipe): "
            "keeps pinned host tables under WDDM's ~44.56-45 GiB ceiling so all 28/28 MoE layers pin with --moe-cache-auto "
            "re-resolved for GPU embeddings and Track 1 hooks active. A pin budget does not guarantee OS pinning succeeds under memory pressure."
        )

    # 3. Pin-budget & live-RAM feasibility (separate checks!)
    explicit_pin = _parse_float_positive("--pin-budget-gb", cli_pin_budget_gb)
    if explicit_pin is None:
        explicit_pin = _parse_float_positive("FREETOKEN_PIN_BUDGET_GB", src_env.get("FREETOKEN_PIN_BUDGET_GB"))

    ram_known = ram_total_gib is not None and ram_avail_gib is not None and ram_total_gib > 0 and ram_avail_gib > 0
    ram_ok = True
    host_ram_viable = True
    if ram_known:
        assert ram_total_gib is not None and ram_avail_gib is not None
        if ram_total_gib < NEMO_MIN_HOST_RAM_TOTAL_GIB:
            ram_ok = False
            host_ram_viable = False
            blocking.append(
                f"Total host RAM ({ram_total_gib:.1f} GiB) is below minimum {NEMO_MIN_HOST_RAM_TOTAL_GIB:.0f} GiB "
                "required for NemoChonk-Nano-95B (~44.63 GiB expert banks + host buffers"
                + ("; raise memory in .wslconfig)." if platform_name == "WSL2" else ").")
            )
        if ram_avail_gib < NEMO_MIN_HOST_RAM_AVAIL_GIB:
            host_ram_viable = False
        if ram_avail_gib < required_ram_avail_gib:
            ram_ok = False
            blocking.append(
                f"Available host RAM ({ram_avail_gib:.1f} GiB) is below estimated {required_ram_avail_gib:.1f} GiB needed "
                f"for full-pin NemoChonk-Nano-95B ({embed_weights} embeds: ~{required_pin_gib:.2f} GiB pinned + "
                f"{NEMO_OS_HEADROOM_GIB:.0f} GiB OS headroom). Close heavy desktop apps to free host RAM."
            )

    pin_budget_gb: float | None = None
    full_pin_ok = True

    if explicit_pin is not None:
        pin_budget_gb = explicit_pin
        if pin_budget_gb < required_pin_gib:
            full_pin_ok = False
            blocking.append(
                f"Explicit pin budget ({pin_budget_gb:g} GiB) is below required ~{required_pin_gib:.2f} GiB "
                f"for NemoChonk-Nano-95B ({embed_weights} embeds: 44.63 GiB banks + "
                f"{NEMO_HOST_EMBED_GIB if embed_weights == 'host' else NEMO_GPU_STAGING_GIB:.2f} GiB host tables/staging)."
            )
    elif not is_wddm:
        # Plain Linux: uncapped unless explicitly supplied.
        pin_budget_gb = None
    elif platform_name == "Windows Native":
        target_pin = NEMO_WIN_PIN_DEFAULT_GIB if embed_weights == "host" else NEMO_WSL2_GPU_PIN_DEFAULT_GIB
        if ram_known:
            assert ram_total_gib is not None and ram_avail_gib is not None
            win_cap = min(ram_total_gib * 0.75, ram_avail_gib - NEMO_OS_HEADROOM_GIB)
            if win_cap < required_pin_gib:
                full_pin_ok = False
                pin_budget_gb = None
                blocking.append(
                    f"Native Windows safe pin ceiling ({win_cap:.1f} GiB from {ram_total_gib:.1f} GiB total / "
                    f"{ram_avail_gib:.1f} GiB available) is below required ~{required_pin_gib:.2f} GiB for full-pin "
                    f"NemoChonk-Nano-95B ({embed_weights} embeds)."
                )
            else:
                pin_budget_gb = float(max(math.ceil(required_pin_gib), min(target_pin, int(math.floor(win_cap)))))
        else:
            pin_budget_gb = float(target_pin)
    else:
        # WSL2 (WDDM-backed guest)
        if embed_weights == "gpu":
            if ram_known:
                assert ram_total_gib is not None and ram_avail_gib is not None
                if not ram_ok:
                    full_pin_ok = False
                    pin_budget_gb = None
                else:
                    pin_budget_gb = float(NEMO_WSL2_GPU_PIN_DEFAULT_GIB)
            else:
                pin_budget_gb = float(NEMO_WSL2_GPU_PIN_DEFAULT_GIB)
        else:
            # WSL2 with host embeds needs 46.13 GiB pinned: only safe-capped when WSL2 45% share covers it (>= ~103 GiB guest RAM).
            if ram_known:
                assert ram_total_gib is not None and ram_avail_gib is not None
                wsl_host_cap = min(ram_total_gib * 0.45, ram_avail_gib - NEMO_OS_HEADROOM_GIB)
                if wsl_host_cap < required_pin_gib:
                    full_pin_ok = False
                    pin_budget_gb = None
                    blocking.append(
                        f"WSL2 host-embed pinning requires ~{required_pin_gib:.2f} GiB (44.63 GiB banks + 1.50 GiB host embeds), "
                        f"exceeding the safe WSL2 pin ceiling ({wsl_host_cap:.1f} GiB on {ram_total_gib:.1f} GiB guest RAM). "
                        "Locked layers disable prefill overlap and trigger _refuse_hooks_bypass for Track 1 learned eviction; "
                        "use Native Windows, plain Linux, or the Plain LRU --moe-cpu-layers auto fallback below."
                    )
                else:
                    pin_budget_gb = float(NEMO_WIN_PIN_DEFAULT_GIB)
            else:
                # Static serve-config on WSL2 <30 GiB (no live RAM probe): cannot guarantee full-pin host embeds on 64 GB WSL2.
                full_pin_ok = False
                pin_budget_gb = None
                blocking.append(
                    f"WSL2 {tier_gb} GB tier with --embed-weights host requires ~{required_pin_gib:.2f} GiB pinned RAM, "
                    "which exceeds WDDM's ~44.56 GiB pin cap on 64 GB WSL2 hosts and triggers _refuse_hooks_bypass when layers lock. "
                    "Use Native Windows, plain Linux, or the Plain LRU --moe-cpu-layers auto fallback."
                )

    if not ram_ok:
        full_pin_ok = False

    # 4. Validated environment knobs (shared vs Track-1 Arm B only)
    mtp_cpu = _parse_mtp_cpu(src_env.get("FREETOKEN_MTP_EXPERTS_CPU"), default_mtp_cpu)
    grouped_prefill = _parse_bool_flag(
        "FREETOKEN_CRELU2_GROUPED_PREFILL",
        src_env.get("FREETOKEN_CRELU2_GROUPED_PREFILL"),
        "1" if is_gen5_32g else "0",
    )
    prefill_tile = _parse_int_flag(
        "FREETOKEN_ML5_PREFILL_TILE",
        src_env.get("FREETOKEN_ML5_PREFILL_TILE"),
        0,
        min_val=0,
        multiple_of=64,
    )
    default_premixer_flag = "1" if (turbo_bundle_default or is_gen5_32g) else "0"
    default_sparse_wdown_flag = "1" if turbo_bundle_default else "0"
    mtp_row_select = _parse_bool_flag(
        "FREETOKEN_MTP_ROW_SELECT", src_env.get("FREETOKEN_MTP_ROW_SELECT"), default_premixer_flag
    )
    premixer_overlap = _parse_bool_flag(
        "FREETOKEN_ML5_PREMIXER_OVERLAP", src_env.get("FREETOKEN_ML5_PREMIXER_OVERLAP"), default_premixer_flag
    )
    sparse_wdown = _parse_bool_flag(
        "FREETOKEN_CPU_MOE_SPARSE_WDOWN", src_env.get("FREETOKEN_CPU_MOE_SPARSE_WDOWN"), default_sparse_wdown_flag
    )
    # Pre-mixer overlap already hides resident GPU compute behind async CPU + PCIe fetch;
    # keep OVERLAP_RESIDENT=0 when PREMIXER_OVERLAP=1 (auto-restoring 1 when PREMIXER_OVERLAP=0).
    overlap_resident = _parse_bool_flag(
        "FREETOKEN_OVERLAP_RESIDENT",
        src_env.get("FREETOKEN_OVERLAP_RESIDENT"),
        "0" if premixer_overlap == "1" else "1",
    )

    # Track 1 Arm-B-only validated overrides (OFF_TRACK1_ENV always zeros these on Arm A)
    auto_split = _parse_bool_flag("FREETOKEN_SPEC_AUTO_SPLIT", src_env.get("FREETOKEN_SPEC_AUTO_SPLIT"), "0")
    admit_margin = _parse_float_range(
        "FREETOKEN_SPEC_ADMIT_MARGIN",
        src_env.get("FREETOKEN_SPEC_ADMIT_MARGIN"),
        0.0,
        min_val=-0.5,
        max_val=0.5,
    )
    fetch_scratch = _parse_int_flag(
        "FREETOKEN_SPEC_FETCH_SCRATCH",
        src_env.get("FREETOKEN_SPEC_FETCH_SCRATCH"),
        10 if is_gen5_32g else 4,
        min_val=0,
        max_val=64,
    )
    scratch_min_rows = _parse_int_flag(
        "FREETOKEN_SPEC_SCRATCH_MIN_ROWS",
        src_env.get("FREETOKEN_SPEC_SCRATCH_MIN_ROWS"),
        1 if is_gen5_32g else 2,
        min_val=1,
        max_val=16,
    )
    scan_all_misses = _parse_bool_flag(
        "FREETOKEN_SPEC_SCAN_ALL_MISSES",
        src_env.get("FREETOKEN_SPEC_SCAN_ALL_MISSES"),
        "1" if is_gen5_32g else "0",
    )
    reserve_host_cores = _parse_int_flag(
        "FREETOKEN_CPU_MOE_RESERVE_HOST_CORES",
        src_env.get("FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"),
        0,
        min_val=0,
        max_val=8,
    )

    if is_gen5_32g:
        src_desc = (
            f"queried PCIe Gen{pcie_gen}"
            if pcie_gen_source == "queried"
            else "inferred from sm_120 (PCIe link generation unavailable; pass --pcie-gen 4 to opt out)"
        )
        tmap_lbl = speculative_token_map or "none"
        notes.append(
            f"32 GB+ PCIe Gen5 preset defaults active ({src_desc}; validated on RTX 5090 WSL2, "
            f"SPARSE_WDOWN kept 0 by default on 32 GB pending 64 B kernel trial). "
            f"Resolved settings: max_fetch={max_fetch}, FETCH_SCRATCH={fetch_scratch}, "
            f"SCRATCH_MIN_ROWS={scratch_min_rows}, SCAN_ALL_MISSES={scan_all_misses}, "
            f"PREMIXER_OVERLAP={premixer_overlap}, MTP_ROW_SELECT={mtp_row_select}, "
            f"GROUPED_PREFILL={grouped_prefill}, SPARSE_WDOWN={sparse_wdown}, "
            f"token_map={tmap_lbl}."
        )

    # Native Windows BANK_CUDA_ALLOC default=1 with explicit "0" opt-out; opt-in on WSL2/Linux
    raw_bank_alloc = src_env.get("FREETOKEN_BANK_CUDA_ALLOC")
    bank_alloc_val: str | None = None
    if raw_bank_alloc is not None and raw_bank_alloc.strip() != "":
        parsed_ba = _parse_bool_flag("FREETOKEN_BANK_CUDA_ALLOC", raw_bank_alloc, "0")
        if parsed_ba == "1":
            bank_alloc_val = "1"
        # Explicit "0" omits it on Windows Native too (preserving opt-out).
    elif platform_name == "Windows Native":
        bank_alloc_val = "1"

    common_env: dict[str, str] = {
        "FREETOKEN_SPARSE_PREFILL": "1",
        "FREETOKEN_SPEC_STAGE": "0",
        "FREETOKEN_MTP_OFFLOAD_SLOTS": "0",
        "FREETOKEN_MTP_EXPERTS_CPU": mtp_cpu,
        "FREETOKEN_HYBRID_FETCH": "recency",
        # Keep learned_evict override caps neutral so explicit CLI --moe-hybrid-max-fetch governs fixed-cap runs.
        "FREETOKEN_SPEC_MAX_FETCH": "0",
        "FREETOKEN_SPEC_FETCH_FRAC": "0",
        "FREETOKEN_CPU_MOE_RESERVE_HOST_CORES": str(reserve_host_cores),
        # Explicit prefill/MTP/decode knobs (default 0; validated env passthrough applies equally to both arms in A/B).
        "FREETOKEN_CRELU2_GROUPED_PREFILL": grouped_prefill,
        "FREETOKEN_ML5_PREFILL_TILE": str(prefill_tile),
        "FREETOKEN_MTP_ROW_SELECT": mtp_row_select,
        "FREETOKEN_ML5_PREMIXER_OVERLAP": premixer_overlap,
        "FREETOKEN_CPU_MOE_SPARSE_WDOWN": sparse_wdown,
    }
    if pin_budget_gb is not None:
        pin_str = _format_pin_budget(pin_budget_gb)
        if pin_str is not None:
            common_env["FREETOKEN_PIN_BUDGET_GB"] = pin_str
    if bank_alloc_val == "1":
        common_env["FREETOKEN_BANK_CUDA_ALLOC"] = "1"

    track1_env: dict[str, str] = {
        "FREETOKEN_SPEC_PREFETCH": "0",
        "FREETOKEN_SPEC_STAGE": "0",
        "FREETOKEN_SPEC_EVICT": "1",
        "FREETOKEN_SPEC_EVICT_GLOBAL": "1",
        "FREETOKEN_SPEC_EMA_ONLY": "0",
        "FREETOKEN_SPEC_PREDICT_GRAPH": "1",
        "FREETOKEN_SPEC_AFTER_GRAPH": "1",
        "FREETOKEN_SPEC_TOKEN_GPU_TOPK": "2048",
        "FREETOKEN_SPEC_CONF_STOP": "0.0",
        "FREETOKEN_SPEC_CONF_MIN_ROWS": "1",
        "FREETOKEN_SPEC_HYBRID_3WAY": "1",
        "FREETOKEN_SPEC_ADMIT_GATE": "1",
        "FREETOKEN_SPEC_ADMIT_MARGIN": admit_margin,
        "FREETOKEN_SPEC_VICTIM_QUEUE": "1",
        "FREETOKEN_OVERLAP_RESIDENT": overlap_resident,
        "FREETOKEN_SPEC_ROW_WEIGHT": "1.0",
        "FREETOKEN_SPEC_FETCH_SCRATCH": str(fetch_scratch),
        "FREETOKEN_SPEC_SCRATCH_MIN_ROWS": str(scratch_min_rows),
        "FREETOKEN_SPEC_SCAN_ALL_MISSES": scan_all_misses,
        "FREETOKEN_HYBRID_FETCH": "recency",
        "FREETOKEN_SPEC_AUTO_SPLIT": auto_split,
        "FREETOKEN_SPEC_MAX_FETCH": "0",
        "FREETOKEN_SPEC_FETCH_FRAC": "0",
        "FREETOKEN_MTP_OFFLOAD_SLOTS": "0",
        "FREETOKEN_CPU_MOE_RESERVE_HOST_CORES": str(reserve_host_cores),
    }

    # 5. Plain-LRU fallback command ONLY when host RAM can hold the 44.63 GiB banks and pinning is the blocker.
    # Intentionally uses full 262K draft vocab (no --speculative-token-map) and 1,216 slots on 16 GB
    # (unless explicit --slots was supplied) with all Track 1 hooks cleared for a conservative baseline.
    fallback_env: dict[str, str] | None = None
    fallback_argv: list[str] | None = None
    fallback_cmd: str | None = None
    if (not full_pin_ok) and host_ram_viable:
        if cli_slots is not None and cli_slots > 0:
            fb_cache_flags = ["--moe-cache-size", str(int(cli_slots))]
        elif is_16g:
            fb_cache_flags = ["--moe-cache-size", "1216"]
        else:
            fb_cache_flags = ["--moe-cache-auto"]
        port_flags = ["--host", "127.0.0.1", "--port", str(port)] if port is not None else []
        fallback_argv = [
            "python", "-m", "freetoken.cli", "serve",
            "--model", model_ref,
            *port_flags,
            "--text-model-only", "--cache-type", "radix",
            "--memory-ratio", f"{memory_ratio:.2f}",
            "--num-pages", str(num_pages),
            "--max-seq-len-override", str(max_seq_len),
            "--max-prefill-length", str(max_prefill_length),
            "--embed-weights", embed_weights,
            "--expert-load", "bounded", "--pretouch-host-banks",
            "--moe-strategy", "hybrid", "--moe-hybrid-max-fetch", str(max_fetch),
            "--moe-cpu-layers", "auto",
            "--moe-cache-scope", "unified",
            *fb_cache_flags,
            "--max-running-requests", "1", "--cuda-graph-max-bs", "1",
            "--speculative-algorithm", "mtp", "--speculative-num-steps", "3",
            "--tool-call-parser", "mistral_large5", "--reasoning-parser", "mistral",
        ]
        # Explicitly clear EVERY trigger checked by engine.py:_build_decode_hooks (lines 2016-2043).
        fallback_env = {
            "FREETOKEN_PROFILE": "default",
            "FREETOKEN_SPEC_PREDICTOR": "",
            "FREETOKEN_SPEC_RECORD_DIR": "",
            "FREETOKEN_SPEC_EMA_ONLY": "0",
            "FREETOKEN_SPEC_LOG_STATS": "0",
            "FREETOKEN_SPEC_EVICT": "0",
            "FREETOKEN_SPEC_HYBRID_3WAY": "0",
            "FREETOKEN_MTP_EXPERTS_CPU": mtp_cpu,
            "FREETOKEN_SPARSE_PREFILL": "1",
            "FREETOKEN_CPU_MOE_RESERVE_HOST_CORES": str(reserve_host_cores),
        }
        if explicit_pin is not None:
            ep_str = _format_pin_budget(explicit_pin)
            if ep_str is not None:
                fallback_env["FREETOKEN_PIN_BUDGET_GB"] = ep_str
        fallback_cmd = format_env_command(platform_name, fallback_env, fallback_argv)

    return NemoChonkLaunchPlan(
        platform_name=platform_name,
        is_wddm=is_wddm,
        vram_gib=vram_gib,
        tier_gb=tier_gb,
        is_16g=is_16g,
        is_gen5_32g=is_gen5_32g,
        pcie_gen_source=pcie_gen_source,
        memory_ratio=memory_ratio,
        embed_weights=embed_weights,
        required_pin_gib=required_pin_gib,
        required_ram_avail_gib=required_ram_avail_gib,
        pin_budget_gb=pin_budget_gb,
        full_pin_ok=full_pin_ok,
        ram_ok=ram_ok,
        host_ram_viable=host_ram_viable,
        ram_checked=ram_known,
        num_pages=num_pages,
        max_seq_len=max_seq_len,
        max_prefill_length=max_prefill_length,
        max_fetch=max_fetch,
        moe_cache_auto=moe_cache_auto,
        moe_cache_size=moe_cache_size,
        speculative_token_map=speculative_token_map,
        common_env=common_env,
        track1_env=track1_env,
        notes=notes,
        blocking=blocking,
        fallback_lru_env=fallback_env,
        fallback_lru_argv=fallback_argv,
        fallback_lru_command=fallback_cmd,
    )
