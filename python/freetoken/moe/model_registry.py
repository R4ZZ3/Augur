"""Per-model Augur policy, VRAM tier, and trace-collection manifest.

Centralizes which learned policies (eviction, prefetch, admission gating,
SpecDec++ pruning) and which trace-collection pipelines are supported for each
MoE model family, so both users and coding agents can inspect allowed options
without guessing flags.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import hashlib
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROFILE_ENV_VAR = "FREETOKEN_PROFILE"
SUPPORTED_PROFILES: tuple[str, ...] = ("default", "gnomon")


def resolve_profile(
    profile: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve the effective workload profile (``'default'`` or ``'gnomon'``).

    Precedence: explicit ``profile`` argument -> ``FREETOKEN_PROFILE`` env var -> ``'default'``.
    """
    raw = (profile or "").strip().lower()
    if not raw:
        source = os.environ if env is None else env
        raw = (source.get(PROFILE_ENV_VAR) or "").strip().lower()
    if not raw:
        return "default"
    if raw not in SUPPORTED_PROFILES:
        valid = ", ".join(SUPPORTED_PROFILES)
        raise ValueError(f"Unknown profile {raw!r}. Supported profiles: {valid}")
    return raw


@dataclass(frozen=True)
class TraceSpec:
    name: str
    status: str  # "ready" | "planned"
    env_flag: str
    disk_cost: str
    trains: str
    notes: str


@dataclass(frozen=True)
class VramTierSpec:
    vram_gb: int
    context_tokens: int
    num_pages: int
    memory_ratio: float
    extra_cli_flags: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    arch: str
    weight_gb: float
    drafter: str
    tool_call_parser: str
    default_env: dict[str, str]
    default_cli_flags: tuple[str, ...]
    policy_summary: dict[str, str]
    vram_tiers: dict[int, VramTierSpec]
    traces: tuple[TraceSpec, ...]
    predictor_hf_repo: str = ""
    default_predictor_file: str = ""
    default_accept_head_file: str = ""
    default_spec_token_map_file: str = ""
    default_spec_token_map_sha256: str = ""
    profile_predictors: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    def predictor_file_for_profile(
        self,
        profile: str | None = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> str:
        """Return the predictor filename for ``profile``, falling back cleanly to ``default_predictor_file``."""
        resolved = resolve_profile(profile, env=env)
        if resolved == "default":
            return self.default_predictor_file
        specialized = (self.profile_predictors.get(resolved) or "").strip()
        if specialized:
            return specialized
        logger.info(
            "model_registry: model %r has no predictor override for profile %r; "
            "falling back to default predictor %r",
            self.key,
            resolved,
            self.default_predictor_file,
        )
        return self.default_predictor_file

    def allowed_trace_names(self, include_planned: bool = False) -> list[str]:
        return [t.name for t in self.traces if include_planned or t.status == "ready"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_SPECS: dict[str, ModelSpec] = {
    "inkling2": ModelSpec(
        key="inkling2",
        hf_id="thinkingmachines/Inkling-2-Mini",
        arch="inkling2_loop (26.4B / 3.4B active, 24 physical -> 48 looped visits, 3,072 experts)",
        weight_gb=20.2,
        drafter="dspark (bundled 606 MiB; optional dflash2 944 MiB)",
        tool_call_parser="inkling2",
        default_env={
            "FREETOKEN_DSPARK_CUDAGRAPH": "1",
            "FREETOKEN_SPEC_PREFETCH": "0",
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
        },
        default_cli_flags=(
            "--text-model-only",
            "--cache-type", "radix",
            "--kv-cache-dtype", "fp8_per_token_head",
            "--expert-load", "bounded",
            "--pretouch-host-banks",
            "--moe-strategy", "hybrid",
            "--moe-hybrid-max-fetch", "2",
            "--moe-cache-scope", "unified",
            "--moe-cache-auto",
            "--embed-weights", "host",
            "--speculative-algorithm", "dspark",
            "--speculative-num-steps", "7",
            "--max-running-requests", "1",
            "--cuda-graph-max-bs", "1",
            "--tool-call-parser", "inkling2",
        ),
        policy_summary={
            "eviction": "on (learned global eviction + O(1) pre-ranked victim queue)",
            "admission_gate": "on (cold misses stay on CPU hybrid lane, 0 PCIe stall)",
            "specdec_pruning": "on (310 KB conditional acceptance head, tau=0.25, 100% lossless)",
            "prefetch": "off (measured -3.5% under hybrid due to PCIe bus contention on tiny NVFP4 experts)",
            "attention_lora": "optional (FREETOKEN_ATTENTION_LORA=<dir> zero-overhead bf16 merge at load)",
        },
        vram_tiers={
            8: VramTierSpec(8, 16384, 16384, 0.84, note="Requires >=32 GB host RAM; highest relative gain from learned eviction + SpecDec++."),
            12: VramTierSpec(12, 24448, 24284, 0.86, note="Validated at 1,100-slot 64k controlled tier (+15.0% OpenCode / +21.9% Pi LoRA vs LRU)."),
            16: VramTierSpec(16, 65536, 65536, 0.88, note="Full 16 GB sweet spot (1,606 slots at 64k, 1,820 slots at 24k; 1.47x-2.02x vs Strata SQ-20)."),
            24: VramTierSpec(24, 65536, 65536, 0.88, note="Mostly fits in 24 GB VRAM already; MoE offloading delta is small here (benchmark qwen36 instead)."),
        },
        traces=(
            TraceSpec(
                name="routing",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="~2-4 KB / verify step",
                trains="Cache eviction & admission predictor (~12 MB, ~30s fine-tune on 1 GPU)",
                notes="Passive, disk-capped, zero impact on output tokens.",
            ),
            TraceSpec(
                name="accept",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="Included in routing trace shard",
                trains="310 KB lossless SpecDec++ conditional acceptance head (~10s train)",
                notes="Prunes rejected draft tail rows before MoE verification (saves ~40% of wasted misses).",
            ),
            TraceSpec(
                name="draft_vocab",
                status="planned",
                env_flag="FREETOKEN_DSPARK_VOCAB_HIST=<path>",
                disk_cost="<1 MB total histogram",
                trains="Per-user top-V vocab_map for DSpark LM-head pruning (zero training)",
                notes="Useful on large 5M+ token corpora or 24 GB resident cards; small impact (~3-4% ceiling) on 16 GB offloaded.",
            ),
            TraceSpec(
                name="dspark_adapt",
                status="planned",
                env_flag="FREETOKEN_DSPARK_RECORD_DIR=<dir>",
                disk_cost="~18 KB / verify step (4 tap hidden vectors + next-7 target tokens)",
                trains="Lightweight DSpark LoRA / Markov-gate adaptation (~2-5 min on 1 GPU)",
                notes="Highest payoff when using a LoRA-adapted target (e.g. pi-adapted) or heavy single-language/repo specialization.",
            ),
        ),
        notes="100% lossless output. Bundled DSpark (606 MiB) beats DFlash2 (944 MiB) on 16 GB due to ~120 extra MoE cache slots.",
        predictor_hf_repo="RASMUS/inkling-2-mini-spec-predictor",
        default_predictor_file="predictor_dspark_k7_token_v17_inkling_base.pt",
        default_accept_head_file="accept_head_v17_inkling.pt",
    ),
    "qwen36": ModelSpec(
        key="qwen36",
        hf_id="Qwen/Qwen3.6-35B-A3B-FP8",
        arch="qwen3_5_moe (35B / 3B active, GDN + QSA hybrid, FP8)",
        weight_gb=35.0,
        drafter="dflash2 (k=7)",
        tool_call_parser="qwen3_coder",
        default_env={
            "FREETOKEN_SPEC_PREFETCH": "1",
            "FREETOKEN_SPEC_PREFETCH_THRESHOLD": "0.65",
            "FREETOKEN_SPEC_EVICT_GLOBAL": "1",
            "FREETOKEN_SPEC_CONF_STOP": "0.55",
            "FREETOKEN_SPEC_TOKEN_GPU_TOPK": "2048",
            "FREETOKEN_SPEC_HYBRID_3WAY": "1",
            "FREETOKEN_SPEC_HYBRID_CPU_CAP": "2",
            "FREETOKEN_SPEC_HYBRID_CPU_THRESH": "0.30",
        },
        default_cli_flags=(
            "--cache-type", "radix",
            "--memory-ratio", "0.88",
            "--moe-cache-scope", "unified",
            "--moe-cache-auto",
            "--speculative-algorithm", "dflash2",
            "--speculative-num-steps", "7",
            "--max-running-requests", "1",
            "--cuda-graph-max-bs", "1",
        ),
        policy_summary={
            "eviction": "on (learned v13 global eviction)",
            "prefetch": "on (paced prefetch at threshold=0.65; wins on large FP8 experts)",
            "hybrid_3way": "on for short/general (cap=2, t=0.30); optional for long agent loops",
            "conf_stop": "0.55",
        },
        vram_tiers={
            16: VramTierSpec(16, 24448, 24284, 0.88, note="91.1 tok/s unseen Tier 1, 73.3-74.4 tok/s OpenCode/Pi (+28% dec / +49% E2E vs Strata 4-bit)."),
            24: VramTierSpec(24, 65536, 65536, 0.88, note="Recommended benchmark model for 24 GB cards (RTX 3090 / 4090) since 35 GB FP8 still offloads."),
            32: VramTierSpec(32, 131072, 131072, 0.88, note="Long-context (64k-128k) offloading on 32 GB+ cards."),
        },
        traces=(
            TraceSpec(
                name="routing",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="~3-6 KB / verify step",
                trains="v13 eviction & paced prefetch route predictor (~1-2 min fine-tune)",
                notes="Use tools/predictor_cli.py sync-traces -> tune -> bench --promote.",
            ),
            TraceSpec(
                name="accept",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="Included in routing trace shard",
                trains="Confidence-stop calibration for DFlash 2 verify blocks",
                notes="Logged automatically alongside routing shards.",
            ),
            TraceSpec(
                name="draft_vocab",
                status="planned",
                env_flag="FREETOKEN_DFLASH_VOCAB_HIST=<path>",
                disk_cost="<1 MB total histogram",
                trains="Per-user top-V vocab_map for DFlash 2 LM-head pruning",
                notes="Zero training; lossless target verification.",
            ),
        ),
        notes="Pretrained v13 checkpoints available at hf.co/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor.",
        predictor_hf_repo="RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor",
        default_predictor_file="predictor_dflash2_k7_token_v13_sep.pt",
        default_accept_head_file="",
    ),
    "qwen4": ModelSpec(
        key="qwen4",
        hf_id="RadixArk/Qwen4-35B-A3B-NVFP4",
        arch="qwen4_exp (35B / 3B active, 40 MoE layers x 256 experts = 10,240 experts, top_k=8, 4-stream HC, QSA sparse page_size=64, FP8 PLE)",
        weight_gb=43.7,
        drafter="dflash (RadixArk/Qwen4-35B-A3B-Dflash2, k=7, 5 causal GQA layers, 0.75 GiB; optional built-in MTP 1.72 GiB)",
        tool_call_parser="qwen3_coder",
        default_env={
            "FREETOKEN_PIN_BUDGET_GB": "44",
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
        },
        default_cli_flags=(
            "--text-model-only",
            "--cache-type", "radix",
            "--kv-cache-dtype", "nvfp4",
            "--qsa-indexer-dtype", "fp8",
            "--ple-backend", "pinned",
            "--embed-weights", "host",
            "--expert-load", "bounded",
            "--pretouch-host-banks",
            "--moe-strategy", "hybrid",
            "--moe-hybrid-max-fetch", "2",
            "--moe-cache-scope", "unified",
            "--moe-cache-auto",
            "--speculative-algorithm", "dflash",
            "--speculative-num-steps", "7",
            "--max-running-requests", "1",
            "--cuda-graph-max-bs", "1",
            "--tool-call-parser", "qwen3_coder",
        ),
        policy_summary={
            "eviction": "on (v3_h8_w512 learned global eviction trained on 8,993 traces / 729.6k verify steps, future_steps=8, width=512 + O(1) victim queue; beat v3_h8_w1024 by +4.65% live across 278 paired reqs)",
            "admission_gate": "on (admit_margin=0.0; cold misses execute on CPU hybrid lane with zero PCIe stall)",
            "track1_lossless": "on (NVFP4 3-way resident/PCIe/CPU overlap + row-aware bus_by_rows + 4-slot non-evicting fetch_scratch + adaptive 30% fetch cap + 32K+1K pruned FP8 DFlash2 draft head + int8 selector codebooks + MLP-only FP8 drafter; +28.0% vs LRU / +12.5% vs v3 baseline across 278 idle reqs, +10.8% at identical 3,800 slots, 100% lossless)",
            "specdec_pruning": "off by default with v3/v2_h8 (pure learned eviction + admit beats SpecDec++ across all suites with 0 AL loss)",
            "prefetch": "off (even admission-gated prefetch at 88.9% precision regressed -10.1% under hybrid f=2 by converting free CPU-lane misses into +30% H2D traffic)",
        },
        vram_tiers={
            16: VramTierSpec(
                16, 24576, 384, 0.86,
                extra_cli_flags=("--max-seq-len-override", "24576"),
                note="Requires >=48-64 GB host RAM for pinned FP8 PLE (19.1 GiB) + experts. Track 1 frees ~200+ MiB net VRAM on DFlash2 for ~3,916 / 10,240 auto slots on RTX 4080 16 GB at memory_ratio=0.86 (1.84 GiB free WDDM headroom, zero spikes; 0.88 yields ~4,093 slots on headless Linux). Validated at 96.4 med / 96.5 tot tok/s across 278 idle multi-domain reqs (+28.0% vs LRU, +12.5% vs v3 baseline, 100% lossless).",
            ),
            24: VramTierSpec(
                24, 65536, 1024, 0.88,
                extra_cli_flags=("--max-seq-len-override", "65536"),
                note="~7,200+ / 10,240 slots on 24 GB cards (RTX 3090 / 4090) with 64k NVFP4 QSA KV.",
            ),
            32: VramTierSpec(
                32, 131072, 2048, 0.88,
                extra_cli_flags=("--max-seq-len-override", "131072"),
                note="Near-full expert residency on 32 GB+ cards with 128k context.",
            ),
        },
        traces=(
            TraceSpec(
                name="routing",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="~2.5-3.5 MB / request (lean trace: ids, anchor, input_ids, out, accepted, hidden, q)",
                trains="sep_v10 global eviction & admission predictor (~30 min train on 3k traces on 1 GPU)",
                notes="Requires DFlash2 causal GQA + HC-mixed block_input tap (commits a814a1d, 0a90eba).",
            ),
            TraceSpec(
                name="accept",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="Included in routing trace shard",
                trains="550 KB lossless SpecDec++ conditional acceptance head (~30s train on 1 GPU)",
                notes="Use tau=0.30 with min_rows=2 (min_rows=1 hurts speculative amortization).",
            ),
        ),
        notes="qsa_sparse uses page_size=64 (384 pages = 24,576 tokens = 0.14 GiB NVFP4 KV). Optional DFlash2 (0.75 GiB) excels on Math; bundled 1207 MTP (qwen4-mtp) is the faster single-repo default on general/coding workloads.",
        predictor_hf_repo="RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor",
        default_predictor_file="predictor_dflash2_k7_qwen4_v3_h8_w512_base.pt",
        default_accept_head_file="",
    ),
    "qwen4-mtp": ModelSpec(
        key="qwen4-mtp",
        hf_id="RadixArk/Qwen4-35B-A3B-NVFP4",
        arch="qwen4_exp (35B / 3B active, 40 MoE layers x 256 experts = 10,240 experts, top_k=8, NVFP4, bundled 1207 MTP)",
        weight_gb=43.7,
        drafter="mtp (bundled 1207 MTP head quantized on the fly to FP8 via FREETOKEN_MTP_FP8=1, k=4)",
        tool_call_parser="qwen3_coder",
        default_env={
            "FREETOKEN_MTP_FP8": "1",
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
        },
        default_cli_flags=(
            "--text-model-only",
            "--cache-type", "radix",
            "--kv-cache-dtype", "nvfp4",
            "--qsa-indexer-dtype", "fp8",
            "--ple-backend", "auto",
            "--embed-weights", "host",
            "--expert-load", "bounded",
            "--pretouch-host-banks",
            "--moe-strategy", "hybrid",
            "--moe-hybrid-max-fetch", "2",
            "--moe-demand-copy-stripes", "16",
            "--moe-cache-scope", "unified",
            "--moe-cache-auto",
            "--speculative-algorithm", "mtp",
            "--speculative-num-steps", "4",
            "--max-running-requests", "1",
            "--cuda-graph-max-bs", "1",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "qwen3",
        ),
        policy_summary={
            "eviction": "on (native 1207 MTP nvfp4_v9_C_ft_pair_g085_w512 global eviction + O(1) victim queue)",
            "admission_gate": "on (admit_margin=0.0; cold misses stay on CPU hybrid lane)",
            "prefetch": "off",
        },
        vram_tiers={
            12: VramTierSpec(
                12, 24576, 384, 0.84,
                note="12 GB tier; --ple-backend auto selects disk + Hot-PLE cache on 32 GB RAM PCs.",
            ),
            16: VramTierSpec(
                16, 24576, 384, 0.86,
                note="Native Windows RTX 4080 16 GB (3,800 slots): 113.7 med / 114.5 tot tok/s Fast40 (+22.9%, 40/40 vs LRU) with v1_scratch; promoted nvfp4_v9_C default hits 107.22 tok/s Coding-102 (+4.00% [+1.62, +6.46]) and 97.11 tok/s General-200 (+3.19% [+2.12, +4.39]) in compliant Full-302 ABBA.",
            ),
            24: VramTierSpec(
                24, 65536, 1024, 0.88,
                note="24 GB cards (RTX 3090 / 4090) with 64k NVFP4 QSA KV.",
            ),
        },
        traces=(
            TraceSpec(
                name="routing",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="~2.5-3.5 MB / request",
                trains="Native 1207 MTP w=512 global eviction & admission predictor",
                notes="Single-repo default winner for Qwen4-35B-A3B-NVFP4.",
            ),
        ),
        notes="Single-repo Qwen4-NVFP4 default winner (bundled 1207 MTP k=4, hybrid-aligned nvfp4_v9_C_ft_pair_g085_w512 default; zero external draft download).",
        predictor_hf_repo="RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor",
        default_predictor_file="predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt",
        default_accept_head_file="",
        profile_predictors={
            "gnomon": "predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt",
        },
    ),
    "qwen4-fp8": ModelSpec(
        key="qwen4-fp8",
        hf_id="Qwen/Qwen4-35B-A3B-FP8",
        arch="qwen4_exp (35B / 3B active, 40 MoE layers x 256 experts = 10,240 experts, top_k=8, official block-128 FP8, bundled 1207 MTP)",
        weight_gb=56.0,
        drafter="mtp (bundled 870 MiB FP8 1207 MTP head, k=3)",
        tool_call_parser="qwen3_coder",
        default_env={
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
        },
        default_cli_flags=(
            "--text-model-only",
            "--cache-type", "radix",
            "--kv-cache-dtype", "nvfp4",
            "--qsa-indexer-dtype", "fp8",
            "--ple-backend", "auto",
            "--embed-weights", "host",
            "--expert-load", "bounded",
            "--pretouch-host-banks",
            "--moe-strategy", "hybrid",
            "--moe-hybrid-max-fetch", "2",
            "--moe-demand-copy-stripes", "16",
            "--moe-cache-scope", "unified",
            "--moe-cache-auto",
            "--speculative-algorithm", "mtp",
            "--speculative-num-steps", "3",
            "--max-running-requests", "1",
            "--cuda-graph-max-bs", "1",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "qwen3",
        ),
        policy_summary={
            "eviction": "on (v3_mtp_scratch_h8_w512 native 1207 MTP predictor + O(1) victim queue)",
            "admission_gate": "on (admit_margin=0.0; cold misses stay on CPU hybrid lane)",
            "prefetch": "off",
        },
        vram_tiers={
            16: VramTierSpec(
                16, 24576, 384, 0.86,
                note="Native Windows RTX 4080 16 GB (2,150 slots, disk PLE, 31.9 GiB RAM): 63.3 med / 61.6 tot tok/s 278-req ABBA (+33.7% vs LRU B1).",
            ),
            24: VramTierSpec(
                24, 65536, 1024, 0.88,
                note="24 GB sm_89+ cards (RTX 4090) with 64k NVFP4 QSA KV.",
            ),
            32: VramTierSpec(
                32, 65536, 1024, 0.88,
                note="Recommended offloaded model for 32 GB GPUs (RTX 5090); 56.0 GiB FP8 overflows 32 GB VRAM.",
            ),
        },
        traces=(
            TraceSpec(
                name="routing",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="~2.5-3.5 MB / request",
                trains="Native FP8 1207 MTP w=512 global eviction & admission predictor",
                notes="Official Qwen4-35B-A3B-FP8 default winner (k=3 bundled FP8 MTP).",
            ),
        ),
        notes="Official 8-bit Qwen4-35B-A3B-FP8 default winner (bundled 870 MiB FP8 1207 MTP k=3).",
        predictor_hf_repo="RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor",
        default_predictor_file="predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt",
        default_accept_head_file="",
        profile_predictors={
            "gnomon": "predictor_mtp1207_fp8_k3_fp8_gnomon_v15_C_h8_d97_w512.pt",
        },
    ),
    "qwen4-swift-fp8": ModelSpec(
        key="qwen4-swift-fp8",
        hf_id="ukisai/Swift-Qwen4-35B-A3B-FP8",
        arch="qwen4_exp (35B / 3B active, 40 MoE layers x 256 experts = 10,240 experts, top_k=8, FP8, reasoning-compressed fine-tune)",
        weight_gb=56.0,
        drafter="mtp (bundled FP8 1207 MTP head, k=3)",
        tool_call_parser="qwen3_coder",
        default_env={
            "FREETOKEN_PIN_BUDGET_GB": "35",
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
        },
        default_cli_flags=(
            "--text-model-only",
            "--cache-type", "radix",
            "--kv-cache-dtype", "nvfp4",
            "--qsa-indexer-dtype", "fp8",
            "--ple-backend", "auto",
            "--embed-weights", "host",
            "--expert-load", "bounded",
            "--pretouch-host-banks",
            "--moe-strategy", "hybrid",
            "--moe-hybrid-max-fetch", "2",
            "--moe-cache-scope", "unified",
            "--moe-cache-auto",
            "--speculative-algorithm", "mtp",
            "--speculative-num-steps", "3",
            "--max-running-requests", "1",
            "--cuda-graph-max-bs", "1",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "qwen3",
        ),
        policy_summary={
            "eviction": "on (native Swift lean w=512 strictfut+mult predictor trained on 5,440 Swift FP8 traces across 6 buckets)",
            "admission_gate": "on (admit_margin=0.0; cold misses stay on CPU hybrid lane)",
            "prefetch": "off",
        },
        vram_tiers={
            16: VramTierSpec(
                16, 24576, 384, 0.86,
                extra_cli_flags=("--max-seq-len-override", "24576"),
                note="Exploratory 12-prompt RTX 4080 16 GB trial (2,150 slots, disk PLE): 56.82 tot / 59.92 med tok/s (+24.7% vs LRU), shorter thinking and faster wall-clock completion than stock FP8.",
            ),
            24: VramTierSpec(
                24, 65536, 1024, 0.88,
                extra_cli_flags=("--max-seq-len-override", "65536"),
                note="24 GB sm_89+ cards (RTX 4090) with 64k NVFP4 QSA KV.",
            ),
            32: VramTierSpec(
                32, 65536, 1024, 0.88,
                extra_cli_flags=("--max-seq-len-override", "65536"),
                note="56.0 GiB FP8 still offloads cleanly on 32 GB GPUs (RTX 5090).",
            ),
        },
        traces=(
            TraceSpec(
                name="routing",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="~2.5-3.5 MB / request",
                trains="Native Swift FP8 w=512 global eviction & admission predictor",
                notes="Pretrained swift_v8c_ft_v3_w512 checkpoint available on Hugging Face.",
            ),
        ),
        notes="Reasoning-compressed Qwen4-35B-A3B-FP8 variant with native lean w=512 predictor (sha256=ec116578e738fd4a).",
        predictor_hf_repo="RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor",
        default_predictor_file="predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt",
        default_accept_head_file="",
    ),
    "thinkingcap-nvfp4": ModelSpec(
        key="thinkingcap-nvfp4",
        hf_id="bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4",
        arch="qwen4_exp (35B / 3B active, 40 MoE layers x 256 experts = 10,240 experts, top_k=8, compressed-tensors NVFP4 + native NVFP4 MTP)",
        weight_gb=42.6,
        drafter="mtp (bundled compressed-tensors NVFP4 MTP head, k=4)",
        tool_call_parser="qwen3_coder",
        default_env={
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
        },
        default_cli_flags=(
            "--text-model-only",
            "--cache-type", "radix",
            "--kv-cache-dtype", "nvfp4",
            "--qsa-indexer-dtype", "fp8",
            "--ple-backend", "auto",
            "--embed-weights", "host",
            "--expert-load", "bounded",
            "--pretouch-host-banks",
            "--moe-strategy", "hybrid",
            "--moe-hybrid-max-fetch", "2",
            "--moe-cache-scope", "unified",
            "--moe-cache-auto",
            "--speculative-algorithm", "mtp",
            "--speculative-num-steps", "4",
            "--max-running-requests", "1",
            "--cuda-graph-max-bs", "1",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "qwen3",
        ),
        policy_summary={
            "eviction": "on (zero-shot stock 1207 MTP v1_scratch_w512 predictor; native ThinkingCap predictor can be trained from routing traces)",
            "admission_gate": "on (admit_margin=0.0; cold misses stay on CPU hybrid lane)",
            "prefetch": "off",
        },
        vram_tiers={
            12: VramTierSpec(
                12, 24576, 384, 0.84,
                extra_cli_flags=("--max-seq-len-override", "24576"),
                note="Compressed-tensors NVFP4 MTP head uses less VRAM than BF16/FP8 MTP, leaving more room for GPU MoE slots.",
            ),
            16: VramTierSpec(
                16, 24576, 384, 0.86,
                extra_cli_flags=("--max-seq-len-override", "24576"),
                note="Exploratory 12-prompt RTX 4080 16 GB trial (3,800 slots, disk PLE): 69.90 tot / 74.91 med tok/s (+12.8% vs LRU) with strong thinking compression and ~1.08 GiB (1,104 MiB matched v1; 1,119 MiB LRU) lower VRAM than stock NVFP4.",
            ),
            24: VramTierSpec(
                24, 65536, 1024, 0.88,
                extra_cli_flags=("--max-seq-len-override", "65536"),
                note="24 GB sm_89+ cards (RTX 4090) with 64k NVFP4 QSA KV.",
            ),
        },
        traces=(
            TraceSpec(
                name="routing",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="~2.5-3.5 MB / request",
                trains="Native ThinkingCap NVFP4 global eviction & admission predictor",
                notes="Currently uses stock v1_scratch_w512 zero-shot by default.",
            ),
        ),
        notes="Reasoning-compressed compressed-tensors NVFP4 Qwen4 variant with native NVFP4 bundled MTP head.",
        predictor_hf_repo="RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor",
        default_predictor_file="predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt",
        default_accept_head_file="",
    ),
    "nemochonk-nano-95b": ModelSpec(
        key="nemochonk-nano-95b",
        hf_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        arch="mistral_large5 (95B / 7B active, 28 MoE layers x 512 experts = 14,336 experts, top_k=10, MXFP4 routed experts, GDP linear attention + DSA sparse MQA, bundled depth=3 MTP)",
        weight_gb=58.9,
        drafter="mtp (bundled 1.59 GiB depth=3 MXFP4 MTP head, k=3)",
        tool_call_parser="mistral_large5",
        default_env={
            "FREETOKEN_SPARSE_PREFILL": "1",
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
            "FREETOKEN_SPEC_ADMIT_MARGIN": "0.0",
            "FREETOKEN_SPEC_VICTIM_QUEUE": "1",
            "FREETOKEN_OVERLAP_RESIDENT": "1",
            "FREETOKEN_SPEC_ROW_WEIGHT": "1.0",
            "FREETOKEN_SPEC_FETCH_SCRATCH": "4",
            "FREETOKEN_SPEC_SCRATCH_MIN_ROWS": "2",
            "FREETOKEN_HYBRID_FETCH": "recency",
            "FREETOKEN_SPEC_AUTO_SPLIT": "0",
            "FREETOKEN_SPEC_MAX_FETCH": "0",
            "FREETOKEN_SPEC_FETCH_FRAC": "0",
            "FREETOKEN_MTP_OFFLOAD_SLOTS": "0",
            "FREETOKEN_CPU_MOE_RESERVE_HOST_CORES": "0",
            "FREETOKEN_CRELU2_GROUPED_PREFILL": "0",
            "FREETOKEN_ML5_PREFILL_TILE": "0",
            "FREETOKEN_MTP_ROW_SELECT": "0",
            "FREETOKEN_ML5_PREMIXER_OVERLAP": "0",
            "FREETOKEN_CPU_MOE_SPARSE_WDOWN": "0",
        },
        default_cli_flags=(
            "--text-model-only",
            "--cache-type", "radix",
            "--embed-weights", "host",
            "--expert-load", "bounded",
            "--pretouch-host-banks",
            "--moe-strategy", "hybrid",
            "--moe-hybrid-max-fetch", "2",
            "--max-prefill-length", "1536",
            "--moe-cache-scope", "unified",
            "--speculative-algorithm", "mtp",
            "--speculative-num-steps", "3",
            "--max-running-requests", "1",
            "--cuda-graph-max-bs", "1",
            "--tool-call-parser", "mistral_large5",
            "--reasoning-parser", "mistral",
        ),
        policy_summary={
            "eviction": "on (v3_premix_default_w256_d96 native R=4 MTP global eviction trained on post-PR-#37 pre-mixer traces; +50.43% vs LRU and +5.70% vs v2_d96 in single-order GPU-only offload with 10/10 normalized parity, +4.88% vs v2_d96 on eval24 hybrid [+8.41% bundle vs LRU], +3.65% vs v2_d96 on guardrail40 hybrid; zero-download FREETOKEN_SPEC_EMA_ONLY=1 EMA(0.96) also available for hybrid with predictor unset)",
            "admission_gate": "on (Track 1 3-way hybrid + admit_margin=0.0; default fetch_scratch=4, scratch_min_rows=2, scan_all_misses=0; 16 GB Native Windows promotes PREMIXER_OVERLAP=1 + SPARSE_WDOWN=1 + OVERLAP_RESIDENT=0 + ROW_SELECT=1 + --speculative-token-map auto at 1,152 slots; 32 GB+ PCIe Gen5 / sm_120 promotes max_fetch=10 + fetch_scratch=10 + scratch_min_rows=1 + scan_all_misses=1 + PREMIXER_OVERLAP=1 + ROW_SELECT=1 + GROUPED_PREFILL=1 + OVERLAP_RESIDENT=0 + --speculative-token-map auto with SPARSE_WDOWN=0 pending 64 B kernel trial; 24 GB, 32 GB Gen4, and 16 GB Linux keep the turbo bundle opt-in)",
            "prefetch": "off (eviction-only sep_v10 checkpoint)",
            "hybrid_cpu_moe": "on (4-row AVX-512 mxfp4_crelu2 CPU MoE with 64-byte 128-ch route-parallel sparse W_down Pass 2; 16 GB Native Windows uses FREETOKEN_MTP_EXPERTS_CPU=1 + PREMIXER_OVERLAP=1 + SPARSE_WDOWN=1 + 1,152 slots + 144 MiB BF16 24K draft vocab head + double-buffered prefill overlap + max_fetch=2; 32 GB+ PCIe Gen5 / sm_120 uses resident GPU MTP + PREMIXER_OVERLAP=1 + ROW_SELECT=1 + GROUPED_PREFILL=1 + SPARSE_WDOWN=0 + max_fetch=10 + --moe-cache-auto; 24 GB / 32 GB Gen4 keep turbo flags opt-in)",
            "draft_vocab_map": "default on 16 GB Native Windows and 32 GB+ PCIe Gen5 / sm_120 presets (--speculative-token-map auto -> nemochonk_draft_vocab_24k_pblend70_v3.bin, 96 KiB file / 144 MiB BF16 draft LM-head copy, 24,576 of 262,144 rows; target verification stays on full 262K vocab; opt-in on 24 GB, 32 GB Gen4, 16 GB Linux, and bare ft serve; pass --speculative-token-map none to opt out)",
            "sparse_prefill": "on (FREETOKEN_SPARSE_PREFILL=1 for T<=128 with double-buffered prefill overlap for T>128; 1536-tok prefill chunking on 16 GB with prefill GDP/crelu2 peak-VRAM trimming, 4096-tok on 24/32 GB, plus FREETOKEN_CRELU2_GROUPED_PREFILL=1 default on 32 GB+ PCIe Gen5 / sm_120)",
        },
        vram_tiers={
            16: VramTierSpec(
                16, 16384, 16384, 0.86,
                extra_cli_flags=("--moe-cache-size", "1152", "--moe-hybrid-max-fetch", "2", "--max-prefill-length", "1536", "--num-pages", "16384", "--max-seq-len-override", "16384"),
                extra_env={"FREETOKEN_MTP_EXPERTS_CPU": "1"},
                note="RTX 4080 16 GB + 64 GB RAM. Native Windows preset promotes the tested turbo bundle (PREMIXER_OVERLAP=1, SPARSE_WDOWN=1, OVERLAP_RESIDENT=0, ROW_SELECT=1, --speculative-token-map auto [96 KiB file / 144 MiB BF16 draft head], 1,152 slots, FREETOKEN_MTP_EXPERTS_CPU=1, FREETOKEN_PIN_BUDGET_GB=47, FREETOKEN_BANK_CUDA_ALLOC=1); Linux keeps the turbo bundle opt-in at 1,216 slots. To reproduce the prior 16 GB Native Windows preset, pass --speculative-token-map none (auto-restores 1,216 slots) and set FREETOKEN_ML5_PREMIXER_OVERLAP=0 FREETOKEN_CPU_MOE_SPARSE_WDOWN=0 FREETOKEN_MTP_ROW_SELECT=0 FREETOKEN_OVERLAP_RESIDENT=1.",
            ),
            24: VramTierSpec(
                24, 32768, 32768, 0.88,
                extra_cli_flags=("--moe-cache-auto", "--moe-hybrid-max-fetch", "3", "--max-prefill-length", "4096", "--num-pages", "32768", "--max-seq-len-override", "32768"),
                extra_env={"FREETOKEN_MTP_EXPERTS_CPU": "0"},
                note="24 GB sm_89+ cards (RTX 4090) + 64 GB+ RAM using --moe-cache-auto, 4096-token prefill chunks, max_fetch=3, and resident GPU MTP (FREETOKEN_MTP_EXPERTS_CPU=0). Keeps PREMIXER_OVERLAP, SPARSE_WDOWN, ROW_SELECT, and --speculative-token-map auto opt-in pending direct 24 GB validation.",
            ),
            32: VramTierSpec(
                32, 65536, 65536, 0.88,
                extra_cli_flags=("--moe-cache-auto", "--moe-hybrid-max-fetch", "3", "--max-prefill-length", "4096", "--num-pages", "65536", "--max-seq-len-override", "65536"),
                extra_env={"FREETOKEN_MTP_EXPERTS_CPU": "0"},
                note="32 GB sm_89+ cards (RTX 5090) + 64 GB+ RAM; --moe-cache-auto, 4096-token prefill chunks, resident GPU MTP. On PCIe Gen5 / sm_120 hosts (or with --pcie-gen 5), defaults promote Elja's tested RTX 5090 WSL2 recipe: max_fetch=10, FETCH_SCRATCH=10, SCRATCH_MIN_ROWS=1, SCAN_ALL_MISSES=1, PREMIXER_OVERLAP=1, MTP_ROW_SELECT=1, GROUPED_PREFILL=1, OVERLAP_RESIDENT=0, --speculative-token-map auto, and SPARSE_WDOWN=0 (kept off on 32 GB pending 64 B kernel verification on Zen 5). Static 32 GB without --pcie-gen 5 or explicit --pcie-gen 4 stays conservative (max_fetch=3, FETCH_SCRATCH=4, SCRATCH_MIN_ROWS=2, SCAN_ALL_MISSES=0, turbo flags opt-in). On 64 GB WSL2, selects --embed-weights gpu + FREETOKEN_PIN_BUDGET_GB=45 (28/28 pinned layers, Track 1 active).",
            ),
        },
        traces=(
            TraceSpec(
                name="routing",
                status="ready",
                env_flag="FREETOKEN_SPEC_RECORD_DIR=<dir>",
                disk_cost="~3-6 MB / request (native R=4 MTP routing trace across 28 MoE layers x 512 experts)",
                trains="Native R=4 FutureNet w=256/w=512 global eviction predictor (sep_v10)",
                notes="Requires mistral_common>=1.13 for Tekken tokenizer.",
            ),
        ),
        notes="Official Mistral NemoChonk-Nano-95B-A7B-Preview (MXFP4 routed experts + bundled depth=3 MTP). Uses post-PR-#37 lean-head w=256 default predictor (v3_premix_default_w256_d96, 459 MB) and audited 24K draft vocab map (nemochonk_draft_vocab_24k_pblend70_v3.bin, 144 MiB) with target verification kept on the full 262K LM head.",
        predictor_hf_repo="RASMUS/nemochonk-nano-95b-mxfp4-spec-predictor",
        default_predictor_file="predictor_nemochonk_mxfp4_v3_premix_default_w256_d96.pt",
        default_accept_head_file="",
        default_spec_token_map_file="nemochonk_draft_vocab_24k_pblend70_v3.bin",
        default_spec_token_map_sha256="b8d9582218ce135fe2c5016e5f5e527a2555a0207ae00d096927588a1994b340",
        profile_predictors={},
    ),
}


def _model_name_component(norm: str) -> str:
    parts = [p for p in norm.replace("\\", "/").split("/") if p]
    for p in parts:
        if p.startswith("models--"):
            return p
    return parts[-1] if parts else norm


def resolve_model_spec(
    model_key_or_id: str,
    *,
    spec_algo: str | None = None,
    expert_quant: str | None = None,
    model_type: str | None = None,
) -> ModelSpec:
    norm = (model_key_or_id or "").strip().lower()
    algo = (spec_algo or "").strip().lower()
    eq = (expert_quant or "").strip().lower()
    mtype = (model_type or "").strip().lower()
    is_dflash = algo.startswith("dflash")
    runtime_ctx = bool(algo or eq or mtype)

    # 1. Exact CLI key lookup when no runtime engine metadata is passed.
    if not runtime_ctx and norm in MODEL_SPECS:
        return MODEL_SPECS[norm]

    name_part = _model_name_component(norm)
    is_nvfp4 = ("nvfp4" in eq) or (not eq and "nvfp4" in name_part)
    is_fp8 = ("fp8" in eq) or (not eq and "fp8" in name_part and "nvfp4" not in name_part)

    def _resolve_qwen4() -> ModelSpec:
        if is_dflash:
            return MODEL_SPECS["qwen4"]
        if "swift" in name_part and "qwen4" in name_part and not is_nvfp4:
            return MODEL_SPECS["qwen4-swift-fp8"]
        if "thinkingcap" in name_part and ("qwen4" in name_part or name_part == "thinkingcap-nvfp4") and not is_fp8:
            return MODEL_SPECS["thinkingcap-nvfp4"]
        return MODEL_SPECS["qwen4-fp8"] if is_fp8 else MODEL_SPECS["qwen4-mtp"]

    # 2. Prefer recognized runtime model_type over path heuristics.
    if "inkling" in mtype:
        return MODEL_SPECS["inkling2"]
    if "qwen3_5" in mtype or "qwen36" in mtype:
        return MODEL_SPECS["qwen36"]
    if mtype == "qwen4_exp":
        return _resolve_qwen4()
    if mtype == "mistral_large5":
        return MODEL_SPECS["nemochonk-nano-95b"]

    # 3. Path/ID heuristics strictly scoped to basename or HF cache models--* component.
    if "inkling" in name_part:
        return MODEL_SPECS["inkling2"]
    if "qwen3.6" in name_part or "qwen36" in name_part or "qwen3_5" in name_part:
        return MODEL_SPECS["qwen36"]
    if "qwen4" in name_part or name_part == "thinkingcap-nvfp4":
        return _resolve_qwen4()
    if "nemochonk" in name_part or "mistral_large5" in name_part or "mistral-large-5" in name_part or "mistral-large5" in name_part:
        return MODEL_SPECS["nemochonk-nano-95b"]

    valid = ", ".join(sorted(MODEL_SPECS))
    raise KeyError(f"Unknown model {model_key_or_id!r}. Supported models: {valid}")


def resolve_predictor_uri(
    predictor: str | None,
    *,
    model_hint: str | None = None,
    profile: str | None = None,
    spec_algo: str | None = None,
    expert_quant: str | None = None,
    model_type: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve a predictor specifier to an explicit path or ``hf://`` URI without downloading.

    Explicit paths or URIs override ``profile``. When ``predictor`` is ``None``, empty, or
    ``"auto"``, selects the profile-appropriate filename from ``MODEL_SPECS`` (falling back to
    ``default_predictor_file`` if the model has no override for ``profile``).
    """
    raw = (predictor or "").strip()
    if raw and raw.lower() != "auto":
        return raw
    mspec = resolve_model_spec(
        model_hint or "",
        spec_algo=spec_algo,
        expert_quant=expert_quant,
        model_type=model_type,
    )
    filename = mspec.predictor_file_for_profile(profile, env=env)
    if not filename or not mspec.predictor_hf_repo:
        return ""
    return f"hf://{mspec.predictor_hf_repo}/{filename}"


def resolve_checkpoint_path(
    spec_or_path: str,
    *,
    model_hint: str | None = None,
    kind: str = "predictor",
    spec_algo: str | None = None,
    expert_quant: str | None = None,
    model_type: str | None = None,
    profile: str | None = None,
) -> str:
    """Resolve a local path, Hugging Face checkpoint URI, or ``auto`` to a local ``.pt`` file.

    Supported forms:
      - Existing local file path -> returned unchanged.
      - ``auto`` -> resolves the default (or ``profile``-specialized) checkpoint for
        ``(model_hint, spec_algo, expert_quant, model_type, profile)`` from ``MODEL_SPECS`` and
        downloads/caches it via ``huggingface_hub.hf_hub_download``. Returns ``""`` if the model
        does not require an accept head when ``kind == "accept_head"``.
      - ``hf://<org>/<repo>/<filename>`` -> downloads ``filename`` from ``<org>/<repo>``.
      - ``<org>/<repo>:<filename>`` -> downloads ``filename`` from ``<org>/<repo>``.
      - ``<org>/<repo>`` (matching a registered ``predictor_hf_repo``) -> downloads its default
        (or ``profile``-specialized) file for ``kind``.
    """
    raw = (spec_or_path or "").strip()
    if not raw:
        return ""
    if Path(raw).is_file():
        return raw

    repo_id = ""
    filename = ""
    if raw.lower() == "auto":
        if not model_hint and not model_type:
            raise ValueError("Cannot resolve 'auto' checkpoint without a model_hint")
        mspec = resolve_model_spec(
            model_hint or "",
            spec_algo=spec_algo,
            expert_quant=expert_quant,
            model_type=model_type,
        )
        repo_id = mspec.predictor_hf_repo
        filename = (
            mspec.default_accept_head_file
            if kind == "accept_head"
            else mspec.predictor_file_for_profile(profile)
        )
        if not filename:
            return ""
    elif raw.startswith("hf://"):
        parts = raw[len("hf://") :].strip("/").split("/")
        if len(parts) < 3:
            raise ValueError(f"Invalid hf:// checkpoint URI {raw!r}; expected hf://<org>/<repo>/<filename>")
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:])
    elif ":" in raw:
        left, right = raw.split(":", 1)
        if len(left) > 1 and "/" in left and right:
            repo_id = left.strip()
            filename = right.strip()
    elif raw.count("/") == 1 and not raw.startswith((".", "/")):
        for mspec in MODEL_SPECS.values():
            if mspec.predictor_hf_repo.lower() == raw.lower():
                repo_id = mspec.predictor_hf_repo
                filename = (
                    mspec.default_accept_head_file
                    if kind == "accept_head"
                    else mspec.predictor_file_for_profile(profile)
                )
                break

    if not repo_id:
        return raw
    if not filename:
        return ""

    from huggingface_hub import hf_hub_download

    return str(hf_hub_download(repo_id=repo_id, filename=filename))


def _verify_file_sha256(path: str, expected_sha256: str) -> None:
    expected = (expected_sha256 or "").strip().lower()
    if not expected:
        return
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )


def resolve_token_map_path(
    spec_or_path: str | None,
    *,
    model_hint: str | None = None,
    spec_algo: str | None = None,
    expert_quant: str | None = None,
    model_type: str | None = None,
) -> str:
    """Resolve a ``--speculative-token-map`` specifier to a local file path or ``""`` (disabled).

    Supported forms:
      - Empty / ``none`` / ``off`` / ``0`` / ``false`` -> ``""`` (explicit opt-out).
      - Existing local file path -> returned unchanged.
      - ``auto`` -> resolves the registered ``default_spec_token_map_file`` from ``MODEL_SPECS``
        (returns ``""`` cleanly if the model has no registered draft vocab map), downloads/caches
        it via ``huggingface_hub.hf_hub_download``, and verifies ``default_spec_token_map_sha256``.
      - ``hf://<org>/<repo>/<filename>`` or ``<org>/<repo>:<filename>`` -> downloads/caches from HF
        Hub and verifies SHA-256 when matching a registered ``(predictor_hf_repo, default_spec_token_map_file)``.
    """
    raw = (spec_or_path or "").strip()
    if not raw or raw.lower() in ("none", "off", "0", "false"):
        return ""

    # Resolve reserved specifiers ('auto', 'hf://...', '<org>/<repo>:<file>') BEFORE checking
    # Path(raw).is_file() so a stray file named 'auto' in cwd can never shadow HF resolution
    # and skip SHA-256 verification. Explicit local paths like './auto' still resolve locally.
    repo_id = ""
    filename = ""
    expected_sha256 = ""
    if raw.lower() == "auto":
        if not model_hint and not model_type:
            return ""
        try:
            mspec = resolve_model_spec(
                model_hint or "",
                spec_algo=spec_algo,
                expert_quant=expert_quant,
                model_type=model_type,
            )
        except KeyError:
            return ""
        repo_id = mspec.predictor_hf_repo
        filename = mspec.default_spec_token_map_file
        expected_sha256 = mspec.default_spec_token_map_sha256
        if not repo_id or not filename:
            return ""
    elif raw.startswith("hf://"):
        parts = raw[len("hf://") :].strip("/").split("/")
        if len(parts) < 3:
            raise ValueError(f"Invalid hf:// token-map URI {raw!r}; expected hf://<org>/<repo>/<filename>")
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:])
    elif ":" in raw and not Path(raw).is_file():
        left, right = raw.split(":", 1)
        if len(left) > 1 and "/" in left and right and not left.startswith((".", "/")):
            repo_id = left.strip()
            filename = right.strip()

    if not repo_id:
        return raw
    if not expected_sha256:
        for mspec in MODEL_SPECS.values():
            if (
                mspec.predictor_hf_repo.lower() == repo_id.lower()
                and mspec.default_spec_token_map_file == filename
                and mspec.default_spec_token_map_sha256
            ):
                expected_sha256 = mspec.default_spec_token_map_sha256
                break

    from huggingface_hub import hf_hub_download

    local_path = str(hf_hub_download(repo_id=repo_id, filename=filename))
    _verify_file_sha256(local_path, expected_sha256)
    return local_path


def select_vram_tier(spec: ModelSpec, vram_gb: int) -> VramTierSpec:
    tiers = sorted(spec.vram_tiers)
    chosen = tiers[0]
    for t in tiers:
        if vram_gb >= t:
            chosen = t
    return spec.vram_tiers[chosen]


def validate_trace_selection(spec: ModelSpec, requested: list[str]) -> tuple[list[TraceSpec], list[str]]:
    by_name = {t.name: t for t in spec.traces}
    selected: list[TraceSpec] = []
    warnings: list[str] = []
    for name in requested:
        key = name.strip().lower()
        if not key:
            continue
        if key not in by_name:
            allowed = ", ".join(t.name for t in spec.traces)
            raise ValueError(f"Trace type {name!r} is not supported for {spec.key}. Allowed: {allowed}")
        ts = by_name[key]
        if ts.status != "ready":
            warnings.append(f"Trace {ts.name!r} is currently '{ts.status}' for {spec.key}: {ts.notes}")
        selected.append(ts)
    return selected, warnings
