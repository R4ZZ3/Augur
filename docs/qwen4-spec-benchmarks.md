# Qwen4-35B-A3B-NVFP4 + DFlash2 Benchmark & Speculative MoE Report (RTX 4080 16 GB)

**Date:** 2026-12-04  
**Target Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`43.7 GiB`, 40 MoE layers × 256 experts = 10,240 experts, `top_k=8`, 4-stream Hyper-Connections, QSA sparse attention with `page_size=64`, FP8 PLE in pinned host RAM)  
**Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`k=7`, 5 causal GQA layers, `0.75 GiB` VRAM)  
**Engine Branch:** `R4ZZ3/Augur` (`qwen4-spec`, commits `47f48ab`, `a814a1d`, `0a90eba`, + `qwen4` registry entry)  
**Local Hardware:** Single NVIDIA RTX 4080 16 GB + 64 GB host RAM (PCIe Gen4 x16, WSL2)

---

## 1. Executive Summary

We integrated `RadixArk/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2` into Augur (`freetoken`), fixed two day-0 DFlash2 bugs that jumped GSM8K acceptance length from `3.69 → 5.54`, collected **3,000 DFlash2 traces** (1,000 No-Harness, 1,000 Pi, 1,000 OpenCode v1.19.5) with zero eval overlap, trained learned eviction/admission (`sep_v10`) and lossless `SpecDec++` conditional acceptance predictors, and ran controlled apples-to-apples A/B benchmarks on a single **RTX 4080 16 GB** at identical pinned `--moe-cache-size 3800` (`37.1%` expert residency, 24k context).

### Headline Untouched 3-Suite Confirmation (RTX 4080 16 GB, `hybrid f=2`, pinned 3,800 slots)

All arms use identical VRAM, identical 3,800-slot unified MoE cache, `temperature=0.0`, `max_tokens=192`, and zero overlap with training or threshold-selection requests (`final3_frozen3_3800.json`):

| Untouched Suite (24 reqs each) | Engine Only: Plain LRU (`conf_stop=0`) | Pure Learned Eviction (`evict_only_base`, `conf_stop=0`, 0 AL loss) | Full Learned Stack (`Evict + Admit -0.05 + SpecDec++ 0.30, m=2`) |
|---|---|---|---|
| **OpenCode Holdout (24 reqs)** | 71.13 med / 73.34 tot (`13.64 ms/tok`) | 82.21 med / 81.99 tot (**+11.86%** `[+6.49%, +17.80%]`) | **84.40 med / 88.13 tot** (**+17.89%** `[+13.08%, +23.19%]`; **+5.39%** over evict-only `[+0.43%, +10.64%]`) |
| **Pi Agent (24 reqs)** | 66.97 med / 63.59 tot (`15.73 ms/tok`) | **85.60 med** / 76.14 tot (**+18.67%** `[+15.51%, +21.74%]`) | 81.70 med / **77.37 tot** (**+16.53%** `[+11.00%, +22.83%]`) |
| **No-Harness Tier 1 (24 reqs)** | 91.68 med / 89.80 tot (`11.14 ms/tok`) | 105.58 med / **104.86 tot** (**+17.35%** `[+12.74%, +22.20%]`) | **108.33 med** / 104.01 tot (**+16.04%** `[+11.97%, +20.56%]`) |

**Key Takeaways:**
1. **Pure learned eviction + admission gate (`evict_only_base`, stopping completely OFF)** delivers **+11.86% to +18.67% paired speedup** across all three unseen workloads with **zero acceptance-length loss** (`mean_AL = 3.50` vs LRU `3.49`).
2. **Adding selective admission (`admit_margin = -0.05`) + lossless `SpecDec++` (`tau=0.30, min_rows=2`)** cuts demand copies per 1,000 output tokens by **-10.7%** (`17,993 → 16,061`), pushing **OpenCode holdout to 88.13 tok/s (+17.89% paired / +20.2% aggregate)** and **Pi to 77.37 tok/s (+21.7% aggregate)** while maintaining **104.0 tok/s (108.3 median)** on No-Harness Tier 1.
3. **Engine-only DFlash2 + Hybrid (`f=2`)** beats built-in MTP (`hybrid f=2`) by **+22.0%** (`71.56` vs `58.68 tok/s` Plain LRU) and plain non-speculative offload by **+21.6%** (`71.56` vs `58.86 tok/s`) on 16 GB VRAM.

---

## 2. Day-0 Engineering Breakthroughs (Committed to `origin/qwen4-spec`)

| Commit | Fix | Measured Impact |
|---|---|---|
| `47f48ab` | Fixed `spec_routes.py:375` `ZeroDivisionError` when `model_config.moe_layer_order == ()` | Unblocked `SpecRouteHooks` trace recording & prediction on Qwen4 |
| `a814a1d` | Added `IS_CAUSAL` masking to Triton DFlash GQA kernel (`dflash.py`) & config (`is_causal: true`) | Matched `RadixArk/Qwen4-35B-A3B-Dflash2` 5 causal GQA layers |
| `0a90eba` | Reverse-engineered `radixark/sglang-day0-qwen4` 4-stream HC tap: read 1-stream HC-mixed `block_input` inside layer `i+1` (zero extra compute) instead of 4-stream `mean(1)` | GSM8K `AL`: **`3.69 → 5.536`** (matching official `5.535–5.800`); A100 OpenCode tok/s **`+35%`** (`94.43 → 127.68`) |

**16 GB Memory Footprint Recipe (`qsa_sparse` uses `page_size=64`):**
- Dense weights (`--embed-weights host`): `4.92 GiB` VRAM
- `DFlash2` drafter: `0.75 GiB` VRAM (vs `1.72 GiB` for built-in MTP -> ~950 extra MoE cache slots!)
- NVFP4 QSA KV cache (`--num-pages 384` × 64 = 24,576 tokens, `--kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8`): **`0.14 GiB` VRAM**
- FP8 PLE table (`--ple-backend pinned`, `FREETOKEN_PIN_BUDGET_GB=44`): `19.1 GiB` pinned host RAM (zero disk bottleneck on 64 GB RAM)
- Remaining VRAM for unified MoE cache: **~3,800–4,012 / 10,240 slots (~37–39% residency)**

---

## 3. Drafter & Engine Bake-Off (Plain LRU Baseline)

### A. Colab A100 80 GB (100% GPU Resident, 16 OpenCode Prompts)
| Configuration | Med tok/s | Tot tok/s | Notes |
|---|---:|---:|---|
| `plain_k0` | 108.34 | 103.57 | No drafter |
| `mtp_k2` | 152.45 | 143.38 | `AL = 2.55` |
| `mtp_k3` | 152.75 | 146.52 | `AL = 2.78` (`mtp_k4`: `AL = 2.862`) |
| `dflash2_k7` (fixed causal + HC-mix) | 127.68 | 127.25 | `AL = 2.77` on 192-tok OpenCode thinking; `AL = 5.536` on GSM8K |

### B. Local RTX 4080 16 GB (24k Context, 12 Real OpenCode Requests, Plain LRU)
| Configuration (`local_fixed_dflash2_results.json`, `local_hybrid_sweep_results.json`) | Med tok/s | Tot tok/s |
|---|---:|---:|
| `dflash2_k7_hybrid_f0` (frozen cache) | 33.16 | 30.55 |
| `mtp_k2_offload` | 42.17 | 40.40 |
| `mtp_k3_offload` | 45.51 | 45.02 |
| `dflash2_k7_offload` (4,012 / 10,240 slots) | 53.54 | 54.19 |
| `plain_k0_offload` (4,536 / 10,240 slots) | 59.52 | 58.86 |
| `mtp_k3_hybrid_f2` | 59.89 | 58.68 |
| `dflash2_k7_hybrid_f4` | 58.67 | 65.47 |
| `dflash2_k7_hybrid_f1` | **68.41** | 67.18 |
| **`dflash2_k7_hybrid_f2`** (**WINNER**) | 66.41 | **71.56** (+22.0% vs MTP hybrid) |

---

## 4. 3,000-Trace Data Collection & Offline Training / Replay

### Dataset (`engine_bench/traces_qwen4/`, lean schema, zero eval overlap)
- `noharness`: **1,000 traces** (`3.55 GB`, Colab A100, `err=0`)
- `pi`: **1,000 traces** (`2.40 GB`, 500 Colab A100 + 500 Colab L4, `err=0`)
- `opencode`: **1,000 traces** (`2.65 GB`, 750 local RTX 4080 + 250 Colab A100, deduplicated, `err=0`)
- **Total:** 3,000 traces (`8.60 GB`), 2,996 valid non-overflow traces, **148,923 verify steps** (`134,248` train / `14,675` val).

### Trained Checkpoints (`engine_bench/models/`)
- `predictor_dflash2_k7_qwen4_{base,noharness,opencode,pi}.pt` (`367.13 MB` on disk; ~30 MiB on GPU at runtime with `FREETOKEN_SPEC_PREFETCH=0` + `TOKEN_GPU_TOPK=2048`):
  - `NowNetV10` (`width=1024`, 4-head cross-row attn): `val_bce = 0.1511`
  - `FutureNetV10` (`width=512`, visit-weighted BCE + 0.15 global listwise ranking loss over 10,240 experts): `base val_bce = 0.2847`, `noharness_ft = 0.2996` (ep 2), `pi_ft = 0.2665` (ep 2), `opencode_ft = 0.2742` (ep 5)
- `accept_head_qwen4.pt` (`550.3 KB`, `SpecDec++` conditional survival head): `val_cond_bce = 0.3380` (best ep 5/12). On OpenCode val (`AL=2.881`), `tau=0.30` saves **-57.9% draft rows** (`8.0 → 3.37` rows, `tok/row = 0.783` vs `0.636` heuristic `cum_q` and `0.360` static).

### Exact 4,000-Slot Unified-Pool Offline Replay (`analysis/train_qwen4_results.json`, 40 held-out traces/split)
| Split | Plain LRU (misses/step) | `base` Predictor | Harness Fine-Tune |
|---|---:|---:|---:|
| `noharness` | 117.74 | 94.68 (**-19.6%**) | 94.68 (**-19.6%**) |
| `opencode` | 166.81 | 123.69 (**-25.8%**) | 123.32 (**-26.1%**) |
| `pi` | 166.20 | 121.20 (**-27.1%**) | 121.23 (**-27.1%**) |

---

## 5. Controlled Ablations, Confound Audit & Astra/Sol Review

### A. Initial 46-Request OpenCode Sweep (`ab_opencode_hybrid_f2_3800.json`)
| Arm (`hybrid f=2`, 3,800 slots) | Med tok/s | Tot tok/s | Paired Δ vs LRU (95% CI) | Demand Copies (dc/step) | Prefetch (used%) | Mean AL |
|---|---:|---:|---|---:|---:|---:|
| `lru` (stopping off) | 74.92 | 71.71 | baseline | — | — | 3.36 |
| `evict_base` *(default `conf_stop=0.55, m=1`)* | 81.23 | 82.33 | +15.34% [+11.42%, +18.97%] | 100,982 (53.1) | 0 | 2.79 |
| `evict_ft` *(default `conf_stop=0.55, m=1`)* | **82.88** | 82.19 | +16.20% [+12.63%, +19.49%] | 100,115 (53.2) | 0 | 2.81 |
| `specdec_020` (`min_rows=2`) | 81.07 | 79.49 | +11.35% [+7.62%, +15.21%] | 99,630 (57.9) | 0 | 3.06 |
| `specdec_025` (`min_rows=2`) | 77.27 | 80.61 | +13.38% [+9.70%, +16.80%] | 103,215 (57.5) | 0 | 2.97 |
| **`specdec_030`** (`min_rows=2`) | 81.54 | **84.39** | **+17.69%** [+13.50%, +21.64%] | **98,112** (55.6) | 0 | 2.95 |
| `prefetch_ft` (`conf_stop=0.55`, `thresh=0.65`) | 74.95 | 76.77 | +7.45% [+4.07%, +10.77%] | 80,587 (43.0) | 71,989 (**71.2%**) | 2.79 |

**Critical Audit Findings:**
1. **Silent `conf_stop=0.55` default in `spec_routes.py:222`**: `evict_base` / `evict_ft` were silently running heuristic per-token stopping (`p<0.55, min_rows=1`), confounding eviction with stopping.
2. **Why `prefetch_ft` regressed (-6.6%) despite 71.2% precision**: Under `hybrid f=2`, cold misses overflow cheaply to CPU, whereas `prefetch_ft` (`thresh=0.65, max_per_layer=32`) inflated total H2D copies by **+52.4%** (`100k → 152.6k`), bypassed `_learned_ensure_hybrid_kernel`'s `ADMIT_GATE`, and did not merge `NowNet` probabilities into `learned.keep` (`spec_routes.py:697-704, 875-878`).

### B. Astra/Sol-Guided 9-Arm Factorial Decomposition (`ab_opencode_dev16_factorial.json`, 16 dev reqs)
| Arm (`hybrid f=2`, 3,800 slots) | Med tok/s | Tot tok/s | Paired Δ vs LRU (95% CI) | Mean AL | `dc/1k tok` |
|---|---:|---:|---|---:|---:|
| `lru` (stopping off) | 62.37 | 63.59 | baseline | 3.03 | — |
| `lru_heur055` (LRU + heur `0.55, m=1`) | 77.10 | 77.59 | +21.71% [+15.24%, +29.58%] | 2.71 | 21,054 |
| `lru_sd030_m1` (LRU + SpecDec++ `0.30, m=1`) | 73.16 | 73.36 | +14.13% [+8.20%, +19.97%] | 2.72 | 20,908 |
| **`evict_only_ft`** (**pure learned eviction**, `conf_stop=0`) | **78.75** | 75.76 | **+22.26%** [+17.16%, +27.84%] | **3.02** | 21,066 |
| `ft_heur055` | 78.18 | 76.88 | +19.37% [+14.61%, +24.62%] | 2.61 | 19,553 |
| `ft_sd030_m2` (`min_rows=2`) | 76.79 | 76.21 | +19.85% [+14.97%, +25.33%] | 2.66 | 20,054 |
| `ft_sd030_m1` (`min_rows=1`) | 70.02 | 70.12 | +9.47% [+2.95%, +17.30%] | 2.63 | 19,332 |
| `ft_sd040_m1` (`min_rows=1`) | 75.76 | 70.89 | +11.04% [+5.19%, +18.00%] | 2.55 | 19,064 |
| **`ft_sd030_m1_admit05`** (`admit_margin=-0.05`) | 77.49 | 76.17 | **+17.08%** [+9.96%, +25.23%] | 2.82 | **18,430** |

**What this proved:**
- Pure learned eviction (`conf_stop=0`) stands on its own (+22.26% paired on `dev16`, zero AL loss).
- `min_rows=1` hurt SpecDec++ (`+9.47%` vs `+19.85%` at `min_rows=2`) because verifying 1 row pays full draft+verify overhead for a single token.
- Selective admission (`FREETOKEN_SPEC_ADMIT_MARGIN=-0.05`) lifted throughput **+8.6%** (`70.12 → 76.17 tok/s`) and achieved the lowest demand copies per 1k tokens (`18,430`).

---

## 6. Recommended Serving Command (RTX 4080 16 GB)

```bash
FREETOKEN_PIN_BUDGET_GB=44 \
FREETOKEN_SPEC_PREDICTOR=engine_bench/models/predictor_dflash2_k7_qwen4_base.pt \
FREETOKEN_SPEC_ACCEPT_HEAD=engine_bench/models/accept_head_qwen4.pt \
FREETOKEN_SPEC_PREFETCH=0 \
FREETOKEN_SPEC_EVICT=1 \
FREETOKEN_SPEC_EVICT_GLOBAL=1 \
FREETOKEN_SPEC_PREDICT_GRAPH=1 \
FREETOKEN_SPEC_AFTER_GRAPH=1 \
FREETOKEN_SPEC_TOKEN_GPU_TOPK=2048 \
FREETOKEN_SPEC_HYBRID_3WAY=1 \
FREETOKEN_SPEC_ADMIT_GATE=1 \
FREETOKEN_SPEC_ADMIT_MARGIN=-0.05 \
FREETOKEN_SPEC_VICTIM_QUEUE=1 \
FREETOKEN_SPEC_CONF_STOP=0.30 \
FREETOKEN_SPEC_CONF_MIN_ROWS=2 \
python -m freetoken.cli serve \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
  --memory-ratio 0.88 --num-pages 384 --max-seq-len-override 24576 \
  --ple-backend pinned --embed-weights host \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 --expert-load bounded --pretouch-host-banks \
  --moe-cache-scope unified --moe-cache-auto \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --speculative-algorithm dflash --speculative-num-steps 7 \
  --speculative-draft-model-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --tool-call-parser qwen3_coder
```

*(For pure maximum acceptance length on high-AL non-agentic workloads like Tier-1 QA/math, set `FREETOKEN_SPEC_CONF_STOP=0.0` to get 104.9 tok/s with zero AL reduction.)*

---

## 7. Next Iteration Roadmap

1. **Combine `NowNet` + `FutureNet` in eviction & gate prefetch installs**: Set `keep = torch.maximum(keep, p_now)` inside `spec_routes.py` so imminent current-step hits are never evicted mid-step, and apply `ADMIT_GATE` (`keep_in > keep_victim`) + tight cap (`thresh=0.90, max_per_layer=2`) before re-testing prefetch in hybrid mode.
2. **Test `admit_margin` (`-0.05` vs `-0.10`) and `hybrid-max-fetch` (`f=1` vs `f=2`)** under the winning learned stack (`evict_only` and `sd030_m2_admit05`).
3. **Longer-horizon `FutureNet` (`future_steps=8`) + CosineAnnealingLR**: Evaluate offline on our 3,000 traces first before promoting to online benchmarks.
4. **Fix `FREETOKEN_SPEC_CONF_STOP` default**: Consider defaulting `FREETOKEN_SPEC_CONF_STOP=0.0` when `FREETOKEN_SPEC_ACCEPT_HEAD` is unset so eviction-only benchmarks are never silently confounded with heuristic stopping.
