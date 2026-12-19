# Qwen4-35B-A3B-NVFP4 + DFlash2 Benchmark & Speculative MoE Report (RTX 4080 16 GB)

**Date:** 2026-12-06 (Updated with Round-3 `9,000`-trace `v3` & 278-req zero-leakage multi-domain audit)  
**Target Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`43.7 GiB`, 40 MoE layers × 256 experts = 10,240 experts, `top_k=8`, 4-stream Hyper-Connections, QSA sparse attention with `page_size=64`, FP8 PLE in pinned host RAM)  
**Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`k=7`, 5 causal GQA layers, `0.75 GiB` VRAM)  
**Engine Branch:** `R4ZZ3/Augur` (`qwen4-spec`, commits `47f48ab`, `a814a1d`, `0a90eba`, + `qwen4` registry entry)  
**Local Hardware:** Single NVIDIA RTX 4080 16 GB + 64 GB host RAM (PCIe Gen4 x16, WSL2)

---

## 1. Executive Summary

We integrated `RadixArk/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2` into Augur (`freetoken`), fixed two day-0 DFlash2 bugs that jumped GSM8K acceptance length from `3.69 → 5.54`, collected **3,000 DFlash2 traces** (1,000 No-Harness, 1,000 Pi, 1,000 OpenCode v1.19.5) with zero eval overlap, trained learned eviction/admission (`sep_v10`) and lossless `SpecDec++` conditional acceptance predictors, and ran controlled apples-to-apples A/B benchmarks on a single **RTX 4080 16 GB** at identical pinned `--moe-cache-size 3800` (`37.1%` expert residency, 24k context).

### Headline Untouched 3-Suite Confirmation (RTX 4080 16 GB, `hybrid f=2`, pinned 3,800 slots)

All arms use identical VRAM, identical 3,800-slot unified MoE cache, `temperature=0.0`, `max_tokens=192`, and zero overlap with training or threshold-selection requests (`final3_frozen3_3800.json` + `final3_v2_vs_v1_3800.json`):

| Untouched Suite (24 reqs each) | Engine Only: Plain LRU (`conf_stop=0`) | `v1` Evict-Only (3k, `h=3`, `conf_stop=0`) | `v1` Full (`+Admit -0.05 +SpecDec++ 0.30, m=2`) | **`v2_h8` Evict-Only (6k, `h=8`, `conf_stop=0`, 0 AL loss)** |
|---|---|---|---|---|
| **OpenCode Holdout (24 reqs)** | 71.13 / 73.34 (`13.64 ms/tok`) | 82.21 / 81.99 (`+11.86%`) | 84.03 / 87.39 (`+17.89%`) | **86.68 med / 87.62 tot** (**+19.5%** agg vs LRU, **+6.9%** vs `v1` evict) |
| **Pi Agent (24 reqs)** | 66.97 / 63.59 (`15.73 ms/tok`) | 85.60 / 76.14 (`+18.67%`) | 79.79 / 76.45 (`+16.53%`) | **83.23 med / 76.76 tot** (**+20.7%** agg vs LRU) |
| **No-Harness Tier 1 (24 reqs)** | 91.68 / 89.80 (`11.14 ms/tok`) | 105.58 / 104.86 (`+17.35%`) | 108.60 / 105.12 (`+16.04%`) | **111.11 med / 108.89 tot** (**+21.3%** agg vs LRU, `+4.05%` paired vs `v1` full) |

**Key Takeaways:**
1. **Scaling to 6,000 traces (including 60% multi-turn tool-output trajectories) + longer eviction horizon (`future_steps=8`, CosineAnnealingLR) is a clean new winner (`v2_h8`):** Pure learned eviction + admission (`conf_stop=0`, `admit_margin=0.0`, zero `SpecDec++` head!) reaches **87.62 OpenCode / 76.76 Pi / 108.89 No-Harness (111.11 med) tok/s** with **zero acceptance-length loss** (`mean_AL = 3.48` vs LRU `3.49`), beating even our best `v1 + SpecDec++ + Admit -0.05` stack on all three suites.
2. **Engine-only DFlash2 + Hybrid (`f=2`)** beats built-in MTP (`hybrid f=2`) by **+22.0%** (`71.56` vs `58.68 tok/s` Plain LRU) and plain non-speculative offload by **+21.6%** (`71.56` vs `58.86 tok/s`) on 16 GB VRAM.
3. **Why prefetch stays OFF under hybrid (`f=2`):** Even after implementing `victim_keep = max(future, p_now)` + admission-gated prefetch (`FREETOKEN_SPEC_PREFETCH_ADMIT=1`, achieving **88.9% prefetch precision**), prefetch still regressed **-10.1%** (`66.45 → 61.73 tok/s`) because `hybrid` already overflows excess misses cheaply to CPU with zero PCIe transfer (`+30.1%` total H2D traffic).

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

### C. 6,000-Trace Round-2 Scaling, Horizon (`h=8` vs `h=3`) & Gated-Prefetch Ablations

We doubled the dataset from **3,000 → 6,000 traces** (`2,001` No-Harness, `2,000` Pi, `2,000` OpenCode, `5,995` valid = **304,328 verify steps**, with 60% multi-turn tool-output trajectories in Round-2 Pi & OpenCode) and trained `v2` predictors with `CosineAnnealingLR` + patience early stopping:

1. **Offline 3,800-Slot Unified-Pool Replay (`future_steps=8` vs `future_steps=3` on identical 6k traces):**
   - **OpenCode (60 held-out traces):** `LRU 171.23` → `v2_h3 125.38 (-26.8%)` → **`v2_h8_base 120.74 (-29.5%)`** → **`v2_h8_ft 120.16 (-29.8%)`** (**-3.7% to -4.2%** fewer misses than `h=3`).
   - **Pi (60 held-out traces):** `LRU 183.10` → `v2_h3 135.13 (-26.2%)` → **`v2_h8_base 128.22 (-30.0%)`** → **`v2_h8_ft 127.90 (-30.1%)`** (**-5.1%** fewer misses than `h=3`).
   - **No-Harness (60 held-out traces):** `LRU 132.07` → `v2_h3 105.05 (-20.5%)` → **`v2_h8_ft 104.50 (-20.9%)`**.
2. **Gated Prefetch & `keep = max(future, p_now)` Negative Result (`ab_opencode_pf_gated_trial.json`, OpenCode `dev16`, `hybrid f=2`, 3,800 slots):**
   - `ctrl_no_pf`: `76.38 med / 66.45 tot` (`dc/1k = 18,833`, total H2D `18,833`)
   - `keep_max_no_pf`: `71.76 med / 52.06 tot` (`-5.01%` paired, `dc/1k = 19,594` — step-start `p_now` over-protected already-visited early-layer one-shot experts)
   - `pf_gated_85_m2` (`thresh=0.85, max=2, admit`): `70.84 med / 61.73 tot` (`-10.06%` paired, **88.9% prefetch precision**, `dc/1k = 17,257`, `pf/1k = 7,236` → total H2D **`+30.1%`**)
   - `pf_gated_75_m4` (`thresh=0.75, max=4, admit`): `69.18 med / 51.12 tot` (`-12.32%` paired, **83.4% precision**, total H2D **`+43.5%`**)
   - *Root cause:* In `hybrid f=2`, ~4,857 of the 6,433 "used" prefetched experts/1k would have run cheaply on the CPU hybrid lane with zero PCIe transfer. Prefetch stays OFF in hybrid mode.

### D. 9,000-Trace Round-3 Scaling (`v3`), Width Ablation (`w=512` vs `w=1024`), and 278-Request Zero-Leakage Multi-Domain & Multi-Turn Benchmark

We expanded the dataset to **8,993 valid traces / `729,644` verify steps (`40.35 GB`)** by adding 3,000 Round-3 traces (`max_tokens=1024` long single-turn + true live 4-turn KV-reused conversations across OpenCode, Pi, and No-Harness; backed up to `RASMUS/qwen4-35b-a3b-dflash2-traces-v3`) and trained 4-arm `v3` models (`v3_h8_w512`, `v3_h16_w512`, `v3_h8_w1024`).

#### 1. Offline 3,800-Slot Unified-Pool Replay (`analysis/train_qwen4_v3_results.json`, 6 Held-Out Buckets)

| Model | Macro Avg Misses/Step (6 Buckets) | Notes |
| :--- | :---: | :--- |
| Plain LRU | 145.36 | Baseline |
| `v2_h8_base` (6k traces, `w=512`, `h=8`) | 109.60 | `-24.6%` vs LRU |
| `v3_h16_w512_base` (9k traces, `w=512`, `h=16`) | 107.84 | `h=8` beat `h=16` on all 6/6 buckets |
| `v3_h8_w512_base` (9k traces, `w=512`, `h=8`) | 106.33 | 87% of `w=1024`'s miss drop at ~4x lower MLP FLOPs |
| `v3_h8_w1024_base` (9k traces, `w=1024`, `h=8`) | **105.84** | Best offline misses/step (6/6 sweep) |

#### 2. Strictly Same-Session 4-Arm Controlled 278-Request Benchmark (`overnight_v3_4arm_clean.json`)

To verify generalization beyond coding with zero training contamination, we built a **200-request non-coding suite** (`100` single-turn across Math, Open Questions, Science/STEM, Humanities/Logic, Writing/Editing + `100` multi-turn across 35 live 2-turn MT-Bench non-coding convs and 30 deep 3-to-9-turn WildBench convs) audited against **`502,740` training/local docs** (`16` overlaps dropped, **`0` exact/substring matches**, max 5-gram containment `0.235`), and ran all 4 arms back-to-back in one uninterrupted session (`1,112` total requests, `0` errors, `1.47` to `1.60 GiB` free VRAM after CUDA graphs, pinned `3,800` slots, `hybrid f=2`, `temperature=0.0`, `conf_stop=0`, `PREFETCH=0`):

| Category (`n` reqs) | Plain LRU *(med / tot tok/s)* | `v2_h8` *(med / tot · vs LRU)* | **`v3_h8_w512` (Default)** *(med / tot · vs LRU)* | `v3_h8_w1024` *(med / tot · vs LRU)* | `dc/step` *(v2 / w512 / w1024)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OpenCode Holdout** (`24`) | 76.5 / 78.9 | 86.8 / 90.5 (+16.9%, 24/24) | **89.5 / 91.7** (+14.2%, 23/24) | 79.2 / 85.7 (+7.1%, 19/24) | 66.9 / **66.3** / 66.9 |
| **Pi Agent** (`24`) | 71.1 / 63.6 | **87.0 / 76.1** (+18.0%, 24/24) | 80.3 / 74.7 (+14.8%, 24/24) | 80.8 / 75.3 (+15.5%, 24/24) | 64.8 / **64.3** / 65.1 |
| **No-Harness Tier 1** (`24`) | 97.9 / 97.6 | 114.9 / 111.0 (+14.7%, 21/24) | **118.5 / 112.2** (+15.8%, 22/24) | 110.9 / 105.9 (+9.7%, 19/24) | **55.7** / 56.1 / 56.0 |
| **Long 1,024-tok Builds** (`6`) | 79.3 / 78.1 | 92.9 / 91.9 (+18.9%, 6/6) | **90.4 / 93.6** (+20.0%, 6/6) | 95.6 / 89.0 (+14.2%, 6/6) | 46.9 / 43.0 / **41.4** |
| **All Coding (`78`)** | 80.4 / 79.3 | 92.3 / 92.4 (+16.7%, 75/78) | **93.8 / 93.1** (+15.7%, **76/78**) | 90.6 / 89.1 (+12.9%, 72/78) | *w512 best on 3/4* |
| **Math** (`20`, MATH-500 + GSM8K) | 123.1 / 119.9 | 156.0 / 152.3 (+28.1%, 19/20) | **157.3 / 152.8** (+27.5%, **20/20**) | 148.1 / 139.4 (+16.6%, 19/20) | 58.8 / 58.4 / **57.6** |
| **Open Questions** (`20`, WildBench) | 73.1 / 66.8 | 79.5 / 80.5 (+19.9%, 18/20) | **82.7 / 79.2** (+17.2%, **20/20**) | 74.8 / 74.2 (+11.1%, 17/20) | 38.6 / **36.5** / 37.6 |
| **Science / STEM** (`20`, MMLU-Pro) | 100.8 / 95.0 | 119.8 / 109.1 (+15.2%, 19/20) | **117.2 / 112.4** (+17.8%, 19/20) | 103.4 / 97.6 (+3.0%, 14/20) | 56.0 / 55.4 / **55.3** |
| **Humanities & Logic** (`20`) | 74.8 / 74.4 | 81.8 / 83.4 (+12.1%, 18/20) | **86.7 / 83.1** (+12.1%, 18/20) | 81.4 / 79.3 (+7.4%, 17/20) | 49.6 / 48.5 / **48.3** |
| **Writing & Editing** (`20`, IFEval/WB) | 76.4 / 74.4 | 83.8 / 82.6 (+11.1%, 17/20) | **83.8 / 83.2** (+11.8%, 17/20) | 84.9 / 80.6 (+8.8%, 17/20) | 48.4 / **47.2** / 48.0 |
| **All Diverse Single (`100`)** | 79.4 / 81.8 | 90.7 / 95.0 (+18.3%, 91/100) | **91.9 / 95.3** (+18.4%, **94/100**) | 86.3 / 88.8 (+9.8%, 84/100) | *w512 < v2 on 5/5* |
| **MT-Bench Live 2-Turn** (`70`) | 81.6 / 80.4 | **92.3 / 90.9** (+14.9%, 65/70) | 91.2 / 88.8 (+13.0%, 58/70) | 88.4 / 87.1 (+9.5%, 61/70) | 45.6 / **43.2** / 44.9 |
| **WildBench Deep MT** (`30`, 3–9t) | 70.9 / 73.3 | **77.7 / 81.8** (+12.1%, 25/30) | 78.4 / 80.1 (+8.8%, 25/30) | 75.7 / 76.5 (+6.3%, 21/30) | 45.5 / **43.8** / 44.8 |
| **All Diverse Multi (`100`)** | 77.8 / 78.0 | **85.3 / 87.7** (+14.1%, 90/100) | 84.5 / 85.8 (+11.9%, 83/100) | 81.7 / 83.4 (+8.6%, 82/100) | *w512 best on 2/2* |
| **GRAND TOTAL (`278` reqs)** | 79.2 / 79.8 | 89.3 / **91.5** (+16.4%, 256/278) | **90.4** / 90.9 (+15.3%, 253/278) | 86.0 / 86.6 (+10.2%, 238/278) | **w512 < v2 on 10/11** |

#### 3. Direct Head-to-Head Paired 95% Bootstrap CIs

| Bucket | `v3_h8_w512` vs `v3_h8_w1024` | `v3_h8_w512` vs `v2_h8` | `v3_h8_w1024` vs `v2_h8` |
| :--- | :---: | :---: | :---: |
| **Coding (`78`)** | **`+2.46%` `[+0.15, +4.93]`** (`44/78`) | `-0.88%` `[-3.42, +1.83]` (`+0.52%` tot) | `-3.25%` `[-5.40, -1.08]` |
| **Diverse Single (`100`)** | **`+7.84%` `[+5.93, +9.72]`** (`77/100`) | `+0.10%` `[-1.48, +1.71]` (`+0.23%` tot) | `-7.18%` `[-8.98, -5.26]` |
| **Diverse Multi (`100`)** | **`+2.98%` `[+0.74, +5.19]`** (`65/100`) | `-1.99%` `[-4.01, +0.02]` | `-4.82%` `[-6.44, -3.21]` |
| **GRAND TOTAL (`278`)** | **`+4.65%` `[+3.33, +5.92]`** (**`186/278`**) | **`-0.89%` `[-2.01, +0.32]`** *(tied)* | **`-5.29%` `[-6.42, -4.17]`** |

**Why `v3_h8_w512` is now the default (`model_registry.py`):** Offline replay slightly favored `w=1024` (`105.84` vs `106.33`), but live on RTX 4080 **`v3_h8_w512` beat `v3_h8_w1024` by `+4.65%` (`186/278` wins)** across every bucket because `w=1024`'s ~4x higher per-step MLP cost outweighs its tiny offline miss edge. Compared to `v2_h8`, `v3_h8_w512` is statistically tied in wall-clock `tok/s` while cutting hardware-invariant **`dc/step` on `10/11` buckets** (`-8.4%` on long 1k builds, `-5.6%` on open questions, `-5.2%` on MT-Bench).

### E. Belady Discounted Next-Use Study (`arXiv:2611.15842`)

Motivated by Bacon et al. (*Fewer Expert Transfers Without Changing Routing*, `arXiv:2611.15842`), we tested whether training our `w=512` predictor on exponentially discounted next-use targets (`gamma^(d-1)` over `h=16`, `gamma=0.80`) + Belady ranking loss fixes the flat `h=16` urgency blur (`107.84` vs `106.33` at `h=8`):

- **Offline 3,800-slot replay (6 held-out buckets):** `belady_ret_h16_g80` dropped misses/step from `107.84` (flat `h=16`) to **`105.84`**, matching 2x-wider `v3_h8_w1024` (`105.85`) at `w=512` speed (`Oracle Belady h=16 = 83.94`, `OPT = 76.98`, `LRU = 145.36`).
- **Live RTX 4080 A/B (`overnight_v4_belady_ab.json` + clean idle `fast40_belady_idle_check.json`):** `belady_ret_h16_g80` edged `v3_h8_w512` in `dc/step` (`46.86` vs `47.21`, winning `8/11` buckets), but in a clean idle Fast40 tie-breaker (`TTFT 2.374s` vs `2.380s`) trailed `-1.85% [-4.99%, +1.06%]` (`78.04 med / 82.78 tot` vs `78.50 / 85.29`, `19/40` wins). **Decision:** kept **`v3_h8_w512`** as the default predictor checkpoint.

### F. Track 1: 100% Lossless Basalt + Augur Systems Stack

Inspired by [Basalt](https://github.com/jesdga95/basalt) (MIT) and engineered on top of our `v3_h8_w512` learned eviction stack, Track 1 adds four strictly **100% lossless** systems upgrades (target weights and full `248,320`-vocab verification remain untouched):

1. **NVFP4 `slot < 0` skip + 3-Way Overlap (`FREETOKEN_NVFP4_SKIP_INACTIVE=1`, `FREETOKEN_OVERLAP_RESIDENT=1`):** Marlin NVFP4 kernel skips inactive rows (`slot < 0`) in-kernel and executes Pass-1 resident GPU GEMM in parallel with PCIe hot fetch and CPU cold-miss compute, followed by Pass-2 for newly fetched slots (`40/40` exact greedy parity).
2. **Row-Aware `bus_by_rows` + Non-Evicting `fetch_scratch` + Adaptive Fetch Cap (`ROW_WEIGHT=1.0`, `FETCH_SCRATCH=4`, `SCRATCH_MIN_ROWS=2`, `MAX_FETCH=4`, `FETCH_FRAC=0.30`):** Prioritizes missed experts hit by multiple draft rows; routes cold multi-row misses through a `4`-slot (`~6.8 MiB`) non-evicting scratch pool so permanent learned-cache residents are not displaced; caps PCIe fetches at `30%` of layer misses (max `4`).
3. **Pruned `32K+1K` FP8 DFlash2 Draft Head + `int8` Selector Codebooks (`FREETOKEN_DFLASH_PRUNE_VOCAB=1`):** Projects only `32,768` frequent base tokens (bootstrapped from Basalt's `data/draft-vocab/qwen4-mtp.txt` + empirical traces in `qwen4_draft_vocab_32k.pt`) plus a live `1,024`-token context ring updated from CPU `req.input_ids` (`0` GPU-to-CPU syncs), cutting draft LM-head latency `20.8x` (`1.683 ms -> 0.081 ms`).
4. **MLP-Only FP8 DFlash2 Drafter (`FREETOKEN_DFLASH_MLP_FP8=1`):** Quantizes only DFlash2's large MLP projections to FP8 (keeping `fc`/`qkv`/`o` in fast cuBLAS BF16), preserving acceptance length (`AL 3.34` vs `3.33` BF16) while freeing `~235 MiB` net VRAM for `+293` extra permanent MoE slots (`3,800 -> 4,093`) under `--moe-cache-auto`.
5. **Idle-Gap Async Promotion (Upgrade 4):** Skipped by profiling: Track 1 averages `1.40` copies/layer (`~105-150 us` via `StripedDemand`), already hidden behind the `~180 us` Pass-1 + CPU overlap window.

#### 1. Incremental Fast40 Ablations (Same-Session Paired A/B, RTX 4080 16 GB)

| Step / Arm | Slots | Med / Tot (tok/s) | Paired Delta vs Control `[95% CI]` (Wins) | Notes / Decision |
| :--- | :---: | :---: | :---: | :--- |
| **U1b: `v3_skip_3way`** vs `v3_old_clamped` | 3,800 | 83.2 / **90.6** vs 78.7 / 86.1 | **`+4.70%` `[+3.31, +6.03]` (35/40)** | **KEPT** (`40/40` exact greedy match) |
| U2a: Fixed `max_fetch=4` (`u2_row_sc_f4`) | 3,800 | - | `-10.50%` | REJECTED (PCIe stalls past Pass-1) |
| U2b: Fixed `max_fetch=2` (`u2_row_sc_f2`) | 3,800 | - | `-1.36%` | REJECTED (cold 2-row misses displaced hot admissions) |
| **U2c: Adaptive `fetch_frac=0.30, max=4`** vs U1b | 3,800 | - | **`+1.19%` `[-1.64, +3.89]` (25/40)** | **KEPT** (`dc/step 61.67 -> 59.54`, `-3.5%`) |
| **U3a: Pruned `32K+1K` FP8 Head + `int8` Codebooks** vs U1b | 3,800 | **93.8 tot** vs 88.4 tot | **`+7.26%` `[+3.41, +11.50]` (29/40)** | **KEPT** (draft head `20.8x` faster) |
| U3b: Full DFlash FP8 (`fc`/`qkv`/`o` + MLP) vs U2c+U3a | 3,800 | - | `-8.76%` | REJECTED (`+0.38 ms` Triton overhead, `-0.18 AL` on opencode) |
| **U3c: MLP-Only FP8 + `--moe-cache-auto`** vs U2c+U3a (`3,800`) | **4,093** | **95.0 / 101.8** vs 94.2 tot | **`+9.57%` `[+6.24, +13.05]` (32/40)** | **KEPT** (`+293` MoE slots, `AL 3.34` vs `3.33` BF16) |

#### 2. Strictly Same-Session Idle 4-Arm Controlled 278-Request Benchmark (`overnight_track1_clean_4arm.json`)

All four arms ran back-to-back on an idle RTX 4080 16 GB (`1,112` requests, `0` errors, greedy `temperature=0.0`, `--memory-ratio 0.86`, `1.81` to `2.01 GiB` free VRAM after CUDA graphs, zero WDDM spikes):

| Arm | Slots | Free VRAM | TTFT | Coding (78)<br/>*med / tot* | Diverse Single (100)<br/>*med / tot* | Diverse Multi (100)<br/>*med / tot* | **Grand Total (278)**<br/>*med / tot (E2E)* | vs. Plain LRU `[95% CI]` (Wins) | vs. `v3_h8_w512` `[95% CI]` (Wins) | `dc/step` | `AL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`plain_lru`** | 3,800 | 1.85 GiB | 2.284s | 76.2 / 76.8 | 76.6 / 79.2 | 73.7 / 74.7 | 75.7 / 76.9 *(49.9)* | baseline | - | - | 3.264 |
| **`v3_h8_w512`** | 3,800 | 1.81 GiB | 2.393s | 89.0 / 88.7 | 86.0 / 90.6 | 82.4 / 83.8 | 86.1 / 87.4 *(53.0)* | **`+14.29%` `[+12.99, +15.56]`** (249/278) | baseline | 46.97 | 3.259 |
| **`track1_3800`** | 3,800 | 2.01 GiB | 2.368s | 96.8 / 97.9 | 99.1 / 102.7 | 85.9 / 86.3 | **93.2 / 94.7** *(56.0)* | **`+26.05%` `[+24.27, +27.77]`** (**266/278**) | **`+10.76%` `[+9.27, +12.35]`** (**220/278**) | 42.45 (`-9.6%`) | 3.220 |
| **`track1_auto`** | **3,916** | 1.84 GiB | 2.406s | **101.2 / 102.4** | **101.9 / 103.3** | **87.5 / 87.8** | **96.4 / 96.5** *(56.3)* | **`+28.04%` `[+26.21, +29.91]`** (**268/278**) | **`+12.46%` `[+10.94, +14.10]`** (**226/278**) | **40.24** (`-14.3%`) | 3.180 |

*Per-bucket highlights (`track1_auto` vs `v3_h8_w512`): Coding `+17.69% [+14.71, +20.95]` (`75/78` wins; `107.6 med` on 1,024-tok builds, `126.5 med` on No-Harness, `97.9-98.8 tot` on OpenCode), Diverse Single `+15.07% [+12.67, +17.54]` (`88/100` wins; `177.9 med` on Math for `track1_3800` / `170.5 med` for `track1_auto`, `131.1 med` on Science), Diverse Multi `+5.78% [+3.53, +7.97]` (`63/100` wins; `91.5 med / 91.0 tot` MT-Bench, `81.7 med / 81.8 tot` WildBench Deep with zero WDDM spikes). Note: on headless Linux 16 GB, `--memory-ratio 0.88` expands `track1_auto` further to `~4,093` slots (`+30.5%` vs LRU).*

---

## 6. Recommended Serving Command (RTX 4080 16 GB, `v3_h8_w512` + Track 1 Lossless)

```bash
FREETOKEN_PIN_BUDGET_GB=44 \
FREETOKEN_SPEC_PREDICTOR=auto \
FREETOKEN_SPEC_PREFETCH=0 \
FREETOKEN_SPEC_EVICT=1 \
FREETOKEN_SPEC_EVICT_GLOBAL=1 \
FREETOKEN_SPEC_PREDICT_GRAPH=1 \
FREETOKEN_SPEC_AFTER_GRAPH=1 \
FREETOKEN_SPEC_TOKEN_GPU_TOPK=2048 \
FREETOKEN_SPEC_HYBRID_3WAY=1 \
FREETOKEN_SPEC_ADMIT_GATE=1 \
FREETOKEN_SPEC_ADMIT_MARGIN=0.0 \
FREETOKEN_SPEC_VICTIM_QUEUE=1 \
FREETOKEN_SPEC_CONF_STOP=0.0 \
FREETOKEN_SPEC_CONF_MIN_ROWS=1 \
FREETOKEN_NVFP4_SKIP_INACTIVE=1 \
FREETOKEN_OVERLAP_RESIDENT=1 \
FREETOKEN_SPEC_ROW_WEIGHT=1.0 \
FREETOKEN_SPEC_FETCH_SCRATCH=4 \
FREETOKEN_SPEC_SCRATCH_MIN_ROWS=2 \
FREETOKEN_SPEC_MAX_FETCH=4 \
FREETOKEN_SPEC_FETCH_FRAC=0.30 \
FREETOKEN_DFLASH_PRUNE_VOCAB=1 \
FREETOKEN_DFLASH_MLP_FP8=1 \
python -m freetoken.cli serve \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
  --memory-ratio 0.86 --num-pages 384 --max-seq-len-override 24576 \
  --ple-backend pinned --embed-weights host \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 --expert-load bounded --pretouch-host-banks \
  --moe-cache-scope unified --moe-cache-auto \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --speculative-algorithm dflash --speculative-num-steps 7 \
  --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

*(Use `--memory-ratio 0.86` on 16 GB Windows/WSL2 to keep `>=1.45 GiB` WDDM headroom; headless Linux 16 GB can use `0.88` for `~4,093` slots.)*

---

## 7. Completed Milestones & Next Ideas

- [x] **Combined `NowNet` + `FutureNet` & admission-gated prefetch tested** — proved negative (`-10.1%` at 88.9% precision) under `hybrid f=2`; prefetch stays OFF.
- [x] **Longer-horizon `FutureNet` (`future_steps=8`) + CosineAnnealingLR + Round-3 `9k`-trace scaling** — validated offline and across `278` live zero-leakage coding/non-coding single-turn & multi-turn requests; promoted **`v3_h8_w512`** (`+4.65%` live vs `w=1024`, lower `dc/step` than `v2_h8` on `10/11` buckets).
- [x] **Belady discounted next-use study (`arXiv:2611.15842`)** — solved flat `h=16` offline (`107.84 -> 105.84`), edged `dc/step` (`46.86` vs `47.21`), but trailed `-1.85%` on idle Fast40; kept `v3_h8_w512`.
- [x] **Track 1 (100% Lossless Basalt + Augur Systems Stack)** — shipped NVFP4 3-way overlap, row-aware `fetch_scratch`, adaptive 30% fetch cap, `32K+1K` pruned FP8 DFlash2 head, `int8` codebooks, and MLP-only FP8 drafter (`96.4 med / 96.5 tot`, `+28.04%` vs Plain LRU / `+12.46%` vs `v3_h8_w512`, `268/278` wins; `+10.76%` / `220/278` wins at identical pinned `3,800` slots, zero WDDM spikes at `--memory-ratio 0.86`). Credits to [Basalt](https://github.com/jesdga95/basalt) (MIT) for the `bus_by_rows`, `fetch_scratch`, adaptive fetch ratio, and pruned Qwen4 draft vocab designs.
- [x] **Native Hugging Face `FREETOKEN_SPEC_PREDICTOR=auto` loading** - `RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor` hosts `v3_h8_w512_base.pt` (DFlash2 default), `v3_h8_w1024_base.pt`, and `v2_h8_base.pt` (plus MTP defaults `nvfp4_v9_C_ft_pair_g085_w512` for stock NVFP4, `v1_scratch` for ThinkingCap NVFP4, and `v3_mtp_scratch_h8_w512` for FP8).
- [x] **Benchmark Suite v2 (`Coding-102` Per-Harness Primary + `General-200` Guardrail)** - See [`docs/benchmark-protocol.md`](benchmark-protocol.md) for the updated Suite v2 evaluation contract and [`docs/qwen4-fp8-benchmarks.md`](qwen4-fp8-benchmarks.md#11-benchmark-suite-v2-retroactive-per-section-audit--live-coding-102-baselines-dec-18-2026) for retroactive per-section 278-req 95% CIs and the first live `Coding-102` per-harness baselines on `Qwen4-FP8` and `Qwen4-NVFP4` (`1207` MTP).
- [ ] **Track 2 (Opt-In Compact Weights / Non-Lossless Flag)** - optional calibrated NVFP4 / reduced-precision expert or KV modes behind explicit opt-in flags, keeping Track 1 using checkpoint expert weights without additional expert quantization or dropping by default.
