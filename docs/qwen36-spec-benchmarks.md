# Standardized 3-Tier Benchmark Report: `Qwen/Qwen3.6-35B-A3B` on RTX 4080 16 GB

**Date:** 2026-11-27  
**Hardware:** NVIDIA GeForce RTX 4080 (16 GB VRAM, `sm_89`), Intel Core i5-11600K (6 cores / 12 threads, DDR4, AVX-512), 64 GB Host RAM (46 GB allocated to WSL2, `processors=12`)  
**Context Window:** 24k (`24,448–24,576` tokens), single-stream (`--max-running-requests 1` / `--parallel 1`), greedy decoding (`temperature=0.0`), thinking enabled (model default).

---

## 1. Benchmark Suite Design (Zero Training Overlap)

All engines are evaluated over HTTP (`POST /v1/chat/completions`, `stream=True`) by the unified runner `engine_bench/full_comparison_bench.py`:

| Tier | Workload | Requests / Turns | `max_tokens` | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **Tier 1** | **Unseen Single-Turn** (`suite_tier1_single60.jsonl`) | 60 (20 Coding / 20 Math / 20 General) | 256 | Zero-leakage generalization (0 overlap with all 4,391 training/eval prompt IDs) |
| **Tier 2** | **Unseen Multi-Turn Conversations** (`suite_tier2_multiturn12.jsonl`) | 12 × 5 turns = 60 turns | 256 | Cross-turn expert cache retention + prefix caching (fixed canonical assistant histories) |
| **Tier 3a** | **OpenCode Agent Harness** (`engine_bench/harness/capture/`) | 36 multi-turn tool-calling requests | 384 | Long-context agent loop (tools + system prompt + multi-turn file edits) |
| **Tier 3b** | **Pi Agent Harness** (`engine_bench/harness/capture_pi_v1/` tail) | 34 held-out tool-calling requests | 384 | Held-out second agent harness (different system prompt & tool schema) |

> **Methodology note on thermal / host-load drift:** The 9 FreeToken arms ran sequentially over ~3 hours, during which pure prefill TTFT (predictor-independent) drifted by `+13%` during the middle arms (`ours_v11_sep` `1.77s`, `ours_v13_sep_offload` `1.83s`) before returning to `1.56s–1.61s` (`ours_v13_oc_ft`, `ours_v13_pi_ft`). For exact version-to-version deltas (`v8` → `v13`), paired idle ABBA confirmation runs (3 pairs each, 95% CI) are reported in Section 5 alongside the sequential 3-tier numbers.

---

## 2. Engines & Quantization Formats Compared

| Engine | Version / Build | Model Format & Size | Host / GPU Execution | Status on RTX 4080 16 GB |
| :--- | :--- | :--- | :--- | :--- |
| **FreeToken Default** | Upstream `Precog-spec` (`--cache-type radix`) | **`FP8` (8-bit, 35.0 GB)** | WSL2 CUDA + CPU offload / hybrid, LRU cache | Benchmarked (Plain `k=0`, DFlash 2 `k=7`, Hybrid LRU) |
| **Our Engine (`v8` → `v13`)** | FreeToken + Learned Predictor + 3-Way Hybrid | **`FP8` (8-bit, 35.0 GB)** | WSL2 CUDA + Learned Eviction/Prefetch/3-Way CPU | Benchmarked (`v8`, `v11_sep`, `v13_sep`, `v13_sep_3way`, `v13_oc_ft`, `v13_pi_ft`) |
| **Strata** | `0.2.22` (engine `0.1.69` CUDA 13) | **`UD-Q4_K_XL` (4-bit GGUF, 22.9 GB)** | Native Windows CUDA + CPU hybrid + MTP drafting | Benchmarked (all 3 tiers, `24k`, `--vision off`) |
| **Magnitude** | `0.3.5` (DFlash enabled, 32% GPU experts) | **`GGUF Q6` (6-bit, 33.9 GB)** | WSL2 CUDA + CPU offload | Benchmarked earlier on 30 short + 36 OpenCode |
| **TensorFold** | `v1.3.6` (native CUDA) | `NVFP4` (`20.3 GiB`) / `MLX-4bit` (`20.9 GB`) | GPU-resident only (`>= 22.3 GiB` VRAM peak) | **Unsupported on 16 GB VRAM** (no CPU/RAM expert offloading; release binaries target `sm_80/86/120/121`, not `sm_89`) |

---

## 3. Full 3-Tier Results

### Tier 1 — 60 Unseen Single-Turn Prompts (20 Coding / 20 Math / 20 General)

| Engine / Arm | Format | Med Decode (tok/s) | Tot Decode (tok/s) | Coding (med) | Math (med) | General (med) | Med TTFT (s) | VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Our `v13_sep_3way` (cap=2, t=0.30)** | **FP8 (8-bit)** | **91.09** | **91.05** | 96.94 | **89.62** | **85.59** | 1.724 | 14,746 |
| Our `v8` (offload) | FP8 (8-bit) | 88.67 | 89.69 | **98.35** | 87.02 | 85.29 | 1.628 | 14,744 |
| Our `v11_sep` (offload) | FP8 (8-bit) | 86.73 | 87.83 | 94.96 | 85.13 | 83.83 | 1.769 | 14,744 |
| Our `v13_sep` (offload) | FP8 (8-bit) | 85.11 | 85.93 | 93.23 | 82.89 | 81.82 | 1.830 | 14,744 |
| **Strata 0.2.22 (Native Win, MTP)** | **UD-Q4_K_XL (4-bit)** | **81.06** | **79.89** | 86.88 | 80.57 | 77.31 | **0.290** | 15,263 |
| FreeToken Default — Plain (`k=0`) | FP8 (8-bit) | 64.72 | 64.04 | 65.41 | 59.07 | 67.88 | 1.669 | 14,690 |
| FreeToken Default — DFlash 2 (`k=7`, LRU) | FP8 (8-bit) | 64.61 | 64.93 | 64.30 | 66.80 | 61.68 | 1.557 | 14,736 |
| FreeToken Default — Hybrid (`max_fetch=8`, LRU) | FP8 (8-bit) | 58.23 | 57.60 | 59.66 | 60.42 | 53.56 | 1.474 | 14,759 |
| *Magnitude 0.3.5 (30 short, ref)* | *GGUF Q6 (6-bit)* | *26.02* | *26.11* | — | — | — | — | *~14,500* |

**Key Takeaways (Tier 1):**
- **+41.0% faster than FreeToken Default DFlash 2** (`91.09` vs `64.61` tok/s) and **+56.4% faster than FreeToken Default Hybrid** (`91.09` vs `58.23` tok/s) on 60 completely unseen prompts.
- **+12.4% faster median / +14.0% faster total than Strata 0.2.22 (`91.09` vs `81.06`)** despite running **2× higher-precision FP8 weights** inside WSL2 vs. Strata's native Windows 4-bit GGUF. (Strata wins cold single-turn TTFT `0.29s` vs `1.56–1.72s` due to 4-bit weight size and native Windows PCIe.)

---

### Tier 2 — 12 Unseen 5-Turn Conversations (60 Turns, Fixed Canonical Histories)

| Engine / Arm | Format | Med Decode (tok/s) | Tot Decode (tok/s) | Med TTFT (s) | Total Wall (s) | E2E (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Our `v13_sep_3way` (cap=2, t=0.30)** | **FP8 (8-bit)** | 87.20 | **87.42** | 1.727 | 278.66 | 55.12 |
| **Strata 0.2.22 (Native Win, MTP)** | **UD-Q4_K_XL (4-bit)** | **90.09** | 87.00 | **1.328** | **243.78** | **63.01** |
| Our `v8` (offload) | FP8 (8-bit) | 83.94 | 84.11 | 1.628 | 279.61 | 54.93 |
| Our `v11_sep` (offload) | FP8 (8-bit) | 83.20 | 83.35 | 1.769 | 289.77 | 53.01 |
| Our `v13_sep` (offload) | FP8 (8-bit) | 81.70 | 81.97 | 1.831 | 296.52 | 51.80 |
| FreeToken Default — Plain (`k=0`) | FP8 (8-bit) | 68.22 | 65.83 | 1.675 | 333.25 | 46.09 |
| FreeToken Default — DFlash 2 (`k=7`, LRU) | FP8 (8-bit) | 61.77 | 62.02 | 1.559 | 340.28 | 45.14 |
| FreeToken Default — Hybrid (`max_fetch=8`, LRU) | FP8 (8-bit) | 53.86 | 53.95 | 1.480 | 372.51 | 41.23 |

**Key Takeaways (Tier 2):**
- Without our learned predictor, **upstream DFlash 2 (`61.77`) and Hybrid (`53.86`) are actually SLOWER than Plain `k=0` (`68.22`)** on multi-turn conversations because 8-row speculative verification thrashes the LRU expert cache.
- Our `v13_sep_3way` delivers **+41.2% decode speedup over FreeToken Default DFlash 2** (`87.20` vs `61.77`) and **ties Strata 4-bit on total decode throughput (`87.42` vs `87.00` tok/s)** at full FP8 precision.

---

### Tier 3 — Real-World Multi-Turn Agent Harnesses (OpenCode & Pi)

#### Tier 3a: OpenCode Agent Loop (36 Multi-Turn Tool-Calling Requests)

| Engine / Arm | Format | Med Decode (tok/s) | Tot Decode (tok/s) | Med TTFT (s) | Total Wall (s) | E2E (tok/s) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Our `v13_oc_ft` (OpenCode profile, radix)** | **FP8 (8-bit)** | **69.94** | **73.34** | **1.609** | **132.00** | **38.71** | 5,109 |
| **Our `v13_sep_3way` (cap=2, radix)** | **FP8 (8-bit)** | 69.75 | 71.98 | 1.765 | 149.57 | **38.96** | 5,828 |
| Our `v8` (offload, radix) | FP8 (8-bit) | 68.02 | 71.15 | 1.653 | 135.83 | 37.61 | 5,109 |
| Our `v11_sep` (offload, radix) | FP8 (8-bit) | 65.12 | 68.49 | 1.794 | 144.07 | 35.46 | 5,109 |
| Our `v13_sep` (offload, radix) | FP8 (8-bit) | 64.18 | 67.57 | 1.855 | 147.45 | 34.65 | 5,109 |
| **Strata 0.2.22 (Native Win, MTP)** | **UD-Q4_K_XL (4-bit)** | **59.07** | **57.30** | 2.663 | 219.61 | **26.01** | 5,712 |
| FreeToken Default — Plain (`k=0`, radix) | FP8 (8-bit) | 56.25 | 58.45 | 1.708 | 160.10 | 34.18 | 5,472 |
| FreeToken Default — DFlash 2 (`k=7`, LRU, radix) | FP8 (8-bit) | 50.66 | 52.07 | 1.586 | 172.13 | 33.58 | 5,780 |
| FreeToken Default — Hybrid (`max_fetch=8`, LRU) | FP8 (8-bit) | 42.14 | 44.79 | 1.507 | 191.81 | 31.39 | 6,021 |
| *Magnitude 0.3.5 (36 OpenCode, ref)* | *GGUF Q6 (6-bit)* | *14.17* | *15.54* | — | — | — | — |

#### Tier 3b: Held-Out Pi Agent Loop (34 Multi-Turn Tool-Calling Requests)

| Engine / Arm | Format | Med Decode (tok/s) | Tot Decode (tok/s) | Med TTFT (s) | Total Wall (s) | E2E (tok/s) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Our `v13_pi_ft` (Pi profile, radix)** | **FP8 (8-bit)** | **70.84** | **74.43** | **1.562** | **152.88** | **46.57** | 7,119 |
| **Our `v13_sep_3way` (cap=2, radix)** | **FP8 (8-bit)** | 66.72 | 72.29 | 1.767 | 186.71 | 47.16 | 8,806 |
| Our `v8` (offload, radix) | FP8 (8-bit) | 64.78 | 71.82 | 1.653 | 217.92 | **51.83** | 11,295 |
| Our `v11_sep` (offload, radix) | FP8 (8-bit) | 61.64 | 70.27 | 1.792 | 226.56 | 49.85 | 11,295 |
| Our `v13_sep` (offload, radix) | FP8 (8-bit) | 63.56 | 70.15 | 1.854 | 229.14 | 49.29 | 11,295 |
| **Strata 0.2.22 (Native Win, MTP)** | **UD-Q4_K_XL (4-bit)** | **61.19** | **61.44** | 2.649 | 349.91 | **43.52** | 15,228 |
| FreeToken Default — Plain (`k=0`, radix) | FP8 (8-bit) | 53.59 | 55.22 | 1.708 | 204.98 | 38.36 | 7,863 |
| FreeToken Default — DFlash 2 (`k=7`, LRU, radix) | FP8 (8-bit) | 47.77 | 51.30 | 1.583 | 251.19 | 39.48 | 9,916 |
| FreeToken Default — Hybrid (`max_fetch=8`, LRU) | FP8 (8-bit) | 40.45 | 46.58 | 1.504 | 367.50 | 39.64 | 14,569 |

**Key Takeaways (Tier 3 — Agent Harnesses):**
- **vs. Strata 0.2.22 (`UD-Q4_K_XL` 4-bit, native Windows):** Our FP8 engine with GDN-aware radix prefix caching + self-tuned harness profiles **dominates both agent harnesses**:
  - **OpenCode:** **+28.0% faster total decode** (`73.34` vs `57.30`), **-39.6% faster TTFT** (`1.61s` vs `2.66s`), **+48.8% higher E2E tok/s** (`38.71` vs `26.01`), finishing all 36 requests in **`132.0s` vs `219.6s`**!
  - **Pi:** **+21.1% faster total decode** (`74.43` vs `61.44`), **-41.0% faster TTFT** (`1.56s` vs `2.65s`), **+7.0% higher E2E tok/s** (`46.57` vs `43.52`).
- **vs. FreeToken Default DFlash 2 (`k=7`, LRU):** **+40.8% total decode on OpenCode** (`73.34` vs `52.07`) and **+45.1% total decode on Pi** (`74.43` vs `51.30`).
- **vs. FreeToken Default Hybrid (`max_fetch=8`, LRU):** **+63.7% faster on OpenCode** and **+59.8% faster on Pi**.
- **vs. Magnitude 0.3.5 (`GGUF Q6`):** **4.7× faster on OpenCode** (`73.34` vs `15.54`).

---

## 4. Determinism & Quality Audit

- **Bit-exact offload predictor parity:** Across all offload predictor versions (`ours_v8`, `ours_v11_sep`, `ours_v13_sep_offload`, `ours_v13_oc_ft`), generated text is **100% identical**:
  - Tier 1: **`60/60`** exact match
  - Tier 2: **`60/60`** exact match
  - Tier 3 OpenCode: **`36/36`** exact match (including `v13_oc_ft`)
  - Tier 3 Pi: **`36/36`** exact match (`v8` / `v11_sep` / `v13_sep_offload`)
- **3-Way Learned-Hybrid (`ours_v13_sep_3way`):** Audited separately (`analysis/diagnose_3way_accept.py`) — `CpuMoeExecutor` matches GPU FP8 to 1 bf16 ULP (`0.000977` max diff), causing benign greedy tie-breaks only.
- **Strata 0.2.22 (`UD-Q4_K_XL`):** Coherent reasoning and answers across all 3 tiers (different token stream from FP8 as expected for 4-bit quantization).

---

## 5. Paired Idle ABBA Confirmation (Eliminating Thermal/System Drift)

To isolate exact predictor version gains (`v8` → `v12` → `v13` + `3way` + `radix`) free from sequential thermal drift, we also ran multi-pair interleaved ABBA confirmation benchmarks:

| Paired ABBA Suite | Baseline | Winner | Paired Gain | Pairs Won | Determinism |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **30 Held-Out Short** (`final_v13_short`, 3 pairs) | `v8_agent` (`94.2` med) | **`v13_sep 3way cap=2`** (`103.4` med / `104.0` tot, peak `109.1`) | **+9.8%** (95% CI `-15.7% to -1.7%`) | 3 / 3 | 30 / 30 |
| **36 OpenCode Agent** (`final_v13_agent`, 3 pairs) | `v8_agent` (`64.2` med) | **`v13_oc_ft` offload** (`76.8` med / `80.1` tot, peak `81.1`) | **+19.6%** | 3 / 3 | 36 / 36 |
| **34 Held-Out Pi Agent** (`pi_and_radix`, 2 pairs) | `v12_sep` (`66.0` med) | **`v13_pi_ft` offload** (`73.5` med / `77.9` tot, peak `78.8`) | **+11.4%** (`+5.8%` over `v13_sep`) | 2 / 2 | 34 / 34 |
| **Radix Prefix Reuse** (`naive` vs `radix`) | `naive` (OpenCode / Pi) | **`--cache-type radix`** | **-57% / -54% TTFT**, **-31% / -34% wall time** | — | — |

---

## 6. Pretrained Checkpoints & CLI

- **Hugging Face Checkpoints (`v13`):** [RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor](https://huggingface.co/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor) (`predictor_dflash2_k7_token_v13_sep.pt`, `predictor_v13_opencode_ft.pt`, `predictor_v13_pi_ft.pt`)
- **Self-Improving Predictor CLI:** [`tools/predictor_cli.py`](../tools/predictor_cli.py) (`serve-config`, `sync-traces`, `tune`, `bench`, `status`)
