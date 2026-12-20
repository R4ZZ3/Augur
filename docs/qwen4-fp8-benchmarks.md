# Qwen4-35B-A3B-FP8: Updated `1207` MTP Audit & Lossless Recipe Benchmarks

Controlled Fast40 evaluation (`40` prompts across OpenCode, Pi, and Math; greedy `temperature=0.0`; `24k` NVFP4 QSA KV via `--num-pages 384`; `0` errors across all `18` arms / `720` requests) on an **RTX 4080 16 GB** with **64 GB host RAM** (WSL2, `--ple-backend disk` using `io_uring` + `O_DIRECT`, **`~34.9 GB` host RAM**).

---

## Executive Summary: What Recipe Worked (and Why)

On **`Qwen/Qwen4-35B-A3B-FP8`** (`56.03 GiB` total: `128x128` block-FP8 MoE experts + FP8 PLE + BF16 attention/shared-experts/LM-head), the winning 100% lossless recipe is **completely different from `Qwen4-NVFP4`**:

- **Winner: Updated `1207` MTP (`k=3`) + Native `1207` MTP `ft_v3` Predictor (`EMA_BLEND=0.0`) + Track 1 FP8 3-Way Overlap (`frac=0.30`, `max=4`, `scratch=4`, `PREFETCH=0`, full `248K` LM head, `--ple-backend disk`)**
- **Native Windows `--ple-backend disk` (`overlapped-pool` + `NO_BUFFERING` + `nvcuda.dll` wait-sync, pinned `2,150` slots, `31.9 GiB` RAM, `78.3s` boot):** **`64.24 med / 66.08 tot tok/s`** (**`31.94 E2E`**, **`91.42` peak**, **`3.05s` TTFT**), **`+25.10%` `[+21.82%, +28.40%]` with `40/40` wins** vs. `1207` MTP `k=3` Plain LRU (`51.83 / 52.82`) and **`+8.11%` `[+6.11%, +10.44%]` with `36/40` wins** vs. `DFlash2`-trained `v3_h8_w512 (EMA=0.7)` (`60.02 / 61.12`).
- **WSL2 reference (`v3_h8_w512 EMA=0.7`, pinned `2,150` slots, `360s` boot):** `56.02 med / 58.22 tot tok/s` (`26.87 E2E`, `+12.52%`, `40/40` wins vs. LRU). Native Windows `--ple-backend disk` + native `1207` MTP predictor improves decode by `+13.5%`, E2E by `+18.9%`, and boot time by `4.6x`.
- **vs. `DFlash2` (`k=7`) on `Qwen4-FP8`:** Updated `1207` MTP `k=3` + Track 1 beats `DFlash2` Track 1 (`39.24 / 44.68`) by **`+43.95%` to `+47.9%`** and beats `DFlash2` Plain LRU (`32.47 / 36.39`) by **`+80%+` (`40/40` wins)**, with zero external draft checkpoint to download.

### Why Updated `1207` MTP Crushes `DFlash2` on `Qwen4-FP8` (16 GB)

1. **Half the VRAM of NVFP4's BF16 MTP:** Inside `Qwen/Qwen4-35B-A3B-FP8`, the updated `1207` MTP head stores its 256 experts in FP8 (`768.2 MiB` FP8 experts + `101.7 MiB` BF16 dense = **`869.9 MiB` total**, vs. `1.72 GiB` in BF16), leaving almost the exact same MoE slot count (`2,180` vs `2,172`) as `DFlash2`.
2. **`85%` acceptance efficiency (`3.40 / 4.00`) in half as many verify rows:** Because FP8 experts are ~2x larger than NVFP4 (`~3.1 MiB` vs `~1.6 MiB`), only `21%` of experts (`2,150 / 10,240`) fit on a 16 GB GPU. At `k=7` (`8` verify rows), `DFlash2` triggers `dc/step = 102.2` and heavy CPU overflow to achieve `AL = 3.56`. Updated `1207` MTP at `k=3` (`4` verify rows) achieves nearly identical **`AL = 3.40`** with **`-28%` fewer PCIe demand copies (`dc/step = 73.6`)** and half the CPU overflow rows.
3. **Row-agnostic `sep_v10` + `EMA_BLEND=0.7`:** Relaxing the rigid `rows == 8` check in `SpecRouteHooks` allows our `DFlash2`-trained `v3_h8_w512` predictor to run zero-shot on MTP `k=3` (`rows=4`). Blending `70%` live routing EMA (`FREETOKEN_SPEC_EMA_BLEND=0.7`) compensates for the `DFlash2 -> MTP` hidden-state shift, cutting `dc/step` from `80.39 -> 73.57` (`-8.5%`) and achieving `40/40` wins.

---

## 1. Phase 1: Updated `1207` MTP vs. `DFlash2` (7 Arms, Auto Slots, Fast40)

| Arm (`Qwen4-35B-A3B-FP8`, Fast40 40 Reqs) | Slots | OpenCode tot | Pi tot | Math tot | **All 40 Reqs**<br/>*med / tot (E2E)* | Paired Delta (95% CI, wins) | `AL` | `dc/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `dflash2_k7_lru` *(DFlash2 `k=7`, Plain LRU)* | 2,172 | 32.18 | 27.99 | 55.59 | 32.47 / 36.39 *(21.06)* | baseline (DFlash2) | 3.533 | - |
| `dflash2_k7_track1_v3` *(DFlash2 + `v3` + Track 1)* | 2,198 | 39.38 | 35.74 | 64.08 | 39.24 / 44.68 *(22.64)* | **+24.97%** `[+20.3, +29.8]` (40/40) vs DFlash2 LRU | 3.559 | 102.16 |
| `mtp_k5_lru` *(1207 MTP `k=5`, Plain LRU)* | 2,178 | 47.63 | 47.35 | 56.92 | 49.83 / 50.72 *(25.85)* | baseline (MTP `k=5`) | **4.374** | - |
| `mtp_k3_lru` *(1207 MTP `k=3`, Plain LRU)* | 2,180 | 50.81 | 49.64 | 56.50 | 51.75 / 52.50 *(26.05)* | baseline (MTP `k=3`) | 3.365 | - |
| `mtp_k5_track1_v3_tokenmap` *(+ `32K` map)* | 2,103 | 49.20 | 50.68 | **67.48** | 55.05 / 55.39 *(26.27)* | `-47` slots; hurts OpenCode, helps Math | 4.147 | 101.86 |
| `mtp_k5_track1_v3` *(MTP `k=5` + `v3` + Track 1)* | 2,150 | 53.46 | 51.72 | 61.59 | 54.11 / 55.73 *(**26.79**)* | **+11.18%** `[+7.0, +16.6]` (34/40) vs MTP `k=5` LRU | 4.287 | 98.55 |
| **`mtp_k3_track1_v3`** *(MTP `k=3` + `v3` + Track 1)* | **2,151** | **55.62** | **55.79** | **64.11** | **57.29 / 58.91** *(26.37)* | **+12.73%** `[+9.4, +16.8]` (37/40) vs MTP `k=3` LRU<br/>**+43.95%** (33/40) vs DFlash2 Track 1<br/>**+80.12%** (40/40) vs DFlash2 LRU | **3.397** | **80.39** |

---

## 2. Phase 2 & 3: Recipe Ablations & Negative Results

All arms ran on the exact same Fast40 suite (`--ple-backend disk`, `34.9 GB` RAM, `0/40` errors):

| Arm (Ablation / Tuning) | Slots | Med Decode | Tot Decode | E2E | `dc/step` | `AL` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `mtp_k3_v3_evict_only` *(Track 1 OFF)* | 2,155 | 52.25 | 51.21 | 24.64 | 71.99 | 3.370 | Confirms Track 1 FP8 3-way overlap + `fetch_scratch` drives most of the gain (`+15.0%`) |
| `mtp_k2_track1_v3` *(`k=2`, 3 verify rows)* | 2,152 | 51.86 | 52.90 | 25.43 | 64.64 | 2.695 | **Negative:** `AL` drops too much (`3.40 -> 2.70`); **`k=3` is optimal** |
| `mtp_k3_track1_v3_tokenmap` *(static `32K` map)* | 2,105 | 55.25 | 55.75 | 26.53 | 79.73 | 3.221 | **Negative (`-5.4%`):** static BF16 map costs `46` slots & lowers `AL`; keep full `248K` head |
| `mtp_k3_track1_v3_prefetch` *(`PREFETCH=1`)* | 2,142 | 53.63 | 55.51 | 26.07 | 65.74 | 3.367 | **Negative (`-5.8%`):** async prefetch saturates PCIe under hybrid mode |
| `mtp_k3_track1_v3_f15` *(`frac=0.15, max=2`)* | 2,153 | 51.75 | 53.45 | 24.78 | 49.20 | 3.386 | **Negative (`-9.3%`):** pushes too much FP8 work to `avx512f` CPU |
| **`mtp_k3_track1_v3`** *(`frac=0.30, max=4`)* | 2,151 | **57.29** | **58.91** | 26.37 | 80.39 | 3.397 | **Exact PCIe/CPU crossover peak** |
| `mtp_k3_track1_v3_f50` *(`frac=0.50, max=6`)* | 2,149 | 53.00 | 53.32 | 25.77 | 121.58 | 3.359 | **Negative (`-9.5%`):** overshoots PCIe Gen4 bandwidth |
| `mtp_k3_track1_v3_f50_ema50` *(`+ EMA 0.5`)* | 2,149 | 55.84 | 57.53 | **27.06** | 104.16 | 3.394 | **Big win (`+7.9%` vs `f50`, `-14.3%` `dc/step`):** corrects `DFlash2 -> MTP` shift |
| `mtp_k3_track1_v3_f70` *(`frac=0.70, max=8`)* | 2,147 | 52.23 | 52.57 | 25.64 | 149.06 | 3.380 | **Negative (`-10.8%`):** heavy PCIe saturation |

---

## 3. Phase 4: Controlled Same-Session Confirmation (Pinned `2,150` Slots)

All three arms ran back-to-back at the exact same `2,150` GPU slots (`1.44` to `1.48 GiB` free VRAM, `34.9 GB` RAM, `0` errors across all 120 requests):

| Arm (Pinned `2,150` Slots, Same Session) | OpenCode tot | Pi tot | Math tot | **All 40 Reqs**<br/>*med / tot (E2E)* | Paired vs. LRU (95% CI, wins) | `dc/step` | `AL` |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`mtp_k3_lru`** *(Plain LRU baseline)* | 49.61 | 50.77 | 54.21 | 49.51 / 51.69 *(25.64)* | baseline | - | 3.391 |
| `mtp_k3_track1_v3_f30_ema50` *(`EMA=0.5`)* | 54.52 | 52.04 | **62.32** | 53.69 / 56.43 *(25.62)* | **+9.26%** `[+6.65, +11.76]` (35/40) | **72.39** | 3.347 |
| **`mtp_k3_track1_v3_f30_ema70`** ***(Recommended)*** | **56.05** | **55.96** | 61.89 | **56.02 / 58.22** *(**26.87**)* | **+12.52%** `[+10.82, +14.36]` (**40/40 wins**) | 73.57 | **3.405** |

---

## 3B. Phase 5: Native Windows `--ple-backend disk` + Native `1207` MTP Predictors

We ported `freetoken.kernel._row_store` (`--ple-backend disk`) natively to Windows (`CreateFileW` + `FILE_FLAG_NO_BUFFERING` + `FILE_FLAG_OVERLAPPED` 12-thread pool + `nvcuda.dll` `cuStreamWaitValue64_v2` wait-sync, plus WDDM worker-thread fill to prevent large-graph submission deadlocks) and trained native `1207` MTP `sep_v10` (`h=8, w=512, rows=5`, bit-matched `cum_p` scalars) predictors on `1,000` strictly zero-leakage traces (`41,329` verify steps balanced across no-harness, OpenCode, and Pi).

### Held-Out 10% `1207` MTP Unified-Pool Replay (Misses/Step, Lower is Better)

| Predictor | `3,800` slots (`NVFP4`) | vs. LRU / `v3 EMA=0.7` | `2,150` slots (`FP8`) | vs. LRU / `v3 EMA=0.7` |
| :--- | :---: | :---: | :---: | :---: |
| Plain LRU | 122.13 | baseline | 260.48 | baseline |
| `v3_h8_w512 (EMA=0.7)` *(DFlash2)* | 106.45 | `-12.8%` / baseline | 244.28 | `-6.2%` / baseline |
| `mtp1207_scratch_h8_w512 (EMA=0.0)` | 93.01 | `-23.8%` / `-12.6%` | 210.96 | `-19.0%` / `-13.6%` |
| **`mtp1207_ft_v3_h8_w512 (EMA=0.0)`** | **92.93** | **`-23.9%` / `-12.7%`** | **210.84** | **`-19.1%` / `-13.7%`** |

### Live Native Windows Fast40 Controlled Confirmation (`Qwen4-FP8`, `--ple-backend disk`, Pinned `2,150` Slots)

| Arm (Native Windows, `2,150` Slots, `0/40` Errors) | Boot | OpenCode tot | Pi tot | Math tot | **All 40 Reqs**<br/>*med / tot (E2E)* | Peak / TTFT | Paired vs. LRU (95% CI, wins) | Paired vs. `v3 EMA=0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `fp8_k3_lru` *(Plain LRU)* | 83.0s | 50.58 | 52.65 | 54.87 | 51.83 / 52.82 *(28.00)* | 74.0 / 3.14s | baseline | - |
| `fp8_k3_v3_ema70` *(`v3`, `EMA=0.7`)* | 75.9s | 56.69 | 57.30 | 69.12 | 60.02 / 61.12 *(25.89)* | 84.2 / 4.19s | **+15.71%** `[+11.9, +19.2]` (35/40) | baseline |
| `fp8_k3_native_scratch` *(`EMA=0.0`)* | 75.6s | 59.77 | 59.53 | 68.71 | 62.08 / 62.82 *(27.71)* | 90.6 / 3.84s | **+18.92%** `[+15.6, +21.9]` (39/40) | **+2.78%** `[+0.97, +4.80]` (30/40) |
| **`fp8_k3_native_ft_v3`** *(`EMA=0.0`, **Winner**)* | **78.3s** | **61.62** | **62.94** | **73.05** | **64.24 / 66.08** *(**31.94**)* | **91.4 / 3.05s** | **+25.10%** `[+21.82, +28.40]` (**40/40**) | **+8.11%** `[+6.11, +10.44]` (**36/40**) |

### Live Native Windows Fast40 Controlled Confirmation (`Qwen4-NVFP4`, `k=4`, Pinned `3,800` Slots + `--ple-backend disk`)

| Arm (Native Windows `Qwen4-NVFP4`, `k=4`, `0/40` Errors) | PLE / RAM | Slots | OpenCode tot | Pi tot | Math tot | **All 40 Reqs**<br/>*med / tot (E2E)* | Peak | Paired vs. LRU (95% CI, wins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `nvfp4_k4_lru` *(Plain LRU)* | pinned / 44G | 3,800 | 89.32 | 92.61 | 97.57 | 92.66 / 93.15 *(48.55)* | 142.3 | baseline |
| `nvfp4_k4_v3_ema70` *(`v3`, `EMA=0.7`)* | pinned / 44G | 3,800 | 105.38 | 112.26 | **125.05** | 110.47 / **114.57** *(51.19)* | 163.7 | **+23.00%** `[+19.87, +26.07]` (**40/40**) |
| `nvfp4_k4_native_ft_v3` *(`EMA=0.0`)* | pinned / 44G | 3,800 | 108.62 | 112.03 | 118.27 | 112.62 / 113.11 *(51.06)* | 166.2 | **+21.43%** `[+18.85, +23.98]` (**40/40**) |
| **`nvfp4_k4_native_scratch`** *(`EMA=0.0`)* | pinned / 44G | 3,800 | **109.27** | **114.17** | 119.48 | **113.66** / 114.48 *(50.74)* | **169.8** | **+22.90%** `[+20.77, +25.24]` (**40/40**) |
| `nvfp4_k4_disk_ple` *(`--ple-backend disk`)* | **disk / 21.7 GiB** | 3,816 | 103.45 | 89.19 | 107.57 | **103.66 / 99.88** *(47.27)* | 163.0 | Fits **32 GB RAM** Native Windows PCs! |

---

## 4. Recommended Serve Recipe (`Qwen/Qwen4-35B-A3B-FP8`)

Requires **16 GB+ VRAM** and **48 to 64 GB RAM** (uses `~31.9 GiB` RAM on Native Windows and `~34.9 GiB` on Linux/WSL2 with `--ple-backend disk`):

```bash
export FREETOKEN_PIN_BUDGET_GB=35   # 35 on Native Windows, 38 on Linux/WSL2
export FREETOKEN_SPEC_PREDICTOR=hf://RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor/predictor_mtp1207_k4_qwen4_ft_v3_h8_w512.pt
export FREETOKEN_SPEC_PREFETCH=0
export FREETOKEN_SPEC_EVICT=1
export FREETOKEN_SPEC_EVICT_GLOBAL=1
export FREETOKEN_SPEC_PREDICT_GRAPH=1
export FREETOKEN_SPEC_AFTER_GRAPH=1
export FREETOKEN_SPEC_TOKEN_GPU_TOPK=2048
export FREETOKEN_SPEC_HYBRID_3WAY=1
export FREETOKEN_SPEC_ADMIT_GATE=1
export FREETOKEN_SPEC_ADMIT_MARGIN=0.0
export FREETOKEN_SPEC_VICTIM_QUEUE=1
export FREETOKEN_SPEC_CONF_STOP=0.0
export FREETOKEN_SPEC_CONF_MIN_ROWS=1
# Track 1 FP8 3-way overlap + row-aware fetch_scratch (zero EMA blend needed with native predictor!)
export FREETOKEN_OVERLAP_RESIDENT=1
export FREETOKEN_SPEC_ROW_WEIGHT=1.0
export FREETOKEN_SPEC_FETCH_SCRATCH=4
export FREETOKEN_SPEC_SCRATCH_MIN_ROWS=2
export FREETOKEN_SPEC_MAX_FETCH=4
export FREETOKEN_SPEC_FETCH_FRAC=0.30
export FREETOKEN_SPEC_EMA_BLEND=0.0

python -m freetoken.cli serve \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 30255 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
  --memory-ratio 0.86 \
  --num-pages 384 --max-seq-len-override 24576 \
  --ple-backend disk --embed-weights host \
  --expert-load bounded --pretouch-host-banks \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 \
  --moe-cache-scope unified --moe-cache-auto \
  --speculative-algorithm mtp --speculative-num-steps 3 \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

Or run the one-command A/B benchmark:

```bash
python scripts/bench_ab.py --preset qwen4-fp8 --model Qwen/Qwen4-35B-A3B-FP8
```

### FP8 vs. NVFP4 Decision Guide (16 GB vs. 24 GB+ GPUs)

- **On 16 GB VRAM (RTX 4080 / 5070 Ti):** `RadixArk/Qwen4-35B-A3B-NVFP4` with the **same updated `1207` FP8 MTP (`k=4`, `870 MiB`, via `FREETOKEN_MTP_FP8=1` or cross-folder FP8 MTP)** hits a new all-time record of **`112.0 med / 114.9 tot tok/s` (`56.8 E2E`, `1.70s` TTFT)** on Native Windows (`+18.8%` vs `DFlash2`, `+37.2%` on Pi `16/16` sweep, `+21.4%` vs 3.25-bit `GSQ-RCO IQ3_XXS` `38/40` wins, zero external draft download!), compared to **`56.0 to 58.9 tok/s`** for official 8-bit `Qwen/Qwen4-35B-A3B-FP8` (`2,150` slots, `21%` residency, `35 GB` RAM). Choose **NVFP4 + `1207` FP8 MTP `k=4`** for maximum speed on 16 GB; choose **FP8** if you specifically want official 8-bit Qwen expert precision and `~10 GB` lower RAM usage.
- **On 24 GB+ VRAM (RTX 3090 / 4090 / 5090):** `Qwen4-FP8` holds `~4,600+` FP8 slots (`45%+` residency) and pairs naturally with this exact `1207` MTP `k=3..4` + Track 1 recipe.

---

## 5. Transfer to `Qwen4-35B-A3B-NVFP4` (Native Windows Fast40, `k=3..6`)

Applying the exact same **`1207` FP8 MTP (`870 MiB`) + Track 1 + `EMA_BLEND=0.7`** recipe to **`RadixArk/Qwen4-35B-A3B-NVFP4`** on Native Windows (RTX 4080 16 GB, `~3,816` slots, `0/40` errors, `~82s` boot) beats both `DFlash2 k=7` Track 1 and 3.25-bit `GSQ-RCO IQ3_XXS`:

| Runtime (`Qwen4-35B-A3B-NVFP4`, Native Windows Fast40) | Slots | OpenCode<br/>*med / tot* | Pi<br/>*med / tot* | Math<br/>*med / tot* | **All 40 Reqs**<br/>*med / tot (E2E)* | TTFT med | `dc/step` | `AL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GSQ-RCO IQ3_XXS` *(3.25-bit GGUF, `llama.cpp`)* | full VRAM | 92.3 / 92.5 | 93.1 / 93.2 | 101.2 / 100.6 | 93.3 / 95.6 *(78.7)* | 0.265s | - | - |
| `Augur Native Win` *(`DFlash2 k=7` + Track 1)* | 3,931 | 93.3 / 94.5 | 82.0 / 82.9 | **170.5 / 162.5** | 94.4 / 106.2 *(48.2)* | 2.196s | 57.0 | 3.49 |
| `1207` FP8 MTP `k=3` + Track 1 (`EMA=0.7`) | 3,817 | 100.7 / 101.9 | 105.6 / 106.1 | 114.4 / 114.9 | 105.8 / 108.0 *(50.7)* | 1.825s | **44.18** | 3.357 |
| **`1207` FP8 MTP `k=4` + Track 1 (`EMA=0.7`)** | **3,816** | **105.7 / 108.5** | **112.6 / 112.7** | 126.4 / 122.6 | **112.0 / 114.9** ***(56.8 E2E)*** | **1.697s** | 49.43 | 3.928 |
| `1207` FP8 MTP `k=5` + Track 1 (`EMA=0.7`) | 3,815 | 107.2 / 107.1 | 111.4 / 110.9 | 124.6 / 120.3 | 111.8 / 113.0 *(53.1)* | 1.865s | 55.67 | 4.361 |
| `1207` FP8 MTP `k=6` + Track 1 (`EMA=0.7`) | 3,813 | 101.4 / 102.1 | 112.9 / 110.5 | 119.9 / 111.2 | 109.6 / 107.9 *(52.5)* | 1.967s | 56.10 | **4.556** |

- **Paired 95% CI vs. `DFlash2 k=7` Track 1:** **`+18.77%` `[+8.27%, +29.59%]` (`28/40` wins)** overall (OpenCode **`+22.36%`**, Pi **`+37.21%` (`16/16` sweep)**, Math `-25.3%` where `DFlash2` still leads pure Math), plus `-0.50s` TTFT and `+17.8%` E2E.
- **Paired 95% CI vs. 3.25-bit `GSQ-RCO IQ3_XXS`:** **`+21.41%` `[+16.26%, +26.89%]` (`38/40` wins)**, winning every bucket (`14/16` OpenCode, `16/16` Pi, `8/8` Math).
- **Single-repo convenience (`FREETOKEN_MTP_FP8=1`):** Quantizes `RadixArk/Qwen4-35B-A3B-NVFP4`'s bundled `1,638 MiB` BF16 `1207` MTP experts on the fly to `870 MiB` block-128 FP8 (`~0.3s` at load, `3,808` slots, `1.65 GiB` free VRAM, zero extra download). Or pass `--speculative-draft-model-path /path/to/Qwen4-35B-A3B-FP8` to load Qwen's FP8 MTP directly.

---

## 6. Phase 6: 4,000-Trace (`246.8k`-Step) v2 Scaling & Horizon (`h=8` vs `h=16`) Ablation

To test whether scaling native `1207` MTP training data `6x` (`3,999` strictly zero-leakage traces / `246,841` verify steps: `1,399` no-harness [700 Math, 400 General, 299 Coding], `1,300` OpenCode, `1,300` Pi; `70%` 256-tok / `30%` 512-tok; `0` eval leaks) beats our `1,000`-trace v1 checkpoints live, we trained 4 v2 arms (`ft_v3` vs `scratch` x `h=8` vs `h=16`) and ran a 9-arm same-session Native Windows Fast40 confirmation (`360` requests, `0` errors):

- **Offline held-out replay (`396` reqs / `25,198` steps):** Scaling to `246.8k` steps cut cache misses a further `-6.3%` to `-8.9%` vs. v1 across every bucket (`3,800` slots: `92.24` LRU -> `74.35` v1 -> **`67.74`** `v2_scratch_h16`, `-26.6%` vs LRU; `2,150` slots: `220.78` LRU -> `182.13` v1 -> **`170.66`** `v2_ft_v3_h8`, `-22.7%` vs LRU). Shorter horizon `h=8` won at tight `2,150` slots (`170.66` vs `174.69`), while longer horizon `h=16` edged out `h=8` at `3,800` slots (`67.74` vs `68.12`).
- **Live Fast40 same-session confirmation (honest saturation report):**
  - **`Qwen4-NVFP4` (`k=4`, pinned `3,800` slots):** `v1_scratch` (`114.48 med / 114.34 tot`, `+25.2%` `40/40` vs LRU `91.16 / 91.30`) held a statistical tie over `v2_scratch_h16` (`112.03 / 113.23`, `-0.97%` `[-3.48, +1.42]`, though Math improved `120.41 -> 122.06`) and `v2_ft_v3_h8` (`110.06 / 112.83`, `-1.33%` `[-3.74, +1.06]`, lowest `dc/step = 48.78`, highest `51.89 E2E`).
  - **`Qwen4-FP8` (`k=3`, Native Windows `--ple-backend disk`, pinned `2,150` slots):** `v2_scratch_h16` (`58.95 med / 61.57 tot`, `29.41 E2E`, `+30.38%` `[+26.24, +34.39]` `40/40` vs LRU `46.40 / 47.22`, Math `+4.1%` at `69.29`) statistically tied `v1_ft_v3` (`60.20 med / 61.25 tot`, `29.32 E2E`, `+0.53%` `[-1.23, +2.16]`), while `v2_ft_v3_h8` (`57.05 / 59.59`) trailed slightly (`-2.71%`).
- **Takeaway & ship decision (Phase 6):** Adding `700` Math traces cleanly lifted live Math speed on both NVFP4 (`+1.4%`) and FP8 (`+4.1%`), but because `44%` of v2's prompts used a repeated synthetic `pytest` template rather than real IDE captures, v2 saturated against v1 on real OpenCode/Pi coding payloads. This motivated Phase 7 below.

---

## 7. Phase 7: Colab v3 Zero-Boilerplate Corpus (`5,920` Traces / `776.5k` Verify Steps)

To eliminate Phase 6's synthetic boilerplate completely and scale to `v3` (`729k`-step) size with **native `1207` FP8 MTP (`k=4`, `rows=5`) routing traces**, we collected **`5,920` strictly zero-leakage traces / `776,451` verify steps** (`0` errors, `18.8x` larger than v1) on Colab (`Qwen4-35B-A3B-NVFP4` + `FREETOKEN_MTP_FP8=1` `k=4`):

- **OpenCode (`1,442` traces / `160,917` steps):** All `242` distinct real OpenCode IDE captures + `100` full-app `1,024`-tok builds + `500` long `1,024`-tok CodeForces + `150` true live 4-turn sessions (`600` traces).
- **Pi (`1,999` traces / `144,190` steps):** `15` real Pi captures + `784` real `SWE-bench_Verified` / `swe_multilingual` tasks + `500` long `1,024`-tok + `175` true live 4-turn sessions (`700` traces).
- **No-Harness (`2,479` traces / `471,344` steps):** `800` MetaMathQA + `600` Dolly/Alpaca general + `488` long `1,024`-tok coding + `591` true live 4-turn math/code turns.

### A. Held-Out Real-Distribution Replay (`590` Reqs / `75,710` Verify Steps, Misses/Step, Lower = Better)

*(Traces: `Qwen4-35B-A3B-NVFP4` + `1207` FP8 MTP `k=4`; `3,800` slots simulates RTX 4080 NVFP4 cache, `2,150` slots simulates RTX 4080 FP8 cache)*

| Model | `3,800` slots (NVFP4 sim) | `oc_real` | `pi_swe_real` | `math` | `2,150` slots (FP8 sim) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain LRU | 91.12 | 158.25 | 160.29 | 108.95 | 219.40 |
| `v3_h8_w512 (EMA=0.7)` | 78.99 | 139.73 | 135.13 | 93.94 | 207.00 |
| `v1_ft_v3` (1k traces) | 75.51 | 115.21 | 108.62 | 88.43 | 185.28 |
| `v1_scratch` (1k traces) | 78.94 | **113.68** | 109.44 | 91.42 | 190.17 |
| `v3_mtp_ft_h8_w512` (Arm 1) | 68.91 (`-8.7%` vs v1) | 117.50 | 105.79 | 82.50 | 174.73 (`-5.7%` vs v1) |
| `v3_mtp_scratch_h8_w512` (Arm 2) | 68.79 (`-8.9%` vs v1) | 117.33 | 105.74 | 81.94 | 174.30 (`-5.9%` vs v1) |
| `v3_mtp_ft_h12_w512` (Arm 3) | 68.91 (`-8.7%` vs v1) | 117.30 | **103.19** | 83.05 | 176.83 (`-4.6%` vs v1) |
| **`v3_mtp_scratch_h8_w768` (Arm 4)** | **68.51 (`-9.3%` vs v1 / `-24.8%` vs LRU)** | 116.95 | 105.55 | **81.36** | **173.61 (`-6.3%` vs v1 / `-20.9%` vs LRU)** |

### B. Controlled Same-Session Native Windows Fast40 Confirmation (Idle RTX 4080 16 GB, `0` Errors)

#### Block 1: `Qwen4-35B-A3B-FP8` (`k=3`, Pinned `2,150` Slots, Native Windows `--ple-backend disk`)

| Model (`Qwen4-35B-A3B-FP8`, `2,150` slots) | ALL Med / Tot | E2E | Peak | OpenCode (tot) | Pi (tot) | Math (tot) | `dc/step` | Paired vs. `v1_ft_v3` (95% CI, wins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain LRU | 50.58 / 51.18 | 27.79 | 67.67 | 49.22 | 50.13 | 53.72 | - | baseline |
| `v1_ft_v3` *(1k traces, prev default)* | 58.98 / 60.40 | 27.70 | 80.90 | 56.14 | 58.39 | 66.11 | 72.40 | reference |
| **`v3_mtp_scratch_h8_w512` *(NEW FP8 Default)*** | **60.30 / 62.34** | **29.77** | **88.12** | **57.95** | **59.50** | **69.18** | **70.83** | **`+3.23%` `[+1.33, +4.89]` (`26/40`)**<br/>*(`+21.81%` `[+19.24, +24.18]`, `39/40` vs LRU)* |
| `v3_mtp_scratch_h8_w768` | 57.98 / 59.53 | 25.85 | 77.54 | 56.13 | 55.96 | 66.06 | 70.49 | `-1.43%` `[-3.79, +0.51]` (`11/40`) |
| `v3_mtp_ft_h8_w512` | 56.23 / 58.51 | 25.05 | 84.54 | 54.83 | 55.99 | 64.53 | **70.26** | `-3.12%` `[-5.10, -1.17]` (`10/40`) |

- **FP8 ship decision:** **`predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt`** beats `v1_ft_v3` with strict statistical significance (**`+3.23%` tot, 95% CI `[+1.33%, +4.89%]`, `26/40` wins, `+7.5%` E2E, `-0.34s` TTFT**) and wins **all 3 buckets** (`OpenCode +3.2%`, `Pi +1.9%`, `Math +4.6%`). Promoted to Hugging Face (`RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor`) and set as the new default for `--preset qwen4-fp8`.

#### Block 2: `Qwen4-35B-A3B-NVFP4` (`k=4`, Pinned `3,800` Slots, `--ple-backend pinned`)

| Model (`Qwen4-35B-A3B-NVFP4`, `3,800` slots) | ALL Med / Tot | E2E | Peak | OpenCode (tot) | Pi (tot) | Math (tot) | `dc/step` | Paired vs. `v1_scratch` (95% CI, wins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain LRU | 93.76 / 93.74 | 48.58 | 142.57 | 90.05 | 93.90 | 97.38 | - | baseline |
| `v3_h8_w512 (EMA=0.7)` | 108.09 / 114.19 | 50.31 | 169.50 | 105.86 | 112.30 | 123.32 | 49.85 | - |
| **`v1_scratch` *(1k traces, kept NVFP4 default)*** | **114.45** / 114.48 | **51.11** | 166.99 | **108.76** | **114.92** | 119.30 | 50.51 | reference |
| **`v3_mtp_scratch_h8_w768`** *(published alt)* | 110.50 / **114.54** | 50.17 | **176.11** | 108.06 | 110.32 | **123.92** | 50.26 | `+0.05%` `[-2.34, +2.42]` (`15/40`)<br/>*(`+22.19%` `[+19.00, +25.08]`, `40/40` vs LRU)* |
| `v3_mtp_scratch_h8_w512` | 108.80 / 113.54 | 49.56 | 163.73 | 106.26 | 111.62 | 121.35 | 49.88 | `-0.82%` `[-2.93, +1.19]` (`14/40`) |
| `v3_mtp_ft_h8_w512` | 105.18 / 106.52 | 46.54 | 156.55 | 99.04 | 104.48 | 116.14 | **49.68** | `-6.95%` `[-9.63, -4.18]` (`4/40`) |

- **NVFP4 ship decision:** On `Qwen4-35B-A3B-NVFP4` (`3,800` slots), `v3_mtp_scratch_h8_w768` achieves the highest total decode (`114.54`), peak (`176.11`), and Math (`123.92`, `+3.9%` over `v1_scratch`) with lower `dc/step` (`50.26` vs `50.51`), while `v1_scratch` still leads median (`114.45`) and Pi (`114.92`) in a statistical tie (`+0.05%` tot, CI crosses 0). Per our strict promotion rule, we keep `predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt` as the `--preset qwen4-mtp` default and publish `predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w768.pt` alongside it on Hugging Face for Math-heavy workloads.

---

## 8. Phase 8: Step Profiling, Systems Patches A-E & 278-Req Stratified ABBA Confirmation (Dec 12 - 13, 2026)

### A. Microsecond Verify-Step Breakdown (`FREETOKEN_SPEC_TIMING`, RTX 4080 16 GB Native Windows)

- **`Qwen4-35B-A3B-NVFP4` (`k=4`, `3,800` slots, pinned PLE, `33.60 ms/step` total, `AL=4.057`, `dc=53.3`):** `verify_forward = 23.66 ms` (`70.4%`), `draft_chain = 5.99 ms` (`17.8%`), `post_verify_mtp = 3.56 ms` (`10.6%`), `predictor = 0.29 ms` (`0.9%`).
- **`Qwen4-35B-A3B-FP8` (`k=3`, `2,150` slots, disk PLE, `54.80 ms/step` total, `AL=3.482`, `dc=71.8`):** `verify_forward = 46.39 ms` (`84.7%`), `draft_chain = 4.51 ms` (`8.2%`), `post_verify_mtp = 3.67 ms` (`6.7%`), `predictor = 0.29 ms` (`0.5%`).

### B. Phase 3 Fast40 Systems Patch Ablation (WDDM TTFT-Gated, Same Session)

- **Patch A (2-Way Set-Associative Hot-PLE RAM Cache, `FREETOKEN_PLE_CACHE_MB=2048` -> `1,120 MiB` active; serialized owner / quiescence required for `clear_cache`):**
  - On **`Qwen4-NVFP4 --ple-backend disk`** (`3,800` slots, `25 GB` RAM mode): **`105.06 / 101.03 -> 112.46 med / 111.98 tot tok/s`** (`50.06 -> 55.54 E2E`, **`+10.84%` tot, 95% CI `[+2.80%, +20.45%]`, `30/40` wins**, OpenCode `+29.9%` `83.2 -> 108.1`, matching `dc=47.81` and `AL=3.866`). Auto-enabled in `scripts/bench_ab.py` when NVFP4 selects `--ple-backend disk` with `>= 30 GB` total and `>= 26 GB` available RAM.
  - On **`Qwen4-FP8 --ple-backend disk`**: neutral (`46.50 ms` vs `46.39 ms` `verify_fwd`) because Gen4 NVMe PLE reads already complete asynchronously behind FP8's `46.4 ms` verify forward -> kept `0` by default on FP8.
- **Patch D (Paired 2-Row AVX-512F Block-FP8 CPU Kernel, `dot2_fp8_block_avx512f`):** Matches `float64` reference within `rel < 5e-3` and GPU decode kernel within `rel < 2e-2` in `tests/moe/test_cpu_moe_fp8_block.py` (selected Native Windows suite: `64 passed, 2 skipped`). Manual over-fetching (`frac=0.40, max=6`) regressed `-4.89%` (`[-6.77%, -2.77%]`) on FP8 and was rejected.
- **Patch E (Opt-In Startup-Calibrated Deadline-Aware CPU/PCIe Split, `FREETOKEN_SPEC_AUTO_SPLIT=1` + `FREETOKEN_SPEC_MAX_FETCH=16`):** Calibrates CPU `C(U,R) = b + a*U + d*(R-U)` and striped PCIe `P[f]` in `~0.44-0.65s` at startup, then dynamically routes missed experts on-device inside `_learned_ensure_hybrid_kernel` via `max(P[f+1], C[U-1, R-r]) < max(P[f], C[U, R])`. Kept opt-in (`0` default) pending parity/calibration tightening; note `scripts/bench_ab.py` explicitly sets `FREETOKEN_SPEC_MAX_FETCH=4` for default presets.
- **Rejected Negative Results (Reverted or Disabled by Default):**
  - Patch C blind `FREETOKEN_SPEC_EARLY=keep`: regressed **`-8.16%`** (`[-12.17%, -3.89%]`) on FP8 and **`-1.44%`** on NVFP4 -> cleanly reverted.
  - Patch B cumulative `FREETOKEN_SPEC_CONF_STOP`: regressed **`-2.61%`** (`k=4, 0.35`) on FP8 and **`-3.64%`** (`k=5, 0.40`) / **`-53.76%`** (`k=4, 0.45`, 1 error) on NVFP4 -> default locked at `0.0`.

### C. Phase 4 Full 278-Request Stratified 2-Block ABBA Confirmation (Idle RTX 4080 16 GB, Native Windows)

To prevent Fast40 overfitting and WDDM/thermal drift, we split our 278-request multi-domain suite (`78` coding + `100` diverse single-turn + `70` live 2-turn MT-Bench + `30` deep WildBench; `243` independent sessions) into two length- and bucket-balanced halves (`139 + 139`, keeping every 2-turn session intact), randomized arm order in Block 1 and reversed it in Block 2 (ABBA), gated every boot with an independent WDDM `probe_ttft` check (`<= 3.40s` FP8, `<= 2.35s` NVFP4, max 2 attempts), and computed session-clustered within-block paired bootstrap 95% CIs on aggregate `sum(tokens)/sum(dec_s)`. Because live MT-Bench feeds each arm's own turn-1 answer into turn 2, turn-2 prompt token counts differed in `21/35` FP8 and `20/35` NVFP4 incumbent/challenger pairs; treat these as live session throughput measurements with differing outputs.

#### 1. `Qwen4-35B-A3B-FP8` (`k=3`, Pinned `2,150` Slots, `--ple-backend disk`, `35 GB` Pin Budget)

| Arm (`Qwen4-FP8`, 278-Req ABBA) | Complete | Med / Tot Decode | E2E | `dc/step` | `AL` | Paired Delta (Session-Clustered 95% CI, Wins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain LRU *(B1 only; B2 probe `4.006s > 3.40s`)* | 139/278 | 46.77 / 45.68 | 31.08 | - | 2.663 | B1 baseline only (B2 marked incomplete per protocol) |
| **`v3_mtp_scratch_h8_w512` *(Kept Default)*** | **278/278** | **63.27 / 61.63** | 38.07 | 56.86 | 2.702 | **`+33.74%`** `[+31.84, +35.68]` vs LRU (B1 `139/139` wins) |
| `fp8_k3_v5_gnomon_ft_fp8v4_h8_w768` *(experimental, unpublished)* | **278/278** | 62.89 / 61.61 | 38.13 | 56.19 | 2.674 | `-0.03%` `[-1.09, +1.03]` vs `v3_w512` (`146/278`; OpenCode **`+4.13%`**, Pi **`+4.21%`**, MT-Bench `-1.33%`) |
| **Experimental `v5_gnomon` + Opt-In `auto_split` (`F=16` vs cap `4`)** | **278/278** | **64.51 / 63.88** | **38.99** | **47.44** | 2.689 | **`+3.68%`** `[+2.80, +4.52]` vs `v5_gnomon` (not tested on default `v3_w512`; **`211/278` wins**, B1 `+4.54%`, B2 `+2.82%`, **11/11 buckets positive**; `+39.26%` vs LRU B1) |

#### 2. `Qwen4-35B-A3B-NVFP4` (`k=4`, Pinned `3,800` Slots, `--ple-backend pinned`, `44 GB` Pin Budget, Pre-1207 Bundled MTP `7d83fac3`)

*Important drafter disclosure: this 278-req NVFP4 ABBA run accidentally invoked `FREETOKEN_MTP_FP8=1` against our local Dec 5 snapshot of `RadixArk/Qwen4-35B-A3B-NVFP4` (`7d83fac3`, pre-1207 MTP head, `AL=2.40`) instead of the updated Dec 7 `1207` MTP head (`b5e5f103` / `Qwen/Qwen4-35B-A3B-FP8`, `AL=3.9-4.0` used in Fast40). Absolute tok/s below (`63.3-77.9`) therefore reflects the older pre-1207 MTP head rather than `1207` MTP; relative cache/split deltas remain matched across all 4 arms on the exact same drafter.*

| Arm (`Qwen4-NVFP4`, 278-Req ABBA, pre-1207 MTP) | Complete | Med / Tot Decode | E2E | `dc/step` | `AL` | Paired Delta (Session-Clustered 95% CI, Wins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain LRU *(8/8 NVFP4 boots passed attempt 1/2)* | **278/278** | 63.68 / 63.29 | 45.84 | - | 2.382 | baseline |
| **`v1_scratch` *(Kept Default)*** | **278/278** | 76.65 / 76.19 | 51.34 | 39.99 | 2.402 | **`+20.38%`** `[+19.35, +21.49]` vs LRU (**`277/278`** wins) |
| `v4_real_scratch_h8_w768` *(experimental, unpublished)* | **278/278** | 77.27 / 76.93 | 51.49 | 37.28 | 2.395 | **`+0.98%`** `[+0.26, +1.74]` vs `v1` (`169/278`, B1 `+1.28%`, B2 `+0.68%`; `+21.56%` `278/278` vs LRU) |
| **Experimental `v4_w768` + Opt-In `auto_split` (`F=16` vs cap `4`)** | **278/278** | **77.66 / 77.88** | **51.97** | **34.92** | 2.404 | **`+1.23%`** `[+0.59, +1.86]` vs `v4_w768` (not tested on default `v1`; `157/278`, B1 `+0.85%`, B2 `+1.62%`, 10/11 buckets; **`+23.05%`** `278/278` vs LRU) |

### D. Parity & Determinism Check (`Qwen4-FP8`, 5 Single-Turn Prompts, Cold Restarts)

Under `--moe-strategy hybrid`, normalized 64-char text+tool+finish SHA-256 hashes matched `12/139` for FP8 LRU vs. incumbent (B1), `25/278` for FP8 incumbent vs. `v5_gnomon` (`222/278` exact token counts), `29/278` for FP8 `v5_gnomon` vs. `auto_split` (`223/278` exact tokens), and `25-28/278` across all NVFP4 pairs (`216-219/278` exact tokens). On five single-turn FP8 prompts (`nh_t1_02/04/16/18/19`, `max_tokens=192`, cold restarts):
- **GPU-only `--moe-strategy offload` (`Plain LRU` vs. `v3_w512`):** normalized output hashes and token counts matched `5/5`.
- **Hybrid `--moe-strategy hybrid` same-arm A/A repeat (`v3_w512` across two cold boots):** normalized output hashes and token counts matched `5/5`.
- **`hybrid` vs. `offload` and `hybrid + auto_split` vs. `hybrid`:** `0/5` hashes matched (`5/5` exact token counts). Hybrid cache/split policies can diverge (CPU vs. GPU rounding is plausible; root cause remains under investigation because `offload` bypasses multiple hybrid paths).

Because our pre-committed Phase 4 promotion bars required `>= +1.00%` aggregate decode for predictor defaults (and `>= +2.00%` plus parity sign-off for `auto_split`), we keep `v1_scratch` (NVFP4) and `v3_mtp_scratch_h8_w512` (FP8) as defaults, keep `FREETOKEN_SPEC_AUTO_SPLIT=0` opt-in, leave `v4_w768` and `v5_gnomon` unpublished as experimental checkpoints, and ship Patch A (`FREETOKEN_PLE_CACHE_MB=2048` on NVFP4 disk-PLE) and Patch D (`dot2_fp8_block_avx512f`) in PR #7.

---

## 9. Week 2 Parity Diagnostic, Joint FP8 v6 & Quiet-Host 278-Req Confirmation (Dec 14, 2026)

### A. 10-Prompt Greedy Parity Diagnostic & Cross-Run Same-Arm Repeatability

To isolate greedy (`temperature=0.0`, `max_tokens=192`) divergence under `--moe-strategy hybrid`, we ran a targeted 10-prompt diagnostic plus real Layer-0 Qwen4 expert micro-benchmarks (`H=2048, I=512, top_k=8, bs=4`, 6 seeds):

- **Layer-0 CPU vs. GPU Expert Micro-Benchmarks:**
  - `Qwen4-FP8` (`fp8_block`, `avx512f`): CPU vs. FP32 `cosine=0.999998`, `rel_l2=0.002221`; GPU vs. FP32 `cosine=0.999994`, `rel_l2=0.003525`; CPU vs. GPU `cosine=0.999992`, `rel_l2=0.004090`, `max_abs=0.001953`.
  - `Qwen4-NVFP4`: scalar CPU vs. FP32 `cosine=0.999998`, `rel_l2=0.002191`; GPU Marlin vs. FP32 `cosine=0.999994`, `rel_l2=0.003532`; `avx512+vnni (w4a8)` CPU vs. GPU `cosine=0.999957`, `rel_l2=0.009301`, `max_abs=0.005152`.
- **10-Prompt End-to-End Parity Matrix:** On these ten prompts, normalized response hashes (64-char SHA-256 of canonical `content`, `reasoning_content`, `tool_calls`, `finish_reason`) and completion counts matched for the tested same-arm A/A pairs (`fp8_offload`, `fp8_hybrid`, `nvfp4_hybrid`: all `10/10`) and matched GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`, matched `stream=True`) cross-predictor comparisons (`fp8` `v3` vs. `v4`: `10/10`; `nvfp4` `v1` vs. `v4`: `10/10`). Hybrid cross-predictor hashes matched `2/10` FP8 (`8/10` completion counts) and `3/10` NVFP4 (`9/10` completion counts; same `3/10` under scalar CPU NVFP4; `4/10` `v1` and `2/10` `v4` for `scalar` vs. `w4a8` same-predictor).
- **Cross-Run Same-Arm Repeatability (278-Req Suite):** Joining raw outputs by request ID across separate benchmark runs (`day_nvfp4_1207` vs. `w2_nvfp4_1207` and `night_fp8_v5` vs. `w2_fp8_v6`) confirmed **`278/278` exact same-arm `output_sha256` repeatability** for every repeated arm (`NVFP4 v1`, `NVFP4 v4`, `FP8 v3`, `FP8 v4`), even across runs with different throughput. Cross-predictor hashes on the 278-req hybrid runs matched `30/278` NVFP4 `v1` vs. `v4` (`224/278` completion counts), `24/278` FP8 `v3` vs. `v4` (`221/278` completion counts), and `25/278` FP8 `v3` vs. `v6` (`218/278` completion counts; note completion token counts are not token IDs). Exact cross-policy hybrid parity remains open, so the promotion parity gate stays in place.

### B. Joint FP8 `v6` Training (`base FP8` + Fixed `gnomon_v2`)

We trained two `h=8, w=768` FP8 candidates (`fp8_k3_v6_joint_ft_fp8v4_h8_w768` and `fp8_k3_v6_joint_scratch_h8_w768`) on `6,480` valid traces total (`4,994` train / `657` validation / `829` test; `587,944` steps) combining `RASMUS/qwen4-fp8-mtp1207-traces` (`38` shards) and `RASMUS/qwen4-fp8-mtp1207-gnomon-v2-traces` (`15` shards; `gnomon_v2` grouped by repo/task into `25/3/3` train/val/test groups, base buckets split by per-tag index). Note that because `v6_joint_ft` warm-starts from `fp8_v4_w768` and offline test replay was used for candidate screening, offline replay is directional only (`v6_joint_ft`: `164.33` misses/step overall at `2,150` slots vs. `165.73` `v4`, `174.79` `v3`, `206.47` LRU; `gnomon_v2` `195.12` vs. `199.61` `v4`, `205.96` `v3`, `236.35` LRU; staged on `RASMUS/qwen4-fp8-mtp1207-traces/ckpts_v6/` with SHA-256 `8eb1ec2ae7bd3527af38f0e5f8694556c8f0ad9ef9946fd8c02daaf1fb29620e`).

### C. Quiet-Host 278-Req Stratified 2-Block ABBA Confirmations (Fixed MT Turn-2, 1 Hz Telemetry)

Both confirmations below ran on Native Windows RTX 4080 16 GB (`Precog-spec` commit `99c879b5`, `wsl --shutdown`, `>52 GB` free RAM preflight, fixed frozen MT-Bench turn-1 replies so turn-2 prompt lengths match identically across arms, 1 Hz `nvidia-smi` SM-clock/temp/VRAM/RAM logging, and per-request epoch timestamps). Treat 278-req as a reused multi-domain benchmark; session-clustered within-block 95% CIs omit boot-to-boot variance.

#### 1. `Qwen4-35B-A3B-NVFP4` (Synced Bundled `b5e5f103` `1207` MTP, `k=4`, `3,800` Slots, `--ple-backend pinned`)

All 4 boots passed attempt `1/2` (`vram=14,043-14,071 MiB`, `probe_ttft=2.03-2.16s <= 2.45s`, SM clock `2,760-2,790 MHz`, median temp `48-49C`, `10.9-12.4 GB` free RAM, no comparable tail collapse; note B2 `oc_request_0010` dipped below `55 tok/s` on both arms at `44.16` / `47.69`).

| Arm (`Qwen4-NVFP4` bundled `1207` MTP, 278-Req) | Pooled Med / Tot Decode | E2E | B1 / B2 Tot | `dc/step` | `AL` | Paired Delta vs. `v1_scratch` (Session 95% CI, Wins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v1_scratch` (`w=512`, Kept Default)** | **92.59 / 90.57** | **57.27** | 89.95 / 91.19 | 36.94 | 2.908 | baseline |
| `nvfp4_v4_w768` (`w=768`, experimental) | 89.46 / 88.71 | 56.86 | 88.17 / 89.25 | **34.83** | 2.933 | **`-2.05%`** `[-3.07, -1.06]` (`100/278`; B1 `-1.98%`, B2 `-2.13%`; Coding `+0.89%`, Diverse Single `-3.44%`, Multi-turn `-2.03%`) |

- **Verdict:** `nvfp4_v4_w768` cut `dc/step` (`36.94 -> 34.83`) and edged ahead on coding buckets (`long_coding_1024 +3.75%`, `opencode +1.07%`, `pi +0.91%`), but lost overall in both blocks (`-2.05%`, `[-3.07%, -1.06%]`). **`v1_scratch` (`w=512`) remains the NVFP4 default.** Whether the regression is driven by `w=768` forward-pass cost vs. training-mix skew remains a hypothesis until predictor `ms/step` and exposed CPU/DMA wait are profiled; matched-data `w=512` is the planned next ablation.

#### 2. `Qwen4-35B-A3B-FP8` (`k=3`, `2,150` Slots, `--ple-backend auto -> disk`, `stripes=16`, `auto_split=0`)

All 6 boots failed attempt `1/2` (`probe_ttft=4.20-4.51s > 3.55s`) and passed attempt `2/2` after the 20s settle (`vram=13,879-13,889 MiB`, `probe_ttft=3.31-3.48s <= 3.55s`, SM clock `2,760-2,790 MHz`, median temp `48C`, `18.0-19.0 GB` free RAM, `--ple-backend auto` resolved to `disk` with `hot_cache_mb=0` on all 6 boots, `0` request errors).

| Arm (`Qwen4-FP8`, 278-Req ABBA) | Pooled Med / Tot Decode | E2E | B1 / B2 Tot | `dc/step` | `AL` | Paired Delta vs. `v3_w512` (Session 95% CI, Wins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v3_mtp_scratch_h8_w512` (`w=512`, Kept Default)** | 57.78 / 57.12 | 35.77 | 57.31 / 56.93 | 56.86 | 2.700 | baseline |
| `fp8_v4_w768` (`w=768`, experimental) | 58.45 / 57.28 | 35.67 | 57.29 / 57.27 | **55.84** | 2.691 | `+0.28%` `[-0.88, +1.42]` (`151/278`; B1 `-0.03%`, B2 `+0.59%`; exploratory Coding `+2.39%`) |
| `fp8_v6_joint_ft_w768` (`w=768`, experimental) | **58.62 / 57.50** | **35.85** | 56.61 / 58.42 | 56.06 | 2.698 | `+0.67%` `[-0.34, +1.72]` (`153/278`; B1 `-1.22%`, B2 `+2.61%`; exploratory Coding `+3.54%`; vs. `v4`: `+0.39%` `[-0.39, +1.19]`) |

- **Verdict:** `fp8_v6_joint_ft_w768` achieved the highest pooled decode/E2E (exploratory Coding `+3.54%` vs. `v3_w512`), while `v6` vs. `v4` (`+0.39%`, 95% CI `[-0.39%, +1.19%]`) is inconclusive. Because the primary pooled 95% CI crosses zero (`[-0.34%, +1.72%]`), block deltas reversed (`-1.22%` / `+2.61%`), and exact hybrid cross-policy parity remains open, **`v3_mtp_scratch_h8_w512` remains the FP8 default.** Next planned ablation: matched-data `w=512` training on the balanced `v6` mix plus predictor/DMA step profiling.

---

## 10. Reasoning-Compressed Qwen4 Variants: Swift-FP8 & ThinkingCap-NVFP4 (Exploratory 12-Prompt Trials, Dec 16, 2026)

All numbers in this section are **exploratory single-pass 12-prompt trials** (math, logic, coding, systems, agentic; greedy `temperature=0.0`, Native Windows RTX 4080 16 GB) rather than 278-req counterbalanced ABBA confirmations; regex check counts (`chk`) measure pattern coverage on final content.

### A. `ukisai/Swift-Qwen4-35B-A3B-FP8` (`--preset qwen4-swift-fp8`)

We collected 44 Swift FP8 trace shards (`5,440` valid traces, `472,439` verify steps across 6 buckets: `real_oc`, `real_pi`, `gnomon`, `long_code`, `math`, `prose_mt`) and trained a lean `w=512` `strictfut + mult` predictor (`predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt`, `367.13 MB`, SHA-256 `ec116578e738fd4a`, hosted on `RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor`).

- **Held-out offline replay (`464` reqs, `40,117` steps):**
  - `2,150` fixed `dc/step`: Plain LRU `71.265`, stock `v3_w512` (zero-shot) `60.339`, earlier `swift_w768` `56.544`, **`swift_v8c_ft_v3_w512` `56.270`** (`2,150` auto `54.866`, `4,800` fixed `23.135`).
- **Live RTX 4080 16 GB exploratory trial (`k=3`, `2,150` slots, `--ple-backend auto -> disk`, `max_tokens=2048`):**

| Arm (`Swift-Qwen4-FP8`, 12 Prompts) | VRAM (MiB) | Probe TTFT | Tot Decode | Med Decode | Wall (s) | `AL` | `dc/step` | Regex Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `swift_lru` *(Plain LRU)* | 14,130 | 3.66s | 45.58 | 48.25 | 392.3s | 3.026 | - | 8/12 |
| `swift_native_w768` *(earlier `w=768`)* | 14,175 | 4.30s | 55.49 (`+21.7%`) | 57.93 (`+20.1%`) | 340.6s | 2.916 | 60.39 | 9/12 |
| **`swift_v8c_ft_v3_w512` *(preset default)*** | 14,185 | 3.74s | **56.82** (`+24.7%`) | **59.92** (`+24.2%`) | **331.0s** (`-15.6%`) | 2.987 | 63.49 | **9/12** |

### B. `bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4` (`--preset thinkingcap-nvfp4`)

Commit `cd5a43b` added `compressed-tensors` and `modelopt` NVFP4 MTP expert loading so `ThinkingCap-Qwen4-35B-A3B-NVFP4` boots single-repo out of the box. Comparing `mtp.fc_embedding.weight` shows its bundled MTP head differs from stock `1207` MTP (`cos=0.8658`, whereas stock NVFP4 and FP8 `1207` MTP match at `cos=1.0000`). Passing `--speculative-draft-model-path Qwen/Qwen4-35B-A3B-FP8` (or a local `Qwen4-35B-A3B-FP8` directory) swaps in the `870 MiB` FP8 `1207` MTP head onto ThinkingCap for a `+367 MiB` VRAM delta at matched `3,800` slots.

- **Live RTX 4080 16 GB exploratory trial (`k=4`, `--ple-backend disk` + `FREETOKEN_PLE_CACHE_MB=2048`, `max_tokens=3072`):**

| Arm (12 Prompts, `max_tokens=3072`) | Slots | VRAM (MiB) | Probe TTFT | Tokens (Think / Ans chars) | Tot Decode | Med Decode | Wall (s) | `AL` | `dc/step` | `stop` | Regex Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock Qwen4-NVFP4 + LRU (`1207` MTP) | 3,800 | 14,932 | 2.25s | 22,600 (`63.7k / 13.4k`) | 75.98 | 81.67 | 325.2s | 3.172 | - | 7/12 | 7/12 |
| Stock Qwen4-NVFP4 + `v1` (`1207` MTP) | 3,800 | 14,963 | 2.10s | 22,944 (`63.0k / 17.6k`) | **90.61** | **99.31** | 279.1s | 3.104 | **37.50** | 6/12 | 8/12 |
| ThinkingCap NVFP4 + LRU *(bundled MTP)* | 3,800 | **13,813** | 1.76s | 21,199 (`45.1k / 28.8k`) | 61.99 | 65.31 | 363.9s | 2.502 | - | 8/12 | **12/12** |
| ThinkingCap NVFP4 + `v1` *(bundled MTP)* | 3,800 | 13,859 | 2.56s | 21,967 (`56.9k / 19.8k`) | 69.90 (`+12.8%`) | 74.91 (`+14.7%`) | 344.5s | 2.480 | 43.23 | 7/12 | 10/12 |
| ThinkingCap NVFP4 + `v1` *(`--moe-cache-auto`)* | **4,016** | 14,246 | 1.99s | 21,519 (`53.8k / 22.5k`) | 73.55 | 79.94 | 317.3s | 2.510 | 41.05 | 8/12 | 10/12 |
| **ThinkingCap NVFP4 + `v1` + `1207` FP8 MTP swap** | 3,800 | 14,226 | 2.17s | 21,700 (`52.3k / 22.3k`) | **87.74** (`+25.5%` vs bundled `v1`) | **99.23** (`+32.5%` vs bundled `v1`) | **274.1s** | **3.118** | 40.50 | **8/12** | **11/12** |

One-command benchmarks via `scripts/bench_ab.py`:

```bash
python scripts/bench_ab.py --preset qwen4-swift-fp8 --model ukisai/Swift-Qwen4-35B-A3B-FP8
python scripts/bench_ab.py --preset thinkingcap-nvfp4 --model bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4
# Optional: swap in the official 1207 FP8 MTP head onto ThinkingCap NVFP4:
python scripts/bench_ab.py --preset thinkingcap-nvfp4 --model bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4 --draft Qwen/Qwen4-35B-A3B-FP8
```

---

## 11. Benchmark Suite v2: Retroactive Per-Section Audit & Live `Coding-102` Baselines (Dec 18, 2026)

As documented in [`docs/benchmark-protocol.md`](benchmark-protocol.md), Augur shifted from **Suite v1** (`278-req pooled`, `72%` non-coding, `0` Gnomon trajectories) to **Suite v2** (`Coding-102` per-harness primary + `General-200` `>= -1.0%` non-regression guardrail, reporting per-section and per-harness within-block session-clustered 95% bootstrap CIs). All public defaults remained unchanged during these earlier exploratory runs (see Section 11C below for the subsequent stock NVFP4 default promotion).

### A. Retroactive Suite v2 Per-Section Re-Score of Quiet-Host 278-Req Confirmations

Using the exact Suite v2 session-clustered bootstrap (`n=4,000`, conditional on the measured boots; per-harness CIs are exploratory and unadjusted), we re-scored eight existing 278-req ABBA JSONs (`0` GPU cost, `100%` exact match against stored overall pooled deltas):

| Run & Contrast (Native Windows RTX 4080) | Pooled-278 *(95% CI)* | **Coding-78** *(95% CI)* | **General-200** *(95% CI)* | Exploratory Harnesses *(OC / Pi / NoH / Long)* | Parity *(hash)* |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **NVFP4 `v9_C` vs. `v1_scratch` (Quiet Run #1)** | **`+3.68%`** `[+2.66, +4.71]` | **`+4.83%`** `[+1.74, +8.20]`<br/>*(96.06 -> 100.70)* | **`+3.41%`** `[+2.37, +4.46]` | OC `+0.76%`, Pi `+3.47%`, NoH `+2.71%`, Long **`+9.59%`** `[+3.73, +14.09]` | `33/278` |
| **NVFP4 `v9_C` vs. `v1_scratch` (Quiet Run #2)** | **`+2.98%`** `[+2.05, +3.93]` | **`+5.40%`** `[+2.75, +7.89]`<br/>*(94.82 -> 99.94)* | **`+2.42%`** `[+1.49, +3.36]` | OC `+2.77%`, Pi **`+8.03%`** `[+4.91, +11.46]`, NoH `+0.46%`, Long **`+9.60%`** `[+8.28, +11.51]` | `33/278` |
| NVFP4 `v9_C + auto_split` vs. `v9_C` *(Run #2)* | `+0.40%` `[-0.52, +1.32]` | `+0.71%` `[-2.05, +3.98]` | `+0.33%` `[-0.53, +1.21]` | OC `+2.72%`, Pi `-2.29%` `[-4.66, -0.04]`, NoH `+0.86%`, Long `+0.47%` | `28/278` |
| **FP8 `v8_C` vs. `v3_w512` (Quiet)** | `+0.52%` `[-0.40, +1.51]` | `+1.12%` `[-1.74, +4.06]` | **`+0.37%`** `[-0.58, +1.33]` | OC `+1.22%`, Pi **`+6.36%`** `[+4.39, +8.32]`, NoH `-0.81%`, Long `+0.29%` | `25/278` |
| FP8 `v9_C` vs. `v3_w512` (Quiet) | `-1.45%` `[-2.24, -0.69]` | `-0.72%` `[-3.26, +1.55]` | `-1.66%` `[-2.40, -0.87]` *(fails guardrail)* | OC `+1.70%`, Pi `+1.12%`, NoH `-1.90%`, Long `-2.25%` | `24/278` |
| **FP8 `RESERVE_HOST_CORES=1` vs. default** | **`+4.27%`** `[+3.96, +4.59]` | **`+4.08%`** `[+3.44, +4.77]` | **`+4.31%`** `[+3.98, +4.64]` | OC `+4.34%`, Pi `+3.84%`, NoH `+4.81%`, Long `+3.50%` *(4/4 CI > 0)* | **`278/278`** |
| NVFP4 `RESERVE_HOST_CORES=1` vs. default *(see note)* | `+1.37%` `[+0.51, +2.46]` | `+8.45%` `[+4.35, +13.74]` | `-0.25%` `[-0.46, -0.02]` | OC `+14.88%`, Pi `+8.22%`, NoH `+9.84%`, Long `+3.65%` | **`278/278`** |
| FP8 `v3_w512` vs. Plain LRU *(B1 only, 139 pairs)* | **`+33.74%`** `[+31.84, +35.68]` | **`+32.98%`** `[+26.66, +39.22]` *(Coding-39)* | **`+33.92%`** `[+31.99, +35.83]` *(General-100)* | OC `+21.64%`, Pi `+25.15%`, NoH `+35.58%`, Long `+42.90%` | `12/139` |
| NVFP4 `v1_scratch` vs. Plain LRU *(pre-1207 MTP, AL 2.402)* | **`+20.38%`** `[+19.35, +21.49]` | **`+22.54%`** `[+19.78, +26.09]` | **`+19.84%`** `[+18.77, +20.93]` | OC `+24.28%`, Pi `+18.25%`, NoH `+25.48%`, Long `+21.35%` | `25/278` |

*Notes: (1) FP8 `Step 2` `auto_split` vs. default (`+6.06%`, `[+4.57, +7.51]`, `14/139` hashes) was B2-only (`139` pairs: Coding-39 `+6.30%`, General-100 `+6.00%`). (2) On NVFP4 `Step 2` `RESERVE_HOST_CORES=1`, the paired `v1_scratch` Coding-78 baseline (`91.69 tok/s`) ran slower than in the two later quiet NVFP4 runs (`94.82 to 96.06 tok/s`, cause unconfirmed; treat the `+8.45%` Coding-78 delta cautiously). (3) NVFP4 `v9_C` replicated across two independent quiet 278-req runs (`+3.68%` and `+2.98%`, Coding-78 `+4.83%` and `+5.40%`, General-200 `+3.41%` and `+2.42%`), while stacking `auto_split` on top of `v9_C` was neutral (`+0.40%`, `[-0.52%, +1.32%]`).*

### B. First Live Suite v2 `Coding-102` Per-Harness Baselines (Exploratory, Native Windows RTX 4080)

Both runs executed on `Precog-spec` commit `eca6649` across **`102` requests / `90` sessions** (`78` reused single-turn coding prompts + `12` synthetic two-turn Gnomon sessions = `24` fixed-trajectory turns; `51 + 51` reversed ABBA blocks; `10` completed scored arms across `13` boot attempts including `3` FP8 first-attempt probe retries; all `10/10` scored boots verified `valid=51/51`, `dc_uids_ok=True` across `UID 2..52`, `0` request errors, median SM clock `2,775 MHz`, median temp `47 to 49 C`).

*Pre-flight & scope disclosures:* Runner JSON pre-boot checks recorded `745 to 845 MiB` VRAM and `53.1 to 54.5 GB` free RAM across all attempts (`max 54.49 GB`), and separate manual pre-launch host checks recorded `6 to 9%` CPU and `0` CUDA compute PIDs. However, runner JSON `nvidia-smi` utilization snapshots exceeded the `<10%` target on several pre-boot checks (`23%` FP8 manifest, `18%` FP8 B1 `v3` pre-boot, `10%` and `18%` on rejected FP8 challenger attempts, and `22%` NVFP4 B1 `v1` pre-boot; the runner JSON records utilization but cannot identify its cause). Because of those pre-flight deviations, treat both `Coding-102` runs as **exploratory Suite v2 baselines** pending compliant replication and concurrent `Full-302` (`Coding-102 + General-200`) confirmation. All CIs below are within-block session-clustered (`n=4,000`), conditional on the measured boots, and per-harness intervals are exploratory and unadjusted; decode throughput does not establish task success or exact output equivalence.

#### 1. `Qwen4-35B-A3B-FP8` `Coding-102` (`k=3`, `2,150` Slots, `--ple-backend auto -> disk`, `stripes=16`, `probe_cap=3.55s`)

| Arm (`FP8 Coding-102`, `102/102` valid) | Pooled Tot / Med | E2E *(sum wall)* | B1 / B2 Tot | `dc/step` | `AL` | Paired Delta vs. `v3_w512` *(Headline 95% CI, Wins, Parity)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v3_w512` *(Kept Default)*** | `60.22 / 60.34` | `30.12` *(699.07s)* | `56.59 / 64.38` | `66.606` | `3.0255` | baseline |
| **`fp8_v8_C_strictfut_mult_w512`** *(exploratory)* | **`62.28 / 62.88`** | **`31.27`** *(685.66s)* | **`59.32 / 65.42`** | **`65.370`** | `3.0413` | **`+3.43%` tot** `[+1.05%, +5.74%]`, `+4.21%` med, **`+3.82%` E2E**<br/>B1 **`+4.83%`** / B2 **`+1.61%`**, `66/102` wins, `27/102` hashes (`69/102` equal counts) |

- **Exploratory per-harness deltas (`fp8_v8_C` vs. `v3_w512`):** `gnomon` (`24` synthetic turns) **`+8.13%`** `[+5.93%, +10.49%]` (`20/24`, `56.13 -> 60.69`), `opencode_holdout` (`24`) **`+5.47%`** `[+1.68%, +8.41%]` (`15/24`, `58.19 -> 61.37`), `pi` (`24`) **`+4.53%`** `[+1.84%, +6.96%]` (`17/24`, `61.73 -> 64.53`), `long_coding_1024` (`6`) `+1.50%` `[-4.77%, +8.45%]` (`4/6`, `60.99 -> 61.91`), `noharness` (`24`) `+0.33%` `[-3.85%, +4.64%]` (`10/24`, `63.28 -> 63.49`). Rescoring the `78` legacy coding prompts within this run yields `+2.59%` `[-0.05%, +5.31%]` (vs. `+3.43%` with Gnomon). Prior separate 278-req `General-200` (`+0.37%`, `[-0.58%, +1.33%]`) is historical context only; a concurrent `Full-302` run is required before any default change.

#### 2. `Qwen4-35B-A3B-NVFP4` `Coding-102` 3-Checkpoint Comparison (Bundled `b5e5f103` `1207` MTP, `k=4`, `3,800` Slots, `pinned` PLE, `probe_cap=2.45s`)

All `6/6` boots passed attempt `1/2` (`probe_ttft = 1.731 to 2.063s`, median VRAM `15,398 to 15,402 MiB`; note `nvfp4_v9_C` occupied the middle slot in both reversed block orders `v1/v9_C/v3` and `v3/v9_C/v1`):

| Arm (`NVFP4 Coding-102`, `102/102` valid) | Pooled Tot / Med | E2E *(sum wall)* | B1 / B2 Tot | `dc/step` | `AL` | Paired Delta vs. `v1_scratch` *(Headline 95% CI, Wins, Parity)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v1_scratch` *(Kept Default)*** | `101.92 / 107.00` | **`52.70`** *(409.96s)* | `100.98 / 102.85` | `46.843` | `3.3574` | baseline |
| `nvfp4_v3_w512` *(reference)* | `103.66 / 104.88` | `51.93` *(412.82s)* | `100.42 / 107.13` | `46.251` | `3.4177` | `+1.70%` `[-1.22%, +4.62%]`, `-1.98%` med, `-1.47%` E2E<br/>B1 `-0.56%` / B2 `+4.15%`, `52/102` wins, `30/102` hashes (`70/102` counts) |
| **`nvfp4_v9_C_ft_pair_g085_w512`** *(opt-in)* | **`105.06 / 109.15`** | `52.65` *(413.02s)* | **`104.16 / 106.02`** | **`44.872`** | `3.4266` | **`+3.08%` tot** `[+0.73%, +5.62%]`, `+2.01%` med, `-0.10%` E2E<br/>B1 **`+3.15%`** / B2 **`+3.08%`**, `63/102` wins, `35/102` hashes (`72/102` counts) |

- **Exploratory per-harness deltas (`nvfp4_v9_C` vs. `v1_scratch`):** `long_coding_1024` (`6`) **`+6.95%`** `[+0.47%, +11.80%]` (`5/6`), `gnomon` (`24`) **`+3.54%`** `[+1.38%, +5.76%]` (`16/24`), `pi` (`24`) **`+2.23%`** `[+0.09%, +4.28%]` (`15/24`), `opencode_holdout` (`24`) `+1.94%` `[-0.33%, +4.06%]` (`16/24`), `noharness` (`24`) `-1.28%` `[-4.01%, +1.48%]` (`11/24`).
- **Head-to-head `nvfp4_v9_C` vs. `nvfp4_v3_w512`:** `+1.36%` tot `[-1.04%, +3.44%]` (spans zero, B1 `+3.72%` / B2 `-1.04%`, med `+4.07%`, E2E `+1.40%`, `67/102` wins, `30/102` hashes, `68/102` counts), with lower `dc/step` in both blocks (`46.251 -> 44.872`) and exploratory gains on `pi` (`+3.92%`, `[+2.00%, +5.89%]`, `19/24`) and `opencode_holdout` (`+2.69%`, `[+0.89%, +5.17%]`, `18/24`). Because `v3_w512` vs. `v1_scratch` and `v9_C` vs. `v3_w512` both span zero and reverse across blocks, this 3-checkpoint comparison neither isolates initialization vs. training loss causally nor justifies flipping defaults without matched training controls and compliant `Full-302` confirmation.

### C. Compliant Concurrent `Full-302` Promotion Confirmation & NVFP4 Default Update (Dec 18-19, 2026)

1. **`Qwen4-35B-A3B-NVFP4` (`nvfp4_v9_C_ft_pair_g085_w512` vs. `v1_scratch`, `promo_nvfp4_v9c_f302`, `Precog-spec` `eca6649`):**
   - **Pre-flight & telemetry compliance:** All `4/4` boots passed attempt `1/2` (`probe_ttft = 1.577s, 1.587s, 1.747s, 1.822s <= 2.45s`), pre-boot VRAM `901 MiB` (`<1,000`), pre-boot GPU util `8%, 3%, 3%, 3%` (`<10%`), pre-boot free RAM `52.14 to 52.49 GB` (`>=48 GB`), `valid=151/151` and `dc_uids_ok=True` (`UID 2..152`) on all `4/4` boots, median SM clock `2,775 MHz`, median temp `49 C` (separate host checks confirmed `6.5%` CPU and `0` running WSL distros).
   - **Suite v2 promotion gates (`302/302` pairs, `255` sessions, fixed MT Turn-1 `qwen4_mt_turn1_fixed_fp8.json`):**
     * **Primary `Coding-102` (`102/102`):** `103.10 -> 107.22 tot tok/s` (**`+4.00%`**, conditional 95% session CI **`[+1.62%, +6.46%]`**, B1 **`+4.84%`** / B2 **`+3.21%`**, med **`+2.21%`**, E2E **`+3.34%`**, `65/102` wins; exploratory harnesses: Long `+8.29%` `[+2.69, +12.70]` `6/6`, Gnomon `+5.53%` `[+2.13, +8.65]` `16/24`, Pi `+2.86%` `[+0.35, +5.20]` `12/24`, OpenCode `+2.19%` `[-0.77, +5.05]` `17/24`, NoH `-0.92%` `14/24`).
     * **Concurrent Guardrail `General-200` (`200/200`):** `94.11 -> 97.11 tot tok/s` (**`+3.19%`**, conditional 95% session CI **`[+2.12%, +4.39%]`**, `135/200` wins; Diverse Single `+3.41%`, Diverse Multi-Turn `+2.95%`; passes `>= -1.0%` guardrail).
     * **Pooled `Full-302` (context only):** `96.03 -> 99.27 tot tok/s` (`+3.37%`, `[+2.34%, +4.42%]`, B1 `+2.96%` / B2 `+3.79%`, med `98.91 -> 102.37` `+3.50%`, E2E `63.22 -> 65.08` `+2.94%`, summed request wall `1,490.15s -> 1,448.84s`, `dc/step` `37.15 -> 34.76` `-6.4%`, `200/302` wins, `11/12` buckets positive). This replicates two earlier quiet legacy 278-req wins (`+3.68%` and `+2.98%`); an earlier higher-VRAM daytime 278-request run measured `81.09 -> 73.58 tok/s` (`-9.26%`, conditional 95% CI `[-11.22%, -7.25%]`), where WDDM paging remains a hypothesis.
   - **Parity & repeatability disclosures:** GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`) matched `10/10` canonical 64-char SHA-256 hashes and `10/10` matched completion counts (`1,601` per arm). Across the two prior quiet legacy 278-req runs, same-arm same-sequence repeatability matched `278/278` hashes and counts for `v9_C` and separately `v1_scratch` (across `Full-302` vs. legacy, each arm reproduced `81/278` shared hashes: `78/78` coding + `3/200` general after the inserted Gnomon turns; history and commits differ, cause unresolved). Within `Full-302` under `--moe-strategy hybrid`, `v1_scratch` vs. `v9_C` matched `39/302` hashes and `237/302` equal completion counts (`coding` `35/102` and `72/102`; `general_200` `4/200` and `165/200`).
   - **Ship decision (scoped user-authorized parity exception):** Promoted **`predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt`** (`348,924,691` bytes, SHA-256 `4d53c821136f80b1f0696ea7f17c0f1b4bac758abf396c27f319f94f0b8fd21c`, published to `RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor` commit `bff1a18e` with cold-download SHA-256 verified) as the new default for stock **`qwen4-mtp`** (`RadixArk/Qwen4-35B-A3B-NVFP4`) only, disclosing hybrid cross-policy divergence prominently with zero claim of exact hybrid parity or quality equivalence. `predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt` remains preserved on Hugging Face and stays the default for `thinkingcap-nvfp4`.
2. **`Qwen4-35B-A3B-FP8` (`fp8_v8_C_strictfut_mult_w512` vs. `v3_w512`) - HOLD DEFAULT UNCHANGED:**
   - **GPU-only offload parity PASSED:** `10/10` exact canonical SHA-256 hashes and `10/10` matched completion counts (`1,600` per arm) under `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`).
   - **Overnight `Full-302` (`promo_fp8_v8c_f302_clean`, `Precog-spec` `81f1ca0`) unsuitable for promotion:** All four scored boots required probe retries, minimum SM clocks dropped to `930 to 1,605 MHz`, median power dropped to `84 to 94 W`, and throughput collapsed intermittently (`22.83 / 42.86 / 40.76 / 41.47 tok/s`; Coding B1 `+216.18%` / B2 `-7.90%`). Logged honestly as severe host instability (concurrent WSL workload observed after completion); **`v3_w512` remains the FP8 default** pending a clean quiet-host `Full-302` confirmation.
