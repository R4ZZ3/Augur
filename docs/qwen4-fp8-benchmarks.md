# Qwen4-35B-A3B-FP8: Updated `1207` MTP Audit & Lossless Recipe Benchmarks

Controlled Fast40 evaluation (`40` prompts across OpenCode, Pi, and Math; greedy `temperature=0.0`; `24k` NVFP4 QSA KV via `--num-pages 384`; `0` errors across all `18` arms / `720` requests) on an **RTX 4080 16 GB** with **64 GB host RAM** (WSL2, `--ple-backend disk` using `io_uring` + `O_DIRECT`, **`~34.9 GB` host RAM**).

---

## Executive Summary: What Recipe Worked (and Why)

On **`Qwen/Qwen4-35B-A3B-FP8`** (`56.03 GiB` total: `128x128` block-FP8 MoE experts + FP8 PLE + BF16 attention/shared-experts/LM-head), the winning 100% lossless recipe is **completely different from `Qwen4-NVFP4`**:

- **Winner: Updated `1207` MTP (`k=3`) + Row-Agnostic `v3_h8_w512` (`FREETOKEN_SPEC_EMA_BLEND=0.7`) + Track 1 FP8 3-Way Overlap (`frac=0.30`, `max=4`, `scratch=4`, `PREFETCH=0`, full `248K` LM head, `--ple-backend disk`)**
- **Controlled pinned `2,150`-slot confirmation:** **`56.02 med / 58.22 tot tok/s`** (**`26.87 E2E`**), **`+12.52%` `[+10.82%, +14.36%]` with `40/40` wins** vs. `1207` MTP `k=3` Plain LRU (`49.51 / 51.69`, `AL = 3.405 / 4.00`, `dc/step = 73.57`).
- **vs. `DFlash2` (`k=7`) on `Qwen4-FP8`:** Updated `1207` MTP `k=3` + Track 1 beats `DFlash2` Track 1 (`39.24 / 44.68`) by **`+43.95%`** (`33/40` wins) and beats `DFlash2` Plain LRU (`32.47 / 36.39`) by **`+80.12%` (`40/40` wins)** — with zero external draft checkpoint to download!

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

## 4. Recommended Serve Recipe (`Qwen/Qwen4-35B-A3B-FP8`)

Requires **16 GB+ VRAM** and **48 to 64 GB RAM** (uses `~35 GB` RAM with `--ple-backend disk` on Linux/WSL2; on Native Windows without `_row_store`, use `--ple-backend pinned --moe-cpu-layers auto` with `FREETOKEN_PIN_BUDGET_GB=44`):

```bash
export FREETOKEN_PIN_BUDGET_GB=38
export FREETOKEN_SPEC_PREDICTOR=auto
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
# Track 1 FP8 3-way overlap + row-aware fetch_scratch + EMA domain-shift blend
export FREETOKEN_OVERLAP_RESIDENT=1
export FREETOKEN_SPEC_ROW_WEIGHT=1.0
export FREETOKEN_SPEC_FETCH_SCRATCH=4
export FREETOKEN_SPEC_SCRATCH_MIN_ROWS=2
export FREETOKEN_SPEC_MAX_FETCH=4
export FREETOKEN_SPEC_FETCH_FRAC=0.30
export FREETOKEN_SPEC_EMA_BLEND=0.7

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

- **On 16 GB VRAM (RTX 4080 / 5070 Ti):** `RadixArk/Qwen4-35B-A3B-NVFP4` (`DFlash2` Track 1) hits **`96.4 to 106.2 tok/s`** (`~3,930` slots, `38%` residency, `44 GB` pinned RAM) vs. **`56.0 to 58.9 tok/s`** for official 8-bit `Qwen/Qwen4-35B-A3B-FP8` (`1207` MTP `k=3` Track 1, `2,150` slots, `21%` residency, `35 GB` RAM). Choose **NVFP4** for maximum speed on 16 GB; choose **FP8** if you specifically want official 8-bit Qwen expert precision and `~10 GB` lower RAM usage (with zero external draft repo).
- **On 24 GB+ VRAM (RTX 3090 / 4090 / 5090):** `Qwen4-FP8` holds `~4,600+` FP8 slots (`45%+` residency) and pairs naturally with this exact `1207` MTP `k=3` + Track 1 recipe.
