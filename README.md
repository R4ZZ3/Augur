<div align="center">
  <img src="assets/augur-banner.png" alt="Augur: Predictive Hybrid MoE Inference" width="100%" />
</div>

# Augur

**Trace-trained expert caching and speculation control for consumer GPUs.**

> *"A production line, you see. Its workers, you monitor. Future needs, you learn."*

Large MoE models do not fit in 8 to 16 GB consumer VRAM. Augur splits them automatically across **VRAM + Host RAM + NVMe SSD** (`--ple-backend auto`), runs the **exact expert weights** of the checkpoint you load (`Qwen4-35B-A3B` NVFP4/FP8, `Inkling-2-Mini`, `Qwen3.6-35B-A3B`; zero extra expert quantization and zero expert dropping), and learns routing patterns from real traces so speculative decoding stays fast instead of thrashing PCIe. *(Opt-in lossy tiers may be added later and will always be labeled separately; see the parity note under Summary Results.)*

---

## Quick Setup (Native Windows, WSL2, and Linux)

Augur runs natively on **Windows 11 (zero WSL2, CUDA 13 + MSVC)**, **WSL2**, and **Linux x86_64**.

### Option 1: Hand it to your coding agent (recommended)

Point Claude Code, OpenCode, Codex, Cursor, or Pi at [`AGENTS.md`](AGENTS.md) with one line:

```text
Clone this repo, read AGENTS.md, check my NVIDIA GPU and free VRAM, install Augur for my OS, and run the Plain LRU vs. Augur benchmark.
```

### Option 2: Install and benchmark manually (~5 minutes)

Follow [`docs/install.md`](docs/install.md) for Native Windows, WSL2, or Linux, then run the built-in one-command A/B script (Plain LRU vs. Augur Track 1 at matched GPU slots, greedy `temperature=0.0`, pretrained predictors auto-downloaded from Hugging Face):

```bash
# Single-repo Qwen4-NVFP4 winner (bundled 1207 MTP k=4 quantized on the fly to FP8, zero extra draft download):
python scripts/bench_ab.py \
  --preset qwen4-mtp \
  --model RadixArk/Qwen4-35B-A3B-NVFP4
```

*(Also supports `--preset qwen4` for DFlash2, `--preset qwen4-fp8` for official 8-bit FP8, `--preset qwen4-swift-fp8` for `ukisai/Swift-Qwen4-35B-A3B-FP8`, `--preset thinkingcap-nvfp4` for `bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4`, `--preset inkling2`, and `--preset qwen36`. See [`AGENTS.md`](AGENTS.md) for 8 GB, 12 GB, 16 GB, 24 GB, and 32 GB+ GPU tiers.)*

---

## Summary Results (RTX 4080 16 GB, 64 GB RAM, Exact Checkpoint Weights)

| Checkpoint (Loaded Weights) | Benchmark Suite | Augur Speed | Gain vs. Baseline | Platform |
| :--- | :--- | :---: | :--- | :---: |
| **Qwen4-35B-A3B NVFP4** (43.7 GB, 24k NVFP4 KV) | Fast40 (`1207` FP8 MTP `k=4` + native MTP predictor + Track 1) | **113.7 med / 114.5 tot tok/s**<br/>*(112.5 / 112.0 in ~25 GB RAM with disk PLE + Hot-PLE RAM cache)* | **+22.9%** vs. MTP LRU (**`40/40`** wins, same 3,800 slots)<br/>**+10.8%** on NVFP4 disk-PLE via `FREETOKEN_PLE_CACHE_MB=2048` (`30/40`, `[+2.8, +20.5]`) | **Windows Native**<br/>*(pinned & disk PLE)* |
| **Qwen4-35B-A3B NVFP4** (43.7 GB, 24k NVFP4 KV) | 278-req stratified 2-block ABBA (pre-1207 bundled MTP `k=4`, `AL=2.40`, 3,800 slots) | **76.7 med / 76.2 tot tok/s** *(default `v1`)*<br/>**77.7 / 77.9** *(experimental `v4` + opt-in `auto_split`)* | **+20.4%** `[+19.4, +21.5]` vs. MTP LRU (**`277/278`** wins)<br/>**+23.1%** `[+22.2, +24.0]` (**`278/278`** wins) with experimental `v4` + `auto_split` (`F=16` vs cap `4`) | **Windows Native** |
| **Qwen4-35B-A3B NVFP4** (43.7 GB, 24k NVFP4 KV) | 278-req suite (`DFlash2` Track 1) | **96.4 med / 96.5 tot tok/s** | **+28.0%** vs. Plain LRU (`268/278` wins)<br/>**+12.5%** over `v3` ML alone (`226/278`) | WSL2 |
| **Qwen4-35B-A3B FP8** (56.0 GiB, 24k NVFP4 KV) | 278-req stratified 2-block ABBA (`1207` MTP `k=3`, 2,150 slots, `disk` PLE) | **63.3 med / 61.6 tot tok/s** *(default `v3_w512`)*<br/>**64.5 / 63.9** *(experimental `v5` + opt-in `auto_split`)* | **+33.7%** `[+31.8, +35.7]` vs. MTP LRU (`139/139` B1 wins)<br/>Opt-in `auto_split` vs. `v5`: **+3.68%** `[+2.80, +4.52]` (`211/278`, 11/11 buckets, `F=16` vs cap `4`) | **Windows Native**<br/>*(`disk` PLE, 31.9 GiB RAM)* |
| **Qwen4-35B-A3B FP8** (56.0 GiB, 24k NVFP4 KV) | Fast40 (`1207` MTP `k=3` + `v3_mtp_scratch_h8_w512` + Track 1) | **60.3-65.1 med / 62.3-67.8 tot tok/s**<br/>*(29.8-31.9 E2E, 88-94 peak, 78-84s boot)* | **+21.8% to +26.5%** vs. MTP LRU (**`39/40` to `40/40`** wins, same 2,150 slots) | **Windows Native**<br/>*(`disk` PLE, 31.9 GiB RAM)* |
| **Inkling 2 Mini SF4+MX8** (20.2 GB, 64k FP8 KV) | 36-req OpenCode 64k (Track 1 + `v17`) | **66.3 med / 67.3 tot tok/s** | **+18.0%** over `v17` (`+16.1%` at same slots)<br/>**1.47x to 2.02x** vs. Strata SQ-20 live | WSL2 |
| **Qwen3.6-35B-A3B FP8** (35.0 GB, 24k ctx) | 60-req unseen single-turn (`v13`) | **91.1 med / 91.1 tot tok/s** | **+28.0% dec / +48.8% E2E** vs. Strata Q4<br/>**+41% to +45%** vs. upstream FreeToken | WSL2 |

*All speeds are greedy (`temperature=0.0`) decode tok/s on the same RTX 4080 16 GB using exact checkpoint expert weights (no additional expert quantization or expert dropping). Note: the NVFP4 278-req ABBA row above ran on a Dec 5 `RadixArk/Qwen4-35B-A3B-NVFP4` snapshot (`7d83fac3`, pre-1207 MTP head, `AL=2.40`); a subsequent quiet-host 278-req confirmation on the synced Dec 7 bundled `1207` MTP head (`b5e5f103`, `AL=2.91`, `3,800` slots) reached `92.6 med / 90.6 tot tok/s` (`57.3 E2E`) for default `v1_scratch` (see [`docs/qwen4-fp8-benchmarks.md`](docs/qwen4-fp8-benchmarks.md#9-week-2-parity-diagnostic-joint-fp8-v6--quiet-host-278-req-confirmation-dec-14-2026)). Parity: on a 10-prompt diagnostic (`temp=0.0`, `max_tokens=192`), normalized response hashes and completion counts matched for tested same-arm A/A pairs (`10/10`) and matched GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`) cross-predictor pairs (`10/10`), and repeated full 278-req hybrid arms matched `278/278` same-arm output hashes across runs; however, hybrid cross-predictor hashes matched `2/10` FP8 (`v3` vs. `v4`) and `3/10` NVFP4 (`v1` vs. `v4`) (`24/278` FP8 `v3` vs. `v4`, `25/278` FP8 `v3` vs. `v6`, and `30/278` NVFP4 `v1` vs. `v4` on 278-req; exact hybrid cross-policy parity remains open).*

---

## 1. Comparison Against Other Engines (RTX 4080 16 GB)

All engines below ran on the same RTX 4080 16 GB + 64 GB RAM. Speeds are **decode tok/s** unless marked E2E.

| Model (Loaded Checkpoint) | Strata *(Win CUDA 13)* | FreeToken *(Default / LRU)* | Magnitude *(GGUF)* | **Augur (Ours, Exact Weights)** | Augur Gain |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen4-35B-A3B**<br/>35B MoE · NVFP4 (43.7 GB) | N/A<br/>*(day-0 model)* | 49.5-54.8 tok/s *(MTP live)*<br/>92.7 / 93.2 *(Win MTP LRU)* | N/A | **113.7 / 114.5** *(Win Fast40 MTP)*<br/>**96.4 / 96.5** *(278-req DFlash2)* | **+22.9%** vs MTP LRU (`40/40`)<br/>**+28.0%** vs DFlash2 LRU (`268/278`) |
| **Inkling 2 Mini**<br/>26.4B MoE · SF4+MX8 (20.2 GB) | 44.5-51.9 tok/s *(SQ-20)*<br/>*(DSpark auto-OFF)* | 50.2-54.3 tok/s *(default)*<br/>47.1 tok/s *(64k LRU)* | Timed out *(>180s)*<br/>*(256K KV spill)* | **76.3-89.8 tok/s** *(live)*<br/>**66.3 / 67.3** *(64k OC Track 1)* | **1.47-2.02x** vs Strata<br/>**+18.0%** over `v17` |
| **Qwen3.6-35B-A3B**<br/>35B MoE · FP8 (35.0 GB) | 57.3 / 61.4 tok/s *(Q4)*<br/>26.0 / 43.5 E2E | 51.3-52.1 tok/s<br/>*(DFlash2 LRU)* | 15.5 tok/s *(Q6)*<br/>*(OpenCode)* | **73.3-74.4 tok/s** *(OC / Pi)*<br/>**91.1 tok/s** *(unseen T1)* | **+28% dec / +49% E2E** vs Strata<br/>**+41-45%** vs FreeToken |

*Versions tested: Strata `0.1.72` (Inkling SQ-20, 19.3 GB) and `0.2.22` (Qwen3.6 UD-Q4_K_XL, 22.9 GB); Magnitude `0.3.13` (NVFP4 GGUF + DFlash2) and `0.3.5` (Q6 GGUF, 33.9 GB).*

**Why Strata turned drafting off on 16 GB:** Strata's startup probe tested DSpark on `Inkling-2-Mini SQ-20` on the RTX 4080 16 GB, measured `0.97x` to `0.99x`, and disabled drafting (`45` to `52 tok/s`). Without learned eviction and draft pruning, speculative decoding thrashes a 16 GB expert cache. Augur fixes the cache first so DSpark and DFlash2 deliver real speedups.

**Exact-weight NVFP4 vs. 3.25-bit GGUF reference (Qwen4 Fast40, RTX 4080 16 GB):** On the exact same 40-request Fast40 suite, `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS` + SSD-streamed `ngram-Q8_0`, `llama.cpp b13072`) fits in `14.7 GiB` VRAM with only `~3 GB` host RAM, boots in `11.7s`, achieves `0.265s` median TTFT (`78.7 E2E`), and decodes at `93.3 med / 95.6 tot tok/s`. **Native Windows Augur Track 1 (`1207` FP8 MTP `k=4`)** uses exact NVFP4 checkpoint expert weights and decodes at **`113.7 med / 114.5 tot tok/s`** (`169.8` peak, `+22.9%` `40/40` vs MTP LRU, `+21.4%` `38/40` vs GSQ-RCO) with pinned PLE (`44 GB` RAM), or **`112.5 med / 112.0 tot tok/s`** in `~25 GB` RAM using **Native Windows `--ple-backend disk` + `FREETOKEN_PLE_CACHE_MB=2048`** (`103.7 / 99.9` without RAM cache; fits comfortably on **32 GB RAM** Windows PCs). Pick GSQ-RCO if you have 16 GB RAM or want instant boot; pick Augur if you have 32 to 64 GB RAM and want unmodified checkpoint expert weights and faster decode.

---

## 2. How Augur Works & What We Learned

Augur trains lightweight neural predictors on real routing traces to learn **eviction**, **prefetch**, and **draft-pruning** policies, paired with our Track 1 systems stack:

```text
[1. Fast Speculative Draft]   [2. Trace Predictor]       [3. Hybrid Execution & Policy]
Pruned 32K+1K FP8 draft head  Scores future expert       NVFP4 & MXFP8 3-way overlap (GPU || PCIe || CPU)
+ MLP FP8 (target verify      reuse & predicts draft     + row-aware non-evicting fetch_scratch
 keeps full 248K BF16         row acceptance             + adaptive 30% PCIe/CPU split
 LM head)                     (CUDA-graphed)             Qwen4: v3 Evict | Inkling 2: v17 + SpecDec++
```

### Progress Timeline

| Milestone | Model & Scope | Key Result (RTX 4080 16 GB) |
| :--- | :--- | :--- |
| **Jun 2026** | Early OLMoE routing & sparsity studies | Validated trace-driven expert reuse predictability across MoE layers |
| **Nov 2026** | **Qwen3.5 & Qwen3.6-35B-A3B FP8 (`v13`)** | Learned eviction + paced prefetch + 3-way CPU hybrid: **91.1 tok/s** unseen T1, **+28% dec / +49% E2E** vs. Strata 0.2.22 |
| **Nov 29 - Dec 3, 2026** | **Inkling 2 Mini (`v17`)** | CUDA-graphed DSpark + single-pass eviction + admit gate + SpecDec++: **1.47x to 2.02x** vs. Strata 0.1.72 SQ-20 across [6 live demos](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v1) |
| **Dec 4 - 5, 2026** | **Qwen4-35B-A3B NVFP4 + DFlash2 (`v1 -> v2_h8`)** | Day-0 DFlash2 causal GQA + HC-mix fixes (`AL 3.69 -> 5.54`), 6k traces: **103.5 to 121.2 tok/s** across [3 live demos](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v2-qwen4) |
| **Dec 6, 2026** | **Qwen4 `v3` (9k traces) + HF Auto-Download** | Added long 1,024-tok & live 4-turn traces, `FREETOKEN_SPEC_PREDICTOR=auto`, and 278-req zero-leakage audit (`v3_h8_w512`) |
| **Dec 7, 2026** | **Qwen4 Track 1 Lossless Systems Stack** | NVFP4 3-way overlap + row-aware `fetch_scratch` + pruned `32K+1K` FP8 DFlash2 head + MLP FP8: **96.4 / 96.5 tok/s** (**+28.0%** vs. LRU, `268/278` wins) |
| **Dec 8, 2026** | **Native Windows Augur + Inkling 2 Track 1** | Zero-WSL2 Windows port (**94.4 / 106.2 tok/s**, **+4.4%** over WSL2 on Qwen4 Fast40) + MXFP8/DSpark Track 1 port on Inkling 2 Mini (**+18.0%** over `v17`, `189 MiB` VRAM freed) |
| **Dec 9, 2026** | **Native Windows Disk PLE + Native `1207` MTP Predictors** | Ported `_row_store` (`--ple-backend disk`) to Win32 `OVERLAPPED` + `NO_BUFFERING` + `nvcuda.dll` wait-sync (**`21.7 GiB` RAM** on NVFP4 for 32 GB PCs; **`78s` boot** on FP8 vs `360s` WSL2) and trained native `1207` MTP `sep_v10` predictors (**`64.2 / 66.1 tok/s`** on `Qwen4-FP8`, `+25.1%` `40/40` vs LRU, `+8.1%` `36/40` vs `v3 EMA=0.7`; **`113.7 / 114.5 tok/s`** on `Qwen4-NVFP4`, `40/40` vs LRU) |
| **Dec 11, 2026** | **Colab v3 Zero-Boilerplate `1207` MTP (`776.5k` Steps) + Auto RAM Tiering** | Collected `5,920` zero-boilerplate real-capture + SWE-bench + `1,024`-tok + live 4-turn traces (`776,451` steps); new `v3_mtp_scratch_h8_w512` beat v1 by **`+3.23%`** (`[+1.33, +4.89]`, `26/40`, wins OpenCode/Pi/Math) on **`Qwen4-FP8`** (`60.3 / 62.3 tok/s`, `+21.8%` `39/40` vs LRU) and `v3_mtp_scratch_h8_w768` hit **`114.54 tot / 176.1 peak`** (`+3.9%` Math) on **`Qwen4-NVFP4`**; added host-RAM auto `pinned`/`disk` PLE selection and 3-way pin-budget accounting |
| **Dec 12 - 13, 2026** | **Hot-PLE RAM Cache + Opt-In Auto-Split + 278-Req Stratified ABBA Audit** | Added 2-way Hot-PLE RAM cache (`FREETOKEN_PLE_CACHE_MB=2048`, **`+10.84%`** `[+2.80, +20.45]` on NVFP4 `--ple-backend disk`, `112.0 tot` in ~25 GB RAM), paired AVX-512F block-FP8 CPU kernel, and opt-in startup-calibrated deadline-aware CPU/PCIe split (`FREETOKEN_SPEC_AUTO_SPLIT=1`, `F=16` vs fixed cap `4`: **`+3.68%`** `[+2.80, +4.52]` vs experimental `v5_gnomon` on FP8 278-req across 11/11 buckets and **`+1.23%`** `[+0.59, +1.86]` vs experimental `v4` on NVFP4 278-req); ran full 278-req counterbalanced ABBA confirmation + 5-prompt `offload` vs. `hybrid` parity check (`5/5` normalized hash matches for GPU-only LRU vs `v3` and hybrid `v3` A/A) |

Three principles guide every change in this repo:

1. **Watch the experts, not guesses:** Across dozens of MoE layers and thousands of experts, which experts fire next depends strongly on your harness, domain, and the draft model's hidden states.
2. **Separate engine wins from ML wins:** Every ablation compares **Plain LRU** against **Augur** at the exact same VRAM and cache slot count, with session-clustered paired bootstrap 95% confidence intervals.
3. **Report what failed:** Under `hybrid` mode on both **Inkling 2 Mini** (`-3.5%`) and **Qwen4-35B-A3B** (`-6.6%` ungated; `-10.1%` admission-gated prefetch at `88.9%` precision; `-8.16%` FP8 / `-1.44%` NVFP4 for blind `early=keep`), async prefetch slowed decode down because `hybrid` already overflows excess misses cheaply to CPU. On Qwen4 `1207` MTP, cumulative draft confidence stop (`conf_stop`) regressed (`-2.6%` FP8, `-3.6%` to `-53.8%` NVFP4) and defaults to `0.0`, manual over-fetching (`frac=0.40, max=6`) regressed `-4.89%` on FP8, and the coding-weighted `v5_gnomon` FP8 checkpoint won coding (`+4.1%` OpenCode, `+4.2%` Pi) but was flat overall on 278-req (`-0.03%`, `[-1.09, +1.03]`), so `v3_mtp_scratch_h8_w512` remains the default FP8 predictor.

---

## 3. Detailed Benchmarks (RTX 4080 16 GB)

### A. Qwen4-35B-A3B NVFP4 + DFlash2: Track 1 Lossless Stack (278-Request Zero-Leakage Suite)

Building on `v3_h8_w512`, **Track 1** adds four systems upgrades inspired by [Basalt](https://github.com/jesdga95/basalt). Target model expert weights and full `248K`-vocab verification remain unmodified:

1. **NVFP4 3-Way Overlap (Resident GPU GEMM || PCIe Fetch || CPU Misses):** Computes resident GPU hits immediately (skipping inactive `slot < 0` rows in-kernel) in parallel with PCIe transfers and CPU cold-miss math, then finishes only the newly fetched experts in Pass-2 (`+4.70%` paired on Fast40, `35/40` wins, `40/40` exact greedy parity).
2. **Row-Aware Priority + Non-Evicting `fetch_scratch` + Adaptive PCIe Split:** Prioritizes missed experts shared across multiple verify rows and lands cold multi-row misses in a `4`-slot (`~6.8 MiB`) non-evicting scratch buffer so they do not evict hot learned-cache experts. An adaptive `30%` fetch cap (`max 4` per layer) prevents PCIe stalls (`-9.6%` to `-14.3%` `dc/step`).
3. **Pruned `32K+1K` FP8 DFlash2 Draft Head + `int8` Codebooks:** Projects only a `32,768`-token frequent base vocabulary plus a live `1,024`-token prompt ring (`0` GPU-to-CPU syncs), cutting draft LM-head time `20.8x` (`1.683 ms -> 0.081 ms`) while target verification stays full `248,320`-token BF16.
4. **MLP-Only FP8 Drafter + Auto Cache Expansion:** Quantizes only DFlash2's large MLP projections to FP8 while keeping `fc`/`qkv`/`o` in BF16, preserving draft acceptance length and freeing `~235 MiB` net VRAM for extra permanent MoE expert slots under `--moe-cache-auto`.

All four arms below ran back-to-back on an idle RTX 4080 16 GB (`1,112` requests, `0` errors, greedy `temperature=0.0`, `--memory-ratio 0.86`, `1.81` to `2.01 GiB` free VRAM, zero WDDM spikes):

| Arm (278-Req Zero-Leakage Suite) | GPU Slots | Coding (78)<br/>*med / tot* | Diverse Single (100)<br/>*med / tot* | Diverse Multi (100)<br/>*med / tot* | **Grand Total (278)**<br/>*med / tot (E2E)* | vs. Plain LRU<br/>*(paired 95% CI, wins)* | vs. `v3_h8_w512`<br/>*(paired 95% CI, wins)* | `dc/step` | `AL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain LRU** *(baseline)* | 3,800 | 76.2 / 76.8 | 76.6 / 79.2 | 73.7 / 74.7 | 75.7 / 76.9 *(49.9)* | baseline | - | - | 3.26 |
| **`v3_h8_w512`** *(Augur ML)* | 3,800 | 89.0 / 88.7 | 86.0 / 90.6 | 82.4 / 83.8 | 86.1 / 87.4 *(53.0)* | **+14.3%** `[+13.0, +15.6]` (249/278) | baseline | 46.97 | 3.26 |
| **Track 1 + `v3_h8_w512`** *(pinned)* | 3,800 | 96.8 / 97.9 | 99.1 / 102.7 | 85.9 / 86.3 | **93.2 / 94.7** *(56.0)* | **+26.1%** `[+24.3, +27.8]` (**266/278**) | **+10.8%** `[+9.3, +12.4]` (**220/278**) | 42.45 (`-9.6%`) | 3.22 |
| **Track 1 + `v3_h8_w512` (`auto`)** | **3,916** | **101.2 / 102.4** | **101.9 / 103.3** | **87.5 / 87.8** | **96.4 / 96.5** *(56.3)* | **+28.0%** `[+26.2, +29.9]` (**268/278**) | **+12.5%** `[+10.9, +14.1]` (**226/278**) | **40.24** (`-14.3%`) | 3.18 |

#### Native Windows Augur vs. WSL2 & 3.25-Bit GGUF (Qwen4 Fast40, RTX 4080 16 GB)

| Runtime (Qwen4-35B-A3B, Fast40 40 Reqs) | Weights | Host RAM | GPU Slots | OpenCode<br/>*med / tot* | Pi<br/>*med / tot* | Math<br/>*med / tot* | **All 40 Reqs**<br/>*med / tot (E2E)* | TTFT med |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Augur Native Windows** *(`1207` FP8 MTP `k=4`, native predictor, pinned PLE)* | **Native NVFP4 (lossless)** | 44 GB pin | 3,800 | **110.2 / 109.3** | **113.3 / 114.2** | 124.8 / 119.5 *(169.8 peak)* | **113.7 / 114.5** *(50.7)* | 2.107s |
| **Augur Native Windows** *(`1207` FP8 MTP `k=4`, `--ple-backend disk`)* | **Native NVFP4 (lossless)** | **21.7 GiB** *(32 GB PCs!)* | 3,816 | 101.8 / 103.5 | 99.0 / 89.2 | 115.5 / 107.6 *(163.0 peak)* | **103.7 / 99.9** *(47.3)* | 1.987s |
| **Augur Native Windows** *(`1207` MTP `k=3`, native `ft_v3`, `--ple-backend disk`)* | **Official FP8 (lossless)** | **31.9 GiB** *(78s boot)* | 2,150 | 62.4 / 61.6 | 62.8 / 62.9 | 75.0 / 73.1 *(91.4 peak)* | **64.2 / 66.1** *(31.9)* | 3.053s |
| **Augur Native Windows** *(`DFlash2 k=7`, Track 1)* | **Native NVFP4 (lossless)** | 44 GB pin | 3,931 | 93.3 / 94.5 | 82.0 / 82.9 | **170.5 / 162.5** *(212.2 peak)* | 94.4 / 106.2 *(48.2)* | 2.196s |
| **Augur WSL2** *(Track 1)* | **Native NVFP4 (lossless)** | 44 GB pin | 4,093 | 95.3 / 95.6 | 85.1 / 85.0 | 158.0 / 150.7 | 95.0 / 101.8 *(46.2)* | 2.410s |
| `llama.cpp b13072` GSQ-RCO *(reference)* | IQ3_XXS (3.25-bit) | ~3 GB (SSD ngram) | full VRAM | 92.3 / 92.5 | 93.1 / 93.2 | 101.2 / 100.6 | 93.3 / 95.6 *(78.7)* | **0.265s** |

*Native Windows Augur uses MSVC-compiled AVX-512F + AVX-512VNNI CPU MoE kernels with physical-core pinning (`GetLogicalProcessorInformationEx` + `SetThreadAffinityMask`) and `triton-windows` with zero `flashinfer` or `sgl_kernel`, beating WSL2 by `+4.4%` total decode throughput and `-0.21s` median TTFT.*

#### Live Qwen4 Coding Demos (1080p 3-Way Comparison Videos)

Click any preview below to open the full 1080p comparison MP4 (hosted on [`demo-videos-v2-qwen4`](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v2-qwen4)):

| OpenCode 24k Snake (`2.09x` dec vs MTP · **114.3 tok/s**) | Pi 24k Snake (`2.21x` dec / `2.16x` E2E · **121.2 tok/s**) | OpenCode 4-Turn Particle Sim (`2.09x` dec · **73.9s vs 156.6s**) |
| :---: | :---: | :---: |
| [![Qwen4 OpenCode 24k Snake](assets/thumbs/qwen4_opencode_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_24k_3way.mp4) | [![Qwen4 Pi 24k Snake](assets/thumbs/qwen4_pi_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_pi_24k_3way.mp4) | [![Qwen4 OpenCode 4-Turn Particle Sim](assets/thumbs/qwen4_multiturn_opencode_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_multiturn_24k_3way.mp4) |

<details>
<summary><b>Click to expand: Full 278-Request Pure ML Breakdown (v2_h8 vs v3_h8_w512 vs v3_h8_w1024, Identical 3,800 Slots)</b></summary>

To test whether Augur generalizes beyond coding traces, we built a **200-request non-coding suite** covering Math (`MATH-500` + `GSM8K` test), Open Questions (`WildBench v2`), Science/STEM (`MMLU-Pro`), Humanities & Logic (`MMLU-Pro` + `WildBench`), Writing & Editing (`WildBench` + `IFEval`), live 2-turn chat (`MT-Bench`), and deep 3-to-9-turn conversations (`WildBench`), plus `78` coding & long `1,024`-token build requests (`278` paired requests, `0` exact/substring overlap across `502,740` audited training docs).

| Category (`n` reqs) | Plain LRU *(med / tot)* | `v2_h8` *(med / tot · vs LRU)* | **`v3_h8_w512` (Default)** *(med / tot · vs LRU)* | `v3_h8_w1024` *(med / tot · vs LRU)* | `dc/step` *(v2 / w512 / w1024)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Math** (`20`, MATH-500 + GSM8K) | 123.1 / 119.9 | 156.0 / 152.3 (**+28.1%**) | **157.3 / 152.8** (+27.5%, **20/20**) | 148.1 / 139.4 (+16.6%) | 58.8 / 58.4 / **57.6** |
| **Open Questions** (`20`, WildBench) | 73.1 / 66.8 | 79.5 / 80.5 (**+19.9%**) | **82.7 / 79.2** (+17.2%, **20/20**) | 74.8 / 74.2 (+11.1%) | 38.6 / **36.5** / 37.6 |
| **Science / STEM** (`20`, MMLU-Pro) | 100.8 / 95.0 | 119.8 / 109.1 (+15.2%) | **117.2 / 112.4** (**+17.8%**) | 103.4 / 97.6 (+3.0%) | 56.0 / 55.4 / **55.3** |
| **Humanities & Logic** (`20`) | 74.8 / 74.4 | 81.8 / 83.4 (+12.1%) | **86.7 / 83.1** (**+12.1%**) | 81.4 / 79.3 (+7.4%) | 49.6 / 48.5 / **48.3** |
| **Writing & Editing** (`20`, IFEval/WB) | 76.4 / 74.4 | 83.8 / 82.6 (+11.1%) | **83.8 / 83.2** (**+11.8%**) | 84.9 / 80.6 (+8.8%) | 48.4 / **47.2** / 48.0 |
| **All Diverse Single-Turn (`100`)** | 79.4 / 81.8 | 90.7 / 95.0 (+18.3%) | **91.9 / 95.3** (**+18.4%**, **94/100**) | 86.3 / 88.8 (+9.8%) | *w512 < v2 on 5/5* |
| **MT-Bench Live 2-Turn (`70`)** | 81.6 / 80.4 | **92.3 / 90.9** (**+14.9%**) | 91.2 / 88.8 (+13.0%) | 88.4 / 87.1 (+9.5%) | 45.6 / **43.2** / 44.9 |
| **WildBench Deep MT (`30`, 3-9t)** | 70.9 / 73.3 | **77.7 / 81.8** (**+12.1%**) | 78.4 / 80.1 (+8.8%) | 75.7 / 76.5 (+6.3%) | 45.5 / **43.8** / 44.8 |
| **Coding & 1k Builds (`78`)** | 80.4 / 79.3 | 92.3 / 92.4 (**+16.7%**) | **93.8 / 93.1** (+15.7%, **76/78**) | 90.6 / 89.1 (+12.9%) | *w512 best on 3/4* |
| **Grand Total (`278` reqs)** | 79.2 / 79.8 | 89.3 / **91.5** (**+16.4%**, 256/278) | **90.4** / 90.9 (+15.3%, 253/278) | 86.0 / 86.6 (+10.2%, 238/278) | **w512 < v2 on 10/11** |

</details>

Full Qwen4-NVFP4 ablations are in [docs/qwen4-spec-benchmarks.md](docs/qwen4-spec-benchmarks.md). Full official 8-bit **`Qwen/Qwen4-35B-A3B-FP8`**, **`1207` FP8 MTP (`k=3..6`)**, and exploratory **`Swift-Qwen4-35B-A3B-FP8`** & **`ThinkingCap-Qwen4-35B-A3B-NVFP4`** trials (including swapping the `1207` FP8 MTP head onto ThinkingCap for `99.23 med / 87.74 tot tok/s`, `AL=3.118`) are in [docs/qwen4-fp8-benchmarks.md](docs/qwen4-fp8-benchmarks.md).

---

### B. Inkling 2 Mini: Track 1 Lossless Port & Live Demos vs. Strata SQ-20

Porting Track 1 onto `thinkingmachines/Inkling-2-Mini` (MXFP8 + NVFP4 3-way overlap, row-aware `fetch_scratch`, pruned `32K+1K` FP8 DSpark draft head with pruned `fold_weight`, and MLP-only FP8 DSpark) freed **189 MiB VRAM** (`704 -> 515 MiB` DSpark) and added **+16.1% to +18.0%** on top of our already-tuned `v17` predictor (64k OpenCode 36 reqs, `0` errors across all 108 requests):

| Arm (Inkling 2 Mini 64k OpenCode, 36 reqs) | GPU Slots | DSpark VRAM | Free VRAM | Med Decode | Tot Decode | E2E (tok/s) | Wall (s) | Paired Delta vs. `v17` Base (95% CI, wins) | `AL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`v17` Base** *(evict + admit + SpecDec++)* | 1,500 | 704 MiB | 1.92 GiB | 59.83 | 58.14 | 28.87 | 201.5s | baseline | 3.97 |
| **`v17` + Track 1** *(identical 1,500 slots)* | 1,500 | **515 MiB** (`-189 MiB`) | **2.16 GiB** | **67.69** | 66.78 | 33.17 | **169.1s** (`-32.4s`) | **+16.10%** `[+10.44, +21.97]` (**32/36 wins**) | **4.13** |
| **`v17` + Track 1 (`auto`)** | **1,582** (`+82`) | **515 MiB** (`-189 MiB`) | 1.90 GiB | 66.31 | **67.31** | **33.93** (`+17.5%`) | 171.1s (`-30.4s`) | **+17.97%** `[+12.06, +24.11]` (**29/36 wins**) | 4.07 |

Click any preview below to open the 1080p side-by-side MP4 vs. Strata 0.1.72 SQ-20 (hosted on [`demo-videos-v1`](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v1)):

| OpenCode 24k Snake (`2.02x` dec / `1.75x` E2E) | Pi 24k Snake (`1.80x` dec / `1.64x` E2E) |
| :---: | :---: |
| [![OpenCode 24k Snake](assets/thumbs/opencode_24k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_24k_vs_strata_3way.mp4) | [![Pi 24k Snake](assets/thumbs/pi_24k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_24k_vs_strata_3way.mp4) |
| **OpenCode 64k 4-Turn Particle Sim (`1.61x` dec)** | **Pi 64k 4-Turn Particle Sim (`1.54x` dec)** |
| [![OpenCode 64k 4-Turn Sim](assets/thumbs/multiturn_opencode_64k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_multiturn_64k_vs_strata_3way.mp4) | [![Pi 64k 4-Turn Sim](assets/thumbs/multiturn_pi_64k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_multiturn_64k_vs_strata_3way.mp4) |

<details>
<summary><b>Click to expand: Inkling 2 Mini Pure ML Ablation, DFlash2 Transfer &amp; Qwen3.6-35B-A3B FP8 Results</b></summary>

#### Inkling 2 Mini: Controlled Pure ML Gain vs. Plain LRU (Same Engine & VRAM)

| Held-Out Agent Suite | Cache Slots | Med Decode (tok/s) | Tot Decode (tok/s) | Pure ML Gain (vs. LRU) |
| :--- | :---: | :---: | :---: | :---: |
| OpenCode 64k (12 GB-Class): Plain LRU | 1,100 | 47.14 | 47.47 | baseline |
| **OpenCode 64k: `v17` + Admit + SpecDec++ (`tau=0.25`)** | 1,100 | **54.55** | **54.60** | **`+15.04%` `[+12.4%, +17.7%]` (33/36 wins)** |
| OpenCode 64k (Full 16 GB): Plain LRU | 1,607 | 60.80 | 60.15 | baseline |
| **OpenCode 64k (Full 16 GB): `v17` + Queue + Admit** | 1,606 | **66.30** | **66.34** | **`+9.0%` med / `+10.3%` tot** |
| Pi 64k (`pi-adapted` LoRA, 1,100 slots): Plain LRU | 1,100 | 50.34 | 49.76 | baseline |
| **Pi 64k (`pi-adapted` LoRA): `v17_pi` + SpecDec++** | 1,100 | **61.24** | **60.66** | **`+21.7%` med / `+21.9%` tot (`-33.1s` wall)** |
| `DFlash2` 64k, 1,100 slots + Augur Zero-Shot vs. LRU | 1,100 | **52.16** vs 38.39 | **51.09** vs 37.60 | **`+35.9%` dec / `+75.2%` E2E** |

#### Qwen3.6-35B-A3B FP8: Standardized 3-Tier Suite (24k Context, RTX 4080 16 GB)

| Engine / Arm | Format | Tier 1 Unseen (60) | Tier 2 5-Turn (60) | Tier 3a OpenCode (36) | Tier 3b Pi (34) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Augur `v13` Best** (`v13_sep_3way` / `v13_oc_ft` / `v13_pi_ft`) | **FP8 (8-bit)** | **91.09 / 91.05** | 87.20 / **87.42** | **69.94 / 73.34** (**38.71** E2E) | **70.84 / 74.43** (**46.57** E2E) |
| **Strata 0.2.22** (MTP, Native Win) | UD-Q4_K_XL (4-bit) | 81.06 / 79.89 | **90.09** / 87.00 | 59.07 / 57.30 (26.01 E2E) | 61.19 / 61.44 (43.52 E2E) |
| FreeToken Default (DFlash 2, LRU) | FP8 (8-bit) | 64.61 / 64.93 | 61.77 / 62.02 | 50.66 / 52.07 (33.58 E2E) | 47.77 / 51.30 (39.48 E2E) |

Pretrained `v13` checkpoints are on Hugging Face: [RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor](https://huggingface.co/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor). Full Qwen3.6 breakdowns are in [docs/qwen36-spec-benchmarks.md](docs/qwen36-spec-benchmarks.md).

</details>

---

## 4. Pretrained Predictors & Custom Trace Training

All trained predictors and acceptance heads are hosted publicly on Hugging Face. Setting `FREETOKEN_SPEC_PREDICTOR=auto` (and `FREETOKEN_SPEC_ACCEPT_HEAD=auto` on Inkling) automatically downloads and caches the matching checkpoint for `--model` via `huggingface_hub`.

| Model | Hugging Face Predictor Repo | Default Checkpoint |
| :--- | :--- | :--- |
| **Qwen4-35B-A3B (NVFP4 & FP8)** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_dflash2_k7_qwen4_v3_h8_w512_base.pt` (DFlash2), `predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt` (NVFP4 MTP), `predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt` (FP8 MTP) |
| **Swift-Qwen4-35B-A3B-FP8** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt` (native Swift lean `w=512`) |
| **ThinkingCap-Qwen4-35B-A3B-NVFP4** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt` (zero-shot; supports `--draft Qwen/Qwen4-35B-A3B-FP8` for `1207` MTP) |
| **Inkling 2 Mini** | [RASMUS/inkling-2-mini-spec-predictor](https://huggingface.co/RASMUS/inkling-2-mini-spec-predictor) | `predictor_dspark_k7_token_v17_inkling_base.pt` + `accept_head_v17_inkling.pt` |
| **Qwen3.6-35B-A3B-FP8** | [RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor](https://huggingface.co/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor) | `predictor_dflash2_k7_token_v13_sep.pt` |

To adapt Augur to your own coding harness or prompts in under a minute, use [`tools/predictor_cli.py`](tools/predictor_cli.py):

```bash
python tools/predictor_cli.py models
python tools/predictor_cli.py traces --model inkling2
python tools/predictor_cli.py serve-config --model inkling2 --vram 16 --collect routing,accept
```

---

## 5. Using Augur With Agent Harnesses (`gnomonharness`)

Augur includes built-in agent-harness support on `/v1/chat/completions`:

- **Engine-level `--ple-backend auto` (default):** Automatically chooses `pinned` (full RAM) on high-RAM workstations (e.g., 128 GB RAM for Qwen4-FP8) or `disk` (direct NVMe PLE streaming) when live available host RAM or the platform pin budget is tighter.
- **SSE Keep-Alives (`FREETOKEN_SSE_KEEPALIVE_S=5.0`):** Emits `: keep-alive` frames during long multi-turn prefills so HTTP clients do not drop idle connections.
- **Per-Turn Telemetry Wire Contract (`x-augur-*` + `augur_telemetry`):** Echoes `x-session-id` as `x-augur-session-id` and exposes `kv_used_pct`, `moe_slots`, `cache_hit_ratio`, `prefill_ms`, `decode_tps`, `spec_accept_rate`, and `moe_demand_copies_per_step` when `--enable-cache-report --enable-timings-report` are set.

Recommended launch for **`Qwen/Qwen4-35B-A3B-FP8`** with [`gnomonharness`](https://github.com/eljaplacido/gnomonharness):

```bash
FREETOKEN_SPEC_PREDICTOR=auto \
python -m freetoken.cli serve \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 1919 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
  --memory-ratio 0.90 --max-seq-len-override 24576 \
  --ple-backend auto --embed-weights host \
  --moe-strategy offload --expert-load bounded --pretouch-host-banks \
  --moe-cache-scope unified --moe-cache-auto \
  --moe-demand-copy-stripes 16 \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --speculative-algorithm mtp --speculative-num-steps 3 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --enable-cache-report --enable-timings-report
```

See [docs/gnomon-wire-contract.md](docs/gnomon-wire-contract.md) for the exact HTTP/SSE header and `augur_telemetry` JSON schema, and [docs/gnomon-fp8-benchmarks.md](docs/gnomon-fp8-benchmarks.md) for live multi-turn `gnomonharness` benchmark results on `Qwen4-35B-A3B-FP8`.

---

## Credits, Attribution & License

- **[FreeToken](https://github.com/FlashML-org/FreeToken) (Apache-2.0, [paper](https://arxiv.org/abs/2608.16157), [license](LICENSE)):** **Augur** started as an Apache-2.0 fork of `FlashML-org/FreeToken` and has since diverged into its own predictive MoE inference engine. The FreeToken team did not make or review this fork. If you use the underlying engine or kernels, please cite FreeToken.
- **[Basalt](https://github.com/jesdga95/basalt) (MIT):** Several lossless systems ideas in our Track 1 stack were directly inspired by `jesdga95/basalt`, including row-multiplicity PCIe prioritization (`bus_by_rows`), non-evicting `fetch_scratch` slots for cold multi-row misses, adaptive PCIe/CPU fetch ratio splitting, and the pruned draft vocabulary design (with our `qwen4_draft_vocab_32k.pt` base frequency list bootstrapped from Basalt's MIT-licensed `data/draft-vocab/qwen4-mtp.txt` alongside our empirical traces). Credit also goes to the upstream open-source inference projects Basalt builds upon and references, including **Strata**, **Infernix**, and **NInfer**.
- **Models & Research:** Native model and drafter weights from **[RadixArk](https://huggingface.co/RadixArk)** (`Qwen4-35B-A3B-NVFP4` & `DFlash2`), **[Thinking Machines](https://huggingface.co/thinkingmachines)** (`Inkling-2-Mini`), and **[Qwen](https://huggingface.co/Qwen)** (`Qwen4-35B-A3B-FP8` & `Qwen3.6-35B-A3B-FP8`); plus research insights from **SpecDec++**, **Apex** ([arXiv:2610.23006](https://arxiv.org/abs/2610.23006)), and **Fewer Expert Transfers Without Changing Routing** ([arXiv:2611.15842](https://arxiv.org/abs/2611.15842)).
