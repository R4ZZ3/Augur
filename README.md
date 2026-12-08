<div align="center">
  <img src="assets/augur-banner.png" alt="Augur: Predictive Hybrid MoE Inference" width="100%" />
</div>

# Augur

**Trace-trained expert caching and speculation control for consumer GPUs.**

> *"A production line, you see. Its workers, you monitor. Future needs, you learn."*

Big MoE models do not fit in consumer GPU VRAM. Hybrid engines like **Strata**, **FreeToken**, and **Magnitude** keep active experts on the GPU and offload the rest to RAM, while speculative decoding adds extra cache pressure by checking several draft tokens at once.

**Augur** learns routing and speculation patterns from real usage traces. We evaluate eviction, prefetch, admission, and draft-pruning options **model by model**, keep only what actually beats the baseline, and publish the benchmarks so you can pick the right setup for your hardware.

### Headline Results (RTX 4080 16 GB, 64 GB RAM, 100% Lossless)

- **Qwen4-35B-A3B NVFP4 + DFlash2 + Track 1 Systems Stack (43.7 GB on 16 GB VRAM, 24k ctx):** **96.4 med / 96.5 tot tok/s** across a **278-request zero-leakage suite** (**+28.0% vs. Plain LRU, `268/278` wins; +12.5% on top of `v3_h8_w512`, `226/278` wins**, `-14.3%` PCIe demand copies, **100% lossless**): **`102.4 tot`** on coding (`+33.3%` vs LRU), **`103.3 tot`** on unseen non-coding single-turn (`177.9 med` on Math), and **`87.8 tot`** on live multi-turn chat. Even at identical pinned `3,800` slots, Track 1 gains **+26.1% vs. LRU (`266/278` wins) / +10.8% vs. `v3_h8_w512` (`220/278` wins)**. Live coding demos already hit **103.5 to 121.2 tok/s** (**2.09x to 2.21x faster decode** vs. FreeToken MTP `k=3` offload) before Track 1.
- **Qwen4 Pure ML Eviction Gain (`v3_h8_w512` vs. Plain LRU, identical 3,800 slots, 278-req zero-leakage audit):** **+15.3% to +16.4% overall** (`253/278` to `256/278` wins), including **+15.7% to +16.7%** on coding (**+20.0%** on 1,024-tok builds) and **+15.2% to +16.3%** across **200 zero-leakage non-coding single-turn & multi-turn prompts** (peaking at **+27.5% to +28.1% / `157.3 tok/s` med** on unseen Math; `0` overlap across `502,740` audited training docs) with **zero AL loss**.
- **Inkling 2 Mini vs. Strata 0.1.72 SQ-20 (same native SF4+MX8):** **1.47x to 2.02x faster decode** (`1.42x` to `1.75x` E2E) across 6 live coding demos, **+15.0% to +21.9%** pure ML gain over Plain LRU, and **+35.9% decode / +75.2% E2E** zero-shot transfer onto `DFlash2`.
- **Qwen3.6-35B-A3B FP8 (35 GB on 16 GB VRAM):** **91.1 tok/s** unseen single-turn decode, **+28.0% decode / +48.8% E2E** over Strata 0.2.22 (4-bit GGUF), and **+41% to +45%** over upstream FreeToken DFlash2.

---

## 1. Comparison Against Other Hybrid Engines (RTX 4080 16 GB)

All engines below were tested on the same RTX 4080 16 GB with 64 GB host RAM using their standard settings. All speeds are **decode tok/s** unless marked E2E.

| Model (Native Weights) | Strata *(Win CUDA 13)* | FreeToken *(Default / LRU)* | Magnitude *(GGUF)* | **Augur (Ours)** *(100% lossless)* | Augur Gain |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen4-35B-A3B**<br/>35B MoE · NVFP4 (43.7 GB) | N/A<br/>*(day-0 model)* | **49.5-54.8 tok/s** *(MTP live)*<br/>75.7 med / 76.9 tot *(278-req LRU)* | N/A | **103.5-121.2 tok/s** *(live)*<br/>**96.4 med / 96.5 tot** *(278-req Track 1)* | **2.09-2.21x** vs MTP<br/>**+28.0%** vs LRU *(268/278)* |
| **Inkling 2 Mini**<br/>26.4B MoE · SF4+MX8 (20 GB) | **44.5–51.9 tok/s** *(SQ-20)*<br/>*(DSpark auto-OFF)* | **50.2–54.3 tok/s** *(default)*<br/>47.1 tok/s *(64k LRU)* | **Timed out** *(>180s)*<br/>*(256K KV VRAM spill)* | **76.3–89.8 tok/s** *(live)*<br/>73.5–81.4 tok/s *(suites)* | **1.47–2.02x** vs Strata<br/>**+15.0–21.9%** vs LRU |
| **Qwen3.6-35B-A3B**<br/>35B MoE · FP8 (35.0 GB) | **57.3 / 61.4 tok/s** *(4-bit Q4)*<br/>26.0 / 43.5 E2E | **51.3–52.1 tok/s**<br/>*(DFlash2 LRU)* | **15.5 tok/s** *(Q6)*<br/>*(OpenCode)* | **73.3–74.4 tok/s** *(OC / Pi)*<br/>**91.1 tok/s** *(unseen T1)* | **+28% dec / +49% E2E** vs Strata<br/>**+41–45%** vs FreeToken |

*Versions tested: Strata `0.1.72` (Inkling SQ-20, 19.3 GB) and `0.2.22` (Qwen3.6 UD-Q4_K_XL, 22.9 GB); Magnitude `0.3.13` (NVFP4 GGUF + DFlash2) and `0.3.5` (Q6 GGUF, 33.9 GB). FreeToken and Augur both run the exact native weights listed in column 1.*

> **Why Strata turned drafting off on 16 GB:** Strata's own startup probe tested DSpark on `Inkling-2-Mini SQ-20` on the RTX 4080 16 GB, measured `0.97x` to `0.99x`, and automatically switched drafting off (`45` to `52 tok/s`). Without smart eviction and draft pruning, speculative decoding thrashes a 16 GB expert cache. Augur fixes the cache first, so DSpark delivers a real speedup instead of stalling.

---

## 2. Project Progress & What We Learned

This project started in **June 2026** while reading papers on MoE inference and sparsity. The initial idea was simple: combining sparse MoE models, routing prediction, and speculative decoding should make 35B+ MoE models run fast on regular consumer GPUs.

### Progress Timeline

| Milestone | Model & Scope | Key Result (RTX 4080 16 GB) |
| :--- | :--- | :--- |
| **Jun 2026** | Early OLMoE routing & sparsity studies | Validated trace-driven expert reuse predictability across MoE layers |
| **Nov 2026** | **Qwen3.5 & Qwen3.6-35B-A3B FP8 (`v13`)** | Learned eviction + paced prefetch + 3-way CPU hybrid: **91.1 tok/s** unseen T1, **+28% dec / +49% E2E** vs. Strata 0.2.22 |
| **Nov 29 – Dec 3, 2026** | **Inkling 2 Mini (`v17`)** | CUDA-graphed DSpark + single-pass eviction + admit gate + SpecDec++: **1.47x to 2.02x** vs. Strata 0.1.72 SQ-20 across [6 live demos](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v1) |
| **Dec 4 – 5, 2026** | **Qwen4-35B-A3B NVFP4 + DFlash2 (`v1 → v2_h8`)** | Day-0 DFlash2 causal GQA + HC-mix fixes (`AL 3.69 → 5.54`), 6k traces: **103.5 to 121.2 tok/s** across [3 live demos](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v2-qwen4) |
| **Dec 6, 2026** | **Qwen4 `v3` (9k traces) + HF Auto-Download + Multi-Domain Audit** | Added long 1,024-tok & live 4-turn traces, `FREETOKEN_SPEC_PREDICTOR=auto` HF loading, and a 4-arm 278-req zero-leakage audit: promoted **`v3_h8_w512`** (`+15.3%` overall, `+27.5%` unseen Math, `+4.65%` faster live than `w=1024`) |
| **Dec 7, 2026** | **Qwen4 Track 1: 100% Lossless Basalt + Augur Systems Stack** | NVFP4 3-way overlap + row-aware `fetch_scratch` + pruned `32K+1K` FP8 DFlash2 head + `int8` codebooks + MLP-only FP8 drafter: **`96.4 med / 96.5 tot` (`+28.0%` vs. Plain LRU, `268/278` wins; `+12.5%` over `v3_h8_w512`, `226/278` wins; `+10.8%` at identical `3,800` slots)** |

Three principles guide every change in this repo:

1. **Watch the experts, not guesses:** Across dozens of MoE layers and thousands of experts, which experts fire next depends strongly on your harness, domain, and the draft model's hidden states.
2. **Separate engine wins from ML wins:** Every ablation compares **Engine Only (Plain LRU)** against **Engine + Learned Predictor** at the exact same VRAM and cache slot count, with paired bootstrap 95% confidence intervals.
3. **Report what failed:** Under `hybrid` mode on both **Inkling 2 Mini** (`-3.5%`) and **Qwen4-35B-A3B** (`-6.6%` ungated; `-10.1%` even with `victim_keep = max(future, p_now)` + admission-gated prefetch at **88.9% precision**), async prefetch slowed decode down because `hybrid` already overflows excess misses cheaply to CPU (`+30%` to `+52%` total H2D traffic). On Qwen4, pure learned eviction + admission (`future_steps=8`, `conf_stop=0`) beat every `SpecDec++` combination while keeping zero AL loss.

---

## 3. How Augur Works

Augur trains lightweight neural predictors on real routing traces to learn **eviction**, **prefetch**, and **draft-pruning** patterns. Because different MoE models have different expert sizes and PCIe bottlenecks, Augur treats each policy as a toggle, benchmarks what helps for that model, and enables only the options that beat Plain LRU:

```text
[1. Fast Speculative Draft]  [2. Trace Predictor]       [3. Hybrid Execution & Policy]
Pruned 32K+1K FP8 DFlash2 -> Scores future expert   --> Qwen4 NVFP4:   v3 Evict + Admit + 3-Way NVFP4
+ int8 codebooks + MLP FP8   reuse & predicts draft     + row-aware fetch_scratch (100% lossless)
(target verify stays full    row acceptance             Qwen3.6 FP8:   v13 Evict + Prefetch
 248K BF16, 100% lossless)                              Inkling 2:     v17 Evict + SpecDec++
```

---

## 4. Detailed Benchmarks (RTX 4080 16 GB)

### A. Qwen4-35B-A3B NVFP4 + DFlash2: Live Coding Demos & Zero-Leakage Multi-Domain Confirmation

On `RadixArk/Qwen4-35B-A3B-NVFP4` (`43.7 GiB`, 40 MoE layers × 256 experts = 10,240 experts, NVFP4 QSA KV `0.14 GiB` for 24k ctx via `--num-pages 384`, FP8 PLE pinned in 64 GB RAM), we fixed two day-0 `DFlash2` bugs, causal GQA masking (`a814a1d`) and 1-stream HC-mixed `block_input` tapping (`0a90eba`, GSM8K `AL 3.69 → 5.54`), and collected **9,000 traces (`729.6k` verify steps)** across OpenCode, Pi, and No-Harness (including long `1,024`-token and live 4-turn conversations) to train our `v2_h8` and `v3` (`future_steps=8`) global eviction + admission predictors.

Click any preview below to open the full 1080p 3-way comparison MP4 (hosted on the [`demo-videos-v2-qwen4`](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v2-qwen4) release):

| OpenCode 24k Snake (`2.09x` dec vs MTP · **114.3 tok/s**) | Pi 24k Snake (`2.21x` dec / `2.16x` E2E · **121.2 tok/s**) | OpenCode 4-Turn Particle Sim (`2.09x` dec · **73.9s vs 156.6s**) |
| :---: | :---: | :---: |
| [![Qwen4 OpenCode 24k Snake](assets/thumbs/qwen4_opencode_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_24k_3way.mp4) | [![Qwen4 Pi 24k Snake](assets/thumbs/qwen4_pi_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_pi_24k_3way.mp4) | [![Qwen4 OpenCode 4-Turn Particle Sim](assets/thumbs/qwen4_multiturn_opencode_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_multiturn_24k_3way.mp4) |

| Live Agentic Demo (24k ctx, RTX 4080 16 GB) | FreeToken Default (`MTP k=3` Offload, 3,556 slots) | Augur Engine Only (`DFlash2 + Hybrid f=2`, Plain LRU, 3,800 slots) | Augur Full `v2_h8` (`+Evict +Admit`, 0 AL loss, 3,800 slots) | Decode vs MTP | E2E vs MTP | Video |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCode 24k Snake** | `80.6s` · 54.7 dec · 45.9 E2E | `50.7s` · 102.8 dec · 75.8 E2E | **`50.8s` · 114.3 dec · 83.1 E2E** | **2.09x** | **1.81x** | [1080p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_24k_3way.mp4) · [720p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_24k_3way_web.mp4) |
| **Pi 24k Snake** | `83.6s` · 54.8 dec · 46.8 E2E | `64.8s` · 99.2 dec · 75.0 E2E | **`38.3s` · 121.2 dec · 101.3 E2E** | **2.21x** | **2.16x** | [1080p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_pi_24k_3way.mp4) · [720p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_pi_24k_3way_web.mp4) |
| **OpenCode 4-Turn Particle Sim** | `156.6s` · 49.5 dec · 40.2 E2E | `101.0s` · 96.5 dec · 69.8 E2E | **`73.9s` · 103.5 dec · 70.1 E2E** | **2.09x** | **1.74x** | [1080p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_multiturn_24k_3way.mp4) · [720p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_multiturn_24k_3way_web.mp4) |

#### Track 1 Lossless Systems Stack (Basalt-Inspired Systems + Augur `v3_h8_w512`, 278-Request Controlled Benchmark)

Building on `v3_h8_w512`, **Track 1** adds four **100% lossless** systems upgrades inspired by [Basalt](https://github.com/jesdga95/basalt) and paired with our learned eviction cache. Target model weights and full `248K`-vocab verification remain completely untouched:

1. **NVFP4 3-Way Overlap (Resident GPU GEMM || PCIe Fetch || CPU Misses):** Instead of stalling the GPU while waiting for missed experts to arrive over PCIe, the NVFP4 Marlin kernel computes resident GPU hits immediately (skipping inactive `slot < 0` rows in-kernel) in parallel with PCIe transfers and CPU cold-miss math, then finishes only the newly fetched experts in Pass-2 (`+4.70%` paired on Fast40, `35/40` wins, `40/40` exact greedy parity).
2. **Row-Aware Priority + Non-Evicting `fetch_scratch` + Adaptive PCIe Split:** During speculative verification (`8` rows per step), a missed expert needed by multiple draft rows is prioritized for PCIe transfer, and cold multi-row misses land in a `4`-slot (`~6.8 MiB`) non-evicting scratch buffer so they run fast on GPU without kicking hot learned-cache experts out of permanent slots. An adaptive `30%` fetch cap (`max 4` per layer) prevents PCIe stalls (`+1.19%` on Fast40, `-3.5%` to `-9.5%` `dc/step`).
3. **Pruned `32K+1K` FP8 DFlash2 Draft Head + `int8` Selector Codebooks:** The draft model projects only a `32,768`-token frequent base vocabulary (starting from Basalt's Qwen4 draft vocab + empirical trace tokens) plus a live `1,024`-token ring updated from the active prompt/conversation (`0` GPU-to-CPU syncs), cutting draft LM-head time `20.8x` (`1.683 ms -> 0.081 ms`) while target verification still uses the full `248,320`-token BF16 head (`+7.26%` on Fast40, `29/40` wins).
4. **MLP-Only FP8 Drafter + Auto Cache Expansion:** Quantizing only DFlash2's large MLP projections to FP8 (plus `int8` codebooks) while keeping `fc`/`qkv`/`o` in fast cuBLAS BF16 preserves draft acceptance length (`AL 3.34` vs `3.33` BF16 on Fast40) and frees `~235 MiB` net VRAM for **`+293` extra permanent MoE expert slots** (`3,800 -> 4,093`) under `--moe-cache-auto` (`+9.57%` on Fast40, `32/40` wins, `101.8 tok/s` tot).

All four arms below ran back-to-back on an idle RTX 4080 16 GB in one strictly same-session 278-request controlled run (`1,112` requests, `0` errors, greedy `temperature=0.0`, `--memory-ratio 0.86`, `1.81` to `2.01 GiB` free VRAM after CUDA graphs, matched `2.28` to `2.41s` TTFT):

| Arm (278-Req Zero-Leakage Suite) | GPU Slots | Coding (78)<br/>*med / tot* | Diverse Single (100)<br/>*med / tot* | Diverse Multi (100)<br/>*med / tot* | **Grand Total (278)**<br/>*med / tot (E2E)* | vs. Plain LRU<br/>*(paired 95% CI, wins)* | vs. `v3_h8_w512`<br/>*(paired 95% CI, wins)* | `dc/step` | `AL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain LRU** *(baseline)* | 3,800 | 76.2 / 76.8 | 76.6 / 79.2 | 73.7 / 74.7 | 75.7 / 76.9 *(49.9)* | baseline | - | - | 3.26 |
| **`v3_h8_w512`** *(Augur ML)* | 3,800 | 89.0 / 88.7 | 86.0 / 90.6 | 82.4 / 83.8 | 86.1 / 87.4 *(53.0)* | **+14.3%** `[+13.0, +15.6]` (249/278) | baseline | 46.97 | 3.26 |
| **Track 1 + `v3_h8_w512`** *(pinned)* | 3,800 | 96.8 / 97.9 | 99.1 / 102.7 | 85.9 / 86.3 | **93.2 / 94.7** *(56.0)* | **+26.1%** `[+24.3, +27.8]` (**266/278**) | **+10.8%** `[+9.3, +12.4]` (**220/278**) | 42.45 (`-9.6%`) | 3.22 |
| **Track 1 + `v3_h8_w512` (`auto`)** | **3,916** | **101.2 / 102.4** | **101.9 / 103.3** | **87.5 / 87.8** | **96.4 / 96.5** *(56.3)* | **+28.0%** `[+26.2, +29.9]` (**268/278**) | **+12.5%** `[+10.9, +14.1]` (**226/278**) | **40.24** (`-14.3%`) | 3.18 |

*Zero WDDM paging spikes across all 1,112 requests (`1.84 GiB` free VRAM on `track1_auto` with `--memory-ratio 0.86`; `2.01 GiB` free on `track1_3800`, `+200 MiB` more free VRAM than `v3_h8_w512`). Per-suite peaks: `177.9 med / 169.5 tot` on unseen Math (`track1_3800`), `131.1 med` on Science/STEM, `126.5 med / 126.0 tot` on No-Harness coding, `107.6 med / 102.1 tot` on 1,024-tok long builds, and `98.8 tot` on OpenCode holdout.*

<details>
<summary><b>Click to expand: Detailed 278-Request Pure ML Breakdown (v2_h8 vs v3_h8_w512 vs v3_h8_w1024, Identical 3,800 Slots)</b></summary>

To test whether Augur generalizes beyond coding traces, we built a **200-request non-coding suite** covering Math (`MATH-500` + `GSM8K` test), Open Questions (`WildBench v2`), Science/STEM (`MMLU-Pro`), Humanities & Logic (`MMLU-Pro` + `WildBench`), Writing & Editing (`WildBench` + `IFEval`), live 2-turn chat (`MT-Bench`, 7 non-coding categories with live KV reuse), and deep 3-to-9-turn conversations (`WildBench`), plus our `78` coding & long `1,024`-token build requests (`278` paired requests, `~90.7k` tokens per arm).

- **Zero training leakage:** Every candidate was audited against **`502,740` training/local docs** (`100%` of MetaMathQA, Alpaca, Dolly-15k, SWE-bench, plus CodeFeedback and all local prompt files); `16` overlaps were dropped (including an exact `MATH-500` leak into MetaMathQA), leaving **`0` exact/substring matches** and max 5-gram overlap `0.235`.
- **How to read `dc/step`:** Demand copies per speculative verify step (missed experts copied over PCIe from RAM into GPU cache across 40 layers, max `80`). Lower `dc/step` means fewer PCIe transfers and is **hardware-invariant** (immune to host CPU drift).
- **Strictly same-session 4-arm hardware control:** All four arms (`Plain LRU`, `v2_h8`, `v3_h8_w512`, `v3_h8_w1024`) ran back-to-back in one uninterrupted idle session (`1.47` to `1.60 GiB` free VRAM after CUDA graphs, `0` errors across `1,112` requests, `--moe-cache-size 3800`, `hybrid f=2`, `temperature=0.0`, `conf_stop=0`, `PREFETCH=0`).

| Category (`n` reqs) | Plain LRU *(med / tot tok/s)* | `v2_h8` *(med / tot · vs LRU)* | **`v3_h8_w512` (Default)** *(med / tot · vs LRU)* | `v3_h8_w1024` *(med / tot · vs LRU)* | `dc/step` *(v2 / w512 / w1024)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Math** (`20`, MATH-500 + GSM8K) | 123.1 / 119.9 | 156.0 / 152.3<br/>**+28.1%** `[+21.6, +34.0]` | **157.3 / 152.8**<br/>+27.5% `[+22.9, +33.0]` (**20/20**) | 148.1 / 139.4<br/>+16.6% `[+12.6, +20.9]` | 58.8 / 58.4 / **57.6** |
| **Open Questions** (`20`, WildBench) | 73.1 / 66.8 | 79.5 / 80.5<br/>**+19.9%** `[+13.6, +27.3]` | **82.7 / 79.2**<br/>+17.2% `[+12.9, +22.0]` (**20/20**) | 74.8 / 74.2<br/>+11.1% `[+6.5, +15.9]` | 38.6 / **36.5** / 37.6 |
| **Science / STEM** (`20`, MMLU-Pro) | 100.8 / 95.0 | 119.8 / 109.1<br/>+15.2% `[+11.6, +19.2]` | **117.2 / 112.4**<br/>**+17.8%** `[+13.2, +22.5]` | 103.4 / 97.6<br/>+3.0% `[-0.5, +6.3]` | 56.0 / 55.4 / **55.3** |
| **Humanities & Logic** (`20`) | 74.8 / 74.4 | 81.8 / 83.4<br/>+12.1% `[+7.9, +16.2]` | **86.7 / 83.1**<br/>**+12.1%** `[+6.8, +17.2]` | 81.4 / 79.3<br/>+7.4% `[+1.9, +12.5]` | 49.6 / 48.5 / **48.3** |
| **Writing & Editing** (`20`, IFEval/WB) | 76.4 / 74.4 | 83.8 / 82.6<br/>+11.1% `[+6.0, +15.9]` | **83.8 / 83.2**<br/>**+11.8%** `[+6.2, +17.1]` | 84.9 / 80.6<br/>+8.8% `[+4.7, +13.3]` | 48.4 / **47.2** / 48.0 |
| **All Diverse Single-Turn (`100`)** | 79.4 / 81.8 | 90.7 / 95.0<br/>+18.3% `[+15.4, +21.2]` | **91.9 / 95.3**<br/>**+18.4%** `[+15.8, +21.1]` (**94/100**) | 86.3 / 88.8<br/>+9.8% `[+7.5, +12.1]` | *w512 < v2 on 5/5* |
| **MT-Bench Live 2-Turn (`70`)** | 81.6 / 80.4 | **92.3 / 90.9**<br/>**+14.9%** `[+12.3, +17.5]` | 91.2 / 88.8<br/>+13.0% `[+10.2, +15.9]` | 88.4 / 87.1<br/>+9.5% `[+7.1, +11.9]` | 45.6 / **43.2** / 44.9 |
| **WildBench Deep MT (`30`, 3-9t)** | 70.9 / 73.3 | **77.7 / 81.8**<br/>**+12.1%** `[+8.5, +15.6]` | 78.4 / 80.1<br/>+8.8% `[+5.5, +12.2]` | 75.7 / 76.5<br/>+6.3% `[+2.3, +10.6]` | 45.5 / **43.8** / 44.8 |
| **Coding & 1k Builds (`78`)** | 80.4 / 79.3 | 92.3 / 92.4<br/>**+16.7%** `[+13.7, +19.7]` | **93.8 / 93.1**<br/>+15.7% `[+13.4, +18.0]` (**76/78**) | 90.6 / 89.1<br/>+12.9% `[+10.2, +15.6]` | *w512 best on 3/4* |
| &nbsp;&nbsp;↳ *Long 1,024-tok Builds (`6`)* | 79.3 / 78.1 | 92.9 / 91.9<br/>+18.9% `[+12.2, +28.9]` | **90.4 / 93.6**<br/>**+20.0%** `[+11.1, +30.9]` (**6/6**) | 95.6 / 89.0<br/>+14.2% `[+8.0, +20.6]` | 46.9 / 43.0 / **41.4** |
| **Grand Total (`278` reqs)** | 79.2 / 79.8 | 89.3 / **91.5**<br/>**+16.4%** `[+14.8, +18.0]` (256/278) | **90.4** / 90.9<br/>+15.3% `[+13.9, +16.8]` (253/278) | 86.0 / 86.6<br/>+10.2% `[+8.8, +11.6]` (238/278) | **w512 < v2 on 10/11** |

**Key takeaways (why we promoted `v3_h8_w512` over `v3_h8_w1024` as default):**
1. **Generalizes across every non-coding domain:** `100%` of categories beat Plain LRU with strictly positive 95% CIs (`253/278` wins for `v3_h8_w512`, `256/278` for `v2_h8`), peaking at **+27.5% to +28.1%** (`157.3 tok/s` med, `20/20` wins) on unseen competition Math.
2. **Live end-to-end testing beats offline replay (`w=512` vs `w=1024`):** In offline replay, wider `v3_h8_w1024` slightly edged `v3_h8_w512` (`105.84` vs `106.33`). Live on the RTX 4080, however, **`v3_h8_w512` beat `v3_h8_w1024` by `+4.65%` `[+3.33%, +5.92%]` (`186/278` wins)** across every aggregate bucket because `w=512` avoids `w=1024`'s ~4x per-step MLP compute tax while cutting `dc/step` below `w=1024` on `7/11` buckets.
3. **`v3_h8_w512` vs. `v2_h8`:** Both `w=512` predictors are statistically tied in wall-clock `tok/s` (`-0.89%` `[-2.01%, +0.32%]`), while **`v3_h8_w512` cut hardware-invariant `dc/step` below `v2_h8` on `10/11` buckets**. We also tested Belady discounted next-use targets (`arXiv:2611.15842`, `h=16, gamma=0.80`), which solved flat `h=16` offline (`107.84 -> 105.84`) and edged `v3_h8_w512` in `dc/step` (`46.86` vs `47.21`) but trailed `-1.85%` on idle Fast40, so `v3_h8_w512` remains the default checkpoint on [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor).

</details>

<details>
<summary><b>Click to expand: Earlier Qwen4 v1 → v2_h8 Progression (72 Untouched Requests, max_tokens=192)</b></summary>

Zero overlap with training traces or `dev16` selection; identical VRAM, `hybrid f=2`, `--moe-cache-size 3800`, `temperature=0.0`, `max_tokens=192`:

| Untouched Suite (24 reqs each) | Plain LRU (`conf_stop=0`) | `v1` Evict-Only (3k, `h=3`) | `v1` + Admit(`-0.05`) + SpecDec++ | **`v2_h8` Evict-Only (6k, `h=8`, 0 AL loss)** |
| :--- | :---: | :---: | :---: | :---: |
| **OpenCode Holdout** | 71.1 / 73.3 tok/s | 82.2 / 82.0 (`+11.9%`) | 84.0 / 87.4 (`+17.9%`) | **86.7 med / 87.6 tot** (**+19.5%** agg vs LRU) |
| **Pi Agent** | 67.0 / 63.6 tok/s | 85.6 / 76.1 (`+18.7%`) | 79.8 / 76.5 (`+16.5%`) | **83.2 med / 76.8 tot** (**+20.7%** agg vs LRU) |
| **No-Harness Tier 1** | 91.7 / 89.8 tok/s | 105.6 / 104.9 (`+17.4%`) | 108.6 / 105.1 (`+16.0%`) | **111.1 med / 108.9 tot** (**+21.3%** agg vs LRU) |

</details>

Full Qwen4 ablations (9-arm factorial decomposition, 6k-trace `h=8` vs `h=3` study, gated-prefetch negative result, and exact serve flags) are in [docs/qwen4-spec-benchmarks.md](docs/qwen4-spec-benchmarks.md).

### B. Inkling 2 Mini: 6 Live Coding Demos vs. Strata 0.1.72 SQ-20

Same prompts, same OpenCode / Pi tool schemas, greedy `temperature=0.0`, all 6 runs verified working HTML5 apps in headless Chrome. Strata decode tok/s is taken directly from Strata's own server logs (`[strata] done: N tokens in S s (X.X tok/s)`) to avoid SSE tool-call buffering inflation.

Click any preview below to open the full 1080p side-by-side MP4 (hosted on the [`demo-videos-v1`](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v1) release, zero git bloat):

| OpenCode 24k Snake (`2.02x` dec / `1.75x` E2E) | Pi 24k Snake (`1.80x` dec / `1.64x` E2E) |
| :---: | :---: |
| [![OpenCode 24k Snake](assets/thumbs/opencode_24k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_24k_vs_strata_3way.mp4) | [![Pi 24k Snake](assets/thumbs/pi_24k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_24k_vs_strata_3way.mp4) |
| **OpenCode 64k 4-Turn Particle Sim (`1.61x` dec)** | **Pi 64k 4-Turn Particle Sim (`1.54x` dec)** |
| [![OpenCode 64k 4-Turn Sim](assets/thumbs/multiturn_opencode_64k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_multiturn_64k_vs_strata_3way.mp4) | [![Pi 64k 4-Turn Sim](assets/thumbs/multiturn_pi_64k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_multiturn_64k_vs_strata_3way.mp4) |

| Live Agentic Demo | Strata 0.1.72 SQ-20 (Win) | Augur Engine Only (Plain LRU) | Augur Full (`+v17 +Admit +SpecDec++`) | Decode Gain | E2E Gain | Video |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCode 24k Snake** | `81.2s` · 44.5 dec · 37.1 E2E | `57.8s` · 97.1 dec · 71.4 E2E | **`70.1s` · 89.8 dec · 64.9 E2E** | **2.02x** | **1.75x** | [1080p MP4](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_24k_vs_strata_3way.mp4) |
| **Pi 24k Snake** *(Augur w/ pi-LoRA)* | `76.2s` · 45.6 dec · 40.9 E2E | `71.0s` · 80.0 dec · 66.4 E2E | **`65.2s` · 82.3 dec · 67.3 E2E** | **1.80x** | **1.64x** | [1080p MP4](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_24k_vs_strata_3way.mp4) |
| **OpenCode 64k Snake** | `80.9s` · 50.1 dec · 38.8 E2E | `64.4s` · 84.1 dec · 71.3 E2E | **`62.9s` · 77.4 dec · 62.1 E2E** | **1.55x** | **1.60x** | [1080p MP4](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_64k_vs_strata_3way.mp4) |
| **Pi 64k Snake** *(Augur w/ pi-LoRA)* | `82.6s` · 51.9 dec · 44.7 E2E | `91.0s` · 70.7 dec · 64.0 E2E | **`87.9s` · 76.3 dec · 67.2 E2E** | **1.47x** | **1.50x** | [1080p MP4](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_64k_vs_strata_3way.mp4) |
| **OpenCode 64k 4-Turn Particle Sim** | `148.2s` · 49.8 dec · 41.6 E2E | `118.0s` · 79.5 dec · 63.1 E2E | **`126.0s` · 80.3 dec · 60.5 E2E** | **1.61x** | **1.45x** | [1080p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_multiturn_64k_vs_strata_3way.mp4) · [720p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_multiturn_64k_vs_strata_3way_web.mp4) |
| **Pi 64k 4-Turn Particle Sim** *(pi-LoRA)* | `153.1s` · 50.4 dec · 43.2 E2E | `136.5s` · 72.3 dec · 57.2 E2E | **`144.9s` · 77.9 dec · 61.4 E2E** | **1.54x** | **1.42x** | [1080p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_multiturn_64k_vs_strata_3way.mp4) · [720p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_multiturn_64k_vs_strata_3way_web.mp4) |

### C. Inkling 2 Mini: Controlled Pure ML Gain vs. Plain LRU (Same Engine & VRAM)

| Held-Out Agent Suite | Cache Slots | Med Decode (tok/s) | Tot Decode (tok/s) | Pure ML Gain (vs. LRU) |
| :--- | :---: | :---: | :---: | :---: |
| OpenCode 64k (12 GB-Class): Plain LRU | 1,100 | 47.14 | 47.47 | baseline |
| OpenCode 64k: `v17` Eviction + O(1) Queue + Admit Gate | 1,100 | 50.42 | 49.97 | `+5.28%` `[+2.2%, +8.4%]` (29/36 wins) |
| **OpenCode 64k: `v17` + Admit + SpecDec++ (`tau=0.25`)** | 1,100 | **54.55** | **54.60** | **`+15.04%` `[+12.4%, +17.7%]` (33/36 wins)** |
| OpenCode 64k (Full 16 GB): Plain LRU | 1,607 | 60.80 | 60.15 | baseline |
| **OpenCode 64k (Full 16 GB): `v17` + Queue + Admit** | 1,606 | **66.30** | **66.34** | **`+9.0%` med / `+10.3%` tot** |
| Pi 64k (`pi-adapted` LoRA, 1,100 slots): Plain LRU | 1,100 | 50.34 | 49.76 | baseline (load-time bf16 LoRA merge) |
| **Pi 64k (`pi-adapted` LoRA): `v17_pi` + SpecDec++** | 1,100 | **61.24** | **60.66** | **`+21.7%` med / `+21.9%` tot (`-33.1s` wall)** |

<details>
<summary><b>Click to expand: DFlash2 Zero-Shot Transfer &amp; Qwen3.6-35B-A3B FP8 Results</b></summary>

#### Inkling 2 Mini: Native `DFlash2` vs. Bundled `DSpark` (36 OpenCode Reqs)

| Arm | VRAM | Med Decode | Tot Decode | Wall Time | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `DFlash2` (944 MiB) 64k, 1,100 slots, Plain LRU | 12,578 MiB | 38.39 | 37.60 | 327.7s | baseline |
| **`DFlash2` 64k, 1,100 slots + Augur Zero-Shot** | 12,326 MiB | **52.16** | **51.09** | **205.2s** | **`+35.9%` dec / `+75.2%` E2E** |
| **`DSpark` (606 MiB) 64k, 1,100 slots + Augur** | 13,348 MiB | **54.55** | **54.60** | **202.9s** | Faster on 16 GB (~120 more cache slots) |
| **`DSpark` 24k full + `v17_opencode`** | 13,933 MiB | **73.54** | **71.73** | **188.7s** | Fastest 24k config on 16 GB |

#### Qwen3.6-35B-A3B FP8: Standardized 3-Tier Suite (24k Context, RTX 4080 16 GB)

| Engine / Arm | Format | Tier 1 Unseen (60) | Tier 2 5-Turn (60) | Tier 3a OpenCode (36) | Tier 3b Pi (34) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Augur `v13` Best** (`v13_sep_3way` / `v13_oc_ft` / `v13_pi_ft`) | **FP8 (8-bit)** | **91.09 / 91.05** | 87.20 / **87.42** | **69.94 / 73.34** (**38.71** E2E) | **70.84 / 74.43** (**46.57** E2E) |
| **Strata 0.2.22** (MTP, Native Win) | UD-Q4_K_XL (4-bit) | 81.06 / 79.89 | **90.09** / 87.00 | 59.07 / 57.30 (26.01 E2E) | 61.19 / 61.44 (43.52 E2E) |
| FreeToken Default (DFlash 2, LRU) | FP8 (8-bit) | 64.61 / 64.93 | 61.77 / 62.02 | 50.66 / 52.07 (33.58 E2E) | 47.77 / 51.30 (39.48 E2E) |
| FreeToken Default (Plain `k=0`) | FP8 (8-bit) | 64.72 / 64.04 | 68.22 / 65.83 | 56.25 / 58.45 (34.18 E2E) | 53.59 / 55.22 (38.36 E2E) |

Pretrained `v13` Qwen3.6 checkpoints are on Hugging Face: [RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor](https://huggingface.co/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor). Full Qwen3.6 breakdowns are in [docs/qwen36-spec-benchmarks.md](docs/qwen36-spec-benchmarks.md).

</details>

---

## 5. Try & Benchmark It Yourself (Or Hand It to Your Agent)

This repo includes an **[AGENTS.md](AGENTS.md)** playbook written for coding agents (Claude Code, OpenCode, Codex, Cursor, Pi). Hand your agent this one-line prompt and it will inspect your NVIDIA GPU and free VRAM, pick the right tier, and run an apples-to-apples Plain LRU vs. Augur benchmark:

```text
Clone this repo, read AGENTS.md, check my NVIDIA GPU and free VRAM, pick the matching tier, and run the Plain LRU vs. Augur benchmark.
```

### Quick Hardware Tier Guide (NVIDIA)

| GPU VRAM | Recommended Model | Context | Recommended Augur Mode |
| :--- | :--- | :---: | :--- |
| **8 GB** (RTX 3070 / 4060) | `Inkling-2-Mini` (20.2 GB, best default) or `Qwen3.6-35B-A3B-FP8` (`sm_89+` RTX 4060, 48-64 GB RAM) | 8k - 24k | Inkling: `v17` Evict + Admit + SpecDec++ \| Qwen3.6: `v13` Evict + Prefetch + 3-Way CPU |
| **12 GB** (RTX 3060 12G / 4070) | `Inkling-2-Mini`, `Qwen4-35B-A3B-NVFP4` (48-64 GB RAM), or `Qwen3.6-35B-A3B-FP8` | 24k - 64k | Inkling: `v17` Evict + Admit + SpecDec++ \| Qwen4: DFlash2 + `v3` Evict + Track 1 Lossless \| Qwen3.6: `v13` Evict + Prefetch |
| **16 GB** (RTX 4080 / 5070 Ti) | `Qwen4-35B-A3B-NVFP4`, `Inkling-2-Mini`, or `Qwen3.6-35B-A3B-FP8` | 24k - 64k | Qwen4: DFlash2 + `v3` Evict + Track 1 Lossless (`--memory-ratio 0.86` on Win/WSL2) \| Inkling: `v17` Evict + Admit + SpecDec++ \| Qwen3.6: `v13` Evict + Prefetch |
| **24 GB** (RTX 3090 / 4090) | `Qwen4-35B-A3B-NVFP4` (43.7 GB) or `Qwen3.6-35B-A3B-FP8` (35.0 GB) | 24k - 64k | Qwen4: DFlash2 + `v3` Evict + Track 1 Lossless \| Qwen3.6: `v13` Evict + Paced Prefetch *(Inkling fits mostly in 24 GB already)* |
| **32 GB+** (RTX 5090 / A6000) | `Qwen4-35B-A3B-NVFP4` / `Qwen3.6-35B-A3B-FP8` (long ctx) | 64k - 128k | Qwen4: DFlash2 + `v3` Evict + Track 1 Lossless \| Qwen3.6: `v13` Evict + Paced Prefetch |

*Note on 8 GB GPUs: `Qwen3.6-35B-A3B-FP8` has a `~4.1 GiB` non-cache base (`~2.5-3.2 GiB` left for expert cache on 8 GB `sm_89+`), whereas `Qwen4-35B-A3B-NVFP4` has a `~6.2 GiB` base and really wants **12 GB+** to avoid Windows WDDM spill. See [AGENTS.md](AGENTS.md) for exact memory flags.*

### Pretrained Predictors (Auto-Downloaded from Hugging Face)

All trained predictors and acceptance heads are hosted publicly on Hugging Face. Setting `FREETOKEN_SPEC_PREDICTOR=auto` (and `FREETOKEN_SPEC_ACCEPT_HEAD=auto` on Inkling) automatically downloads and caches the matching checkpoint for `--model` via `huggingface_hub`. You can also pin any specific file with `hf://<org>/<repo>/<filename>` or pass a local `.pt` path.

| Model | Hugging Face Predictor Repo | Default Checkpoint | Notes |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B-NVFP4** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_dflash2_k7_qwen4_v3_h8_w512_base.pt` | `v3` (9k traces / 729.6k steps, width `512`, `+4.65%` faster live than `w=1024`, lower `dc/step` than `v2_h8` on `10/11` buckets); `v3_w1024` & `v2_h8` also included |
| **Inkling 2 Mini** | [RASMUS/inkling-2-mini-spec-predictor](https://huggingface.co/RASMUS/inkling-2-mini-spec-predictor) | `predictor_dspark_k7_token_v17_inkling_base.pt`<br/>+ `accept_head_v17_inkling.pt` | Includes `base`, `opencode`, `pi`, `normal` profiles + 310 KB SpecDec++ head; works zero-shot on `DFlash2` |
| **Qwen3.6-35B-A3B-FP8** | [RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor](https://huggingface.co/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor) | `predictor_dflash2_k7_token_v13_sep.pt` | Includes `v13_sep`, `v13_opencode_ft`, `v13_pi_ft` |

### Quickstart: Serve `Qwen4-35B-A3B-NVFP4 + DFlash2` (`v3` + Track 1 Lossless, 24k Context, 16 GB GPU, 64 GB RAM)

```bash
export FREETOKEN_PIN_BUDGET_GB=44
# Auto-downloads & caches predictor_dflash2_k7_qwen4_v3_h8_w512_base.pt from Hugging Face:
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
# Track 1 (100% lossless): NVFP4 3-way overlap, row-aware fetch_scratch, pruned FP8 DFlash2 head + MLP FP8
export FREETOKEN_NVFP4_SKIP_INACTIVE=1
export FREETOKEN_OVERLAP_RESIDENT=1
export FREETOKEN_SPEC_ROW_WEIGHT=1.0
export FREETOKEN_SPEC_FETCH_SCRATCH=4
export FREETOKEN_SPEC_SCRATCH_MIN_ROWS=2
export FREETOKEN_SPEC_MAX_FETCH=4
export FREETOKEN_SPEC_FETCH_FRAC=0.30
export FREETOKEN_DFLASH_PRUNE_VOCAB=1
export FREETOKEN_DFLASH_MLP_FP8=1

# Use --memory-ratio 0.86 on 16 GB Windows/WSL2 for safe WDDM headroom (0.88 on headless Linux)
python -m freetoken.cli serve \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 30255 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
  --memory-ratio 0.86 \
  --num-pages 384 --max-seq-len-override 24576 \
  --ple-backend pinned --embed-weights host \
  --expert-load bounded --pretouch-host-banks \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 \
  --moe-cache-scope unified --moe-cache-auto \
  --speculative-algorithm dflash --speculative-num-steps 7 \
  --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

### Quickstart: Serve `Inkling-2-Mini` (64k Context, 16 GB GPU)

```bash
export FREETOKEN_PIN_BUDGET_GB=32
export FREETOKEN_DSPARK_CUDAGRAPH=1
# Auto-downloads & caches v17 predictor + 310 KB SpecDec++ head from Hugging Face:
export FREETOKEN_SPEC_PREDICTOR=auto
export FREETOKEN_SPEC_ACCEPT_HEAD=auto
export FREETOKEN_SPEC_PREFETCH=0
export FREETOKEN_SPEC_EVICT_GLOBAL=1
export FREETOKEN_SPEC_PREDICT_GRAPH=1
export FREETOKEN_SPEC_AFTER_GRAPH=1
export FREETOKEN_SPEC_TOKEN_GPU_TOPK=2048
export FREETOKEN_SPEC_HYBRID_3WAY=1
export FREETOKEN_SPEC_ADMIT_GATE=1
export FREETOKEN_SPEC_VICTIM_QUEUE=1
export FREETOKEN_SPEC_CONF_STOP=0.25
export FREETOKEN_SPEC_CONF_MIN_ROWS=2

python -m freetoken.cli serve \
  --model thinkingmachines/Inkling-2-Mini \
  --host 127.0.0.1 --port 30255 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype fp8_per_token_head \
  --memory-ratio 0.88 \
  --num-pages 65536 --max-seq-len-override 65536 \
  --expert-load bounded --pretouch-host-banks \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 \
  --moe-cache-scope unified --moe-cache-auto \
  --embed-weights host \
  --speculative-algorithm dspark --speculative-num-steps 7 \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --tool-call-parser inkling2
```

### Train on Your Own Traces

Every coding setup activates a slightly different set of experts. Use [`tools/predictor_cli.py`](tools/predictor_cli.py) to inspect which policies and trace types are supported for each model, generate a VRAM-matched server config with passive trace collection, fine-tune in under a minute, and benchmark against Plain LRU before enabling:

```bash
python tools/predictor_cli.py models
python tools/predictor_cli.py traces --model inkling2
python tools/predictor_cli.py serve-config --model inkling2 --vram 16 --collect routing,accept
```

---

## Credits, Attribution & License

- **[FreeToken](https://github.com/FlashML-org/FreeToken) (Apache-2.0, [paper](https://arxiv.org/abs/2608.16157), [license](LICENSE)):** **Augur** started as an Apache-2.0 fork of `FlashML-org/FreeToken` and has since diverged into its own predictive MoE inference engine. The FreeToken team did not make or review this fork. If you use the underlying engine or kernels, please cite FreeToken.
- **[Basalt](https://github.com/jesdga95/basalt) (MIT):** Several lossless systems ideas in our Track 1 stack were directly inspired by `jesdga95/basalt`, including row-multiplicity PCIe prioritization (`bus_by_rows`), non-evicting `fetch_scratch` slots for cold multi-row misses, adaptive PCIe/CPU fetch ratio splitting, and the pruned DFlash 2 draft vocabulary design (with our `qwen4_draft_vocab_32k.pt` base frequency list bootstrapped from Basalt's MIT-licensed `data/draft-vocab/qwen4-mtp.txt` alongside our empirical traces). Credit also goes to the upstream open-source inference projects Basalt itself builds upon and references, including **Strata**, **Infernix**, and **NInfer**.
- **Models & Research:** Quantized model and drafter weights from **[RadixArk](https://huggingface.co/RadixArk)** (`Qwen4-35B-A3B-NVFP4` & `DFlash2`), **[Thinking Machines](https://huggingface.co/thinkingmachines)** (`Inkling-2-Mini`), and **[Qwen](https://huggingface.co/Qwen)** (`Qwen3.6-35B-A3B-FP8`); plus research insights from **SpecDec++** (conditional draft acceptance), **Apex** ([arXiv:2610.23006](https://arxiv.org/abs/2610.23006), load-aware hybrid MoE scheduling), and **Fewer Expert Transfers Without Changing Routing** ([arXiv:2611.15842](https://arxiv.org/abs/2611.15842), Belady discounted next-use eviction analysis).
