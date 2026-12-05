<div align="center">
  <img src="assets/augur-banner.png" alt="Augur: Predictive Hybrid MoE Inference" width="100%" />
</div>

# Augur

**Trace-trained expert caching and speculation control for consumer GPUs.**

> *"A production line, you see. Its workers, you monitor. Future needs, you learn."*

Big MoE models do not fit in consumer GPU VRAM. Hybrid engines like **Strata**, **FreeToken**, and **Magnitude** keep active experts on the GPU and offload the rest to RAM, while speculative decoding adds extra cache pressure by checking several draft tokens at once.

**Augur** learns routing and speculation patterns from real usage traces. We evaluate eviction, prefetch, admission, and draft-pruning options **model by model**, keep only what actually beats the baseline, and publish the benchmarks so you can pick the right setup for your hardware.

### Headline Results (RTX 4080 16 GB, 64 GB RAM, 100% Lossless)

- **Qwen4-35B-A3B NVFP4 + DFlash2 (43.7 GB on 16 GB VRAM, 24k ctx):** **103.5 to 121.2 tok/s live agentic decode** (**101.3 tok/s E2E** on Pi Snake in `38.3s`, **2.09x to 2.21x faster decode** / **1.74x to 2.16x faster E2E** vs. FreeToken built-in MTP `k=3` offload) across 3 live OpenCode & Pi coding demos — enabled by our day-0 DFlash2 causal GQA + 1-stream HC-mix tap fixes (`GSM8K AL: 3.69 → 5.54`).
- **Qwen4-35B-A3B Pure ML Gain (`v2_h8`, 6,000 traces, `future_steps=8`, identical 3,800-slot cache vs. Plain LRU, 72 untouched requests):** **87.6 tok/s OpenCode (+19.5% agg)**, **76.8 tok/s Pi (+20.7% agg)**, and **108.9 tok/s No-Harness Tier 1 (111.1 med, +21.3% agg)** from pure learned eviction + admission alone (`conf_stop=0`, **zero AL loss**, no acceptance head required).
- **Inkling 2 Mini vs. Strata 0.1.72 SQ-20 (same native SF4+MX8 precision):** **1.47x to 2.02x faster decode** (`1.42x` to `1.75x` faster E2E) across 6 live agentic coding demos (OpenCode & Pi, 24k & 64k, single-turn & 4-turn).
- **Inkling 2 Mini Pure ML Gain (same engine & VRAM vs. Plain LRU):** **+15.04%** on controlled 64k OpenCode (`[+12.4%, +17.7%]` 95% CI, `33/36` wins) and **+21.7% med / +21.9% tot** on Pi (`pi-adapted` LoRA, `-33.1s` wall).
- **Qwen3.6-35B-A3B FP8 (35 GB on 16 GB VRAM):** **91.1 tok/s** unseen single-turn decode, and **+28.0% decode / +48.8% E2E** over Strata 0.2.22 (4-bit GGUF) on OpenCode (`+41%` to `+45%` over upstream FreeToken DFlash 2).
- **Zero-Shot Drafter Transfer:** Moving our Inkling predictor onto `DFlash2` gives **+35.9% decode / +75.2% E2E** over `DFlash2` Plain LRU with zero retraining.

---

## 1. Comparison Against Other Hybrid Engines (RTX 4080 16 GB)

All engines below were tested on the same RTX 4080 16 GB with 64 GB host RAM using their standard settings for the hardware.

| Engine | Weights / Format | Qwen4-35B-A3B (35B MoE, 43.7 GB) | Inkling 2 Mini (26.4B MoE) | Qwen3.6-35B-A3B (35B MoE) | Takeaway |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Strata** (`0.1.72` / `0.2.22`, Native Win CUDA 13) | `SQ-20` (SF4+MX8, 19.3 GB)<br/>`UD-Q4_K_XL` (4-bit, 22.9 GB) | — *(day-0 model)* | `44.5 - 51.9` dec tok/s<br/>*(Auto-probe turned DSpark OFF: `0.97-0.99x`)* | `57.3` dec / `26.0` E2E (OpenCode)<br/>`61.4` dec / `43.5` E2E (Pi) | Augur keeps DSpark fast on 16 GB (`1.47x-2.02x` decode on Inkling) and beats Strata 4-bit on Qwen3.6 at full FP8 (`+28%` dec / `+49%` E2E). |
| **FreeToken (Upstream)** (Default Offload / Plain LRU) | Native `NVFP4` (43.7 GB)<br/>`NVFP4+MXFP8` (20.2 GB)<br/>`FP8` (35.0 GB) | `49.5 - 54.8` dec (MTP `k=3` live)<br/>`63.6 - 89.8` tot (DFlash2+Hybrid LRU) | `50.2 - 54.3` dec (Default)<br/>`47.1` dec (64k 1,100-slot LRU) | `52.1` dec (OpenCode DFlash 2)<br/>`51.3` dec (Pi DFlash 2) | `+19.5%` to `+21.3%` agg pure learned gain on Qwen4 (`2.09x-2.21x` vs MTP offload); `+15.0%` to `+21.9%` on Inkling; `+41%` to `+45%` on Qwen3.6. |
| **Magnitude** (`0.3.13` DFlash2 GGUF / `0.3.5`) | `NVFP4 GGUF` + DFlash2<br/>`Q6 GGUF` (33.9 GB) | — | Timed out `>180s` on 16 GB *(default 256K KV caused VRAM spill, 6% GPU experts)* | `15.5` dec tok/s (OpenCode) | Augur uses NVFP4/FP8 KV and unified MoE caching with zero spill. |
| **Augur (Ours)** | Native `NVFP4` (43.7 GB)<br/>`NVFP4+MXFP8` (20.2 GB)<br/>`FP8` (35.0 GB) | **`103.5 - 121.2`** dec (live demos)<br/>**`87.6`** OpenCode / **`76.8`** Pi / **`108.9`** T1 | **`76.3 - 89.8`** dec / **`60.5 - 67.3`** E2E (demos)<br/>**`73.5 - 81.4`** med (held-out suites) | **`91.1`** dec (unseen Tier 1)<br/>**`73.3 - 74.4`** dec (OpenCode & Pi) | 100% lossless output. Per-model policy toggles + local trace fine-tuning. |

> **Why Strata turned drafting off on 16 GB:** Strata's own startup probe tested DSpark on `Inkling-2-Mini SQ-20` on the RTX 4080 16 GB, measured `0.97x` to `0.99x`, and automatically switched drafting off (`45` to `52 tok/s`). Without smart eviction and draft pruning, speculative decoding thrashes a 16 GB expert cache. Augur fixes the cache first, so DSpark delivers a real speedup instead of stalling.

---

## 2. Where This Started & What We Learned

This project started in **June 2026** while reading papers on MoE inference and sparsity. The initial idea was simple: combining sparse MoE models, expert pruning/merging (REAP and REAM), and speculative decoding should make big models run fast on regular consumer GPUs.

That led from early routing experiments on **OLMoE**, to trace-trained FP8 offloading on **Qwen3.5 and Qwen3.6-35B-A3B** (`91.1 tok/s` on 16 GB), to **Inkling 2 Mini**, and now to **Qwen4-35B-A3B NVFP4 + DFlash2** (`105–110 tok/s` live coding on 16 GB).

Three principles guide every change in this repo:

1. **Watch the experts, not guesses:** Across dozens of MoE layers and thousands of experts, which experts fire next depends strongly on your coding harness, language, and the draft model's hidden states.
2. **Separate engine wins from ML wins:** Every ablation compares **Engine Only (Plain LRU)** against **Engine + Learned Predictor** at the exact same VRAM and cache slot count, with paired bootstrap 95% confidence intervals.
3. **Report what failed:** Under `hybrid` mode on both **Inkling 2 Mini** (`-3.5%`) and **Qwen4-35B-A3B** (`-6.6%` ungated; `-10.1%` even with `victim_keep = max(future, p_now)` + admission-gated prefetch at **88.9% precision**), async prefetch slowed decode down because `hybrid` already overflows excess misses cheaply to CPU (`+30%` to `+52%` total H2D traffic). On Qwen4, `v2_h8` (`future_steps=8`, 6k traces, `CosineAnnealingLR`) pure learned eviction + admission beat every `SpecDec++` combination while keeping zero AL loss.

---

## 3. How Augur Works

Augur trains lightweight neural predictors on your real routing traces to learn **eviction**, **prefetch**, and **draft-pruning** patterns. Because different MoE models have different expert sizes and PCIe bottlenecks, Augur treats each policy as a toggle, benchmarks what helps for that model, and enables only the options that beat Plain LRU:

```text
[1. Speculative Draft]          [2. Learned Trace Predictor]          [3. Per-Model Policy Toggle]
DSpark or DFlash2 drafts 7  --> Scores future expert reuse        --> Qwen4-35B-A3B NVFP4: v2_h8 Eviction + Admit Gate (0 AL loss, Prefetch off)
tokens + hidden states          (eviction + prefetch) & predicts      Qwen3.6 FP8: Eviction + Prefetch + 3-Way CPU
                                which draft rows will reject          Inkling 2 Mini: Eviction + Admit Gate + SpecDec++ (Prefetch off)
```

---

## 4. Detailed Benchmarks (RTX 4080 16 GB)

### A. Qwen4-35B-A3B NVFP4 + DFlash2: Live Coding Demos & Untouched 3-Suite Confirmation

On `RadixArk/Qwen4-35B-A3B-NVFP4` (`43.7 GiB`, 40 MoE layers × 256 experts = 10,240 experts, NVFP4 QSA KV `0.14 GiB` for 24k ctx via `--num-pages 384`, FP8 PLE pinned in 64 GB RAM), we fixed two day-0 `DFlash2` bugs — causal GQA masking (`a814a1d`) and 1-stream HC-mixed `block_input` tapping (`0a90eba`, GSM8K `AL 3.69 → 5.54`) — collected **6,000 traces** across OpenCode, Pi, and No-Harness (including multi-turn tool-output trajectories), and trained our unified `v2_h8` (`future_steps=8`, `CosineAnnealingLR`) global eviction + admission predictor.

Click any preview below to open the full 1080p 3-way comparison MP4 (hosted on the [`demo-videos-v2-qwen4`](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v2-qwen4) release):

| OpenCode 24k Snake (`2.09x` dec vs MTP · **114.3 tok/s**) | Pi 24k Snake (`2.21x` dec / `2.16x` E2E · **121.2 tok/s**) | OpenCode 4-Turn Particle Sim (`2.09x` dec · **73.9s vs 156.6s**) |
| :---: | :---: | :---: |
| [![Qwen4 OpenCode 24k Snake](assets/thumbs/qwen4_opencode_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_24k_3way.mp4) | [![Qwen4 Pi 24k Snake](assets/thumbs/qwen4_pi_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_pi_24k_3way.mp4) | [![Qwen4 OpenCode 4-Turn Particle Sim](assets/thumbs/qwen4_multiturn_opencode_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_multiturn_24k_3way.mp4) |

| Live Agentic Demo (24k ctx, RTX 4080 16 GB) | FreeToken Default (`MTP k=3` Offload, 3,556 slots) | Augur Engine Only (`DFlash2 + Hybrid f=2`, Plain LRU, 3,800 slots) | Augur Full `v2_h8` (`+Evict +Admit`, 0 AL loss, 3,800 slots) | Decode vs MTP | E2E vs MTP | Video |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCode 24k Snake** | `80.6s` · 54.7 dec · 45.9 E2E | `50.7s` · 102.8 dec · 75.8 E2E | **`50.8s` · 114.3 dec · 83.1 E2E** | **2.09x** | **1.81x** | [1080p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_24k_3way.mp4) · [720p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_24k_3way_web.mp4) |
| **Pi 24k Snake** | `83.6s` · 54.8 dec · 46.8 E2E | `64.8s` · 99.2 dec · 75.0 E2E | **`38.3s` · 121.2 dec · 101.3 E2E** | **2.21x** | **2.16x** | [1080p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_pi_24k_3way.mp4) · [720p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_pi_24k_3way_web.mp4) |
| **OpenCode 4-Turn Particle Sim** | `156.6s` · 49.5 dec · 40.2 E2E | `101.0s` · 96.5 dec · 69.8 E2E | **`73.9s` · 103.5 dec · 70.1 E2E** | **2.09x** | **1.74x** | [1080p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_multiturn_24k_3way.mp4) · [720p](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_multiturn_24k_3way_web.mp4) |

#### Controlled Pure ML Gain vs. Plain LRU (72 Completely Untouched Requests, Identical 3,800 Slots)

Zero overlap with the 6,000 training traces or `dev16` selection; identical VRAM, `hybrid f=2`, `--moe-cache-size 3800`, `temperature=0.0`, `max_tokens=192`:

| Untouched Suite (24 reqs each) | Plain LRU (`conf_stop=0`) | `v1` Evict-Only (3k, `h=3`, `conf_stop=0`) | `v1` + Admit(`-0.05`) + SpecDec++ | **`v2_h8` Evict-Only (6k, `h=8`, `conf_stop=0`, 0 AL loss)** |
| :--- | :---: | :---: | :---: | :---: |
| **OpenCode Holdout** | 71.13 / 73.34 | 82.21 / 81.99 (`+11.9%`) | 84.03 / 87.39 (`+17.9%`) | **86.68 med / 87.62 tot** (**+19.5%** agg vs LRU) |
| **Pi Agent** | 66.97 / 63.59 | 85.60 / 76.14 (`+18.7%`) | 79.79 / 76.45 (`+16.5%`) | **83.23 med / 76.76 tot** (**+20.7%** agg vs LRU) |
| **No-Harness Tier 1** | 91.68 / 89.80 | 105.58 / 104.86 (`+17.4%`) | 108.60 / 105.12 (`+16.0%`) | **111.11 med / 108.89 tot** (**+21.3%** agg vs LRU) |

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

| Held-Out Agent Suite | Cache Slots | Med Decode | Tot Decode | Pure ML Gain (vs. LRU) |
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
| **8 GB** (RTX 3070 / 4060) | `Inkling-2-Mini` (20.2 GB) | 16k - 24k | Hybrid + Eviction + Admit Gate + SpecDec++ (`PREFETCH=0`) |
| **12 GB** (RTX 3060 12G / 4070) | `Inkling-2-Mini` (20.2 GB) | 24k - 64k | Hybrid + Eviction + Admit Gate + SpecDec++ (`PREFETCH=0`) |
| **16 GB** (RTX 4080 / 5070 Ti) | `Qwen4-35B-A3B-NVFP4`, `Inkling-2-Mini`, or `Qwen3.6-35B-A3B-FP8` | 24k - 64k | Qwen4: DFlash2 + `v2_h8` Eviction + Admit (`conf_stop=0`) \| Inkling: Eviction + Admit + SpecDec++ \| Qwen3.6: Eviction + Prefetch + 3-Way CPU |
| **24 GB** (RTX 3090 / 4090) | `Qwen4-35B-A3B-NVFP4` (43.7 GB) or `Qwen3.6-35B-A3B-FP8` (35.0 GB) | 24k - 64k | Qwen4: DFlash2 + `v2_h8` Eviction + Admit \| Qwen3.6: Eviction + Paced Prefetch + 3-Way CPU *(Inkling fits mostly in 24 GB already)* |
| **32 GB+** (RTX 5090 / A6000) | `Qwen4-35B-A3B-NVFP4` / `Qwen3.6-35B-A3B-FP8` (long ctx) | 64k - 128k | Qwen4: DFlash2 + `v2_h8` Eviction + Admit \| Qwen3.6: Eviction + Paced Prefetch + 3-Way CPU |

### Quickstart: Serve `Qwen4-35B-A3B-NVFP4 + DFlash2` (`v2_h8`, 24k Context, 16 GB GPU, 64 GB RAM)

```bash
export FREETOKEN_PIN_BUDGET_GB=44
export FREETOKEN_SPEC_PREDICTOR=./models/predictor_dflash2_k7_qwen4_v2_h8_base.pt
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

python -m freetoken.cli serve \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 30255 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
  --memory-ratio 0.88 \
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
export FREETOKEN_SPEC_PREDICTOR=./models/predictor_dspark_k7_token_v17_inkling_opencode.pt
export FREETOKEN_SPEC_ACCEPT_HEAD=./models/accept_head_v17_inkling.pt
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

## Attribution & License

**Augur** started as an Apache-2.0 fork of [FlashML-org/FreeToken](https://github.com/FlashML-org/FreeToken) ([paper](https://arxiv.org/abs/2608.16157), [license](LICENSE)) and has since diverged into its own predictive MoE inference engine. The FreeToken team did not make or review this fork. If you use the underlying engine or kernels, please cite FreeToken.
