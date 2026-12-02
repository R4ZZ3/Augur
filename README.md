<div align="center">
  <img src="assets/augur-banner.png" alt="Augur: Predictive Hybrid MoE Inference" width="100%" />
</div>

# Augur

**Trace-trained expert caching and speculation control for consumer GPUs.**

> *"A production line, you see. Its workers, you monitor. Future needs, you learn."*

Big MoE models do not fit in consumer GPU VRAM. Hybrid engines like **Strata**, **FreeToken**, and **Magnitude** keep active experts on the GPU and offload the rest to RAM, while speculative decoding adds extra cache pressure by checking several draft tokens at once.

**Augur** learns routing and speculation patterns from real usage traces. We evaluate eviction, prefetch, admission, and draft-pruning options **model by model**, keep only what actually beats the baseline, and publish the benchmarks so you can pick the right setup for your hardware.

### Headline Results (RTX 4080 16 GB, 64 GB RAM, 100% Lossless)

- **Inkling 2 Mini vs. Strata 0.1.72 SQ-20 (same native SF4+MX8 precision):** **1.47x to 2.02x faster decode** (`1.42x` to `1.75x` faster E2E) across 6 live agentic coding demos (OpenCode & Pi, 24k & 64k, single-turn & 4-turn).
- **Inkling 2 Mini Pure ML Gain (same engine & VRAM vs. Plain LRU):** **+15.04%** on controlled 64k OpenCode (`[+12.4%, +17.7%]` 95% CI, `33/36` wins) and **+21.7% med / +21.9% tot** on Pi (`pi-adapted` LoRA, `-33.1s` wall).
- **Qwen3.6-35B-A3B FP8 (35 GB on 16 GB VRAM):** **91.1 tok/s** unseen single-turn decode, and **+28.0% decode / +48.8% E2E** over Strata 0.2.22 (4-bit GGUF) on OpenCode (`+41%` to `+45%` over upstream FreeToken DFlash 2).
- **Zero-Shot Drafter Transfer:** Moving our Inkling predictor onto `DFlash2` gives **+35.9% decode / +75.2% E2E** over `DFlash2` Plain LRU with zero retraining.

---

## 1. Comparison Against Other Hybrid Engines (RTX 4080 16 GB)

All engines below were tested on the same RTX 4080 16 GB with 64 GB host RAM using their standard settings for the hardware.

| Engine | Weights / Format | Inkling 2 Mini (26.4B MoE) | Qwen3.6-35B-A3B (35B MoE) | Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Strata** (`0.1.72` / `0.2.22`, Native Win CUDA 13) | `SQ-20` (SF4+MX8, 19.3 GB)<br/>`UD-Q4_K_XL` (4-bit, 22.9 GB) | `44.5 - 51.9` dec tok/s<br/>*(Auto-probe turned DSpark OFF: `0.97-0.99x`)* | `57.3` dec / `26.0` E2E (OpenCode)<br/>`61.4` dec / `43.5` E2E (Pi) | Augur keeps DSpark fast on 16 GB (`1.47x-2.02x` decode on Inkling) and beats Strata 4-bit on Qwen3.6 at full FP8 (`+28%` dec / `+49%` E2E). |
| **FreeToken (Upstream)** (Default Offload / Plain LRU) | Native `NVFP4+MXFP8` (20.2 GB)<br/>Native `FP8` (35.0 GB) | `50.2 - 54.3` dec (Default)<br/>`47.1` dec (64k 1,100-slot LRU) | `52.1` dec (OpenCode DFlash 2)<br/>`51.3` dec (Pi DFlash 2) | `+15.0%` to `+21.9%` pure learned gain over Plain LRU at identical VRAM; `+41%` to `+45%` on Qwen3.6. |
| **Magnitude** (`0.3.13` DFlash2 GGUF / `0.3.5`) | `NVFP4 GGUF` + DFlash2<br/>`Q6 GGUF` (33.9 GB) | Timed out `>180s` on 16 GB *(default 256K KV caused VRAM spill, 6% GPU experts)* | `15.5` dec tok/s (OpenCode) | Augur uses FP8 KV and unified MoE caching with zero spill. Our native DFlash2 port + predictor hits `52.2 - 68.9` tok/s. |
| **Augur (Ours)** | Native `NVFP4+MXFP8` (20.2 GB)<br/>Native `FP8` (35.0 GB) | **`76.3 - 89.8`** dec / **`60.5 - 67.3`** E2E (demos)<br/>**`73.5 - 81.4`** med (held-out suites) | **`91.1`** dec (unseen Tier 1)<br/>**`73.3 - 74.4`** dec (OpenCode & Pi) | 100% lossless output. Per-model policy toggles + ~30s local trace fine-tuning. |

> **Why Strata turned drafting off on 16 GB:** Strata's own startup probe tested DSpark on `Inkling-2-Mini SQ-20` on the RTX 4080 16 GB, measured `0.97x` to `0.99x`, and automatically switched drafting off (`45` to `52 tok/s`). Without smart eviction and draft pruning, speculative decoding thrashes a 16 GB expert cache. Augur fixes the cache first, so DSpark delivers a real speedup instead of stalling.

---

## 2. Where This Started & What We Learned

This project started in **June 2026** while reading papers on MoE inference and sparsity. The initial idea was simple: combining sparse MoE models, expert pruning/merging (REAP and REAM), and speculative decoding should make big models run fast on regular consumer GPUs.

That led from early routing experiments on **OLMoE**, to trace-trained FP8 offloading on **Qwen3.5 and Qwen3.6-35B-A3B** (`91.1 tok/s` on 16 GB), and now to **Inkling 2 Mini** and beyond.

Three principles guide every change in this repo:

1. **Watch the experts, not guesses:** Across dozens of MoE layers and thousands of experts, which experts fire next depends strongly on your coding harness, language, and the draft model's hidden states.
2. **Separate engine wins from ML wins:** Every ablation compares **Engine Only (Plain LRU)** against **Engine + Learned Predictor** at the exact same VRAM and cache slot count, with paired bootstrap 95% confidence intervals.
3. **Report what failed:** On Inkling 2 Mini under `hybrid` mode, async prefetch actually slowed decode down (`-3.5%` from PCIe contention). Hard loop-locking (`-16.2%`) and manual EMA blending (`-4.2%`) also lost. Learned eviction, score-gated admission, and lossless `SpecDec++` pruning won.

---

## 3. How Augur Works

Augur trains lightweight neural predictors on your real routing traces to learn **eviction**, **prefetch**, and **draft-pruning** patterns. Because different MoE models have different expert sizes and PCIe bottlenecks, Augur treats each policy as a toggle, benchmarks what helps for that model, and enables only the options that beat Plain LRU:

```text
[1. Speculative Draft]          [2. Learned Trace Predictor]          [3. Per-Model Policy Toggle]
DSpark or DFlash2 drafts 7  --> Scores future expert reuse        --> Qwen3.6 FP8: Eviction + Prefetch + 3-Way CPU
tokens + hidden states          (eviction + prefetch) & predicts      Inkling 2 Mini: Eviction + Admit Gate + Pruning
                                which draft rows will reject          (Prefetch off)
```

---

## 4. Detailed Benchmarks (RTX 4080 16 GB)

### A. Inkling 2 Mini: 6 Live Coding Demos vs. Strata 0.1.72 SQ-20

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

### B. Inkling 2 Mini: Controlled Pure ML Gain vs. Plain LRU (Same Engine & VRAM)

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
| **16 GB** (RTX 4080 / 5070 Ti) | `Inkling-2-Mini` or `Qwen3.6-35B-A3B-FP8` | 24k - 64k | Inkling: Eviction + Admit + SpecDec++ \| Qwen3.6: Eviction + Prefetch + 3-Way CPU |
| **24 GB** (RTX 3090 / 4090) | `Qwen3.6-35B-A3B-FP8` (35.0 GB) | 24k - 64k | Eviction + Paced Prefetch + 3-Way CPU *(Inkling fits mostly in 24 GB already)* |
| **32 GB+** (RTX 5090 / A6000) | `Qwen3.6-35B-A3B-FP8` (long ctx) / larger MoEs | 64k - 128k | Eviction + Paced Prefetch + 3-Way CPU |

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
