<div align="center">
  <img src="assets/augur-banner.png" alt="Augur: Predictive Hybrid MoE Inference" width="100%" />
</div>

# Augur

**Fast local inference for 26B to 35B Mixture-of-Experts models on 8 to 16 GB consumer GPUs (60 to 115+ tok/s on an RTX 4080 16 GB).**

> *"A production line, you see. Its workers, you monitor. Future needs, you learn."*

Large MoE models do not fit in consumer VRAM. **Augur** splits them across **VRAM + Host RAM + NVMe SSD**, runs the **exact expert weights** of the checkpoint you load (zero extra quantization, zero expert dropping), and uses lightweight trace-trained predictors to keep hot experts on GPU so speculative decoding stays fast instead of thrashing PCIe.

Runs natively on **Windows 11 (zero WSL2, CUDA 13)**, **WSL2**, and **Linux x86_64**.

---

## Supported Models

Pretrained predictors download automatically via the benchmark presets below (or via `FREETOKEN_SPEC_PREDICTOR=auto` for DFlash2/DSpark/Swift/ThinkingCap; see Pretrained Predictors below for exact URIs).

| Model | Size | Min GPU / RAM | RTX 4080 16 GB | Preset |
| :--- | :---: | :---: | :---: | :---: |
| [**Qwen4-35B-A3B NVFP4**](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 43.7 GB | 12 GB / 32 GB+ | **91 to 115 tok/s** *(MTP)* | `qwen4-mtp` *(or `qwen4`)* |
| [**Qwen4-35B-A3B FP8**](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 56.0 GB | 16 GB (`sm_89+`) / 48-64 GB | **57 to 66 tok/s** *(MTP)* | `qwen4-fp8` |
| [**Swift-Qwen4-35B-A3B FP8**](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | 56.0 GB | 16 GB (`sm_89+`) / 48-64 GB | **57 to 60 tok/s** *(exploratory)* | `qwen4-swift-fp8` |
| [**ThinkingCap-Qwen4-35B-A3B NVFP4**](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4) | 42.6 GB | 12 GB / 32 GB+ | **70 to 99 tok/s** *(exploratory)* | `thinkingcap-nvfp4` |
| [**Inkling 2 Mini**](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 20.2 GB | 8 GB / 32 GB | **66 to 90 tok/s** *(DSpark)* | `inkling2` |
| [**Qwen3.6-35B-A3B FP8**](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) | 35.0 GB | 8-16 GB (`sm_89+`) / 48-64 GB | **73 to 91 tok/s** *(DFlash2)* | `qwen36` |

*See [`AGENTS.md`](AGENTS.md) for GPU tiers from 8 GB laptops to 32 GB+ cards (RTX 5090). ThinkingCap reached `87.7 tot / 99.2 med tok/s` in an exploratory local-directory trial when paired with the `1207` FP8 MTP head (`--draft`).*

---

## Quick Start

### Option 1: Let your coding agent set it up

Point Claude Code, OpenCode, Pi, Codex, Cursor, or Gnomon at [`AGENTS.md`](AGENTS.md):

```text
Clone this repo, read AGENTS.md, probe my GPU and RAM, install Augur for my OS, and run the Plain LRU vs. Augur benchmark.
```

### Option 2: Install and benchmark manually (~5 minutes)

1. **Install** for Native Windows, WSL2, or Linux using [`docs/install.md`](docs/install.md).
2. **Probe your hardware** (zero VRAM; detects GPU, `nvcc >= 13.0`, RAM, and prints the exact benchmark command for your machine):

```bash
python -m freetoken.cli probe
```

3. **Run the emitted command** (or on a **12 GB+ GPU**, try Qwen4-NVFP4 directly):

```bash
python scripts/bench_ab.py \
  --preset qwen4-mtp \
  --model RadixArk/Qwen4-35B-A3B-NVFP4
```

*To benchmark another model, change both `--preset` and `--model` together (and pass `--draft` for `qwen4` DFlash2 or `qwen36`). See [`AGENTS.md`](AGENTS.md) for all ready-to-run commands.*

---

## Live 1080p Side-by-Side Demos (RTX 4080 16 GB)

Click any preview to open the full 1080p comparison video:

| Qwen4 OpenCode 24k (`2.09x` vs MTP · **114.3 tok/s**) | Qwen4 Pi 24k (`2.21x` vs MTP · **121.2 tok/s**) | Qwen4 4-Turn Agent (`2.09x` · **73.9s vs 156.6s**) |
| :---: | :---: | :---: |
| [![Qwen4 OpenCode 24k Snake](assets/thumbs/qwen4_opencode_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_24k_3way.mp4) | [![Qwen4 Pi 24k Snake](assets/thumbs/qwen4_pi_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_pi_24k_3way.mp4) | [![Qwen4 OpenCode 4-Turn Particle Sim](assets/thumbs/qwen4_multiturn_opencode_24k.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v2-qwen4/qwen4_opencode_multiturn_24k_3way.mp4) |

<details>
<summary><b>More demos: Inkling 2 Mini vs. Strata SQ-20 (4 side-by-side 1080p videos)</b></summary>

Hosted on [`demo-videos-v1`](https://github.com/R4ZZ3/Augur/releases/tag/demo-videos-v1):

| OpenCode 24k (`2.02x` dec / `1.75x` E2E) | Pi 24k (`1.80x` dec / `1.64x` E2E) |
| :---: | :---: |
| [![OpenCode 24k Snake](assets/thumbs/opencode_24k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_24k_vs_strata_3way.mp4) | [![Pi 24k Snake](assets/thumbs/pi_24k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_24k_vs_strata_3way.mp4) |
| **OpenCode 64k 4-Turn (`1.61x` dec)** | **Pi 64k 4-Turn (`1.54x` dec)** |
| [![OpenCode 64k 4-Turn Sim](assets/thumbs/multiturn_opencode_64k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_opencode_multiturn_64k_vs_strata_3way.mp4) | [![Pi 64k 4-Turn Sim](assets/thumbs/multiturn_pi_64k_vs_strata.jpg)](https://github.com/R4ZZ3/Augur/releases/download/demo-videos-v1/inkling2_pi_multiturn_64k_vs_strata_3way.mp4) |

</details>

---

## Performance Summary (RTX 4080 16 GB)

Greedy (`temperature=0.0`) decode throughput on the same RTX 4080 16 GB + 64 GB RAM desktop using unmodified checkpoint expert weights:

| Model & Workload | Baseline | **Augur** | Gain vs. Baseline |
| :--- | :---: | :---: | :--- |
| **Qwen4-35B-A3B NVFP4** *(40 coding/math prompts, MTP, Win)* | 93.2 tok/s *(Plain LRU)* | **114.5 tok/s** *(112.0 in ~25 GB RAM)* | **+22.9%** vs. LRU (`40/40` wins; `95.6` llama.cpp 3.25-bit ref) |
| **Qwen4-35B-A3B NVFP4** *(278 multi-domain prompts, DFlash2)* | 76.9 tok/s *(Plain LRU, 3,800 slots)* | **94.7** *(matched)* / **96.5** *(auto 3,916)* | **+26.1%** matched / **+28.0%** auto *(mean per-request vs. LRU)* |
| **Qwen4-35B-A3B FP8** *(278 multi-domain prompts, MTP, Win)* | 45.7 tok/s *(Plain LRU, B1 139 reqs)* | **61.1** *(B1)* / **61.6** *(278 pooled)* | **+33.7%** vs. LRU B1 (`139/139` wins) |
| **Inkling 2 Mini** *(64k OpenCode, 12 GB-class 1,100 slots)* | 47.5 tok/s *(Plain LRU)* | **54.6 tok/s** *(67.3 on full 16 GB)* | **+15.0%** vs. LRU (`1.47x to 2.02x` vs. Strata SQ-20 live) |
| **Qwen3.6-35B-A3B FP8** *(OpenCode 36 reqs / 60 single-turn)* | 57.3 / 79.9 tok/s *(Strata Q4)* | **73.3 / 91.1 tok/s** | **+28.0% dec / +48.8% E2E** OpenCode; **+14.0%** single-turn |

*Parity note: Augur runs exact checkpoint expert weights with zero extra expert quantization and zero expert dropping (KV/indexer dtypes are set explicitly). Normalized greedy output hashes matched `10/10` on same-arm A/A repeats and `10/10` on GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`) cross-predictor checks (`278/278` on repeated hybrid same-arm runs); under `--moe-strategy hybrid`, cross-policy greedy outputs can diverge (under investigation).*

<details>
<summary><b>Click to expand: Full Benchmark Reports, Methodology, Variants &amp; Negative Results</b></summary>

### Benchmark Suites & Detailed Reports
- **40-prompt coding & math suite** (`Fast40`): 40 held-out OpenCode, Pi, and Math prompts at matched GPU cache slots.
- **278-prompt multi-domain suite**: 78 coding/build prompts + 100 diverse single-turn prompts (Math, Science/STEM, Humanities, Writing, Open QA) + 70 live 2-turn MT-Bench + 30 deep WildBench prompts (`0` overlap with training traces); DFlash2 ran 4 back-to-back arms, while later MTP confirmations used two counterbalanced 139-prompt blocks (ABBA) with session-clustered paired bootstrap 95% confidence intervals.
- **Full reports:**
  - [docs/qwen4-spec-benchmarks.md](docs/qwen4-spec-benchmarks.md) (Qwen4 NVFP4 + DFlash2 ablations & 278-prompt breakdown)
  - [docs/qwen4-fp8-benchmarks.md](docs/qwen4-fp8-benchmarks.md) (Qwen4 FP8, Native Windows disk-PLE + Hot-PLE cache, `1207` MTP, Week 2 quiet-host 278-prompt confirmations, parity diagnostic, and exploratory Swift-FP8 / ThinkingCap-NVFP4 trials)
  - [docs/qwen36-spec-benchmarks.md](docs/qwen36-spec-benchmarks.md) (Qwen3.6 FP8 3-tier suite vs. Strata & FreeToken)
  - [docs/gnomon-fp8-benchmarks.md](docs/gnomon-fp8-benchmarks.md) (Live multi-turn coding harness benchmarks on Qwen4 FP8)

### Key Verified Numbers (RTX 4080 16 GB)
- **Qwen4-35B-A3B NVFP4 (`1207` MTP `k=4`, `3,800` slots, Native Windows):**
  - 40-prompt suite: **`113.7 med / 114.5 tot tok/s`** (`+22.9%`, `40/40` wins vs. LRU) with pinned PLE (`44 GB` RAM), or **`112.5 / 112.0 tok/s`** in `~25 GB` RAM with `--ple-backend disk` + `FREETOKEN_PLE_CACHE_MB=2048` (`+10.8%` `[+2.8, +20.5]` over uncached disk PLE; fits 32 GB RAM PCs).
  - Quiet-host 278-prompt confirmation (`b5e5f103` `1207` MTP): **`92.6 med / 90.6 tot tok/s`** (`57.3 E2E`) for default `v1_scratch`.
  - Earlier pre-1207 snapshot (`7d83fac3`, `AL=2.40`) 278-prompt ABBA: `76.7 / 76.2 tok/s` (`+20.4%` `[+19.4, +21.5]`, `277/278` wins vs. LRU).
- **Qwen4-35B-A3B FP8 (`1207` MTP `k=3`, `2,150` slots, `--ple-backend auto -> disk`, `31.9 GiB` RAM, Native Windows):**
  - 278-prompt ABBA: **`63.3 med / 61.6 tot tok/s`** (`61.1` B1 vs. `45.7` LRU B1, `+33.7%` `[+31.8, +35.7]`); quiet-host confirmation `57.8 / 57.1 tok/s` (`35.8 E2E`).
  - Opt-in adaptive PCIe/CPU split (`FREETOKEN_SPEC_AUTO_SPLIT=1 FREETOKEN_SPEC_MAX_FETCH=16`): `+3.68%` `[+2.80, +4.52]` vs. experimental `v5_gnomon` on FP8 (`211/278`, `11/11` buckets) and `+1.23%` `[+0.59, +1.86]` vs. experimental `v4` on NVFP4; kept opt-in (`0` default).
- **Exploratory 12-prompt trials on reasoning-compressed variants (RTX 4080 16 GB):**
  - **`ukisai/Swift-Qwen4-35B-A3B-FP8`** (`2,150` slots, native lean `w=512` predictor): **`56.82 tot / 59.92 med tok/s`** (`+24.7%` vs. LRU, `-61.2s` wall).
  - **`bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4`** (`3,800` slots, bundled NVFP4 MTP): `69.90 tot / 74.91 med tok/s` (`+12.8%` vs. LRU, `~1.08 GiB` lower VRAM; `4,016` auto slots -> `73.55 / 79.94 tok/s`); swapping in the official `1207` FP8 MTP head from a local directory lifted decode to **`87.74 tot / 99.23 med tok/s`** (`AL=3.118`, `274.1s` wall vs. Stock `279.1s`).

### What Failed (Reported Honestly)
- **Async prefetch under hybrid mode:** Regressed on Inkling 2 Mini (`-3.5%`) and Qwen4 (`-6.6%` ungated, `-10.1%` admission-gated) because hybrid mode already handles cold misses cheaply on CPU while prefetch saturates PCIe.
- **Draft confidence stopping (`conf_stop`) on Qwen4 `1207` MTP:** Regressed (`-2.6%` FP8, `-3.6%` to `-53.8%` NVFP4) -> defaults to `0.0` on Qwen4 (stays `0.25` on Inkling 2 Mini where it wins).
- **Wider `w=768` / `w=1024` predictors on Qwen4:** Often cut offline misses, but live throughput lagged lean `w=512` (higher per-step predictor cost vs. training-mix skew remains a hypothesis) -> `w=512` remains default.

</details>

---

## How Augur Works

```text
[1. Auto 3-Tier Memory]        [2. Trace-Trained Predictor]     [3. 3-Way Hybrid Execution]
VRAM (hot experts + KV)        Lightweight neural predictor     GPU computes resident hits
+ Host RAM (cold experts)  ->  scores which experts are     ->  in parallel with PCIe fetches
+ NVMe SSD (auto disk PLE)     needed over upcoming steps       and AVX-512 CPU cold misses
```

1. **Auto VRAM + RAM + SSD placement:** `--moe-cache-auto` sizes the GPU expert cache safely (respecting Windows WDDM headroom), while `--ple-backend auto` checks live available host RAM and platform pin budgets to pick `pinned` RAM (e.g., 96 to 128 GB+ for FP8, 64 GB for NVFP4) or direct NVMe `disk` streaming (e.g., FP8 on 64 GB RAM or NVFP4 on 32 GB RAM).
2. **Learned eviction & admission:** Instead of naive LRU (which thrashes during speculative verification), a CUDA-graphed predictor evicts experts least likely to recur and sends one-off cold misses to a non-evicting scratch buffer or the CPU lane.
3. **3-way overlap:** Resident GPU hits run immediately while missed experts transfer over PCIe and cold misses execute concurrently on AVX-512 CPU threads.

<details>
<summary><b>Click to expand: Pretrained Predictors &amp; Adapting Augur to Your Own Workload</b></summary>

All predictors are hosted publicly on Hugging Face. `scripts/bench_ab.py` presets select the matching MTP or DFlash2 checkpoint automatically; bare `FREETOKEN_SPEC_PREDICTOR=auto` resolves stock Qwen4 IDs to the DFlash2 checkpoint and Swift/ThinkingCap/Inkling/Qwen3.6 IDs to their matching defaults:

| Model | Hugging Face Repo | Checkpoint(s) |
| :--- | :--- | :--- |
| **Qwen4-35B-A3B (NVFP4 & FP8)** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt` (NVFP4 MTP), `predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt` (FP8 MTP), `predictor_dflash2_k7_qwen4_v3_h8_w512_base.pt` (DFlash2 / `auto`) |
| **Swift-Qwen4-35B-A3B-FP8** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt` |
| **ThinkingCap-Qwen4-35B-A3B-NVFP4** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt` (zero-shot) |
| **Inkling 2 Mini** | [RASMUS/inkling-2-mini-spec-predictor](https://huggingface.co/RASMUS/inkling-2-mini-spec-predictor) | `predictor_dspark_k7_token_v17_inkling_base.pt` + `accept_head_v17_inkling.pt` |
| **Qwen3.6-35B-A3B-FP8** | [RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor](https://huggingface.co/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor) | `predictor_dflash2_k7_token_v13_sep.pt` |

To record traces and fine-tune a predictor on your own prompts or repository in minutes, use [`tools/predictor_cli.py`](tools/predictor_cli.py):

```bash
python tools/predictor_cli.py models
python tools/predictor_cli.py traces --model qwen4
python tools/predictor_cli.py serve-config --model qwen4 --vram 16 --collect routing
```

</details>

---

## Works With Coding Agents

Augur exposes a standard OpenAI-compatible `/v1/chat/completions` server tested with **OpenCode**, **Pi**, **Gnomon**, and other OpenAI-compatible coding agents:

- **Tool calling & reasoning parsers** built in (`qwen3_coder`, `qwen3`, `inkling2`, plus `reasoning_effort="none"|"off"` support).
- **SSE keep-alives during long prefills:** Emits `: keep-alive` pings (`FREETOKEN_SSE_KEEPALIVE_S=5.0`), recording `0/241` mid-turn HTTP disconnects in multi-turn harness trials.
- **Session routing memory & optional telemetry:** Reads `x-session-id` (or `x-opencode-session`) for per-session routing EMA caching and emits optional `x-augur-*` headers + end-of-turn `augur_telemetry` (`kv_used_pct`, `kv_status`, `queue_depth`, `queue_ms`, `cache_hit_ratio`, `prefill_ms`, `decode_tps`, `spec_accept_rate`, `moe_demand_copies_per_step`).

See [docs/gnomon-wire-contract.md](docs/gnomon-wire-contract.md) for the HTTP/SSE telemetry schema (and why pinning `reasoning_effort` per session preserves warm radix KV cache on Qwen4).

<details>
<summary><b>Click to expand: Manual server launch command for Qwen4-35B-A3B-FP8</b></summary>

```bash
export FREETOKEN_PIN_BUDGET_GB=35   # 35 on Native Windows, 38 on Linux/WSL2 (58 for pinned PLE on 96-128 GB+ RAM)
export FREETOKEN_SPEC_PREDICTOR=hf://RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor/predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt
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
  --memory-ratio 0.86 --num-pages 384 --max-seq-len-override 24576 \
  --ple-backend auto --embed-weights host \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 \
  --expert-load bounded --pretouch-host-banks \
  --moe-cache-scope unified --moe-cache-auto \
  --moe-demand-copy-stripes 16 \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --speculative-algorithm mtp --speculative-num-steps 3 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --enable-cache-report --enable-timings-report
```

See [`AGENTS.md`](AGENTS.md) for Qwen4-NVFP4 and Inkling 2 Mini manual server commands.

</details>

<details>
<summary><b>Click to expand: Project Milestones &amp; Changelog</b></summary>

| Date | Milestone | Highlights |
| :--- | :--- | :--- |
| **Jun 2026** | Early OLMoE routing studies | Validated trace-driven cross-layer expert predictability |
| **Nov 2026** | **Qwen3.6-35B-A3B FP8** | Learned eviction + paced prefetch + 3-way CPU hybrid (**91.1 tok/s** single-turn; **+28% dec / +49% E2E** OpenCode vs. Strata Q4) |
| **Dec 2026 (W1)** | **Inkling 2 Mini & Qwen4 DFlash2** | CUDA-graphed DSpark + SpecDec++ (**1.47x to 2.02x** vs. Strata); day-0 Qwen4 DFlash2 + 3-way NVFP4 overlap + pruned FP8 draft head (**96.5 tok/s**, `+28.0%` vs. LRU) |
| **Dec 2026 (W2)** | **Native Windows + Disk PLE + `1207` MTP** | Zero-WSL2 Windows CUDA 13 port, native Win32 NVMe disk PLE (`21.7 GiB` RAM for 32 GB PCs) + Hot-PLE RAM cache (`+10.8%`), AVX-512F FP8 CPU kernel, `114.5 tok/s` NVFP4 / `66.1 tok/s` FP8 |
| **Dec 2026 (W3)** | **Agent Telemetry, Auto-Probe & Model Variants** | Engine `--ple-backend auto`, SSE keep-alives, per-session routing EMA + queue/KV telemetry, torch-free `ft probe` CLI, hardened opt-in `auto_split`, NVFP4 MTP loader (`ThinkingCap-NVFP4`), and native lean `w=512` `Swift-Qwen4-FP8` support |

</details>

---

## Credits, Attribution & License

- **[FreeToken](https://github.com/FlashML-org/FreeToken) (Apache-2.0, [paper](https://arxiv.org/abs/2608.16157), [license](LICENSE)):** **Augur** started as an Apache-2.0 fork of `FlashML-org/FreeToken` and has since diverged into its own predictive MoE inference engine. The FreeToken team did not make or review this fork. If you use the underlying engine or kernels, please cite FreeToken.
- **[Basalt](https://github.com/jesdga95/basalt):** Inspired our 3-way GPU/PCIe/CPU overlap and non-evicting scratch-buffer design.
