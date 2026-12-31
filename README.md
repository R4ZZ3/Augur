<div align="center">
  <img src="assets/augur-banner.png" alt="Augur: Predictive Hybrid MoE Inference" width="100%" />
</div>

# Augur

**Fast local inference for 26B to 95B Mixture-of-Experts models on 8 to 32+ GB consumer GPUs (up to 115+ tok/s Qwen4 and 36.6 to 38.0 tok/s NemoChonk-95B on an RTX 4080 16 GB).**

> *"A production line, you see. Its workers, you monitor. Future needs, you learn."*

Large MoE models do not fit in consumer VRAM. **Augur** spans **VRAM + Host RAM + Gen4 NVMe SSD** (hot experts and KV in VRAM, cold experts in pinned RAM, automatic disk PLE streaming, and opt-in same-process NVMe prefix spill/restore), runs the **exact expert weights** of the checkpoint you load (zero extra quantization, zero expert dropping), and uses lightweight trace-trained predictors to keep hot experts on GPU so speculative decoding stays fast instead of thrashing PCIe.

Runs natively on **Windows 11 (zero WSL2, CUDA 13)**, **WSL2**, and **Linux x86_64**.

---

## Supported Models

Pretrained predictors download automatically via `FREETOKEN_SPEC_PREDICTOR=auto` (automatically matching your model, speculative algorithm, and quantization).

| Model | Size | Min GPU / RAM | RTX 4080 16 GB | Preset |
| :--- | :---: | :---: | :---: | :---: |
| [**Qwen4-35B-A3B NVFP4**](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 43.7 GB | 12 GB / 32 GB+ | **91 to 115 tok/s** *(MTP)* | `qwen4-mtp` *(or `qwen4`)* |
| [**Qwen4-35B-A3B FP8**](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 56.0 GB | 16 GB (`sm_89+`) / 48-64 GB | **57 to 66 tok/s** *(MTP)* | `qwen4-fp8` |
| [**Swift-Qwen4-35B-A3B FP8**](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | 56.0 GB | 16 GB (`sm_89+`) / 48-64 GB | **57 to 60 tok/s** *(exploratory)* | `qwen4-swift-fp8` |
| [**ThinkingCap-Qwen4-35B-A3B NVFP4**](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4) | 42.6 GB | 12 GB / 32 GB+ | **70 to 99 tok/s** *(exploratory)* | `thinkingcap-nvfp4` |
| [**Inkling 2 Mini**](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 20.2 GB | 8 GB / 32 GB | **66 to 90 tok/s** *(DSpark)* | `inkling2` |
| [**Qwen3.6-35B-A3B FP8**](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) | 35.0 GB | 8-16 GB (`sm_89+`) / 48-64 GB | **73 to 91 tok/s** *(DFlash2)* | `qwen36` |
| [**NemoChonk-Nano-95B-A7B-Preview**](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 58.9 GB | 16 GB (`sm_89+`) / 64 GB+ | **36.6 to 38.0 tok/s** *(1,152-slot hybrid + 24K draft map)* / **15.8 tok/s** *(offload)* | `nemochonk-nano-95b` |

*See [`AGENTS.md`](AGENTS.md) for GPU tiers from 8 GB laptops to 32 GB+ cards (RTX 5090). `NemoChonk-Nano-95B` also requires `pip install 'mistral_common>=1.13'` for its Tekken tokenizer. ThinkingCap reached `87.7 tot / 99.2 med tok/s` in an exploratory local-directory trial when paired with the `1207` FP8 MTP head (`--draft`).*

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
| **Qwen4-35B-A3B NVFP4** *(40 coding/math prompts, MTP `v1_scratch`, Win)* | 93.2 tok/s *(Plain LRU)* | **114.5 tok/s** *(112.0 in ~25 GB RAM)* | **+22.9%** vs. LRU (`40/40` wins; `95.6` llama.cpp 3.25-bit ref) |
| **Qwen4-35B-A3B NVFP4** *(278 multi-domain prompts, DFlash2)* | 76.9 tok/s *(Plain LRU, 3,800 slots)* | **94.7** *(matched)* / **96.5** *(auto 3,916)* | **+26.1%** matched / **+28.0%** auto *(mean per-request vs. LRU)* |
| **Qwen4-35B-A3B FP8** *(278 multi-domain prompts, MTP, Win)* | 45.7 tok/s *(Plain LRU, B1 139 reqs)* | **61.1** *(B1)* / **61.6** *(278 pooled)* | **+33.7%** vs. LRU B1 (`139/139` wins) |
| **Inkling 2 Mini** *(64k OpenCode, 12 GB-class 1,100 slots)* | 47.5 tok/s *(Plain LRU)* | **54.6 tok/s** *(67.3 on full 16 GB)* | **+15.0%** vs. LRU (`1.47x to 2.02x` vs. Strata SQ-20 live) |
| **Qwen3.6-35B-A3B FP8** *(OpenCode 36 reqs / 60 single-turn)* | 57.3 / 79.9 tok/s *(Strata Q4)* | **73.3 / 91.1 tok/s** | **+28.0% dec / +48.8% E2E** OpenCode; **+14.0%** single-turn |
| **NemoChonk-Nano-95B MXFP4** *(40 guardrail / 24 Gnomon hybrid, 1,152 slots + 24K draft map, `v3_premix_w256_d96`, Win)* | 26.87 guardrail *(prior default)* / 29.01 LRU *(4-prompt smoke)* | **36.65** *(Guardrail)* / **38.03** *(Gnomon)* | **+36.38%** decode & **-7.83%** E2E vs. prior default (`+35.62%` dec / `-5.68%` TTFT / `-12.20%` E2E on final-tree `fresh12`; `+25.94%` vs. LRU on 4-prompt `bench_ab` smoke; `15.85 tok/s` `+50.43%` single-order offload `10/10` normalized parity) |

*Parity note: Augur runs exact checkpoint expert weights with zero extra expert quantization and zero expert dropping (KV/indexer dtypes are set explicitly). Normalized greedy output hashes matched `10/10` on same-arm A/A repeats and `10/10` on GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`) cross-predictor checks (`278/278` on repeated hybrid same-arm runs); under `--moe-strategy hybrid`, cross-policy greedy outputs can diverge (under investigation).*

<details>
<summary><b>Click to expand: Full Benchmark Reports, Methodology, Variants &amp; Negative Results</b></summary>

### Benchmark Suites & Detailed Reports
- **Benchmark Suite v2 ([docs/benchmark-protocol.md](docs/benchmark-protocol.md)):** Separates **Track A `Coding-102`** (`102` requests / `90` sessions: OpenCode `24`, Pi `24`, Gnomon `24` synthetic fixed-trajectory turns, No-Harness `24`, Long-Coding `6`) as the primary metric from **Track B `General-200`** (`100` diverse single-turn + `100` multi-turn) as a `>= -1.0%` non-regression guardrail, reporting per-section and per-harness session-clustered 95% CIs (replacing Suite v1's pooled 278-prompt headline where coding was `78/278` requests / `~19%` of baseline decode time and Gnomon was absent).
- **Quick 40-prompt coding & math suite** (`Fast40`): 40 held-out OpenCode, Pi, and Math prompts at matched GPU cache slots for fast screening.
- **Full reports:**
  - [docs/benchmark-protocol.md](docs/benchmark-protocol.md) (Suite v2 design, WDDM/telemetry pre-flight, parity contract, and default-promotion gates)
  - [docs/qwen4-spec-benchmarks.md](docs/qwen4-spec-benchmarks.md) (Qwen4 NVFP4 + DFlash2 ablations & 278-prompt breakdown)
  - [docs/qwen4-fp8-benchmarks.md](docs/qwen4-fp8-benchmarks.md) (Qwen4 FP8, Native Windows disk-PLE + Hot-PLE cache, `1207` MTP, Suite v2 retroactive per-section CIs + live `Coding-102` per-harness baselines, parity diagnostic, and exploratory Swift-FP8 / ThinkingCap-NVFP4 trials)
  - [docs/qwen36-spec-benchmarks.md](docs/qwen36-spec-benchmarks.md) (Qwen3.6 FP8 3-tier suite vs. Strata & FreeToken)
  - [docs/gnomon-fp8-benchmarks.md](docs/gnomon-fp8-benchmarks.md) (Live multi-turn coding harness benchmarks on Qwen4 FP8)

### Key Verified Numbers (RTX 4080 16 GB)
- **Qwen4-35B-A3B NVFP4 (`1207` MTP `k=4`, `3,800` slots, Native Windows):**
  - 40-prompt suite (measured with `v1_scratch`): **`113.7 med / 114.5 tot tok/s`** (`+22.9%`, `40/40` wins vs. LRU) with pinned PLE (`44 GB` RAM), or **`112.5 / 112.0 tok/s`** in `~25 GB` RAM with `--ple-backend disk` + `FREETOKEN_PLE_CACHE_MB=2048` (`+10.8%` `[+2.8, +20.5]` over uncached disk PLE; fits 32 GB RAM PCs).
  - Suite v2 `Full-302` (`b5e5f103` `1207` MTP, compliant quiet host): promoted **`nvfp4_v9_C_ft_pair_g085_w512`** (`4d53c821`) as the stock `qwen4-mtp` default after clearing primary `Coding-102` **`103.10 -> 107.22 tok/s`** (**`+4.00%`**, `[+1.62%, +6.46%]`, B1 `+4.84%` / B2 `+3.21%`, med `+2.21%`, E2E `+3.34%`, `65/102` wins) and concurrent `General-200` **`94.11 -> 97.11 tok/s`** (**`+3.19%`**, `[+2.12%, +4.39%]`, `135/200` wins; pooled 302 context `+3.37%`, summed wall `1,490.15s -> 1,448.84s`, `dc/step` `37.15 -> 34.76`), replicating two prior quiet 278-prompt wins (`+3.68%` and `+2.98%`; an earlier higher-VRAM daytime 278-req run measured `-9.26%`, WDDM paging hypothesis). Verified `10/10` GPU-only `--moe-strategy offload` parity (`10/10` matched completion counts, `1,601` per arm); within `Full-302` hybrid mode, `v1_scratch` vs. `v9_C` matched `39/302` hashes and `237/302` equal counts (promoted under an explicit scoped parity exception; `v1_scratch` stays preserved on Hugging Face and default for `thinkingcap-nvfp4`).
  - Earlier pre-1207 snapshot (`7d83fac3`, `AL=2.40`) 278-prompt ABBA: `76.7 / 76.2 tok/s` (`+20.4%` `[+19.4, +21.5]`, `277/278` wins vs. LRU; Coding-78 `+22.5%`, General-200 `+19.8%`).
- **Qwen4-35B-A3B FP8 (`1207` MTP `k=3`, `2,150` slots, `--ple-backend auto -> disk`, `31.9 GiB` RAM, Native Windows):**
  - 278-prompt ABBA: **`63.3 med / 61.6 tot tok/s`** (`61.1` B1 vs. `45.7` LRU B1, `+33.7%` `[+31.8, +35.7]` across `139` B1 pairs: Coding-39 `+33.0%`, General-100 `+33.9%`). On an exploratory Suite v2 `Coding-102` run, `fp8_v8_C_strictfut_mult_w512` measured **`60.22 -> 62.28 tok/s`** (`+3.43%`, `[+1.05%, +5.74%]`, B1 `+4.83%` / B2 `+1.61%`, `27/102` hybrid hashes; `v3_w512` stays default pending compliant `Full-302` confirmation).
  - Opt-in adaptive PCIe/CPU split (`FREETOKEN_SPEC_AUTO_SPLIT=1 FREETOKEN_SPEC_MAX_FETCH=16`): `+3.68%` `[+2.80, +4.52]` vs. experimental `v5_gnomon` on FP8 (`211/278`, `11/11` buckets) and `+1.23%` `[+0.59, +1.86]` vs. experimental `v4` on NVFP4; kept opt-in (`0` default).
- **Opt-in Zero-VRAM Suffix Automaton (`FREETOKEN_SPEC_SUFFIX_DRAFT=1`, `0 MiB` persistent VRAM):**
  - Request-local host-RAM suffix automaton on top of greedy BS1 MTP (see [`AGENTS.md`](AGENTS.md) for full details). GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`) matched `10/10` exact SHA-256 hashes at `min_match=5` on both FP8 and NVFP4. On an exploratory reversed 2-block ABBA at `min_match=10` (reused 32-prompt suite = `20` edit-reuse + `12` non-copy, prompt-clustered conditional 95% CIs): tested edit-reuse speedups were **`+8.75%`** (`[+6.56%, +10.86%]`, `38/40` wins) on NVFP4 (`-2.40%` on non-copy; `36/64` hybrid hashes) and **`+2.69%`** (`[+1.38%, +4.14%]`, `30/40` wins) on FP8 (`+0.55%` on non-copy; `34/64` hybrid hashes).
- **Opt-in Same-Process Tier-2 NVMe Radix KV+GDN Cache (`FREETOKEN_KV_NVME_DIR=<fast_nvme_dir>`, `TP=1`):**
  - Spills evicted `hybrid_radix` prefixes (`QSAKVCache + LinearStatePool + MTP KV`) to local Gen4 NVMe (`192.2 MiB` for a `20,480`-token Qwen4-NVFP4 snapshot) and restores them on demand in **`102.5 to 112.1 ms`** (v1 restore component sum: unbuffered read + `CRC32` check before GPU write + pinned H2D), vs. an estimated `~4.2s` cold-minus-warm wall difference (which includes spill and differing outputs). Across 3 ping-pong rounds (`max_tokens=64`, greedy), `3/3` restored responses matched their warm in-VRAM SHA-256 references (`0/3` matched chunked cold prefill; `0` errors; `0` `.nvkv` files after `CacheManager.flush()`).
- **NemoChonk-Nano-95B-A7B-Preview (MXFP4 + bundled depth=3 MTP; 16 GB Native Windows preset promotes `1,152` slots + `FREETOKEN_MTP_EXPERTS_CPU=1` + `FREETOKEN_BANK_CUDA_ALLOC=1` + `PREMIXER_OVERLAP=1` + `SPARSE_WDOWN=1` + `OVERLAP_RESIDENT=0` + `ROW_SELECT=1` + `--speculative-token-map auto` [`96 KiB` file / `144 MiB` BF16 draft LM-head copy]; 32 GB+ PCIe Gen5 / `sm_120` presets promote `max_fetch=10` + `FETCH_SCRATCH=10` + `SCRATCH_MIN_ROWS=1` + `SCAN_ALL_MISSES=1` + `PREMIXER_OVERLAP=1` + `ROW_SELECT=1` + `GROUPED_PREFILL=1` + `OVERLAP_RESIDENT=0` + `--speculative-token-map auto` with `SPARSE_WDOWN=0` pending 64 B kernel trial on Zen 5; 24 GB, 32 GB Gen4, 16 GB Linux, and bare `ft serve` keep the turbo bundle and map opt-in):**
  - **Promoted 16 GB Native Windows Hybrid Turbo Preset (`v3_premix_default_w256_d96` + pre-mixer overlap + sparse `W_down` + `OVERLAP_RESIDENT=0` + `ROW_SELECT=1` + `--speculative-token-map auto` `nemochonk_draft_vocab_24k_pblend70_v3.bin`, SHA-256 `b8d95822...` verified on HF download; to reproduce the prior 16 GB row-major 262K preset, pass `--speculative-token-map none` [auto-restores `1,216` slots] + `FREETOKEN_ML5_PREMIXER_OVERLAP=0 FREETOKEN_CPU_MOE_SPARSE_WDOWN=0 FREETOKEN_MTP_ROW_SELECT=0 FREETOKEN_OVERLAP_RESIDENT=1`):**
    - *Guardrail-40 Reversed `AB/BA` vs. prior shipped 16 GB preset (`160/160` reqs, `20` Coding + `20` General, `max_tokens=256`, RTX 4080 16 GB, pre-async-prefill-fix tree at `61896fe`; combined settings speedup):* Decode **`+36.38%`** `[+33.76%, +39.19%]` (`26.870 -> 36.645 tok/s`, B1 `+36.05%`, B2 `+36.72%`; Coding-20 **`+37.70%`**, General-20 **`+35.33%`** on equal `5,026` tokens), E2E **`-7.83%`** `[-13.63%, -2.66%]` (`646.1s -> 595.5s`), 1 Hz peak VRAM **`15,445 MiB`** (`-42` to `-106 MiB`), `40/40` exact B1/B2 repeatability on both arms (`dc_uids_ok=True`; TTFT `+10.16%` before the async prefill sync fix below, with no full post-fix `guardrail40` TTFT confirmation yet; cross-arm hybrid `2/40` hashes, `29/40` counts, `37/40` finishes, `36/40` tools per block).
    - *Held-Out `eval24` Reversed `AB/BA` (`96/96` reqs, shares `8` IDs with `guardrail40`, `max_tokens=256`, RTX 4080 16 GB, pre-`store_final_state` Phase 4 stack vs. `PREMIXER+SPARSE` 262K baseline):* Decode **`+15.02%`** `[+11.78%, +18.52%]` (`33.065 -> 38.032 tok/s`), E2E **`-7.85%`** `[-8.40%, -7.20%]`, TTFT **`-6.16%`** `[-6.43%, -5.70%]`, 1 Hz peak VRAM `-108 MiB` (`15,407 -> 15,299 MiB`), `24/24` exact B1/B2 repeat, identical `4,894 -> 4,894` tokens/block (per-block cross-arm `4/24` hashes, `22/24` counts, `24/24` finishes, `22/24` tools).
    - *Final-Tree Async Prefill Sync Fix + `fresh12` Reversed `AB/BA` (`48/48` reqs, `12/12` IDs are a subset of `guardrail40`, `max_tokens=256`, RTX 4080 16 GB; combined settings speedup):* Removing per-layer host `.item()` bounds syncs during trusted whole-layer prefill (`fused_crelu2.py`, `mxfp4.py`) lifted steady-state `1,536`-tok prefill `228 -> 294 tok/s` (`+29%` vs. pre-fix, `+9.7%` vs. `origin/main` `268 tok/s`). On `fresh12` vs. prior shipped preset: Decode **`+35.62%`** `[+32.08%, +39.68%]` (`25.802 -> 34.995 tok/s`), TTFT **`-5.68%`** `[-6.31%, -5.10%]` (`12.14s -> 11.45s`), E2E **`-12.20%`** `[-16.22%, -9.30%]` (`230.7s -> 202.5s`, `2,271 -> 2,367` tokens/block), 1 Hz peak VRAM **`14,923 MiB`** (`-104 MiB`), `12/12` exact B1/B2 repeat (per-block cross-arm `1/12` hashes, `6/12` counts, `11/12` finishes, `8/12` tools, `9 -> 14` tool calls).
    - *Shipped `scripts/bench_ab.py --preset nemochonk-nano-95b --num-prompts 4` smoke (`0.86`, `1,152` slots, Option A defaults on both arms with explicit local `--speculative-token-map` path prior to HF upload):* Plain LRU `28.49 med / 29.01 tot tok/s` (`63.1s` wall) vs. **Augur Track 1 `35.62 med / 36.53 tot tok/s`** (`52.4s` wall, **`+25.94%`** `[+21.93, +29.99]`, `4/4` wins, `4/4` exact token counts, `0/4` hybrid hashes; target verification remains on the full 262K LM head, with no exact hybrid parity or lossless-map claim).
  - **Promoted Post-PR-#37 Lean-Head `w=256` Default Predictor (`predictor_nemochonk_mxfp4_v3_premix_default_w256_d96.pt`, `459 MB` file vs. `386 MB` `v2`, SHA-256 `e30d3731...`; prior `default_v2_d96` stays preserved on HF):** Trained on post-PR-#37 (`8db07c1` pre-mixer `shortcut_moe` fix) native `R=4` traces (`329` collected, `2` 6-step exclusions -> `327` eligible / `75,568` steps: `252` train / `58,352` steps [`56,336` `H=8` starts], `36` val, `39` test; `30/3/5` Gnomon repo groups across `38` `gnomon/0.6.23` repos plus `opencode_real`, `pi_real`, `long_code`, and `general_single`). Verified `0` repo/session/ID overlap across all 16 manifests against `eval24`, `guardrail40`, and `eval48`, and `0` user-text hits against Suite v2 `eval_hashes`, `eval_8grams`, banned tokens, and 80-char ends (shared harness scaffolding can overlap on flattened wire text). Selected on validation among default candidates by summed relative Track-1 proxy-ms improvements (`1,216`, `3,264`, and `4,800` slots using the same RTX 4080 cost model as offline simulation, not measured 5090 gains; all candidates were test-scored though test did not drive selection; `v3_premix_default_w256_d96` led all 3 tiers and all 4 slices on both splits, so `--profile gnomon` continues to fall back cleanly to the unified default). Live RTX 4080 16 GB confirmations on `8db07c1` (`1,216` slots, `0.86`, `max_fetch=2`, `1536` prefill, Track 1 ON, `LOG_STATS=1`, `dc_uids_ok=True`, explicit predictor files; `8` prompt IDs overlap between `eval24` and `guardrail40`):
    - *Single-Order GPU-Only `--moe-strategy offload` Parity (`512` slots, `OVERLAP_RESIDENT=0`, `MTP_EXPERTS_CPU=0`, `PROMPTS_10`, `128` tok):* passed **`10/10` normalized text/tools SHA-256 hashes and counts** (not a raw token-ID check) vs. both Plain LRU and `default_v2_d96` (`AL=2.481`, `14,202 MiB` 1 Hz peak VRAM), reaching **`15.846 tok/s`** (**`+50.43%`** vs. LRU `10.534`, **`+5.70%`** vs. `default_v2_d96` `14.991`; `dc/step` `758.98 -> 530.58 -> 521.51`).
    - *Held-Out `eval24` Reversed `ABC/CBA` (`gnomon/0.6.22`, `12` session clusters, `144/144` reqs, `max_tokens=256`, `24/24` exact B1/B2 repeat on all 3 arms, `<=15,451 MiB` 1 Hz peak; `v2`/`v3` arms uninterrupted, 6th arm `B2:plain_lru` resumed cleanly before scoring):* lifted shipped `default_v2_d96` by **`+4.88%`** decode `[+3.30%, +6.59%]` (`24.846 -> 26.057 tok/s`; B1 `+4.59%`, B2 `+5.17%`; decomposed as **`+2.46%` verify steps/s** x **`+2.35%` tokens/logged step** `2.194 -> 2.245`; `dc/step` `53.64 -> 51.98`) and `-2.38%` E2E `[-4.16%, -1.05%]` (partly reflecting shorter completions `4,872 -> 4,733` tokens/block; TTFT `+0.21%` `[-0.20%, +0.53%]`). Against Plain LRU, the Track 1 + `v3` bundle gained **`+8.41%`** `[+4.39%, +11.73%]` (vs. `+3.37%` for pre-fix `v2_d96`; cross-arm hybrid `v3` vs. `v2`: `10/48` hashes, `34/48` counts, `44/48` finishes, `42/48` tools; no exact hybrid parity claim).
    - *Held-Out `guardrail40` Reversed `AB/BA` (`20` Coding + `20` General, `40` clusters, `160/160` reqs, `max_tokens=256`, `40/40` exact B1/B2 repeat on both arms, `15,453 MiB` 1 Hz peak on both):* lifted shipped `default_v2_d96` by **`+3.65%`** decode `[+1.93%, +5.31%]` (`26.190 -> 27.145 tok/s`; B1 `+3.25%`, B2 `+4.05%`; decomposed as **`+2.18%` verify steps/s** x **`+1.43%` tokens/logged step** `2.336 -> 2.369`; `dc/step` `54.29 -> 52.98`; E2E `-1.01%` `[-2.35%, +0.36%]` inconclusive; TTFT `+1.77%` `[+1.26%, +2.09%]`, B1 `+3.49%` / B2 `+0.10%`, cause unknown), gaining on **both** Coding-20 **`+3.54%`** `[+0.47%, +6.07%]` and General-20 **`+3.72%`** `[+1.57%, +6.07%]` (cross-arm hybrid `16/80` hashes, `68/80` counts, `80/80` finishes, `76/80` tools).
  - *Historical pre-PR-#37 `default_v2_d96` (`e2730f8e`) engine bring-up & slot expansion (prior to pre-mixer `shortcut_moe` fix):* Reversed 2-block `AB/BA` (`38f4a502 + working tree` at `memory_ratio=0.90`, vs. prior `512`-slot Track 1 baseline, explicit predictor paths): lifted zero-leakage `40`-prompt guardrail (`80/80` pairs, `max_tokens=256`) from `22.884` to **`27.958 tok/s`** (**`+22.17%`** `[+18.28%, +26.38%]`, B1 `+28.70%` with a slow `21.69 tok/s` baseline / B2 `+15.63%` `24.216 -> 28.001`, Coding `+20.70%` `23.210 -> 28.014`, General `+23.40%` `22.619 -> 27.911`, mean TTFT `12.802s -> 9.617s` `-24.9%`, E2E `1,780.87s -> 1,423.03s` `-20.1%`, `dc/step` `80.78 -> 53.20`, `14,715` loaded / `15,475 MiB` 1 Hz peak VRAM, `40/40` exact B1/B2 same-arm repeat; cross-policy hybrid hashes `14/80`, counts `76/80`), and lifted `24` held-out `gnomon/0.6.22` requests (`48/48` pairs, `max_tokens=512`) from `24.016` to **`28.643 tok/s`** (**`+19.27%`** `[+16.32%, +22.43%]`, B1 `+19.18%` / B2 `+19.35%`, mean TTFT `28.082s -> 21.220s` `-24.4%`, E2E `1,914.47s -> 1,566.83s` `-18.2%`, `dc/step` `80.43 -> 52.28`, `24/24` same-arm repeat; cross-policy hybrid hashes `10/48`, counts `22/48`). Passed `10/10` exact normalized target-offload parity (`PROMPTS_10`, `--moe-strategy offload`, `OVERLAP_RESIDENT=0`, candidate using `FREETOKEN_MTP_EXPERTS_CPU=1` CPU draft experts).
  - Prefill peak-VRAM trim (`GatedDeltaProduct` eager prefill buffer release + `routed_experts_crelu2` `512`-token sub-chunking) + latency-oriented 16 GB `--max-prefill-length 1536` (`memory_ratio=0.86`, `1,216` slots, reversed 2-block `AB/BA` vs. `1024`, both arms including the VRAM trim): cut zero-leakage `40`-prompt guardrail (`80/80` pairs, `max_tokens=256`) TTFT by **`-15.97%`** (`[-20.29%, -8.13%]`, `8.02s -> 6.74s`; Coding `-20.19%`, General `-0.15%`) and E2E wall time by **`-7.08%`** (`[-11.70%, -1.68%]`, `642.1s -> 596.6s`; Coding `-12.08%`, General `+0.98%` `[-0.74%, +2.73%]`), with flat decode (`-0.17%`, `28.45 -> 28.40 tok/s`), `15,576 MiB` 1 Hz sampled peak VRAM (`24 MiB` below the `15,600 MiB` screen limit, vs. `15,416 MiB` on `1024`), and `40/40` exact B1/B2 same-arm repeat on both arms (cross-arm hashes `2/40`, counts `31/40`, finish `35/40`, tools `35/40`). On `24` held-out multi-turn `gnomon/0.6.22` requests (`48/48` pairs, `8` IDs shared with `guardrail40`, `max_tokens=256`), cut TTFT by **`-20.53%`** (`[-23.85%, -16.31%]`, `17.76s -> 14.11s`) and E2E wall time by **`-13.19%`** (`[-17.65%, -7.29%]`, `578.5s -> 502.2s`), with `15,574 MiB` peak VRAM, `24/24` exact B1/B2 repeat on both arms, and cross-arm per block `0/24` hashes, `9/24` counts, `19/24` finishes, `18/24` tools; pooled verify-step rate (`logged_steps / sum(predicted_ms/1000)`) was `12.62 -> 12.74 steps/s` (`+0.96%`, `dc/step` `52.56 -> 52.60`), while raw decode `tok/s` fell `-2.30%` (`27.93 -> 27.29`, estimated AL `2.192 -> 2.129`, prefix-cache hits `9` vs. `8`, `4,374` vs. `4,584` tokens). Use `--max-prefill-length 1024` on 16 GB if tighter VRAM headroom or output sensitivity matters (changing chunk length alters greedy trajectories on long prompts; quality equivalence is not claimed). On GPU-only `--moe-strategy offload` (`OVERLAP_RESIDENT=0`), short `PROMPTS_10` (`28-40` tok, below both the `1,280`-route grouped threshold and `1024`/`1536` chunk boundaries) passed `10/10` as a short fallback smoke; on two long prompts (`2,326` and `5,094` tokens), both `1536` vs. `1024` (`0/2` hashes, `1/2` counts/finish/tools) and opt-in `FREETOKEN_CRELU2_GROUPED_PREFILL=1` (`0/2` hashes, `2/2` counts/finish/tools) diverged in greedy hashes, with opt-in grouped prefill cutting the `5,094`-tok offload TTFT on RTX 4080 from `26.41s -> 22.35s` (`-15.4%`; PCIe Gen5 untested).
  - Bit-exact prefill VRAM trim (`_crelu2` `512`-token epilogue tiling + in-place `WideConnection.write`, always active; peak 1 Hz VRAM observed across P1 vs. P2c screens dropped `15,619 -> 15,393 MiB`, where loaded VRAM already differed `14,779 -> 14,713 MiB` and P2c appended two long prompts; first 10 common hashes matched `10/10` vs. `dedf8c0`) + opt-in 16 GB 3072-chunk prefill tiling mode (`--max-prefill-length 3072` + `FREETOKEN_ML5_PREFILL_TILE=1024` + `FREETOKEN_MTP_ROW_SELECT=1` + `FREETOKEN_CRELU2_GROUPED_PREFILL=0`; tested against the prior `1536, TILE=0, ROW_SELECT=0, GROUPED=0` baseline): on RTX 4080 16 GB (`1,216` slots, `0.86`, comparing settings within the modified tree; `8` IDs shared between `guardrail40` and `eval24`), cut `guardrail40` (`160/160` reqs, `max_tokens=256`) TTFT **`-27.13%`** `[-32.62%, -18.44%]`, E2E **`-15.48%`** `[-20.78%, -9.48%]`, and lifted decode **`+4.99%`** `[+3.22%, +6.81%]` (`26.67 -> 28.00 tok/s`, peak `15,414 MiB`, `40/40` same-arm repeat; cross-arm `7/40` hashes, `33/40` counts); cut held-out `eval24` (`96/96` reqs, `max_tokens=256`) TTFT **`-38.54%`** `[-41.34%, -34.76%]` (matched cold `15.87 -> 9.23s` on `15` IDs, matched cached `11.15 -> 8.16s` on `8` IDs, `walkdir_rs_t1` `cache_n 0 -> 1536`), E2E **`-26.01%`** `[-30.49%, -19.31%]`, and lifted decode **`+8.29%`** `[+5.28%, +11.23%]` (`25.40 -> 27.50 tok/s`, peak `15,412 MiB`, `24/24` same-arm repeat; cross-arm `0/24` hashes, `12/24` counts, `18/24` tools). On GPU-only offload (`512` slots, `max_tokens=128`), `short10` matched `7/10` hashes (`p01/p04/p08` at `30/39/40` prompt tokens differed) and `10/10` counts/finishes/tools (`long2` `0/2` hashes, `1/2` counts, `5,094`-tok TTFT `-31.9%`); no exact-output claim for opt-in turbo mode. On the same `3072 + TILE=1024 + ROW_SELECT=1` stack, the full Track 1 + `default_v2_d96` bundle beat Plain LRU on `eval24` (`48/48` pairs) by **`+14.40%`** `[+12.12%, +16.55%]` decode (`24.15 -> 27.63 tok/s`, `dc/step` `55.20 -> 52.69`, pooled `tokens / verify_steps` `2.192 -> 2.204`) and **`-3.54%`** `[-6.28%, -0.54%]` E2E (`24/24` repeat on both arms).
  - Separate RTX 5090 real-silicon observations (`dedf8c0`, Ryzen 9 9950X3D, `64 GB` RAM / WSL2): `--embed-weights gpu` + `FREETOKEN_PIN_BUDGET_GB=45` unlocked `28/28` pinned MoE layers (`3,264` unified slots, `prefill_overlap=True`, Track 1 active; now offered automatically by `probe`/`bench_ab`/`serve-config` on `>= 30 GiB` WSL2 with sufficient guest RAM), opt-in `FREETOKEN_CRELU2_GROUPED_PREFILL=1` (`BM=16`, recheck after `512` sub-chunking) cut cold `2k/4k/8k` TTFT `-28.7%` to `-35.9%`, and Track 1 `mf=6` reached `62.12 tot / 64.48 med tok/s` (`+5.45%` vs. LRU `mf=3`).
  - Shipped-launch `memory_ratio=0.86` smoke (`bb3447a + working tree`, local checkpoint): `tools/predictor_cli.py serve-config --model nemochonk-nano-95b --vram 16` (plus `FREETOKEN_BANK_CUDA_ALLOC=1` and logging env, now emitted natively on Windows) booted cleanly at `1,216` slots, `16,384` KV pages, and `14,757 MiB` loaded / `14,789 MiB` 1 Hz peak VRAM on two short prompts (`39`/`35` tokens, `29.52` / `24.34 tok/s`); single-order 6-prompt `scripts/bench_ab.py --preset nemochonk-nano-95b` (`0.86`, `14,750 MiB` peak) lifted Plain LRU (`1,216` slots) `23.15 -> 26.28 tot tok/s` (`+13.49%` `[+7.13%, +18.44%]`, `6/6` wins, `112.3s -> 101.2s` wall, `6/6` exact token counts, `0/6` hybrid hashes).
  - Earlier `512`-slot baseline (`6cdeeb3` / `2752795`): single-order GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`, `RECORDER=OFF`) `default_v2_d96` (`e2730f8e`) achieved **`11.064 tok/s`** (`+51.52%` vs. LRU `7.302`; `+5.42%` vs. `EMA(0.96)` `10.496`, `24/24` normalized parity) on `eval24` and **`11.849 tok/s`** (`+40.35%` vs. LRU, `10/10` normalized parity) on `PROMPTS_10`; Track 1 3-way hybrid lifted `512`-slot non-3-way hybrid by `+4.48%` (`23.026 -> 24.058 tok/s`, `40/40` same-arm repeat; a within-suite `12`-prompt `OVERLAP_RESIDENT=1` vs. `0` ablation matched `24/24` cross-arm parity). Matched `hybrid_radix` prefix check (`0` vs. `448` cached tokens) showed differing hashes (cause unexplained).
  - Native Windows WDDM `FREETOKEN_BANK_CUDA_ALLOC=1` (`cudaHostAlloc` vs. `mmap + cudaHostRegister`) measured `2.983x` whole-layer DMA (`7.211 -> 21.508 GB/s`) and `2.946x` 8-expert gather (`6.883 -> 20.278 GB/s`) on RTX 4080. Enabled by default ONLY for `nemochonk-nano-95b` on Native Windows (`born_pinned_default()` stays `False` globally; WSL2/Linux stay opt-in) because `Qwen4-NVFP4` (`pinned` PLE) hit `4/4` failed allocator probes under `BANK_CUDA_ALLOC=1` (boot-gate failure, no paired throughput estimate), whereas opt-in `BANK_CUDA_ALLOC=1` on `Qwen4-FP8` (`disk` PLE) passed `10/10` exact GPU-only offload parity (`+26.39%` offload decode `41.52 -> 52.48 tok/s`), `4/4` attempt-1 hybrid probes (`2.91-3.10s`), and B2 paired Coding-102 on the same B2 IDs (`+3.89%` R1 / `+7.58%` R2, `51/51` exact SHA-256 each; both runs lacked paired B1, so `qwen4-fp8` stays opt-in pending full 2-block opposite-order confirmation).
- **Exploratory 12-prompt trials on reasoning-compressed variants (RTX 4080 16 GB):**
  - **`ukisai/Swift-Qwen4-35B-A3B-FP8`** (`2,150` slots, native lean `w=512` predictor): **`56.82 tot / 59.92 med tok/s`** (`+24.7%` vs. LRU, `-61.2s` wall).
  - **`bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4`** (`3,800` slots, bundled NVFP4 MTP): `69.90 tot / 74.91 med tok/s` (`+12.8%` vs. LRU, `~1.08 GiB` lower VRAM; `4,016` auto slots -> `73.55 / 79.94 tok/s`); swapping in the official `1207` FP8 MTP head from a local directory lifted decode to **`87.74 tot / 99.23 med tok/s`** (`AL=3.118`, `274.1s` wall vs. Stock `279.1s`).

### What Failed (Reported Honestly)
- **Async prefetch under hybrid mode:** Regressed on Inkling 2 Mini (`-3.5%`) and Qwen4 (`-6.6%` ungated, `-10.1%` admission-gated) because hybrid mode already handles cold misses cheaply on CPU while prefetch saturates PCIe.
- **Draft confidence stopping (`conf_stop`) on Qwen4 `1207` MTP:** Regressed (`-2.6%` FP8, `-3.6%` to `-53.8%` NVFP4) -> defaults to `0.0` on Qwen4 (stays `0.25` on Inkling 2 Mini where it wins).
- **Wider `w=768` / `w=1024` predictors on Qwen4:** Often cut offline misses, but live throughput lagged lean `w=512` (higher per-step predictor cost vs. training-mix skew remains a hypothesis) -> `w=512` remains default.
- **NemoChonk 16 GB `FREETOKEN_SPEC_AUTO_SPLIT=1` (`BUDGET_MS=3000`, `max_fetch=3`), overlapped 16 GB `FREETOKEN_CRELU2_GROUPED_PREFILL=1`, and dual-frontier `v3` predictor:** Calibrated `AUTO_SPLIT=1` (`28/28` layers in `~1.0s`, `0` fallbacks; default `350ms` times out at `f=1`) at `max_fetch=3` vs. fixed `max_fetch=2` delivered only `+0.92%` (`[-0.30%, +2.18%]`, CI crossing zero) incremental decode and `-0.43%` (`[-1.28%, +0.37%]`) E2E on `guardrail40`, while reducing B1/B2 cross-boot repeatability from `40/40` to `5/40` (calibration jitter hypothesized) -> `FREETOKEN_SPEC_AUTO_SPLIT=0` stays default. Under 16 GB overlapped hybrid prefill (`1024`-tok chunks), PCIe streaming already hides `routed_experts_crelu2` GEMV, so `FREETOKEN_CRELU2_GROUPED_PREFILL=1` regressed TTFT `+3.48%` (`5.41s -> 5.60s`) on `fresh12` -> kept strictly opt-in (`0` default; tested on RTX 4080 offload only, PCIe Gen5 untested). Dual-frontier `v3` `FutureNet` candidates trained on the same 307-trace corpus tied shipped `default_v2_d96` on offline Track-1 proxy replay validation (`-0.62%` at `1,216` slots, `+0.45%` worse at `4,800` slots; on `4,800`-slot test sensitivity `default_v2_d96` `12.611 ms` vs. LRU `14.094 ms` and `EMA(0.96)` `12.902 ms`) -> shipped `default_v2_d96` remains untouched.
- **Global `FREETOKEN_BANK_CUDA_ALLOC=1` on Windows (`Qwen4-NVFP4` pinned-PLE), 16 GB Hybrid Hot-GPU / Zero-Shot Hot-K MTP, and 16 GB `4096` prefill chunks:** `BANK_CUDA_ALLOC=1` hit `4/4` failed allocator probes alongside `19.1 GiB` pinned PLE (`2.45-2.74s` vs. `1.85-1.88s` `mmap`, boot-gate failure with no paired throughput estimate), so `born_pinned_default()` stays `False` globally. On NemoChonk 16 GB, hybrid hot-GPU MTP (`1120+96`: `-0.87%`; `1184+64`: `+0.14%` flat; `1216+96`: `+5.39%` decode but `15,606 MiB` WDDM prefill paging `+36.2s` E2E), zero-shot frequency-pruned Hot-K GPU MTP (`K=64/96/128`: regressed decode `-7.05%` to `-12.43%` from `-15%` to `-19%` AL drop across 4/4 `fresh12` arms), and `4096`-token prefill chunks (`-2.80%` to `-3.95%` decode on 16 GB) were all killed/reverted cleanly.

</details>

---

## How Augur Works

```text
[1. 3-Tier Memory Stack]       [2. Trace-Trained Predictor]     [3. 3-Way Hybrid Execution]
VRAM (hot experts + KV)        Lightweight neural predictor     GPU computes resident hits
+ Host RAM (cold experts)  ->  scores which experts are     ->  in parallel with PCIe fetches
+ Gen4 NVMe (PLE + Tier-2 KV)  needed over upcoming steps       and AVX-512 CPU cold misses
```

1. **Auto VRAM + RAM + NVMe placement:** `--moe-cache-auto` sizes the GPU expert cache safely (respecting Windows WDDM headroom), `--ple-backend auto` picks `pinned` RAM or direct NVMe `disk` streaming based on live RAM, and opt-in `FREETOKEN_KV_NVME_DIR` (`TP=1`, same-process) spills evicted `hybrid_radix` prefixes (`KV + GDN + MTP KV`) to local Gen4 NVMe (`102.5 to 112.1 ms` v1 restore sum measured on a `20,480`-token snapshot).
2. **Learned eviction, admission & opt-in suffix drafting:** Instead of naive LRU (which thrashes during speculative verification), a CUDA-graphed predictor evicts experts least likely to recur and sends one-off cold misses to a non-evicting scratch buffer or the CPU lane. For heavy code editing and file rewrites, opt-in `FREETOKEN_SPEC_SUFFIX_DRAFT=1` adds a zero-VRAM host-RAM suffix automaton on top of MTP.
3. **3-way overlap:** Resident GPU hits run immediately while missed experts transfer over PCIe and cold misses execute concurrently on AVX-512 CPU threads.

<details>
<summary><b>Click to expand: Pretrained Predictors &amp; Adapting Augur to Your Own Workload</b></summary>

All predictors are hosted publicly on Hugging Face. Setting `FREETOKEN_SPEC_PREDICTOR=auto` inspects `--model`, `--speculative-algorithm` (`mtp` vs. `dflash` / `dspark`), and checkpoint quantization (`nvfp4` vs. `fp8`) to download the matching checkpoint automatically:

| Model | Hugging Face Repo | Auto-Resolved Checkpoint(s) |
| :--- | :--- | :--- |
| **Qwen4-35B-A3B (NVFP4 & FP8)** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt` (NVFP4 MTP; opt-in `--profile gnomon`: `nvfp4_gnomon_v14_C_h8_d97_w512.pt`), `predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt` (FP8 MTP; opt-in `--profile gnomon`: `fp8_gnomon_v15_C_h8_d97_w512.pt`), `predictor_dflash2_k7_qwen4_v3_h8_w512_base.pt` (DFlash2) |
| **NemoChonk-Nano-95B (MXFP4)** | [RASMUS/nemochonk-nano-95b-mxfp4-spec-predictor](https://huggingface.co/RASMUS/nemochonk-nano-95b-mxfp4-spec-predictor) | `predictor_nemochonk_mxfp4_v3_premix_default_w256_d96.pt` (`sep_v10` lean-head `w=256` eviction-only, `459 MB`) + `nemochonk_draft_vocab_24k_pblend70_v3.bin` (`96 KiB` file / `144 MiB` BF16 draft LM-head copy, default on 16 GB Native Windows preset via `--speculative-token-map auto`; opt-in on 24/32 GB, WSL2/Linux, and bare `ft serve`; pass `none` to opt out; prior `default_v2_d96_w512.pt` preserved on HF; optional zero-download `FREETOKEN_SPEC_EMA_ONLY=1` with predictor unset) |
| **Swift-Qwen4-35B-A3B-FP8** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt` |
| **ThinkingCap-Qwen4-35B-A3B-NVFP4** | [RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor](https://huggingface.co/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor) | `predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt` (zero-shot) |
| **Inkling 2 Mini** | [RASMUS/inkling-2-mini-spec-predictor](https://huggingface.co/RASMUS/inkling-2-mini-spec-predictor) | `predictor_dspark_k7_token_v17_inkling_base.pt` + `accept_head_v17_inkling.pt` |
| **Qwen3.6-35B-A3B-FP8** | [RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor](https://huggingface.co/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor) | `predictor_dflash2_k7_token_v13_sep.pt` |

To record traces and fine-tune a predictor on your own prompts or repository in minutes, use [`tools/predictor_cli.py`](tools/predictor_cli.py):

```bash
python tools/predictor_cli.py models
python tools/predictor_cli.py traces --model qwen4-mtp
python tools/predictor_cli.py serve-config --model qwen4-mtp --vram 16 --collect routing
```

</details>

---

## Works With Coding Agents

Augur exposes a standard OpenAI-compatible `/v1/chat/completions` server tested with **OpenCode**, **Pi**, **Gnomon**, and other OpenAI-compatible coding agents:

- **Tool calling & reasoning parsers** built in (`qwen3_coder`, `qwen3`, `inkling2`, plus `reasoning_effort="none"|"off"` support).
- **Same-process NVMe prefix spill/restore & suffix draft (opt-in):** Set `FREETOKEN_KV_NVME_DIR=<fast_nvme_dir>` (`TP=1`) to spill evicted `hybrid_radix` prefixes to local Gen4 NVMe (`102.5 to 112.1 ms` v1 restore sum measured on a `20,480`-token snapshot), and set `FREETOKEN_SPEC_SUFFIX_DRAFT=1` for tested code-edit reuse workloads (`0 MiB` persistent VRAM).
- **SSE keep-alives during long prefills:** Emits `: keep-alive` pings (`FREETOKEN_SSE_KEEPALIVE_S=5.0`), recording `0/241` mid-turn HTTP disconnects in multi-turn harness trials.
- **Session routing memory & optional telemetry:** Reads `x-session-id` (or `x-opencode-session`) for per-session routing EMA caching and emits optional `x-augur-*` headers + end-of-turn `augur_telemetry` (`kv_used_pct`, `kv_status`, `queue_depth`, `queue_ms`, `cache_hit_ratio`, `prefill_ms`, `decode_tps`, `spec_accept_rate`, `moe_demand_copies_per_step`).

See [docs/gnomon-wire-contract.md](docs/gnomon-wire-contract.md) for the HTTP/SSE telemetry schema (and why pinning `reasoning_effort` per session preserves warm radix KV cache on Qwen4).

<details>
<summary><b>Click to expand: Manual server launch command for Qwen4-35B-A3B-FP8</b></summary>

```bash
export FREETOKEN_PIN_BUDGET_GB=35   # 35 on Native Windows, 38 on Linux/WSL2 (58 for pinned PLE on 96-128 GB+ RAM)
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
| **Dec 2026 (W4-W5)** | **Tier-2 NVMe KV Cache, Suffix Draft, Suite v2, `--profile gnomon` & NemoChonk-Nano-95B `36.6 to 38.0 tok/s`** | Opt-in same-process (`TP=1`) Gen4 NVMe Radix KV+GDN prefix spill/restore (`102.5 to 112.1 ms` v1 restore sum on a `20,480`-token snapshot, `3/3` warm-VRAM exact SHA-256 parity), opt-in Zero-VRAM Suffix Automaton MTP drafter (`+8.75%` NVFP4 / `+2.69%` FP8 on tested edit reuse), **Benchmark Suite v2** ([`docs/benchmark-protocol.md`](docs/benchmark-protocol.md)), promoted **`nvfp4_v9_C`** default (`+4.00%` Coding-102, `+3.19%` General-200), opt-in `--profile gnomon` specialist predictors for Qwen4 NVFP4 (`v14_C`) and FP8 (`v15_C`), and **NemoChonk-Nano-95B-A7B-Preview** MXFP4 + bundled depth=3 MTP reaching **`36.6 to 38.0 tok/s`** on RTX 4080 16 GB via `v3_premix_w256` learned eviction, pre-mixer overlap, AVX-512 sparse `W_down` + async prefill overlap, MTP row-select, and auto-downloaded `24K v3` draft vocab map (`+36.38%` guardrail40 decode / `+35.62%` dec & `-12.20%` E2E on final-tree `fresh12`, `+25.94%` vs. LRU on 4-prompt `bench_ab` smoke) |

</details>

---

## Credits, Attribution & License

- **[FreeToken](https://github.com/FlashML-org/FreeToken) (Apache-2.0, [paper](https://arxiv.org/abs/2608.16157), [license](LICENSE)):** **Augur** started as an Apache-2.0 fork of `FlashML-org/FreeToken` and has since diverged into its own predictive MoE inference engine. The FreeToken team did not make or review this fork. If you use the underlying engine or kernels, please cite FreeToken.
- **[Basalt](https://github.com/jesdga95/basalt):** Inspired our 3-way GPU/PCIe/CPU overlap and non-evicting scratch-buffer design.
