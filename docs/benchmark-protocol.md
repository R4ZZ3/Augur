# Augur Benchmark Protocol (Suite v2)

This document defines how **Augur** evaluates MoE predictors, speculative drafters, and engine systems changes on local consumer GPUs, and explains our transition from **Suite v1 (`278-req pooled`)** to **Suite v2 (`Coding-102` Per-Harness Primary + `General-200` Non-Regression Guardrail)**.

---

## 1. Why We Shifted From Suite v1 to Suite v2

Suite v1 pooled total completion tokens divided by total decode time (`sum(tokens) / sum(decode_s)`) across `278` requests (`78` coding + `200` general single-turn and multi-turn):

- **Domain mix (`72%` non-coding by request count):** Coding accounted for `78/278` requests (`28%`) and about `19%` of baseline decode time in the FP8 `v8_C` and two NVFP4 `v9_C` comparisons (`19.0%`, `18.8%`, `19.1%`), while Gnomon trajectories were absent from Suite v1. The pooled result can obscure different effects across workloads.
- **Hidden trade-offs:** A coding-focused predictor that sped up agent harnesses while staying flat on general chat looked indistinguishable from noise in the pooled score, while a predictor that regressed general domains could only be spotted by manually slicing raw JSONs.

**Suite v2** resolves this by separating **primary coding-agent performance** from **general-domain non-regression**, and by reporting **per-section and per-harness 95% confidence intervals** on every run.

---

## 2. Suite v2 Structure (`Coding-102` + `General-200` = `Full-302`)

The Suite v2 `--suite` modes and WDDM pre-flight gates below apply to our separate Windows confirmation runner (`bench_qwen4_phase4_278_win.py` and external prompt fixtures outside this checkout on the RTX 4080 reference host). The in-repo [`scripts/bench_ab.py`](../scripts/bench_ab.py) remains a quick local smoke test for user machines and does not implement these suite flags or host-specific probe gates.

Every Suite v2 run splits into two length- and bucket-balanced counterbalanced ABBA blocks (Block 1 randomized with a fixed seed; Block 2 exact reverse arm order), keeping every multi-turn session intact inside its block:

| Track / Section | Mode Flag | Requests (B1 + B2) | Sessions | Buckets & Harnesses |
| :--- | :---: | :---: | :---: | :--- |
| **Track A: `Coding-102` (Primary)** | `--suite coding` | **102** (`51 + 51`) | **90** (`45 + 45`) | `opencode_holdout` (`24`), `pi` (`24`), `gnomon` (`24` across `12` 2-turn sessions), `noharness` (`24`), `long_coding_1024` (`6`) |
| **Track B: `General-200` (Guardrail)** | *(part of `full` / `legacy278`)* | **200** (`100 + 100`) | **165** (`82 + 83`) | **Diverse Single (`100`):** Math (`20`), Open Questions (`20`), Science/STEM (`20`), Humanities/Logic (`20`), Writing/Editing (`20`)<br/>**Diverse Multi-Turn (`100`):** MT-Bench fixed-Turn-1 2-turn (`70` / `35` sessions), WildBench deep (`30`) |
| **`Full-302` (Promotion Suite)** | `--suite full` | **302** (`151 + 151`) | **255** (`127 + 128`) | `Coding-102` + `General-200` run concurrently in one counterbalanced ABBA |
| **`legacy278` (Backward Compat)** | `--suite legacy278` | **278** (`139 + 139`) | **243** (`121 + 122`) | Original Suite v1 (`Coding-78` without Gnomon + `General-200`; preserves exact `block1_ids_sha256` / `block2_ids_sha256`) |

### Gnomon Synthetic Fixed-Trajectory Fixture (`gnomon_24`)
- **Structure:** `24` fixed-trajectory turns grouped into `12` two-turn sessions (`6 + 6` per block) across `12` synthetic repo scenarios (Python, Rust, TypeScript, Go), covering `12` tool-diagnosis turns, `6` compaction summaries, and `6` post-fold continuations with zero live-tool variance.
- **Effort pinning:** Each session pins a single `reasoning_effort` (`8` `high`, `8` `low`, `8` `none`; `2` sessions per effort level in each block, stratified by effort, Turn-2 regime, and length) and passes `x-session-id` per session.
- **Leakage disclosure:** Repo names, primary filenames, and symbol identifiers were scanned against collector source text (`gnomon_v1`, `gnomon_v2`), and goal+bug 10-grams were scanned against both collectors plus `qwen4_diverse_v1.json` (`0` hits). Because full raw training-corpus text is not rescanned at build time, call `gnomon_24` **synthetic fixed trajectories** rather than claiming full training-corpus disjointness. Likewise, `Coding-102` reuses `78` historical coding prompts (`opencode_holdout`, `pi`, `noharness`, `long_coding_1024`) alongside the `24` synthetic Gnomon turns.

---

## 3. Experimental Controls, Pre-Flight & Telemetry Contract

All confirmation runs enforce the following controls:

1. **Independent Cold Boots & Counterbalancing (ABBA):** Each arm/block starts a fresh server process, waits for `/health`, runs 1 warmup request (`max_tokens=8`, `temperature=0.0`), and passes an independent WDDM `probe_ttft` gate (`<= 3.55s` FP8, `<= 2.45s` NVFP4, max `2` attempts with a `20s` settle; all boot attempts logged). Once scoring begins, a scored run is **never discarded**.
2. **Quiet-Host Pre-Flight & 1 Hz Telemetry:**
   - Pre-flight targets before any local GPU run: `<1,000 MiB` VRAM used, `<10%` GPU util, `0` competing CUDA compute PIDs, `<15%` host CPU, `>=48 GB` free RAM, and `0` running WSL/cloud VMs.
   - Any pre-flight deviation (for example, Windows desktop compositor P8 clock GPU utilization spikes when `0` compute PIDs are active) must be disclosed explicitly alongside the results, and runs with deviations are labeled exploratory pending compliant replication.
   - Continuous 1 Hz `nvidia-smi` + RAM logging (`vram_used_mib`, `sm_clock_mhz`, `temp_c`, `power_w`, `avail_ram_gb`) runs throughout scoring.
3. **Strict Request & Counter Completeness:**
   - Every scored arm must report `valid_reqs == expected_reqs` (`51/51` per block for `Coding-102`, `139/139` for `legacy278`, `151/151` for `Full-302`) with `0` errors and `stream_complete=True`.
   - Server-log demand-copy counters are sentinel-flushed and checked strictly across the exact scored UID range (`UID 2 .. 1+N`, `dc_uids_ok=True`, zero missing or duplicate UIDs).
4. **Confound Isolation:**
   - Never enable `FREETOKEN_SPEC_RECORD_DIR` during scored speed runs.
   - Pin `FREETOKEN_SPEC_CONF_STOP=0`, `FREETOKEN_SPEC_AUTO_SPLIT=0`, `FREETOKEN_CPU_MOE_RESERVE_HOST_CORES=0`, matched `--moe-cache-size` slots, and fixed Turn-1 MT-Bench replies (`qwen4_mt_turn1_fixed_*.json`) for predictor comparisons.
   - Keep throughput completeness and output parity distinct in reporting.

---

## 4. Statistical Reporting & Parity Standards

- **Primary metric:** Aggregate decode throughput `sum(completion_tokens) / sum(decode_seconds)` paired across identical request IDs, with **within-block session-clustered bootstrap 95% CIs (`n=4,000`)**.
- **Required accompanying metrics:** Median decode tok/s, E2E throughput `sum(tokens) / sum(wall_s)`, summed request wall time, per-block deltas (B1 and B2 separately), win counts (`W/N`), `dc/step`, acceptance length `AL`, and exact parity ratios (`output_sha256` and equal completion token counts).
- **Required statistical caveats:**
  - Within-block session-clustered CIs are **conditional on the measured boots** and do not capture boot-to-boot variance.
  - Per-harness CIs are **exploratory and unadjusted for multiple comparisons** (especially small slices such as `long_coding_1024` with `6` sessions and `gnomon` with `12` sessions).
  - Always distinguish **decode throughput** from **task success** and **exact output equivalence**.
- **Parity contract:** Canonical 64-char SHA-256 of `(content, reasoning_content, tool_calls, finish_reason)` plus exact completion token counts.
  - **Engine-only exact-output changes** (e.g., host-core reservation, thread/kernel changes) require `100%` matched response hashes and completion counts under `--moe-strategy hybrid`.
  - **Predictors:** For each candidate, require `10/10` matched canonical hashes and completion counts on the GPU-only `--moe-strategy offload` diagnostic (`FREETOKEN_OVERLAP_RESIDENT=0`). This does not establish hybrid parity; hybrid divergence keeps a candidate opt-in pending separate hybrid parity sign-off. Hybrid cross-policy hash and completion-count match ratios are always reported honestly alongside throughput.

---

## 5. Promotion Gates (Public Default vs. Opt-In)

Existing public defaults (`nvfp4_v9_C_ft_pair_g085_w512` for stock `qwen4-mtp` NVFP4, `v1_scratch` for `thinkingcap-nvfp4`, `v3_w512` for FP8, `swift_v8c_ft_v3_w512` for Swift, `AUTO_SPLIT=0`, `RESERVE_HOST_CORES=0`, `FREETOKEN_SPEC_SUFFIX_DRAFT=0`, `FREETOKEN_KV_NVME_DIR` unset) remain unchanged until **all** of the following hold:

1. **Primary Coding Win:** On a compliant quiet-host concurrent `Full-302` run, evaluate the `coding` subset (`Coding-102`, never the pooled 302 delta): aggregate decode improves **`>= +2.0%`** with 95% session CI lower bound **`> 0`**, **both reversed blocks positive**, and non-negative median decode and E2E throughput.
2. **General-200 Guardrail:** Within the same concurrent `Full-302` run, the `general_200` subset aggregate decode delta is **`>= -1.0%`** with no broad non-coding domain collapse. (`Coding-102` alone cannot establish `General-200` retention or justify a default flip.)
3. **Completeness & Replication:** `100%` valid pairs, `dc_uids_ok=True` on every scored boot, compliant pre-flight telemetry, and independent quiet-host replication.
4. **Parity Sign-Off:** Passes the applicable parity contract above. Verified improvements that do not yet meet every default-promotion gate (or involve hybrid split divergence) stay clearly documented as **opt-in**.

---

## 6. Where Results Live

- **Qwen4-FP8 & Qwen4-NVFP4 `1207` MTP (Suite v2 retroactive sectioned CIs + live `Coding-102` baselines):** [`docs/qwen4-fp8-benchmarks.md`](qwen4-fp8-benchmarks.md)
- **Qwen4-NVFP4 DFlash2 & Track 1:** [`docs/qwen4-spec-benchmarks.md`](qwen4-spec-benchmarks.md)
- **Qwen3.6-FP8:** [`docs/qwen36-spec-benchmarks.md`](qwen36-spec-benchmarks.md)
- **Live Gnomon multi-turn harness & wire contract:** [`docs/gnomon-fp8-benchmarks.md`](gnomon-fp8-benchmarks.md), [`docs/gnomon-wire-contract.md`](gnomon-wire-contract.md)
