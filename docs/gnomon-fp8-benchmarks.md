# Live Multi-Turn Gnomonharness Benchmarks on Qwen4-35B-A3B-FP8

This document reports a controlled live multi-turn `gnomonharness` (`gnomon/0.6.10`) benchmark against Augur (FreeToken) serving **`Qwen/Qwen4-35B-A3B-FP8`** on Native Windows (RTX 4080 16 GB VRAM, 64 GB host RAM).

> **Scope & Honesty Note:** This is a **directional 10-task live agentic validation** (planned 2-block ABBA, actual resumed order detailed in Section 4) focused on end-to-end wire telemetry (`241` captured HTTP 200 SSE responses, `0/241` recorded disconnects, live SSE keep-alives, `augur_telemetry`, `--ple-backend auto`), post-run `pytest` pass counts, MoE demand-copy reduction, and directional throughput under real multi-turn tool-use sessions. Because n=10 multi-turn trajectories have wide variance and session confounds (resumed execution order, updated timeout/WDDM thresholds), paired 95% CIs are descriptive and cross zero; default predictors in `model_registry.py` are **not** changed and no new checkpoint was uploaded to Hugging Face from this run.

## 1. Experimental Setup (Frozen Model & Serving Flags)

- **Hardware:** NVIDIA GeForce RTX 4080 16 GB (Native Windows), 64 GB host RAM (`45.1-48.1 GiB` available at boot), NVMe SSD.
- **Model:** `Qwen/Qwen4-35B-A3B-FP8` (`E:\qwen4_fp8_model_dir`), `k=3` bundled `1207` MTP speculative decoding, `24,576` max seq len (`num_pages=384`, NVFP4 KV cache, FP8 QSA indexer), `2,150` unified MoE GPU cache slots (~21.0% of 10,240 experts resident), `--embed-weights host`, `FREETOKEN_PIN_BUDGET_GB=35`.
- **Engine Flags (identical on every arm, including Plain LRU):**
  - `--ple-backend auto` (logged `PLE backend auto-selected: disk (avail=45.1-48.1 GiB vs ram_need=61.0 GiB; pin_need=52.0 GiB vs pin_cap=35.0 GiB; experts=33.0 GiB, PLE=19.1 GiB, hot_cache_mb=0)` on every boot)
  - `--moe-demand-copy-stripes 16` (enables `StripedDemandHooks` telemetry on Plain LRU as well as predictors)
  - `--enable-cache-report --enable-timings-report`
  - `FREETOKEN_SSE_KEEPALIVE_S=5.0`
- **Client:** Real unattended `gnomon task <prompt> --yes --json` (`gnomon/0.6.10`, `temperature=0.0`, `max_steps=10`, `max_context_tokens=22000`, `reserve_output=2048`), observed passively via a zero-mutation loopback HTTP/SSE telemetry proxy.
- **Checkpoints Tested:**
  - `fp8_plain_lru`: No expert predictor (`--moe-demand-copy-stripes 16`).
  - `fp8_v3_w512` *(current FP8 default)*: `predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt` (`sha256=663b7f388a666ac711299155390df1e826e05600c6bf60b049247711d9429a4b`).
  - `fp8_v5_gnomon_w768` *(experimental challenger, trained on native FP8 + 2,000 live Gnomon traces)*: `predictor_mtp1207_k3_qwen4_fp8_fp8_k3_v5_gnomon_ft_fp8v4_h8_w768.pt` (`sha256=d89e03880b990b8e9eb57a6b5643596a78a993892a4fd673ae4079d4412a51be`).
- **Held-Out Task Suite (10 tasks, verified 0 string overlap against the task/module definitions in `colab_qwen4_fp8_k3_gnomon_collect.py`):**
  - **Block 1 (5 tasks):** 3 greenfield Python+pytest builds (`gf_huffman`, `gf_base58check`, `gf_skiplist`) + 2 multi-file 4-module bugfix repos (`mf_ledger_bugfix`, `mf_jobqueue_bugfix`).
  - **Block 2 (5 tasks):** 3 greenfield Python+pytest builds (`gf_lzw`, `gf_merkle`, `gf_interval_tree`) + 2 multi-file 4-module bugfix repos (`mf_ttlkv_bugfix`, `mf_urlrouter_bugfix`).
  - **Grading Methodology:** On the 4 multi-file bugfix tasks, the harness restores an immutable ground-truth copy of `test_*.py` before running `pytest` (both `fp8_v3_w512` and `fp8_v5_gnomon_w768` passed **4/4** bugfix tasks). On the 6 greenfield tasks, tests are agent-authored and checked for `>= 5` passing tests with exit code 0, so greenfield pass counts reflect post-run `pytest` passes rather than independent oracle correctness.

## 2. Aggregate Live Results (25 Attempted Sessions, 23 With Recorded Calls, 7 Timed Out)

| Arm | Blocks Completed | Post-Run `pytest` Pass (Non-Timeout Pass) | Timed-Out Sessions | Captured HTTP 200 SSE Calls | Recorded Disconnects | Reported Tool Calls (Arg JSON Errors) | Live Keep-Alives | Agg Decode tok/s | Med Task tok/s | Mean `dc/step`* | Mean `AL` | Max `kv_used_pct` | Total Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fp8_plain_lru`** | B1 only (`n=5`)** | 4/5 (4/5) | 0/5 | 50 | **0/50** | 59 (**0**) | 0 | 39.34 | 37.77 | 278.04 | 3.2105 | 40.1% | 724.0 |
| **`fp8_v3_w512`** *(default)* | B1 + B2 (`n=10`) | 6/10 (6/10) | 4/10 | 98 | **0/98** | 121 (**0**) | 0 | 40.90 | 39.25 | 231.73 | 3.3524 | 64.1% | 1,685.4 |
| **`fp8_v5_gnomon_w768`** *(exp.)* | B1 + B2 (`n=10`) | 7/10 (6/10) | 3/10 | 93 | **0/93** | 109 (**0**) | **2** | **41.72** | **41.37** | **209.32** | 3.3292 | 100.0% | 2,057.8*** |

*\*`Mean dc/step` is the equal-task mean of per-call mean demand copies per verify step (not step-weighted). Every arm passed boot-probe `dc/step` verification across two independent UIDs (`Plain LRU`: `214.44 / 383.75`; `v3_w512`: `173.61 / 281.50`; `v5_gnomon`: `181.94 / 251.75`) plus live `x-augur-session-id` echo and `x-augur-moe-slots: 2150`.*

- **Captured Wire Reliability:** Across all **241 captured HTTP 200 SSE responses** (from the 23 attempted sessions that completed at least one turn), every response carried full `augur_telemetry` with **0/241 recorded disconnects**, **289 reported tool calls with 0 recorded argument JSON parse errors**, and **2 live `: keep-alive` frames** consumed cleanly by `gnomonharness` (`v5_gnomon` B2 `gf_merkle`). Note that `gf_lzw` timed out at 300s before Turn 1 completed in both predictor arms, so reliability claims apply strictly to captured responses.
- **Bugfix Pass Rate (Immutable Ground-Truth Tests):** Both `fp8_v3_w512` and `fp8_v5_gnomon_w768` passed **4/4 (100%)** multi-file bugfix tasks (`fp8_plain_lru` passed **2/2** in Block 1). Excluding the timed-out `gf_skiplist` pass on `v5_gnomon`, non-timeout post-run `pytest` passes were **6/10** on both predictor arms (`7/10` vs. `6/10` including `gf_skiplist`).

### Per-Block Breakdown (Within-Block Comparisons Only)

| Block & Arm | Post-Run `pytest` Pass | Timed Out | Agg Decode tok/s | Med Task tok/s | Mean `dc/step` | Mean `AL` | Total Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B1 `fp8_plain_lru`** (`n=5`) | 4/5 | 0 | 39.34 | 37.77 | 278.04 | 3.2105 | 724.0 |
| **B1 `fp8_v3_w512`** (`n=5`) | 4/5 | 1 | 38.47 | 37.62 | 227.63 | 3.3002 | 692.3 |
| **B1 `fp8_v5_gnomon_w768`** (`n=5`) | 4/5 | 1 | **40.73** | **39.20** | **204.41** | 3.3384 | 1,141.5*** |
| **B2 `fp8_v3_w512`** (`n=5`) | 2/5 | 3 | 43.33 | 39.64 | 236.85 | 3.4177 | 993.1 |
| **B2 `fp8_v5_gnomon_w768`** (`n=5`) | **3/5** | 2 | **43.90** | **41.37** | **215.45** | 3.3178 | **916.3** |

## 3. Descriptive Task-Clustered Paired Bootstrap 95% CIs (Decode tok/s)

| Comparison | Matched Tasks | Base Agg tok/s | Cand Agg tok/s | Delta % | Descriptive 95% CI | Task Wins | Mean `dc/step` Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fp8_v5_gnomon_w768` vs. `fp8_v3_w512`** | 10 (B1+B2; 9 informative) | 40.90 | 41.72 | +2.00% | `[-4.15%, +13.09%]` | 7/10 (7/9 non-zero) | **-9.67%** (`231.73 -> 209.32`) |
| **`fp8_v5_gnomon_w768` vs. `fp8_plain_lru`** | 5 (B1 only) | 39.34 | 40.73 | +3.52% | `[-0.90%, +12.85%]` | 4/5 | **-26.48%** (`278.04 -> 204.41`) |
| **`fp8_v3_w512` vs. `fp8_plain_lru`** | 5 (B1 only) | 39.34 | 38.47 | -2.23% | `[-4.16%, +1.38%]` | 3/5 | **-18.13%** (`278.04 -> 227.63`) |

- **Descriptive Sensitivity Check (excluding `gf_skiplist` pre-fix timeout and `gf_lzw` with 0 captured calls, `n=8`):** `fp8_v5_gnomon_w768` averaged `43.84` agg decode tok/s vs. `41.01` tok/s for `fp8_v3_w512` (`+6.90%`).
- Cross-block `fp8_plain_lru` comparisons are intentionally omitted because Block 2 `fp8_plain_lru` aborted under WDDM throttling.

## 4. Per-Task Detail & Transparent Confound Disclosures

| Block | Task | `fp8_plain_lru` (tok/s / dc / wall / pytest) | `fp8_v3_w512` (tok/s / dc / wall / pytest) | `fp8_v5_gnomon_w768` (tok/s / dc / wall / pytest) |
|---|---|---|---|---|
| B1 | `gf_huffman` | 41.45 / 255.98 / 267.5s / Fail | 39.43 / 226.23 / 300.2s (TO) / Fail | **46.48 / 198.23 / 247.4s** / Fail |
| B1 | `gf_base58check` | 37.77 / 281.81 / 177.8s / Pass | 36.42 / 244.13 / 145.3s / Pass | **43.13 / 196.15 / 136.8s** / Pass |
| B1 | `gf_skiplist` | 39.58 / 272.74 / 158.2s / Pass | **39.89 / 200.85 / 127.1s** / Pass | 38.65 / 204.13 / 625.4s (TO***) / Pass |
| B1 | `mf_ledger_bugfix` | 34.88 / 287.76 / 48.2s / Pass | 35.41 / 237.08 / 49.8s / Pass | **37.55 / 212.86** / 56.1s / Pass |
| B1 | `mf_jobqueue_bugfix` | 36.64 / 291.90 / 72.3s / Pass | 37.62 / 229.87 / 69.9s / Pass | **39.20 / 210.70** / 75.8s / Pass |
| B2 | `gf_lzw` | *(B2 WDDM abort)* | 0.0 / None / 300.1s (TO, 0 calls) / Fail | 0.0 / None / 300.2s (TO, 0 calls) / Fail |
| B2 | `gf_merkle` | *(B2 WDDM abort)* | 43.16 / 234.83 / 300.2s (TO) / Fail | **45.25 / 217.09** / 300.2s (TO) / Fail |
| B2 | `gf_interval_tree` | *(B2 WDDM abort)* | 44.29 / 227.63 / 300.2s (TO) / Fail | 43.19 / **211.22 / 219.1s / Pass** |
| B2 | `mf_ttlkv_bugfix` | *(B2 WDDM abort)* | 39.08 / 249.83 / 47.0s / Pass | **41.37 / 222.96** / 50.2s / Pass |
| B2 | `mf_urlrouter_bugfix` | *(B2 WDDM abort)* | 39.64 / 235.11 / 45.7s / Pass | **41.37 / 210.54** / 46.7s / Pass |

### Explicit Confounds & Disclosures

1. **Planned ABBA vs. Actual Resumed Execution Order:** The script planned reversed ABBA order (`B1: LRU -> v3 -> v5`, `B2: v5 -> v3 -> LRU`). Because `fp8_v3_w512` B1 tripped the initial `3.40s` probe cap (`3.44s` on attempt 2) and ran under `--resume`, and `fp8_plain_lru` B2 aborted under WDDM (`3.97s` and `4.23s > 3.65s`), the actual scored execution order was **B1: `LRU -> v5 -> v3`** and **B2: `v5 -> v3`**. Predictor ordering (`v5` before `v3`) therefore did not reverse across blocks, and descriptive CIs cannot control for drift or resumed-session confounds.
2. **Mid-Run Threshold & Timeout Fix (`***`):** During the initial pass, `fp8_v5_gnomon_w768` B1 `gf_skiplist` hit `TASK_TIMEOUT_S=360`, and Windows `subprocess.run` terminated only the outer `tsx.cmd` wrapper while leaving `node.exe` running to `625.4s` (`max_kv_used_pct=100.0%`). Before resuming B1 `v3_w512` and all of Block 2, we fixed the runner to tree-kill timed-out tasks via `taskkill /F /T`, set `TASK_TIMEOUT_S=300`, and calibrated `WDDM_PROBE_CAP_S=3.65` (separating observed `3.00-3.52s` healthy cold-NVMe probes from `3.97-4.25s` WDDM-throttled boots).
3. **`gf_lzw` Turn-1 Timeout (`0` Recorded Calls):** Both `v5_gnomon` and `v3_w512` timed out at `300s` before completing Turn 1 on `gf_lzw`. Because the client process was terminated mid-stream, no partial turn payload was logged by the proxy, so the exact Turn-1 cause is unrecorded.
4. **Block 2 `fp8_plain_lru` Probe Gate Abort (`**`):** Both boot attempts exceeded the `3.65s` probe threshold (`probe_ttft=3.97s`, `4.23s`), with Native Windows WDDM throttling suspected. Rather than scoring under elevated boot latency, Block 2 `fp8_plain_lru` was aborted and recorded in `incomplete_arms`.
5. **Multi-Turn Trajectory Divergence:** Under GPU+offload scheduling across multi-turn tool chains, small numeric differences can change tool/token trajectories (`gf_base58check`: 11 calls on LRU vs. 6 on `v5_gnomon`; `gf_interval_tree`: 9 calls/Pass on `v5_gnomon` vs. 14 calls/TO on `v3_w512`).
