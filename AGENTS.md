# AGENTS.md: Setup & Benchmark Guide for Coding Agents

If a user asked you to clone, set up, and benchmark **Augur** on their NVIDIA GPU, follow this guide step by step. Do not guess flags or VRAM budgets. Always inspect the OS and hardware first, install cleanly for **Native Windows, WSL2, or Linux**, pick the matching GPU tier below, and run an apples-to-apples comparison (Plain LRU vs. Augur at the exact same VRAM and cache slot budget).

### Quickest Path (Any GPU: 16 GB / 24 GB / 32 GB RTX 5090)

1. **Install** via [`docs/install.md`](docs/install.md) (for **NemoChonk-Nano-95B**, also run `pip install 'mistral_common>=1.13'`).
2. **Probe your hardware** (auto-detects GPU VRAM, RAM, `nvcc >= 13.0`, OS, and prints the exact ready-to-run commands):
   ```bash
   python -m freetoken.cli probe                             # auto-select best offload model for this GPU
   python -m freetoken.cli probe --preset nemochonk-nano-95b # NemoChonk-Nano-95B (16 / 24 / 32 GB RTX 5090)
   ```
3. **Run the emitted `bench_ab.py` command** (Plain LRU vs. Augur A/B), or print the exact server flags + env + OpenAI client config for OpenCode / Gnomon / Pi / Claude Code:
   ```bash
   python tools/predictor_cli.py serve-config --model nemochonk-nano-95b --vram 32
   ```

*Engine auto-configuration handles the common footguns automatically: `--moe-cache-auto` sizes GPU slots safely for 16 to 32+ GB VRAM, fixed `--moe-cache-size < 2 * num_experts` auto-disables prefill overlap cleanly instead of crashing, and NemoChonk's `FREETOKEN_MTP_EXPERTS_CPU` auto-selects CPU MTP on `< 22 GiB` hybrid GPUs (reclaiming 1.64 GiB VRAM) vs. fast resident GPU MTP on `>= 22 GiB` GPUs like RTX 4090 / RTX 5090.*

**What Augur currently is:** Accelerates MoE inference using the **exact expert weights of the checkpoint you load** (`RadixArk/Qwen4-35B-A3B-NVFP4`, `Qwen/Qwen4-35B-A3B-FP8`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, `thinkingmachines/Inkling-2-Mini` SF4+MX8, or `Qwen/Qwen3.6-35B-A3B-FP8`) with **zero additional expert quantization and zero expert dropping** (KV cache and QSA indexer precision are configured separately via `--kv-cache-dtype` and `--qsa-indexer-dtype`). On a 10-prompt diagnostic (`temp=0.0`, `max_tokens=192`), normalized response hashes and completion counts matched for tested same-arm A/A pairs (`10/10`) and matched GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`) cross-predictor pairs (`10/10`), and repeated full 278-req hybrid arms matched `278/278` same-arm output hashes across runs; under `--moe-strategy hybrid`, cross-policy greedy outputs can diverge (`2/10` FP8 `v3` vs. `v4`, `3/10` NVFP4 `v1` vs. `v4`; exact hybrid cross-policy parity remains open).

---

## 1. Check & Auto-Probe the Machine First

Once installed (Section 2), the fastest hardware-agnostic way for any agent to inspect the machine and compute safe VRAM, RAM, PLE, and context flags is the built-in zero-VRAM probe:

```bash
python -m freetoken.cli probe          # human-readable summary + recommended command
python -m freetoken.cli probe --json   # machine-readable JSON for coding agents
python -m freetoken.cli probe --preset qwen4-fp8 --json
python -m freetoken.cli probe --preset qwen4-mtp --profile gnomon --json  # opt-in NVFP4 Gnomon specialist predictor
python -m freetoken.cli probe --preset qwen4-fp8 --profile gnomon --json  # opt-in FP8 Gnomon specialist predictor
python -m freetoken.cli probe --preset nemochonk-nano-95b --json         # 95B MXFP4 + bundled depth=3 MTP (16 GB+ VRAM, 64 GB+ RAM)
```

Before installing (or if `freetoken` is not installed yet), run these read-only checks:

**Linux / WSL2:**
```bash
uname -a
nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader
free -g
df -h .
nvcc --version || true
```

**Windows (PowerShell):**
```powershell
nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader
Get-CimInstance Win32_ComputerSystem | Select-Object @{n='RAM_GB';e={[math]::Round($_.TotalPhysicalMemory/1GB)}}
Get-PSDrive -PSProvider FileSystem | Select-Object Name,@{n='Free_GB';e={[math]::Round($_.Free/1GB,1)}}
nvcc --version
```

Record:
- **Platform:** Native Windows (zero WSL2, recommended on Windows), WSL2, or Linux
- **GPU model, total VRAM, and compute capability** (8 GB, 12 GB, 16 GB, 24 GB, 32 GB+)
- **CUDA toolkit:** `nvcc >= 13.0` is required for JIT CUDA kernels (Augur checks this at startup and fails fast with a clear message if missing or `< 13.0`)
- **Free VRAM right now:** On Windows / WSL2, desktop apps can hold 1 to 3 GB. Augur automatically detects Windows/WSL2 WDDM and caps `--moe-cache-auto` at `0.86` (`0.84` on `<= 12 GB` GPUs) to prevent slow shared-RAM paging.
- **Host RAM:** Need at least 32 GB RAM for Inkling 2 Mini or Qwen4-35B-A3B-NVFP4 with `--ple-backend disk` (`~21.7 GiB` RAM, supported natively on Windows, WSL2, and Linux); 48 to 64 GB RAM for Qwen4-35B-A3B-NVFP4 (`--ple-backend pinned`), Qwen4-35B-A3B-FP8 (`--ple-backend disk`, `~31.9 GiB` RAM), or Qwen3.6-35B-A3B-FP8.
- **Disk space:** ~25 GB free for Inkling 2 Mini, ~40 GB for Qwen3.6-35B-A3B-FP8, ~45 GB for Qwen4-35B-A3B-NVFP4 + DFlash2. Put `HF_HUB_CACHE` on a spacious drive rather than a tight `C:` drive.

Set `FREETOKEN_PIN_BUDGET_GB` and `--ple-backend` safely based on available host RAM (`scripts/bench_ab.py` auto-selects `pinned` vs `disk` when `--ple-backend` is omitted):
- **32 GB RAM:** `--ple-backend disk` + `FREETOKEN_PIN_BUDGET_GB=24` + `FREETOKEN_PLE_CACHE_MB=2048` (`~1.1 GiB` Hot-PLE RAM cache, `+10.8%` on NVFP4 disk-PLE; auto-enabled by `scripts/bench_ab.py`) for `Qwen4-35B-A3B-NVFP4` (`~22.8 GiB` total RAM); `FREETOKEN_PIN_BUDGET_GB=18` for Inkling 2 Mini.
- **48 to 64 GB RAM:**
  - `Qwen4-35B-A3B-NVFP4`: `--ple-backend pinned` + `FREETOKEN_PIN_BUDGET_GB=44` when `>= 44 GB` physical RAM is free (`~37 to 40 GiB` combined PLE + embeddings + NVFP4 experts), otherwise `--ple-backend disk` + `FREETOKEN_PIN_BUDGET_GB=24` + `FREETOKEN_PLE_CACHE_MB=2048`.
  - `Qwen4-35B-A3B-FP8`: `--ple-backend disk` + `FREETOKEN_PIN_BUDGET_GB=35` (`38` on Linux/WSL2; `~31.9 GiB` RAM; keep `FREETOKEN_PLE_CACHE_MB=0` on FP8).
- **96 to 128 GB+ RAM:** `--ple-backend pinned` for **both** `Qwen4-35B-A3B-NVFP4` (`44` GB budget) and `Qwen4-35B-A3B-FP8` (`58` GB budget: `~19.1 GiB` PLE + `~34 GiB` FP8 experts + `~1 GiB` embeddings).
- **Engine Auto-Config Defaults (`--ple-backend auto` + `--moe-cache-auto`):** `--ple-backend auto` (now default for Qwen4) inspects live host RAM and platform pin limits at startup to pick `pinned` (full RAM) vs. `disk` (direct NVMe streaming, auto-enabling `FREETOKEN_PLE_CACHE_MB=2048` on NVFP4 disk when `>= 30 GiB` total and `>= 26 GiB` available RAM). Use `python -m freetoken.cli probe --json` to get an estimated hardware-adaptive starting `FREETOKEN_PIN_BUDGET_GB` and command for the host rather than hardcoding another machine's values.
- **Opt-in Host-Core Headroom (`FREETOKEN_CPU_MOE_RESERVE_HOST_CORES=1`):** In `cpu_executor.py`, auto thread sizing (`--moe-cpu-threads 0`) normally assigns `N_phys - 1` workers plus `1` pinned coordinator (`N_phys / N_phys` physical cores). Setting `FREETOKEN_CPU_MOE_RESERVE_HOST_CORES=1` leaves 1 physical core unused by the CPU MoE pool while keeping the coordinator pinned (exact-output; `278/278` response hashes and completion counts matched on both FP8 and NVFP4). On a 6-core Native Windows RTX 4080 host in reversed 2-block 278-req ABBA: on `Qwen4-FP8` (`2,150` slots, `--ple-backend auto` -> `disk`), it delivered `+4.27%` aggregate decode (`[+3.96, +4.59]` conditional on boots), `+3.18%` median, and `+5.58%` E2E (`260/278` wins, both blocks and `11/11` buckets positive; partial UID `2..139` telemetry matched `57.010` B1 / `56.670` B2 `dc/step`); on `Qwen4-NVFP4` (`3,800` slots, `--ple-backend pinned`), it was inconsistent across blocks (`-1.32%` B1, `+4.06%` B2 with an early incumbent slowdown of unknown cause, `-0.18%` pooled E2E, `136/278` wins; full UID `2..140` matched `36.656` B1 / `36.934` B2 `dc/step`). Keep it opt-in and worth testing on similar FP8 disk-PLE hosts.
- **Opt-in Adaptive PCIe/CPU Split (`FREETOKEN_SPEC_AUTO_SPLIT=1` + `FREETOKEN_SPEC_MAX_FETCH=16`):** Startup-calibrated deadline-aware CPU/PCIe split (off by default) that measures each host's actual PCIe H2D and CPU GEMV curves at boot instead of assuming fixed `fetch_frac=0.30, max_fetch=4`. On RTX 4080 16 GB 278-req ABBA (`F=16` vs. fixed cap `4`), measured `+3.68%` (`[+2.80, +4.52]`) vs. experimental `v5_gnomon` on `Qwen4-FP8` and `+1.23%` (`[+0.59, +1.86]`) vs. experimental `v4_w768` on `Qwen4-NVFP4`; on then-default `v1_scratch` `Qwen4-NVFP4` (`3,800` slots), measured `+2.38%` (`[+1.15, +3.64]` conditional on boots, `+0.09%` B1 / `+4.63%` B2 with an early incumbent slowdown of unknown cause, `28/278` response hashes due to hybrid split differences).
- **Opt-in Zero-VRAM Suffix Automaton Hybrid MTP Drafter (`FREETOKEN_SPEC_SUFFIX_DRAFT=1`, default `0`):** Request-local host-RAM Suffix Automaton (`python/freetoken/spec/suffix_draft.py`, default `FREETOKEN_SPEC_SUFFIX_MIN_MATCH=10`, greedy BS1 only; auto-disabled if `conf_stop`, `accept_head`, or `record_dir` is set) with host-only index storage (`0 MiB` persistent VRAM; `~1.9 us` median host extend+query on 16k prompts, excluding hit-path device draft transfer and deterministic predictor state writes) that bypasses neural MTP chain forwards on strong verbatim prompt/output matches. Under deterministic GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`, tested at `min_match=5`), verified `10/10` exact 64-char SHA-256 greedy parity on both `Qwen4-FP8` (`377/698` hits) and `Qwen4-NVFP4` (`308/583` hits). On RTX 4080 16 GB reversed 2-block ABBA (`--moe-strategy hybrid`, exploratory `min_match=10` tuning on a reused 32-prompt suite = 20 `edit_reuse` + 12 `non_copy`, prompt-clustered conditional 95% CIs omitting boot/selection uncertainty, `64/64` exact completion counts; hybrid hashes matched `34/64` FP8 and `36/64` NVFP4 with `0/24` on `non_copy` for each; all scored boots passed after retries including 4 FP8 first-attempt probe retries): on `Qwen4-NVFP4` (`k=4`, `3,800` slots, `v1_scratch`), delivered `+8.75%` (`[+6.56%, +10.86%]`, `38/40` wins, `113.05 -> 125.28` med tok/s) on `edit_reuse`, `-2.40%` (`[-5.24%, +0.40%]`, `1.62%` hit rate) on `non_copy`, and `+4.21%` (`[+1.58%, +6.87%]`, `46/64` wins) pooled; on `Qwen4-FP8` (`k=3`, `2,150` slots, `v3_w512`), delivered `+2.69%` (`[+1.38%, +4.14%]`, `30/40` wins) on `edit_reuse`, `+0.55%` (`[-1.48%, +2.67%]`, `1.90%` hit rate) on `non_copy`, and `+1.93%` (`[+0.76%, +3.19%]`, `44/64` wins) pooled. Keep opt-in for code-editing / file-rewrite workloads.
- **Opt-in Tiered NVMe Radix KV+GDN Cache (`FREETOKEN_KV_NVME_DIR=<fast_nvme_dir>`):** Single-rank (`TP=1`) private per-process Tier-2 disk spillover and on-demand restore for `hybrid_radix` caches (off by default; zero overhead or disk writes when unset; snapshot files are PID-prefixed and not shared across processes; abnormal termination such as `SIGKILL` or crash may leave `.nvkv` files on disk until cleaned up; optional `FREETOKEN_KV_NVME_MAX_GB`, default `16`, and `FREETOKEN_KV_NVME_MIN_TOKENS`, default `1024`). Uses a reusable 4096-aligned CUDA-pinned staging slab (`host_register`), Win32 unbuffered NVMe I/O (buffered fallback elsewhere), exact `schema_hash` + `torch.equal` key matching, and `CRC32` payload verification before writing GPU pools. On Native Windows RTX 4080 (`Qwen4-35B-A3B-NVFP4`, `24k` VRAM budget = `384` pages, two alternating `20,507`-token sessions on a Gen4 NVMe drive), a `20,480`-token snapshot (`192.2 MiB`: `QSAKVCache + LinearStatePool + MTP KV`) recorded `18.6 ms` steady-state D2H (`25.7 ms` initial) + `39.7 to 40.7 ms` unbuffered write (`97.1 ms` full steady-state spill including CRC32 in the server log), and `102.5 to 112.1 ms` total restore (`43.6 to 55.1 ms` unbuffered read + `38.7 to 39.9 ms` CRC32 verify + `17.1 to 20.9 ms` pinned H2D), vs. an estimated `~4,235 ms` cold-minus-warm wall delta (which includes Session A's spill and differing cold-vs-warm outputs). Across 3 ping-pong rounds (`max_tokens=64`, greedy), all 3 NVMe-restored response SHA-256 hashes matched their warm in-VRAM references (while differing from chunked cold prefill outputs), with non-monotonic physical page relocation on all 3 rounds and GDN slot relocation (`6 -> 5`) on round 1 (`0` errors, `0` residual `.nvkv` files after `flush()`). Keep `FREETOKEN_KV_NVME_DIR` on a fast local NVMe volume with `>= 4 GB` free space.
- **Promoted Hybrid-Aligned `v9_C` Default for Stock `qwen4-mtp` NVFP4 (`predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt`, SHA-256 `4d53c821...`; `thinkingcap-nvfp4` stays on `v1_scratch`, FP8 stays on `v3_w512`):** Fine-tuned from `v3_w512` with the `v8_C` objective plus pairwise frontier loss (`gamma=0.85`). On a compliant quiet-host concurrent `Full-302` ABBA (`promo_nvfp4_v9c_f302`, `4/4` attempt-1 boots, pre-boot VRAM `901 MiB` and GPU util `3 to 8%`, `151/151` valid and `dc_uids_ok=True` on all 4 boots), improved primary `Coding-102` `103.10 -> 107.22 tok/s` (`+4.00%`, conditional CI `[+1.62%, +6.46%]`, B1 `+4.84%` / B2 `+3.21%`, med `+2.21%`, E2E `+3.34%`, `65/102` wins) and concurrent `General-200` `94.11 -> 97.11 tok/s` (`+3.19%`, `[+2.12%, +4.39%]`, `135/200` wins; pooled 302 context `+3.37%`, `dc/step` `37.15 -> 34.76`), replicating two prior quiet legacy 278-req wins (`+3.68%` and `+2.98%`). Passed `10/10` exact GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`) parity (`10/10` matched completion counts, `1,601` per arm) and `278/278` same-sequence hybrid repeatability across the two legacy runs (across `Full-302` vs. legacy, `81/278` shared hashes matched after inserted Gnomon turns); within `Full-302` hybrid mode, `v1_scratch` vs. `v9_C` matched `39/302` hashes and `237/302` equal counts (`coding` `35/102` and `72/102`; `general_200` `4/200` and `165/200`). An earlier higher-VRAM daytime 278-req run measured `81.09 -> 73.58 tok/s` (`-9.26%`, `[-11.22%, -7.25%]`; WDDM paging remains a hypothesis). Promoted under an explicit scoped parity exception (no claim of exact hybrid parity or quality equivalence); `v1_scratch` remains preserved on Hugging Face (`--predictor` override).
- **Opt-in `--profile gnomon` Specialist Predictor for Stock `qwen4-mtp` NVFP4 (`predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt`, SHA-256 `cfe6e088...`; `--profile default` stays untouched on `nvfp4_v9_C`):** Fine-tuned from `nvfp4_v9_C` on `1,818` collected live `gnomon/0.6.19+aae1d44` native `R=5` traces before filtering (`73` repo/task groups across splits, `59` training groups; `656` Batch 2 traces aligned by order/count across 6 `effort x profile` cells, `1,162` Batch 1 traces without per-turn wire hashes) plus native `R=5` anchor shards (`50/30/20` mix) with multi-turn session EMA carry-over and long-memory `ema_decay=0.97` (read natively by `spec_routes.py` with zero engine overhead; offline `v14` selection used the validation split, while earlier `v13` results on the same offline test split informed `v14` design). On a quiet RTX 4080 (`3,800` slots, `pinned` PLE, `13,769 MiB` loaded VRAM, `15,249 MiB` scored peak, `dc_uids_ok=True`, tested on `921fd06` with explicit predictor paths) across `24` strictly held-out `gnomon/0.6.19` sessions (`48` authentic multi-turn requests, `max_tokens=1024`), replicated across two independent reversed 2-block ABBA runs reusing the same 24 sessions and block order vs. `nvfp4_v9_C`: Run 1 `+2.09%` (`110.65 -> 112.96 tok/s`, session-clustered 95% CI `[+0.37%, +3.90%]`, B1 `+3.24%` / B2 `+1.07%`, med `+2.48%`, E2E `+0.77%`, 1 attempt-2 WDDM retry on B1 incumbent `2.6114s`, `dc/step` `46.392 -> 43.839` `-5.50%`, matched `AL` `3.6743 -> 3.6751`); Run 2 `+2.39%` (`109.97 -> 112.60 tok/s`, CI `[+0.79%, +4.11%]`, B1 `+3.01%` / B2 `+1.87%`, med `106.23 -> 109.69` `+3.26%`, B1 E2E `-0.62%`, `4/4` attempt-1 boots, `dc/step` `46.392 -> 43.839`). The 12 brand-new sessions (`ev13..ev24`) alone gained `+3.34%` (R1) and `+3.63%` (R2). Both runs matched `48/48` same-arm hybrid hashes across runs, while cross-policy hybrid outputs matched `8/48` hashes and `21/48` equal counts (`22,332 -> 21,911` tokens, so total wall-time reduction `367.66s -> 357.98s` partly reflects shorter completions and carries no claim of hybrid quality equivalence). Under deterministic GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`, recovered across exact 0-based server UIDs `1..10` and `12..35`), passed `10/10` exact 64-char SHA-256 parity on `parity10` (`466` steps, `dc/step` `97.026 -> 95.745` `-1.32%`, `-1.81%` single-order observation) and `24/24` exact 64-char SHA-256 parity across all `24` held-out Gnomon sessions (`1,980` identical verify steps, `dc/step` `115.226 -> 103.933` `-9.80%`, `22,360` fewer demand copies, `89.68 -> 91.63 tok/s` `+2.18%` single-order observation). Enable via `--profile gnomon` or `FREETOKEN_PROFILE=gnomon` (models without a profile override fall back cleanly to their default predictor).
- **Opt-in `--profile gnomon` Specialist Predictor for `qwen4-fp8` (`predictor_mtp1207_fp8_k3_fp8_gnomon_v15_C_h8_d97_w512.pt`, SHA-256 `46c996a7...a48625`; `--profile default` stays untouched on `v3_w512`):** Fine-tuned from `v3_w512` on live `gnomon/0.6.19+aae1d44` native `R=4` traces (`307` collected wire-marked traces / `53,071` steps from `47` attempted sessions including `30` timeouts, `13` non-zero sessions, and `23` retained overflow traces; `287` eligible after the `>8`-step filter across `40` Gnomon repos disjoint by name from `qwen4_gnomon_v0619_48.json`: `32` train, `4` validation, `4` test; order/count-aligned across 6 `effort x profile` cells; skip-eval task-text pre-audit at `>15%` 8-gram threshold) plus `12` native `R=4` FP8 anchor shards (`50/30/20` mix, multi-turn session EMA carry-over, `ema_decay=0.97`, native `pos_denom=4` vs. `5` for `v3_w512`; selected strictly on repo-disjoint validation under `2,150`-slot FP8 replay with hard anchor gates, cutting unseen test `proxy_ms` `-10.26%` Gnomon, `-7.21%` FP8 coding, and `-3.49%` FP8 general). On a quiet RTX 4080 (`2,150` slots, `--ple-backend auto -> disk`, `13,828 MiB` loaded VRAM, `15,268 MiB` scored peak, `dc_uids_ok=True`, tested on `2fd3839` with explicit predictor paths) across the frozen `24` held-out `gnomon/0.6.19` sessions (`48` reqs, `max_tokens=1024`), replicated across both opposite block orders vs. `v3_w512`: R2 (`AB/BA`, `seed=20261299`, `probe_cap=4.00s`, 3 attempt-2 WDDM retries `4.052->3.113s`, `4.256->3.156s`, `4.124->3.047s`, all 4 scored probes `<=3.173s`) gained `+2.93%` (`64.37 -> 66.25 tok/s`, conditional session-clustered 95% CI `[+2.20%, +3.64%]`, B1 `+3.84%` / B2 `+2.10%`, med `62.33 -> 63.87` `+2.47%`, E2E `36.48 -> 37.42` `+2.57%`, `36/48` wins, `dc/step` `70.240 -> 65.412` `-6.87%`, `ms/step` `-3.75%`, `AL` `3.2439 -> 3.2164`); R4 (`BA/AB`, `seed=20261223`, tightened published FP8 `probe_cap=3.55s`, 3 attempt-2 retries `4.262->3.317s`, `4.314->3.051s`, `4.352->3.052s`, all 4 scored probes `<=3.354s`) gained `+2.81%` (`64.46 -> 66.27 tok/s`, conditional CI `[+1.77%, +3.92%]`, B1 `+3.67%` / B2 `+2.03%`, med `62.14 -> 63.41` `+2.04%`, E2E `36.78 -> 37.43` `+1.76%`, `37/48` wins, `dc/step` `70.240 -> 65.412` `-6.87%`, `ms/step` `-3.64%`, `AL` `3.2439 -> 3.2164`). Two incomplete runs are kept separate: R1 (`4.00s` cap: B2 incumbent failed probe at `4.010s/4.144s`; B1 `+0.39% [-0.60%, +1.42%]` with `dc/step -7.10%` on `20/24` reqs and monotonic probe drift `3.255 -> 4.010s`) and R3 (`3.55s` cap: `0/48` paired due to probe failures coinciding with reported Chrome Remote Desktop contention at `+43 MiB` VRAM / `18%` GPU util). Same-arm hybrid hashes and token counts matched `48/48` between R2 and R4 on both arms (and all available R1 rows); cross-policy hybrid outputs matched `6/48` hashes and `22/48` equal counts (`22,802 -> 23,059` tokens in less wall time `625.05s -> 616.27s` R2 and `619.93s -> 616.08s` R4; `22/48` equal-token subset gained `+2.66%` R2 / `+2.22%` R4; no claim of exact hybrid parity or quality equivalence). Under deterministic GPU-only `--moe-strategy offload` (`FREETOKEN_OVERLAP_RESIDENT=0`, verified across exact 0-based server UIDs `1..10` and `12..35`), passed `10/10` exact 64-char SHA-256 & token-count parity on `parity10` (`1,600` toks, `535` steps, `dc/step` `176.135 -> 170.828` `-3.01%`, `-8.72%` single-order observation) and `24/24` exact 64-char SHA-256 & token-count parity on `gnomon_offload` (`7,830` toks, `2,504` identical steps, `dc/step` `215.968 -> 198.722` `-7.99%`, `43,182` fewer demand copies, `-5.72%` single-order observation; offload parity applies only to offload). Enable via `--profile gnomon` or `FREETOKEN_PROFILE=gnomon`.
- **NemoChonk-Nano-95B-A7B-Preview (`nemochonk-nano-95b`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, `58.9 GiB` MXFP4 + bundled depth=3 MTP, requires `mistral_common>=1.13`, `16 GB+` `sm_89+` VRAM, `64 GB+` RAM):**
  - **Promoted Post-PR-#37 Lean-Head `w=256` Default Predictor (`predictor_nemochonk_mxfp4_v3_premix_default_w256_d96.pt`, `459 MB` file vs. `386 MB` `v2`, SHA-256 `e30d3731...`; prior `default_v2_d96` preserved on HF):** Trained on post-PR-#37 (`8db07c1` pre-mixer `shortcut_moe` fix) native `R=4` traces (`329` collected, `2` 6-step exclusions -> `327` eligible / `75,568` steps: `252` train / `58,352` steps [`56,336` `H=8` starts], `36` val, `39` test; `30/3/5` Gnomon repo groups across `38` `gnomon/0.6.23` repos plus `opencode_real`, `pi_real`, `long_code`, and `general_single`). Verified `0` repo/session/ID overlap across all 16 manifests against `eval24`, `guardrail40`, and `eval48`, and `0` user-text hits against Suite v2 `eval_hashes`, `eval_8grams`, banned tokens, and 80-char ends (shared harness scaffolding can overlap on flattened wire text). Selected on validation among default candidates by summed relative Track-1 proxy-ms improvements (`1,216`, `3,264`, and `4,800` slots using the same RTX 4080 cost model as offline simulation, not measured 5090 gains; all candidates were test-scored though test did not drive selection; `w=256, ema_decay=0.96` led all 3 tiers and all 4 slices on both splits, so `--profile gnomon` continues to fall back cleanly to the unified default). Live RTX 4080 16 GB confirmations on `8db07c1` (`1,216` slots, `0.86`, `max_fetch=2`, `1536` prefill, Track 1 ON, `LOG_STATS=1`, `dc_uids_ok=True`, explicit predictor files; `8` prompt IDs overlap between `eval24` and `guardrail40`): single-order GPU-only `--moe-strategy offload` (`512` slots, `OVERLAP_RESIDENT=0`, `MTP_EXPERTS_CPU=0`, `PROMPTS_10`, `128` tok) passed **`10/10` normalized text/tools SHA-256 hashes and counts** (not a raw token-ID check) vs. both Plain LRU and `v2_d96` (`AL=2.481`, `14,202 MiB` 1 Hz peak) at **`15.846 tok/s`** (**`+50.43%`** vs. LRU `10.534`, **`+5.70%`** vs. `v2_d96` `14.991`; `dc/step` `758.98 -> 530.58 -> 521.51`); reversed `ABC/CBA` on held-out `eval24` (`12` clusters, `144/144` reqs, `256` tok, `24/24` exact B1/B2 repeat on all 3 arms, `<=15,451 MiB` peak; `v2`/`v3` uninterrupted, 6th arm `B2:plain_lru` resumed cleanly before scoring) gained **`+4.88%`** `[+3.30%, +6.59%]` decode vs. `v2_d96` (`24.846 -> 26.057 tok/s`, B1 `+4.59%`, B2 `+5.17%`; **`+2.46%` verify steps/s** x **`+2.35%` tokens/logged step** `2.194 -> 2.245`; `dc/step` `53.64 -> 51.98`, E2E `-2.38%` `[-4.16%, -1.05%]` with shorter `4,872 -> 4,733` tokens/block, TTFT `+0.21%`) and **`+8.41%`** `[+4.39%, +11.73%]` for the Track 1 + `v3` bundle vs. Plain LRU (vs. `+3.37%` for pre-fix `v2_d96`; cross-arm hybrid `v3` vs. `v2`: `10/48` hashes, `34/48` counts, `44/48` finishes, `42/48` tools); reversed `AB/BA` on held-out `guardrail40` (`40` clusters, `160/160` reqs, `256` tok, `40/40` exact B1/B2 repeat on both arms, `15,453 MiB` peak) gained **`+3.65%`** `[+1.93%, +5.31%]` decode vs. `v2_d96` (`26.190 -> 27.145 tok/s`, B1 `+3.25%`, B2 `+4.05%`; **`+2.18%` verify steps/s** x **`+1.43%` tokens/logged step** `2.336 -> 2.369`; `dc/step` `54.29 -> 52.98`, E2E `-1.01%` `[-2.35%, +0.36%]` inconclusive, TTFT `+1.77%` `[+1.26%, +2.09%]` B1 `+3.49%` / B2 `+0.10%` cause unknown), lifting Coding-20 **`+3.54%`** `[+0.47%, +6.07%]` and General-20 **`+3.72%`** `[+1.57%, +6.07%]` (cross-arm hybrid `16/80` hashes, `68/80` counts, `80/80` finishes, `76/80` tools; no exact hybrid parity claim).
  - **Unified hardware-adaptive launch resolver (`python/freetoken/moe/nemochonk_config.py`, shared by `ft probe`, `scripts/bench_ab.py`, and `tools/predictor_cli.py serve-config`; precedence: explicit CLI > validated env > preset):**
    - *Native Windows (`64 GB` RAM, `>= 51.1 GiB` available):* `--embed-weights host`, `FREETOKEN_PIN_BUDGET_GB=47` (`44.63 GiB` MXFP4 banks + `~1.50 GiB` pinned host tables/staging), and `FREETOKEN_BANK_CUDA_ALLOC=1` (explicit `=0` opt-out preserved).
    - *Plain Linux (`64 GB+` RAM):* `--embed-weights host`, omits `FREETOKEN_PIN_BUDGET_GB` (uncapped unless explicitly passed), and leaves `FREETOKEN_BANK_CUDA_ALLOC` opt-in.
    - *WSL2 (`32 GB+` GPU such as RTX 5090, `>= 54 GiB` reported `MemTotal`, e.g. `.wslconfig` `memory=56GB` which exposes `~54.9 GiB`; `>= 49.9 GiB` available):* selects Elja's tested `--embed-weights gpu` + `FREETOKEN_PIN_BUDGET_GB=45` recipe so total pinned host bytes (`~44.88 GiB`) stay under WDDM's `~44.56-45 GiB` ceiling, unlocking `28/28` pinned MoE layers, `prefill_overlap=True`, and Track 1 hooks (`--moe-cache-auto` re-resolved for GPU embeddings; note that setting a pin budget does not guarantee OS pinning under host memory pressure). Never inferred at `16` or `22-24 GiB`.
    - *WSL2 `16/24 GB` on `64 GB` RAM or any host below required full-pin budget:* suppresses unsupported Track 1 commands (`_refuse_hooks_bypass` raises when layers lock) and emits an explicit Plain LRU fallback command with hooks off and `--moe-cpu-layers auto`.
    - *Validated env passthrough:* `FREETOKEN_CRELU2_GROUPED_PREFILL`, `FREETOKEN_ML5_PREFILL_TILE`, `FREETOKEN_MTP_ROW_SELECT`, `FREETOKEN_ML5_PREMIXER_OVERLAP`, `FREETOKEN_CPU_MOE_SPARSE_WDOWN`, `--embed-weights`, and `--speculative-token-map` (`FREETOKEN_SPEC_TOKEN_MAP`) apply equally to both arms in `bench_ab.py`; `FREETOKEN_OVERLAP_RESIDENT` (defaults to `0` when `PREMIXER_OVERLAP=1`, auto-restoring `1` when `PREMIXER_OVERLAP=0`), `FREETOKEN_SPEC_AUTO_SPLIT`, `FREETOKEN_SPEC_FETCH_SCRATCH`, `FREETOKEN_SPEC_SCRATCH_MIN_ROWS`, and `FREETOKEN_SPEC_SCAN_ALL_MISSES` (opt-in PCIe Gen5 full-miss candidate scan, default `0`) apply to Arm B only (zeroed on Arm A by `OFF_TRACK1_ENV`); `FREETOKEN_SPEC_MAX_FETCH` and `FREETOKEN_SPEC_FETCH_FRAC` stay `"0"` for fixed CLI `--moe-hybrid-max-fetch`. `FREETOKEN_SPEC_LOG_STATS=1` also emits per-request `hybrid_stats` (`perm_admits`, `scratch_admits`, `rejected_1row_misses`, `rejected_mrow_misses`, `cpu_overflow_misses`, `unused_fetch_slots`) for diagnosing admission/fetch bottlenecks.
  - **Promoted 16 GB Native Windows Hybrid Preset (`PREMIXER_OVERLAP=1`, `SPARSE_WDOWN=1`, `OVERLAP_RESIDENT=0`, `ROW_SELECT=1`, `--speculative-token-map auto` -> `nemochonk_draft_vocab_24k_pblend70_v3.bin` [`96 KiB` / `98,304`-byte int32 file on disk -> `144 MiB` BF16 draft LM-head copy in VRAM, SHA-256 `b8d95822...` verified on HF Hub download], `v3_premix_default_w256_d96`, `1,152` slots, `FREETOKEN_MTP_EXPERTS_CPU=1`, `1536` chunks, `max_fetch=2`):**
    - *Platform & bare-serve scope:* Promoted on the directly tested **16 GB Native Windows** hybrid CPU-MTP preset (`probe`, `bench_ab.py`, `serve-config`), and **32 GB+ PCIe Gen5 / `sm_120`** presets (`--pcie-gen 5` or detected Gen5/`sm_120`) promote Elja's tested RTX 5090 WSL2 recipe (`max_fetch=10`, `FETCH_SCRATCH=10`, `SCRATCH_MIN_ROWS=1`, `SCAN_ALL_MISSES=1`, `PREMIXER_OVERLAP=1`, `ROW_SELECT=1`, `GROUPED_PREFILL=1`, `OVERLAP_RESIDENT=0`, `--speculative-token-map auto`, keeping `SPARSE_WDOWN=0` on 32 GB pending 64 B kernel trial on Zen 5; pass `--pcie-gen 4` to opt out). **24 GB**, **32 GB Gen4**, **16 GB Linux**, and **bare `ft serve`** keep the turbo bundle and `--speculative-token-map` opt-in (bare `ft serve` with custom maps requires explicit `--moe-cache-size` headroom or `--moe-cache-auto`; Plain-LRU fallback intentionally uses full 262K vocab + `1,216` slots on 16 GB unless explicit `--slots` was passed). Target verification stays on the full unmodified 262K LM head and unmodified checkpoint MXFP4 weights, while `SPARSE_WDOWN=1`, `ROW_SELECT=1`, and the `24K v3` draft vocab map alter greedy trajectories relative to the prior row-major 262K preset (no exact hybrid cross-policy parity or lossless-map claim). To reproduce the prior 16 GB Native Windows preset, pass `--speculative-token-map none` (auto-restores `1,216` slots) and set `FREETOKEN_ML5_PREMIXER_OVERLAP=0 FREETOKEN_CPU_MOE_SPARSE_WDOWN=0 FREETOKEN_MTP_ROW_SELECT=0 FREETOKEN_OVERLAP_RESIDENT=1`.
    - *Async prefill overlap fix (`fused_crelu2.py`, `mxfp4.py`):* Whole-layer prefill (`view.slots is None`, `view.n == layer.num_experts`, direct `torch.topk` router indices, after validating `0 < view.n <= min(bank_caps)` and equal capacities in Python) now skips per-layer host `.item()` bounds syncs (keeping fail-closed validation for direct external callers and adding a per-CTA `off_expert >= num_experts` kernel guard), restoring async double-buffered prefill overlap for both `SPARSE_WDOWN=1` (`GP=0`) and `FREETOKEN_CRELU2_GROUPED_PREFILL=1` (`GP=1`). On a 3-prompt RTX 4080 Gnomon smoke (`11,278`-tok `nc_gnm22_05`), steady-state `1,536`-tok prefill jumped `228 -> 294 tok/s` (`+29%` vs. pre-fix, `+9.7%` vs. `origin/main` `268 tok/s`; `11,278`-tok `prompt_ms` `52.57s -> 41.23s` vs. `46.30s` on `origin/main`, `14,915 MiB` 1 Hz peak VRAM).
    - *Full `guardrail40` reversed `AB/BA` vs. prior shipped 16 GB preset (`160/160` reqs, `20` Coding + `20` General, `max_tokens=256`, Flagship AVX-512 Hybrid on RTX 4080 16 GB, pre-async-prefill-fix tree at `61896fe`; combined settings speedup):* Decode **`+36.38%`** `[+33.76%, +39.19%]` (`26.870 -> 36.645 tok/s`, B1 `+36.05%`, B2 `+36.72%`; Coding-20 **`+37.70%`** `26.851 -> 36.973`, General-20 **`+35.33%`** `26.884 -> 36.381` on equal `5,026 -> 5,026` tokens; `AL 2.369 -> 2.317`, `dc/step 52.98 -> 53.13`), E2E **`-7.83%`** `[-13.63%, -2.66%]` (`646.1s -> 595.5s`; General-20 `-18.79%`, Coding-20 `-0.33%`), TTFT `+10.16%` `[+4.79%, +13.41%]` (no full post-fix `guardrail40` TTFT confirmation yet; pre-fix `+10.16%` came from the now-fixed per-layer `.item()` sync on long `T > 128` chunks while short prompts improved `-4.5%` to `-10.5%`), 1 Hz peak VRAM **`15,445 MiB`** (`-42` to `-106 MiB` vs. `15,487-15,551 MiB`), `dc_uids_ok=True`, **`40/40`** exact B1/B2 same-arm repeatability on both arms (`8,976 -> 9,135` tokens/block; cross-arm `2/40` hashes, `29/40` counts, `37/40` finishes, `36/40` tools per block).
    - *Final-tree `fresh12` reversed `AB/BA` vs. prior shipped 16 GB preset (WITH the async prefill `.item()` sync fix; `48/48` reqs, `12/12` IDs are a subset of `guardrail40`, `max_tokens=256`, Flagship AVX-512 Hybrid on RTX 4080 16 GB; combined settings speedup):* Decode **`+35.62%`** `[+32.08%, +39.68%]` (`25.802 -> 34.995 tok/s`, B1 `+34.87%`, B2 `+36.39%`; verify rate `11.57 -> 15.70 steps/s`, `AL 2.224 -> 2.220`, `dc/step 52.58 -> 53.09`), TTFT **`-5.68%`** `[-6.31%, -5.10%]` (`12.14s -> 11.45s`), E2E **`-12.20%`** `[-16.22%, -9.30%]` (`230.7s -> 202.5s` despite more generated tokens `2,271 -> 2,367`/block), 1 Hz peak VRAM **`14,923 MiB`** (`-104 MiB` vs. `15,027 MiB`), `dc_uids_ok=True`, **`12/12`** exact B1/B2 same-arm repeatability on both arms (cross-arm `1/12` hashes, `6/12` counts, `11/12` finishes, `8/12` tools, `9 -> 14` tool calls per block).
    - *Shipped `scripts/bench_ab.py --preset nemochonk-nano-95b --num-prompts 4` smoke (`0.86`, `1,152` slots, Option A defaults on both arms with explicit local `--speculative-token-map` path prior to HF upload, Native Windows RTX 4080):* Plain LRU `28.49 med / 29.01 tot tok/s` (`63.1s` wall, `14,743 MiB` loaded) vs. **Augur Track 1 `35.62 med / 36.53 tot tok/s`** (`52.4s` wall, `14,763 MiB` loaded, **`+25.94%`** `[+21.93, +29.99]`, `4/4` wins, `4/4` exact token counts, `0/4` hybrid hashes).
  - **Prior shipped 16 GB reference (`1,216` slots, `0.86`, `max_fetch=2`, `1536` chunks, `TILE=0`, `ROW_SELECT=0`, `GROUPED=0`, `PREMIXER_OVERLAP=0`, `SPARSE_WDOWN=0`, `OVERLAP_RESIDENT=1`, `FREETOKEN_MTP_EXPERTS_CPU=1`):** Includes always-on bit-exact prefill VRAM trimming (`_crelu2` `512`-tok epilogue tiling + in-place `WideConnection.write`; peak 1 Hz VRAM observed across P1 vs. P2c screens dropped `15,619 -> 15,393 MiB`, `-226 MiB`, though loaded VRAM already differed `14,779 -> 14,713 MiB` and P2c appended two long prompts; first 10 common hashes matched `10/10` vs. `dedf8c0`). `--max-prefill-length 1024` remains a tighter-memory fallback and may change greedy outputs. On `24 GB`, `32 GB Gen4` (or static `serve-config --vram 32` without `--pcie-gen 5`), and `16 GB Linux`, defaults remain `--moe-cache-auto` (`1,216` slots on 16 GB Linux), `--max-prefill-length 4096` (`1536` on 16 GB), `--moe-hybrid-max-fetch 3` (`2` on 16 GB), `FREETOKEN_MTP_EXPERTS_CPU=0` (`1` on 16 GB), `PREMIXER_OVERLAP=0`, `SPARSE_WDOWN=0`, `ROW_SELECT=0`, `GROUPED=0`. On `32 GB+` PCIe Gen5 / `sm_120` hosts, defaults promote Elja's tested RTX 5090 WSL2 Arm 6 settings (`max_fetch=10`, `FETCH_SCRATCH=10`, `SCRATCH_MIN_ROWS=1`, `SCAN_ALL_MISSES=1`, `PREMIXER_OVERLAP=1`, `ROW_SELECT=1`, `GROUPED_PREFILL=1`, `OVERLAP_RESIDENT=0`, `--speculative-token-map auto`, `SPARSE_WDOWN=0`).
  - **Opt-in 16 GB Turbo Mode (`--max-prefill-length 3072` + `FREETOKEN_ML5_PREFILL_TILE=1024` + `FREETOKEN_MTP_ROW_SELECT=1` + `FREETOKEN_CRELU2_GROUPED_PREFILL=0`; baseline switch: `1536`, `TILE=0`, `ROW_SELECT=0`, `GROUPED=0`):** Tested on a quiet Native Windows RTX 4080 16 GB (`1,216` slots, `0.86`, `max_fetch=2`, `default_v2_d96`, `dc_uids_ok=True`, comparing settings within the modified tree including common bit-exact trims; `8` IDs overlap between `guardrail40` and `eval24`):
    - *Block 4A (`guardrail40`, `160/160` reqs, `max_tokens=256`, reversed `AB/BA` vs. `1536` baseline):* TTFT **`-27.13%`** `[-32.62%, -18.44%]` (B1 `-27.46%`, B2 `-26.80%`; Coding `-34.02%`, General `-6.30%`), E2E **`-15.48%`** `[-20.78%, -9.48%]` (Coding `-22.61%`, General `-5.24%`), decode **`+4.99%`** `[+3.22%, +6.81%]` (`26.67 -> 28.00 tok/s`, B1 `+5.31%`, B2 `+4.67%`; verify rate `11.85 -> 12.40 steps/s`, `dc/step` `53.25 -> 53.14`), `15,414 MiB` 1 Hz peak VRAM (vs. `15,436` baseline), `40/40` exact B1/B2 repeatability on both arms (`9,466` vs. `9,389` tokens; cross-arm `7/40` hashes, `33/40` counts, `38/40` finishes, `37/40` tools, `5/7` vs. `6/10` tool calls).
    - *Block 4B (`eval24` held-out Gnomon `v0.6.22`, `96/96` reqs, `max_tokens=256`, reversed `AB/BA` vs. `1536` baseline):* TTFT **`-38.54%`** `[-41.34%, -34.76%]` (B1 `-38.22%`, B2 `-38.86%`; `15.38 -> 9.45s`; matched cold TTFT `15.87 -> 9.23s` across `15` IDs, matched cached TTFT `11.15 -> 8.16s` across `8` IDs, while `walkdir_rs_t1` transitioned `cache_n 0 -> 1536`), E2E **`-26.01%`** `[-30.49%, -19.31%]` (`544.8 -> 403.0s`), decode **`+8.29%`** `[+5.28%, +11.23%]` (`25.40 -> 27.50 tok/s`, B1 `+7.66%`, B2 `+8.92%`; verify rate `11.86 -> 12.48 steps/s`, `dc/step` `52.60 -> 52.69`), `15,412 MiB` 1 Hz peak VRAM, `24/24` exact B1/B2 repeatability on both arms (`4,584` vs. `4,970` tokens; cross-arm `0/24` hashes, `12/24` counts, `21/24` finishes, `18/24` tools, `11/19` vs. `9/18` tool calls).
    - *Block 4C (GPU-only `--moe-strategy offload`, `512` slots, `OVERLAP_RESIDENT=0`, `MTP_EXPERTS_CPU=0`, `max_tokens=128`):* `short10` matched `7/10` hashes (`p01/p04/p08` at `30/39/40` prompt tokens differed) and `10/10` counts/finishes/tools (`1,280/1,280`); `long2` (`2,326` and `5,094` tok) matched `0/2` hashes, `1/2` counts (`237` vs. `251`), `2/2` finishes, `1/2` tools (`5,094`-tok offload TTFT `25.67s -> 17.47s`, `-31.9%`). Follow-up isolated `FREETOKEN_MTP_ROW_SELECT=0` vs. `1` offload bisect (`174f4a0` + working tree; `1536`, `TILE=0`, `MTP_EXPERTS_CPU=0`, `128` tok) reproduced `7/10` hashes (`p01/p04/p08` at chars `499/218/340`) and `10/10` counts/finishes, and showed a changed acceptance trajectory on `p03` (`52/76` vs. `54/74` steps/accepted) with matching output; BF16 `M=1` vs. `M=4`/`M=T` draft MoE accumulation drift is a plausible explanation (not isolated to a specific kernel, and does not exclude every possible bug). Opt-in turbo mode alters greedy trajectories vs. the `1536` baseline and makes no exact-output claim.
    - *Block 4D (`eval24` reversed `AB/BA` on the `3072 + TILE=1024 + ROW_SELECT=1` stack comparing full Track 1 + `default_v2_d96` bundle vs. Plain LRU, `1,216` slots, `0.86`):* decode **`+14.40%`** `[+12.12%, +16.55%]` (`24.153 -> 27.630 tok/s`; B1 `+11.61%`, B2 `+17.17%`; verify rate `11.02 -> 12.54 steps/s`, `dc/step` `55.20 -> 52.69`; pooled `tokens / verify_steps` `4,734 / 2,160 = 2.192` -> `4,970 / 2,255 = 2.204` per block), E2E **`-3.54%`** `[-6.28%, -0.54%]` (`833.1s -> 803.6s`), TTFT `+0.54%` `[+0.12%, +1.03%]`, `15,412 MiB` peak VRAM (LRU `15,376`), `24/24` exact B1/B2 repeatability on both arms (`3/24` cross-arm hashes, `16/24` counts, `22/24` finishes, `21/24` tools per block).
  - **Opt-in Phase 2 Decode Speedups (both default `0`; RTX 4080 16 GB Native Windows, `1,216` slots, `0.86`, `max_fetch=2`, `1536` prefill, `v3_premix_default_w256_d96`, within-tree flags-off baseline; timing JSONs measured on the pre-validation experimental tree with final-tree timing unverified; Windows 11 EcoQoS opt-out gated behind `FREETOKEN_WIN_DISABLE_ECOQOS=1`, default `0`; Linux build and RTX 5090 validation pending before default consideration):**
    - *`FREETOKEN_ML5_PREMIXER_OVERLAP=1` (pre-mixer routed-MoE launch across 28 target layers + MTP draft):* Pure GPU-Only Offload parity (`512` slots, CPU MoE OFF, `PROMPTS_10`, `128` tok): **`10/10` exact 64-char SHA-256 parity** (`tok/finish/tool 10/10`, identical `AL=2.481`, `dc/step=521.51`, `14,159 MiB` 1 Hz peak VRAM) and **`+2.93%` decode** (`16.249 -> 16.725 tok/s`). Isolated Flagship AVX-512 Hybrid `fresh12` (`256` tok): **`+15.48%` decode** (`27.033 -> 31.218 tok/s`, verify rate `12.12 -> 13.99 steps/s`, E2E `215.7 -> 205.5s` `-4.72%`, **`12/12` bit-exact SHA-256**, identical `14,885 MiB` 1 Hz peak VRAM).
    - *`FREETOKEN_CPU_MOE_SPARSE_WDOWN=1` (column-major `W_down` repack keeping packed bank bytes unchanged, with per-channel CPU scratch and load-time packing temporaries; AVX-512 exact-zero skip after `ClampedReLU2` + Tensor-Core `_grouped_prefill_down_col` active during prefill even when `FREETOKEN_CRELU2_GROUPED_PREFILL=0`):* Isolated `fresh12` screen (pre-grouped-prefill fix) lifted decode **`+11.61%`** (`27.202 -> 30.360 tok/s`, verify rate `12.19 -> 13.04`, `0/12` baseline hashes, E2E `215.7 -> 220.0s`).
    - *Stacked `FREETOKEN_ML5_PREMIXER_OVERLAP=1` + `FREETOKEN_CPU_MOE_SPARSE_WDOWN=1`:*
      * *Pure GPU-Only Offload (`512` slots, CPU MoE OFF, `PROMPTS_10`, `128` tok):* `-2.46%` decode (`16.249 -> 15.849 tok/s`, `dc/step 521.51 -> 524.78`, `14,159 MiB` 1 Hz peak VRAM, `10/10` count/finish/tool, `2/10` hashes; column-major reduction-order drift is plausible, not isolated; stack regressed in this offload screen with no isolated sparse-only offload run).
      * *Reversed 2-Block `AB/BA` on held-out `eval24` (`12` sessions repeated in reverse order = `96/96` reqs, `max_tokens=256`, Flagship AVX-512 Hybrid `1,216` slots, `0.86`, within-tree flags-off baseline, `v3_premix_default_w256_d96`):* Decode **`+22.88%`** `[+18.59%, +27.39%]` (`27.623 -> 33.944 tok/s`, B1 `+22.82%`, B2 `+22.94%`, verify rate `12.30 -> 14.67 steps/s`, `dc/step` `51.98 -> 52.14`), E2E **`-6.88%`** `[-10.17%, -4.48%]` (`519.8 -> 484.0s`), TTFT **`-1.61%`** `[-1.87%, -1.27%]` (`14.70 -> 14.47s`), `24/24` exact B1/B2 repeatability within each arm, identical `15,407 MiB` 1 Hz peak VRAM, `dc_uids_ok=True`; cross-arm agreement `0/48` normalized hashes, `28/48` counts, `44/48` finishes, `36/48` tools (per block: `4,733 -> 4,772` tokens, `2,108 -> 2,062` verify steps, `23 -> 21` tool calls; stack alters greedy trajectories and makes no bit-exactness claim). (Opt-in `FREETOKEN_MTP_TOPK=4/5` was screened on `fresh12` and reverted after regressing net decode `-0.95%` to `-1.07%`.)
  - **Phase 3 CPU-MoE Polish & Opt-In `--speculative-token-map` Draft Vocab Slicing (RTX 4080 16 GB Native Windows, `v3_premix_default_w256_d96`; all existing CLI defaults untouched; Linux build and RTX 5090 validation pending):**
    - *`cpu_moe` Pass-1/barrier/wakeup polish (`format.h`, `cpu_moe_ext.cpp`, `ds_fp4.cpp`; wakeup/alignment scheduling changes apply across all CPU MoE formats):* Decodes MXFP4 `gate_up` blocks once across colliding `R=4` verify tokens (`gate_up_multi`), fuses Pass-1 per-block nonzero recording for `down_col_major=1` (eliminating `prep_inter` and saving one barrier per active column-major CPU task), and adds an all-`seq_cst` `parked_workers`/`sync_waiters` wakeup handshake + `alignas(64)` hot atomics. Matched single-token serial execution bit-exactly on tested colliding `R=4` unit cases (`row_major` and `col_major`) and sampled outputs (`24/24` identical `eval24` hashes vs. prior PR #40 `stack_2a_2b` run); historical cross-run observations under `PREMIXER_OVERLAP=1 + SPARSE_WDOWN=1` moved `eval24` `33.944 -> 34.215 tok/s` (`+0.80%`) and `fresh12` `34.722 -> 34.798 tok/s` (`+0.22%`, not isolated causal gains; pre-mixer overlap already hides most CPU MoE latency behind GPU compute on RTX 4080).
    - *Experimental opt-in `--speculative-token-map` (tested with local 16K/32K Tekken draft vocab maps built from trace `input_ids`, which include draft proposals rather than accepted-only output, under an independent 85/15 split; public HF map distribution deferred pending aligned-split regeneration and overlap audit; makes no lossless or exact-output claim):*
      * *Pure GPU-Only Offload (`512` slots, CPU MoE OFF, `PREMIXER_OVERLAP=1`, `SPARSE_WDOWN=0`, `PROMPTS_10`, `128` tok):* `16K v2` (`+80 MiB` peak VRAM `14,160 -> 14,240 MiB`) lifted decode **`+3.47%`** (`17.044 -> 17.636 tok/s`, `AL 2.481 -> 2.424`, E2E `98.0 -> 95.6s`, `10/10` count/finish/tool, **`6/10` hashes matched / `4/10` differed**); `32K v2` (`+200 MiB` -> `14,360 MiB`) lifted decode **`+4.07%`** (`17.738 tok/s`, `AL 2.438`, E2E `95.2s`, `10/10` count/finish/tool, **`7/10` hashes matched / `3/10` differed**).
      * *Flagship AVX-512 Hybrid `eval24` reversed `AB/BA` (`12` sessions = `96/96` reqs, `1,216` slots, `0.86`, `PREMIXER_OVERLAP=1 + SPARSE_WDOWN=1`):* `16K v2` lifted pooled decode **`+7.73%`** `[+4.70%, +10.74%]` (`34.214 -> 36.858 tok/s`, B1 `+8.34%`, B2 `+7.12%`, vrate `14.79 -> 16.43 steps/s`, `dc/step 52.14 -> 52.03`, `24/24` exact B1/B2 repeatability on both arms), while holding `1,216` slots increased 1 Hz peak VRAM `15,408 -> 15,488 MiB`, TTFT **`+6.62%`** `[+5.36%, +7.27%]` (`16.58 -> 17.68s`), and E2E **`+3.33%`** `[+1.81%, +4.46%]` (`533.6 -> 551.4s`; per-block cross-arm agreement `4/24` hashes, `19/24` counts, `23/24` finishes, `22/24` tools, `4,772 -> 4,824` tokens).
      * *Slot-adjusted `fresh12` reversed `AB/BA` (different suite, `48/48` reqs, `1,184` slots + `16K v2` vs. `1,216` slots full 262K):* Sampled peak VRAM dropped `14,886 -> 14,846 MiB` and TTFT moved **`-1.04%`** `[-1.17%, -0.74%]`, while E2E (`-1.58% [-4.02%, +0.60%]`) and decode (`+2.00% [-2.16%, +6.63%]`, vrate `14.58 -> 16.14`) had CIs crossing zero (`12/12` exact B1/B2 repeatability on both arms; per-block cross-arm `1/12` hashes, `6/12` counts, `11/12` finishes, `8/12` tools, `2,368 -> 2,350` tokens). WDDM prefill spill at `15,488 MiB` and its elimination at `1,184` slots remain hypotheses from sampled VRAM/timings; direct matched-slot testing on 24/32 GB GPUs (RTX 4090/5090) is pending.
  - **Phase 4 GPU Kernel Unlocks, MTP `ROW_SELECT` Overlap & Experimental `24K v3` Draft Map Observations (RTX 4080 16 GB Native Windows, `v3_premix_default_w256_d96`; all existing CLI and predictor defaults untouched; Linux build and RTX 5090 validation pending):**
    - *Register E2M1/E8M0 Triton decode (`dsv4/fused_moe.py`, `fused_ds_fp4.py`, `fused_crelu2.py`) & GDP verify `store_final_state=False` (`fused_recurrent.py`, `model.py`):* Replaces global LUT gathers and SFU `tl.exp2` with register E2M1 (`16/16` codes preserving signed zero vs. `_E2M1_VALUES`) and E8M0 (`256/256` codes vs. `torch.ldexp(1.0, codes - 127)`, mapping `0 -> 0x00400000` and `255 -> +inf` under the existing exponent convention, noting `float8_e8m0fnu` reserves `255` for NaN and the test does not compare old `tl.exp2` at subnormals; `down_col` retiling can change reduction order). Isolated RTX 4080 microbench: `gate_up` `117.9 -> 47.9 us` (`2.46x`, `max_diff=0.0`); `down_col` (`TILES_PER_CTA=4, num_warps=2`) `175.7 -> 150.9 us` (`1.16x`, `max_diff=0.0`). In `GatedDeltaProduct.forward`, `store_final_state=not verify` avoids allocating `9 MiB` (`12 * 24 * 64 * 128 * 4` FP32 across NemoChonk's `HV=24, V=64, K=128, nh=3` at `BS=1, TP=1, R=4`) and `288 MiB/verify-step` of discarded logical state stores across NemoChonk's `32` GDP layers (synthetic `HV=32, V=128, T=12` microbench: `98.9 -> 89.9 us`, `1.10x`, `max_diff=0.0`; no measured graph-peak or HBM-traffic claim). Under deterministic Pure GPU-Only Offload (`512` slots, CPU MoE OFF, `OVERLAP_RESIDENT=0`, `PREMIXER_OVERLAP=1`, `SPARSE_WDOWN=0`, `PROMPTS_10`, `128` tok), the final tree matched the `origin/main` 1B baseline on **`10/10` exact 64-char SHA-256 hashes, counts, finishes, and tools** (`1,280` tokens, `513` steps each, `AL=2.481`, `dc/step=521.51`; uncontrolled cross-run decode `16.049 -> 15.501 tok/s`, `-3.41%`); final column-major (`SPARSE_WDOWN=1`) vs. final row-major matched `2/10` hashes and `10/10` counts/finishes/tools (`-3.93%`, not old vs. new column).
    - *MTP `output_rows` + `_premixer_overlap` stacking (`mtp.py`) & single-pass `OVERLAP_RESIDENT=0` under `PREMIXER_OVERLAP=1`:* Enables `FREETOKEN_MTP_ROW_SELECT=1` to overlap 1-row MTP routed MoE with 4-row MTP attention (exact vs. serial `ROW_SELECT=1` on synthetic unit tests, keeping full attention/KV). Isolated single-layer split-to-single microbench delta scaled `28x` was `8.51 ms` (`512.7 -> 208.6 us/layer`). On RTX 4080 `fresh12` (`1,216` slots, `0.86`, `PREMIXER_OVERLAP=1 + SPARSE_WDOWN=1`, pre-`store_final_state` Phase 4 tree), toggling `OVERLAP_RESIDENT=1 -> 0` moved decode `32.553 -> 32.749 tok/s` (`+0.60%`, vrate `13.99 -> 14.08`, **`12/12` exact 64-char SHA-256 hashes**); adding `ROW_SELECT=1` moved vrate `14.08 -> 14.38` (`+2.17%` incremental, `+2.78%` vs. `OV1`), TTFT `14.08 -> 13.43s` (`-4.7%`), and E2E `239.2 -> 231.0s` (`-3.41%`, `1/12` hashes, `7/12` counts, `10/12` finishes, `11/12` tools).
    - *Experimental `24K pblend70_v3` draft vocab map (disjoint `v4` split groups and passed specified exclusion checks; built from emitted target `out[:accepted+1]` including correction/bonus tokens plus audited external text with stride-4 holdout output 8-gram sampling skipping decode exceptions and Suite v2 threshold checks; `97.87%` val / `97.24%` test emitted-target coverage, `97.84%` test verify-input coverage; public HF distribution deferred; makes no lossless or exact-output claim):* Pure GPU-Only Offload (`PROMPTS_10`, `128` tok) kept `AL 2.481 -> 2.476` with `6/10` hashes matched (`4/10` differed) and `10/10` count/finish/tool (`+1.71%` decode). Reversed 2-block `AB/BA` on held-out `eval24` (`12` sessions = `96/96` reqs, `max_tokens=256`, Flagship AVX-512 Hybrid, pre-`store_final_state` Phase 4 tree) comparing the full baseline (`1,216` slots, `OV=1, RS=0`, full 262K) vs. the combined Phase 4 configuration (`1,152` slots + `OV=0 + RS=1 + 24K v3`) measured: Decode **`+15.02%`** `[+11.78%, +18.52%]` (`33.065 -> 38.032 tok/s`, B1 `+19.18%`, B2 `+10.90%`, vrate `14.39 -> 16.99`), E2E **`-7.85%`** `[-8.40%, -7.20%]` (`587.8 -> 541.7s`), TTFT **`-6.16%`** `[-6.43%, -5.70%]` (`18.50 -> 17.36s`), sampled 1 Hz peak VRAM `-108 MiB` (`15,407 -> 15,299 MiB`), `dc/step 52.18 -> 52.06`, `24/24` exact B1/B2 repeatability on both arms, and identical total tokens per block (`4,894 -> 4,894`; per-block cross-arm `4/24` hashes, `22/24` counts, `24/24` finishes, `22/24` tools, `21 -> 25` tool calls).
    - *`v4_default_w256_d96` predictor status (kept local, shipped `v3_premix_default_w256_d96` untouched publicly):* Beat `v3_w256` across all three offline replay tiers (`1,216 / 3,264 / 4,800` slots; on test split, reweighted `v41_bal35_w256_d96` edged `3,264` `mf=6` at `16.250` vs. `16.257 ms` and `v41_bal35_w256_d97` edged `1,216` General at `32.288` vs. `32.375 ms`), cut Pure GPU-Only Offload `dc/step` `-0.70%` (`521.51 -> 517.85`, `10/10` exact parity), and gained `+2.97%` decode on completed `guardrail40` Block 1 (`40/40` reqs, `9,110 -> 8,997` tokens, `7/40` hashes, `dc/step 53.27 -> 53.01`; Coding-20 `+1.52%`, General-20 `+4.14%` with equal `5,026 -> 5,026` tokens and `4/20` hashes), while Block 2 timed out at `31/40` (`B2:base` incomplete), so promotion remains deferred pending a complete 2-block `AB/BA`.
  - **Opt-In Phase 3+4 GPU & CPU-MoE Kernel Stack (all 5 new GPU/prefill flags default `0`; public CLI/preset/predictor defaults untouched; RTX 4080 16 GB Native Windows, `v3_premix_default_w256_d96`, `24K v3` draft map; Linux build and RTX 5090 / Zen 5 `AVX512_BF16` validation pending):**
    - *Opt-in GPU/prefill kernels (`ml5_router_gdp.py`, `model.py`, `mtp.py`, `fused_crelu2.py`):*
      * `FREETOKEN_MTP_STATE_ONLY_PREFILL=1` (`mtp.py` + `SparseMQA.forward_prefill_selected`): writes K/V for all `T` prompt rows, returns empty immediately on non-final `empty_idx` chunks, and runs MQA strictly on `output_rows` for unquantized prefill KV (head expansion is zero-copy for `n_kv=1`, while slot gathers allocate and `output_rows.tolist()` synchronizes). Isolated cached `3840+25` check vs. `TritonAttentionBackend` measured `max_abs = 3.05e-5`, `mean_abs = 1.87e-6`.
      * `FREETOKEN_ML5_FUSED_ROUTER=1` (decode/verify only, `M <= 4`): direct BF16-weight FP32-acc router GEMV (0 extra VRAM, eliminates `168 MB/step` `.float()` casts; `0.931 -> 0.658 ms/step`) + register-only NaN/underflow/zero-sum-safe `sigmoid(logits+bias) -> topk(10) -> renorm*scale` (`0.453 -> 0.083 ms/step`, `-140` launches/step).
      * `FREETOKEN_ML5_FUSED_GDP_PREP=1`: 2-kernel CUDA `libdevice` (`log1p/exp/rsqrt`) GDP prep + verify-stash (`0.959 -> 0.084 ms/step x32`, `11.4x` faster, strict fail-closed validation on `bs`/stashes/devices/dtypes/shapes).
      * `FREETOKEN_ML5_FUSED_CRELU2_ACT=1`: bit-exact (`max_abs=0.0`) 1-launch `clamp(h.float(),0,lim)^2.to(bf16)` (`0.198 -> 0.037 ms/step x40`).
      * `FREETOKEN_CRELU2_GPU_SPARSE_DOWN=1` (column-major decode, `1 <= T <= 4`): 3-kernel fused GPU decode (in-kernel shared `gate_up` across colliding verify tokens emitting 32-bit `nz_mask`, `libdevice.ffs` sparse `down_col`, and fused split-K + `TOP_K` sum for single-pass `routed_experts_crelu2`; `max_abs=0.0` vs. the per-route column-major reference; separate CUDA-graph `28x` colliding `M=4` microbench `6.386 -> 3.538 ms/step`, `1.81x`).
    - *CPU-MoE Phase 3 (`ds_fp4.cpp`, `cpu_moe_ext.cpp`, `common.h`):* Cross-block lookahead prefetch in `down_col_sparse_128_avx512`/`avx2`, expert-grouped Pass 2 scheduling (`p2_grouped_128`), 2-row tiled `dot2_dsfp4_multi_avx512<M>` (observed AVX512F bit-exact parity across `M=1..4` including `2^25+1-2^25` cancellation), and automatic runtime-CPUID-gated `AVX512_BF16` dispatch (`_mm512_dpbf16_ps` when `avx512bw && avx512bf16`, still untested on Zen 5 / SPR hardware). On live RTX 4080 AVX512F `fresh12` with all new flags `0` vs. `origin/main @ ec8dee3`, matched **`12/12` exact 64-char SHA-256** and cut live Pass 2 `p2_p95` `665.7-692.1 us -> 582.4-603.7 us` (`-12.5%`).
    - *Pure GPU-Only Offload parity (`512` slots, CPU MoE OFF, `OVERLAP_RESIDENT=0`, full `262K` vocab, `PROMPTS_10 + p11_multichunk_cold + p12_multichunk_cached`, `128` tok):* `origin/main @ ec8dee3` vs. branch flags-off matched **`12/12` exact 64-char SHA-256** (`tok/finish/tool 12/12`, `14,462 MiB`); vs. `STATE_ONLY_PREFILL=1 + FUSED_CRELU2_ACT=1` matched **`11/12` exact 64-char SHA-256** (`p01..p11` exact; `p12_multichunk_cached` at `cache_n=3840` had `verify_steps 50 -> 51` with `tok/finish/tool 12/12`; SDPA-vs-Triton rounding drift is plausible given the isolated `3.05e-5` check, without proving a single-ULP cause or single changed draft token); combined Turbo-4K offload (`max_prefill=4096, PREFILL_TILE=512, GP=1, WIDE=1, SDSA=1, LM_HEAD_2BIT_SCREEN=1`, Phase 3+4 flags `=1`, with `CPU_MOE_SPARSE_WDOWN=0` and `CRELU2_GPU_SPARSE_DOWN=0`, excluding column-major sparse decode) matched **`12/12` exact same-arm repeat** (`1/12` cross-arm hashes, `12/12` count/finish/tool vs. `ec8dee3`, `p11` cold TTFT `20.88s -> 8.20s`, `14,594 MiB` peak).
    - *Reversed 2-Block `AB/BA` confirmations vs. actual `origin/main @ ec8dee3` (Flagship AVX-512 Hybrid, RTX 4080 16 GB Native Windows, `max_tokens=256`, `dc_uids_ok=True`; `eval24` and `guardrail40` share `8` prompt IDs; same-arm B1/B2 repeatability is `100%` exact and reported separately from cross-arm agreement / target accuracy):*
      * *Combined `1,152`-slot / `1536`-prefill stack (`CPU-MoE Phase 3 + 5 new opt-in flags + PR #49 WIDE=1/SDSA=1 + SP 128->256`, `GP=0`, `LM2BIT=0` vs. `ec8dee3` flags-off):* `eval24` (`96` reqs, `12` clusters): Decode **`+6.79%`** `[+3.79%, +10.34%]` (`41.79 -> 44.62 tok/s`), verify rate **`+9.97%`** `[+8.32%, +11.30%]` (`18.29 -> 20.10 Hz`), E2E **`-2.33%`** `[-3.62%, -1.19%]`, TTFT **`-0.69%`** `[-1.27%, -0.02%]`, `15,442 MiB` 1 Hz peak (`-20 MiB` vs. `15,462`), `24/24` same-arm repeat; per-block cross-arm agreement (identical in B1/B2): `1/15/23/17` of `24` (`hash/count/finish/tool`), `4,832 -> 4,788` tokens, `21 -> 22` tool calls. `guardrail40` (`160` reqs, `40` clusters): Decode **`+9.31%`** `[+6.83%, +11.84%]` (Coding **`+9.95%`**, General **`+8.81%`**, `32`-disjoint **`+9.07%`**), verify rate **`+11.22%`** `[+10.39%, +12.07%]`, E2E **`-4.13%`** `[-5.78%, -2.59%]`, TTFT **`-1.95%`** `[-2.25%, -1.52%]`, `15,446 MiB` (`-20 MiB`), `40/40` same-arm repeat; per-block cross-arm agreement: `2/28/35/37` of `40` (`hash/count/finish/tool`), `8,922 -> 9,064` tokens, `13 -> 14` tool calls.
      * *Combined Opt-In Turbo-4K Stack (changing slots `1,152 -> 1,088`, `max_prefill 1536 -> 4096`, `PREFILL_TILE=512`, `GP=1 BM=16`, approximate greedy `LM_HEAD_2BIT_SCREEN=1` [`mode=target, top_k=512`], `WIDE=1`, `SDSA=1`, `SP=256`, CPU-MoE Phase 3, and 5 new opt-in flags vs. `ec8dee3` `1,152`/`1536`):* `eval24` (`96` reqs; note `walkdir_rs_t1` changed `cache_n 0 -> 1536`, `8 -> 9` hit turns): TTFT **`-45.33%`** `[-48.87%, -39.84%]` (`13.76 -> 7.52s`), E2E **`-35.83%`** `[-40.98%, -28.75%]` (`442.0 -> 283.6s`), verify rate **`+10.96%`** `[+9.50%, +12.26%]` (`18.37 -> 20.38 Hz`), decode **`+6.17%`** `[+2.43%, +10.43%]` (`41.99 -> 44.58 tok/s`), `15,442 MiB` (`-20 MiB`), `24/24` same-arm repeat; per-block cross-arm agreement: `0/14/22/18` of `24`, `4,832 -> 4,733` tokens, `21 -> 20` tool calls. `guardrail40` (`160` reqs): Decode **`+11.06%`** `[+8.62%, +13.57%]` (`42.5 -> 47.2 tok/s`; Coding **`+12.32%`** dec / **`-41.32%`** TTFT / **`-32.95%`** E2E; General **`+10.12%`** dec / **`-6.40%`** E2E; `32`-ID disjoint slice **`+11.52%`** dec / **`-9.46%`** TTFT / **`-8.67%`** E2E vs. **`-22.75%`** across all `40`), verify rate **`+10.75%`** `[+9.08%, +12.11%]`, TTFT **`-31.65%`** `[-39.39%, -18.67%]`, E2E **`-22.75%`** `[-30.16%, -13.71%]`, `15,460 MiB` (`-20 MiB` vs. `15,480`), `40/40` same-arm repeat; per-block cross-arm agreement: `0/26/36/36` of `40`, `8,922 -> 8,835` tokens, `13 -> 10` tool calls.
  - **Separate RTX 5090 Real-Silicon Observations (`dedf8c0`, Ryzen 9 9950X3D, `64 GB` RAM / WSL2, PCIe Gen5):** Using `--embed-weights gpu` + `FREETOKEN_PIN_BUDGET_GB=45` unlocked `28/28` pinned MoE layers (`3,264` unified slots, `28,606-28,742 MiB` VRAM, `prefill_overlap=True`, Track 1 active). Opt-in `FREETOKEN_CRELU2_GROUPED_PREFILL=1` (`BM=16`, recheck after `512` sub-chunking) cut cold `2k/4k/8k` Python prompt TTFT `-28.7%` to `-35.9%` (`+40.2%` to `+55.9%` prefill tok/s). With Track 1 at `3,264` slots, `--moe-hybrid-max-fetch 6` reached `62.12 tot / 64.48 med tok/s` (`+5.45%` vs. Plain LRU `mf=3`, CI95 `[+1.43, +8.51]`, `5/6` wins). A non-matched split-residency Plain LRU configuration (`3,735` slots, `--embed-weights host`, 3 locked layers) scaled monotonically to `72.34 tok/s` at `mf=10`; isolating Track 1 admission/scratch on PCIe Gen5 requires matched full-pin residency, slots, embeddings, and `mf` (varying `FREETOKEN_SPEC_SCRATCH_MIN_ROWS=1`, `FREETOKEN_SPEC_FETCH_SCRATCH=8/10`, and testing `FREETOKEN_SPEC_SCAN_ALL_MISSES=1` separately where the admission/scratch gate binds, with `FREETOKEN_SPEC_LOG_STATS=1` to inspect `hybrid_stats`). `FREETOKEN_SPEC_AUTO_SPLIT=1` (`BUDGET_MS=3000`) previously trailed fixed `mf=6` (`59.41/59.95`) after catching a `16x` WDDM boot jitter spike (`983.1 us` vs. `59.4 us`); `auto_split.py` now pre-warms real host-bank transfers and applies lower-quartile + MAD trimmed-median filtering (on `174f4a0` + working tree, all `28/28` layers calibrated across 3 consecutive cold RTX 4080 boots at `3000 ms` budget in `829-1,115 ms`, `P[1]` `188.8-276.5 us`, `outliers_rej=(cpu=5..6,pcie=5..8)`, with no `16x` spike in fitted values; direct RTX 5090 retest pending).
  - **Prior PR #30 / `512`-slot reference numbers & Windows `BANK_CUDA_ALLOC`:** Paired RTX 4080 WDDM micro-bench measured `cudaHostAlloc` at `21.508 GB/s` DMA (`2.983x`) / `20.278 GB/s` gather (`2.946x`) vs. `mmap + cudaHostRegister`. PR #30 `1,216`-slot confirmation (`0.90`, `38f4a502`) lifted `guardrail40` `22.884 -> 27.958 tok/s` (`+22.17%`) and `eval24` `24.016 -> 28.643 tok/s` (`+19.27%`) with `10/10` target-offload parity (`OVERLAP_RESIDENT=0`, CPU draft); `default_v2_d96` (`e2730f8e`) achieved `10/10` (`+40.35%` vs. LRU) and `24/24` (`+51.52%` vs. LRU, `+5.42%` vs. `EMA(0.96)`) single-order GPU-only offload parity; `gnomon_v2_d97` tied `default_v2_d96` (`-0.13%`), so `--profile gnomon` falls back to `default_v2_d96`; zero-download hybrid fallback `FREETOKEN_SPEC_EMA_ONLY=1 FREETOKEN_SPEC_EMA_DECAY=0.96` (predictor unset) remains supported. A 3-way `k=0` offload `hybrid_radix` bisect (`174f4a0` + working tree; `486` one-shot vs. `448+38` forced split vs. `480` seed -> `cache_n=448 + 38`) produced three differing hashes (including forced split vs. cached at char `42`); reduced GPU component tests (`GDP nh=3` and `SparseMQA` with `topk < history`) found no mismatch beyond tolerance, while the live divergence cause remains unproven.
- **Windows `FREETOKEN_BANK_CUDA_ALLOC=1` Cross-Model Scoping (Native Windows WDDM):** Enabled by default ONLY for `nemochonk-nano-95b` on Native Windows (`probe.py` / `bench_ab.py` / `serve-config`; WSL2 and Linux remain opt-in pending direct evidence, and `born_pinned_default()` stays `False` globally). On `Qwen4-NVFP4` (`pinned` PLE `19.1 GiB`, `3,800` slots, `probe_cap=2.45s`), `BANK_CUDA_ALLOC=1` hit `4/4` failed allocator probes (`2.454-2.744s` vs. `1.852-1.885s` for `mmap`, establishing a boot-gate failure with no paired throughput estimate) and must NOT be enabled alongside pinned PLE. On `Qwen4-FP8` (`disk` PLE, `2,150` slots, `probe_cap=3.55s`), opt-in `BANK_CUDA_ALLOC=1` passed `10/10` exact 64-char SHA-256 GPU-only offload parity with identical `176.135` `dc/step` and `+26.39%` offload decode (`41.52 -> 52.48 tok/s`), passed `4/4` first-attempt hybrid boots (`2.913-3.102s` vs. `mmap` failing B1 probe twice in both runs at `3.586-3.871s`), and on paired B2 (exact `51/51` 64-char SHA-256 on the same B2 IDs in both runs) gained `+3.89%` (`[+3.20%, +4.60%]`, `47/51` wins, E2E `+5.85%`, TTFT `-7.6%`) in R1 (`BA/AB`) and `+7.58%` (`[+6.46%, +8.72%]`, `49/51` wins, E2E `+17.47%`, TTFT `-24.4%`) in R2 (`AB/BA`); both runs lacked paired B1, so `BANK_CUDA_ALLOC=1` stays strictly opt-in on `qwen4-fp8` pending complete 2-block opposite-order confirmation.

---

## 2. Install (Native Windows, WSL2, or Linux)

See [`docs/install.md`](docs/install.md) for full details. Quick summary:

- **Native Windows (recommended on Windows, zero WSL2):**
  1. Create a Python 3.12 conda env with `cuda-nvcc` + `cuda-cudart-dev` (`nvidia/label/cuda-13.0.0`), `torch==2.14.1` (`cu130`), `triton-windows`, `flashlib==0.4.0`, and `apache-tvm-ffi==0.1.13.post3`.
  2. From an x64 VS Build Tools shell (`vcvars64.bat`), run `set DISTUTILS_USE_SDK=1` and `pip install --no-build-isolation -e .`.
  3. No `flashinfer` or `sgl_kernel` needed on Windows.
- **Linux / WSL2:**
  1. Ensure CUDA 13 `nvcc` is first on `PATH` (not Ubuntu `apt`'s CUDA 12).
  2. Run `uv venv --python 3.12 && source .venv/bin/activate && uv pip install -e ".[accel]"`.
- **Optional for NemoChonk-Nano-95B (`mistral_large5` Tekken tokenizer):** `pip install 'mistral_common>=1.13'`.

---

## 3. Pick the Model & Flags by GPU VRAM

Augur speeds up **offloaded MoE models** (models whose experts do not all fit in VRAM). If the entire model already fits in VRAM, expert eviction has nothing to offload. Pick the tier that matches the user's GPU:

| GPU VRAM | Example Cards | Recommended Native Model | Context (`--num-pages` / `--max-seq-len-override`) | Memory / Cache Flags | Augur Lossless Policy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **8 GB** | RTX 3060 Ti, 3070, 4060 | `thinkingmachines/Inkling-2-Mini` (20.2 GB, best default) **or** `Qwen/Qwen3.6-35B-A3B-FP8` (35.0 GB, `sm_89+` + 48-64 GB RAM) | Inkling: `16384` or `24284`<br/>Qwen3.6: `8448` or `16384` | `--memory-ratio 0.84 --moe-cache-auto --embed-weights host` | **Inkling:** `v17` Evict + SpecDec++ + Track 1 (`PREFETCH=0`)<br/>**Qwen3.6:** `v13` Evict + Paced Prefetch + 3-Way CPU |
| **12 GB** | RTX 3060 12 GB, 4070, 4070 Super | `thinkingmachines/Inkling-2-Mini`, `RadixArk/Qwen4-35B-A3B-NVFP4` (43.7 GB, 32 GB+ RAM), **or** `Qwen/Qwen3.6-35B-A3B-FP8` | Inkling: `24284` or `65536`<br/>Qwen4: `--num-pages 384` (24k, `page_size=64`)<br/>Qwen3.6: `24448` | `--memory-ratio 0.84` (Win/WSL2) or `0.86` (Linux) + `--moe-cache-auto --embed-weights host` (Qwen4 adds `--kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 --ple-backend auto`) | **Qwen4:** `1207` MTP `k=4` (`FREETOKEN_MTP_FP8=1`, `nvfp4_v9_C`) or DFlash2 (`v3`) + Track 1 (`conf_stop=0`, `PREFETCH=0`)<br/>**Inkling:** `v17` Evict + SpecDec++ + Track 1<br/>**Qwen3.6:** `v13` Evict + Paced Prefetch |
| **16 GB** | RTX 4080, 4080 Super, 4060 Ti 16 GB, 5070 Ti | `RadixArk/Qwen4-35B-A3B-NVFP4` (43.7 GB, 24k), `Qwen/Qwen4-35B-A3B-FP8` (56.0 GiB, `sm_89+`), `mistralai/NemoChonk-Nano-95B-A7B-Preview` (58.9 GiB, `sm_89+`, 64 GB+ RAM), `thinkingmachines/Inkling-2-Mini` (24k or 64k), **or** `Qwen/Qwen3.6-35B-A3B-FP8` (24k) | Qwen4: `--num-pages 384` (24k)<br/>NemoChonk: `--num-pages 16384` (16k)<br/>Inkling: `24284` or `65536`<br/>Qwen3.6: `24448` | `--memory-ratio 0.86` (Win/WSL2) or `0.88` (Linux) + `--moe-cache-auto --embed-weights host` (Qwen4 adds `--ple-backend auto`; NemoChonk 16 GB uses fixed `--moe-cache-size 1216 --max-prefill-length 1536` + `FREETOKEN_MTP_EXPERTS_CPU=1` + `FREETOKEN_BANK_CUDA_ALLOC=1` on Windows) | **Qwen4-NVFP4:** `1207` MTP `k=4` (`nvfp4_v9_C`, `FREETOKEN_MTP_FP8=1`) or DFlash2 + Track 1<br/>**Qwen4-FP8:** `1207` MTP `k=3` (`v3_mtp_scratch_h8_w512`) + Track 1<br/>**NemoChonk:** MTP `k=3` (`v3_premix_default_w256_d96` or `EMA_ONLY=1`), AVX-512 hybrid `max_fetch=2` + overlap prefill<br/>**Inkling:** `v17` + SpecDec++ + Track 1 \| **Qwen3.6:** `v13` + Prefetch |
| **24 GB** | RTX 3090, 4090 | `RadixArk/Qwen4-35B-A3B-NVFP4` (43.7 GB), `Qwen/Qwen4-35B-A3B-FP8` (56.0 GiB, `sm_89+` RTX 4090), `mistralai/NemoChonk-Nano-95B-A7B-Preview` (58.9 GiB, `sm_89+`, 64 GB+ RAM), or `Qwen/Qwen3.6-35B-A3B-FP8` (35.0 GB) *(Inkling 2 Mini mostly fits in 24 GB)* | Qwen4: `--num-pages 1024` (64k)<br/>NemoChonk: `--num-pages 32768` (32k)<br/>Qwen3.6: `24448` or `65536` | `--memory-ratio 0.86` (Win/WSL2) or `0.88` (Linux) + `--moe-cache-auto --embed-weights host` (Qwen4 uses `--ple-backend auto`; NemoChonk adds `--max-prefill-length 4096` + `FREETOKEN_BANK_CUDA_ALLOC=1` on Native Windows) | Qwen4-NVFP4: `1207` MTP `k=4` (or DFlash2) + Track 1 \| Qwen4-FP8: `1207` MTP `k=3` + `v3_mtp_scratch_h8_w512` (`EMA=0.0`) + Track 1 \| NemoChonk: MTP `k=3` + `v3_premix_default_w256_d96` (`max_fetch=3`, auto GPU-resident MTP) \| Qwen3.6: `v13` Evict + Prefetch |
| **32 GB+** | RTX 5090, A6000 48 GB | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (58.9 GiB, overflows 32 GB VRAM, 64 GB+ RAM), `Qwen/Qwen4-35B-A3B-FP8` (56.0 GiB, overflows 32 GB VRAM), or `Qwen/Qwen3.6-35B-A3B-FP8` (64k-128k) *(Note: `Qwen4-35B-A3B-NVFP4` active weights are ~25 GiB and fit 100% inside 32 GB VRAM with zero MoE offload)* | NemoChonk: `--num-pages 65536` (64k)<br/>Qwen4-FP8: `--num-pages 1024` (64k)<br/>Qwen3.6: `65536` or `131072` | `--memory-ratio 0.86` (Win/WSL2) or `0.88` (Linux) + `--moe-cache-auto --embed-weights host` (NemoChonk: `--max-prefill-length 4096` + `FREETOKEN_BANK_CUDA_ALLOC=1` on Native Windows; Qwen4-FP8: `--ple-backend disk` on 64 GB RAM, `pinned` on 96 GB+) | NemoChonk: MTP `k=3` + `v3_premix_default_w256_d96` (`--moe-cache-auto`, auto GPU-resident MTP; `max_fetch=3` default, experimental `6/8` on PCIe Gen5) \| Qwen4-FP8: `1207` MTP `k=3` + `v3_mtp_scratch_h8_w512` (`EMA=0.0`) + Track 1 \| Qwen3.6: `v13` Evict + Prefetch |

**Honest note for 8 GB cards:** `Qwen/Qwen3.6-35B-A3B-FP8` has a `~4.1 GiB` non-cache GPU base, leaving `~2.5 to 3.2 GiB` (`~800 to 1,050` expert slots) on an 8 GB `sm_89+` GPU (needs 48-64 GB host RAM). `RadixArk/Qwen4-35B-A3B-NVFP4` has a `~6.2 GiB` base, so use **12 GB+** for Qwen4 to avoid WDDM spill.

**Honest note for 24 GB+ / 32 GB+ cards (RTX 4090 / RTX 5090):** `Inkling-2-Mini` (20.2 GB) mostly fits in 24 GB VRAM, and `RadixArk/Qwen4-35B-A3B-NVFP4` (~25 GiB active GPU footprint) fits **100% inside 32 GB VRAM (RTX 5090)** with zero MoE offloading (so an all-in-VRAM Blackwell engine is faster for NVFP4 on a 5090). On **32 GB RTX 5090 + 64 GB RAM**, the flagship offload models are **`mistralai/NemoChonk-Nano-95B-A7B-Preview` (58.9 GiB)** and **`Qwen/Qwen4-35B-A3B-FP8` (56.0 GiB)**:
- **For NemoChonk on RTX 5090 (32 GB, PCIe Gen5)**, `probe --preset nemochonk-nano-95b` and `serve-config --model nemochonk-nano-95b --vram 32` automatically select `--moe-cache-auto`, `--max-prefill-length 4096`, `64k` context, `max_fetch=3`, resident GPU MTP (`FREETOKEN_MTP_EXPERTS_CPU=0`), `FREETOKEN_BANK_CUDA_ALLOC=1` on Native Windows (omitted on Linux/WSL2), and on **64 GB WSL2** select Elja's tested `--embed-weights gpu` + `FREETOKEN_PIN_BUDGET_GB=45` recipe (measured at `3,264` unified slots, `28/28` pinned layers, Track 1 active; plain Linux omits `FREETOKEN_PIN_BUDGET_GB`). Separate RTX 5090 WSL2 observations on `dedf8c0`: opt-in `FREETOKEN_CRELU2_GROUPED_PREFILL=1` (`BM=16`, recheck after `512` sub-chunking) cut cold `2k/4k/8k` TTFT `-28.7%` to `-35.9%`, and Track 1 `--max-fetch 6` reached `62.12 tot / 64.48 med tok/s` (`+5.45%` vs. LRU `mf=3`). Close heavy desktop apps on `64 GB` RAM hosts so `>= 50-52 GiB` RAM is free before loading the `44.63 GiB` expert banks.

**Note on `reasoning_effort="none"` / `"off"` for agent harnesses (Gnomon, AgentLab, LiteLLM):** `/v1/chat/completions` directly honors `reasoning_effort="none"` and `"off"` (translating them to `enable_thinking=False` and stripping `reasoning_effort` before Qwen4's Jinja template), even when `/v1/models` only lists the template's graded effort gears (`['xhigh', 'high', 'low']`).

---

## 4. Fastest Way to Benchmark (~5 Minutes, One Command)

Run the built-in cross-platform A/B harness [`scripts/bench_ab.py`](scripts/bench_ab.py). It launches **Plain LRU** first, captures its resolved GPU slot count, runs **Augur Track 1 + Learned Predictor** at the exact same slots (or `--auto-slots-b` to also include Track 1's freed VRAM), runs 12 greedy coding/math/reasoning prompts, and prints the Markdown report table automatically:

```bash
# Qwen4-35B-A3B-NVFP4 single-repo winner (bundled 1207 MTP k=4 + on-the-fly FP8 MTP, zero extra draft download!)
# Add --profile gnomon (or FREETOKEN_PROFILE=gnomon) to use the opt-in Gnomon specialist predictor (nvfp4_gnomon_v14_C_h8_d97_w512)
python scripts/bench_ab.py \
  --preset qwen4-mtp \
  --model RadixArk/Qwen4-35B-A3B-NVFP4

# Qwen4-35B-A3B-NVFP4 + DFlash2 (alternative for Math-heavy workloads)
python scripts/bench_ab.py \
  --preset qwen4 \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --draft RadixArk/Qwen4-35B-A3B-Dflash2 \
  --pin-budget-gb 44

# Qwen4-35B-A3B-FP8 (official 8-bit Qwen release, updated 1207 MTP k=3, no external draft repo!)
# Add --profile gnomon (or FREETOKEN_PROFILE=gnomon) to use the opt-in FP8 Gnomon specialist predictor (fp8_gnomon_v15_C_h8_d97_w512)
python scripts/bench_ab.py \
  --preset qwen4-fp8 \
  --model Qwen/Qwen4-35B-A3B-FP8

# Swift-Qwen4-35B-A3B-FP8 (reasoning-compressed FP8 + native lean w=512 predictor)
python scripts/bench_ab.py \
  --preset qwen4-swift-fp8 \
  --model ukisai/Swift-Qwen4-35B-A3B-FP8

# ThinkingCap-Qwen4-35B-A3B-NVFP4 (compressed-tensors NVFP4 + native NVFP4 MTP; add --draft Qwen/Qwen4-35B-A3B-FP8 to swap in the 1207 FP8 MTP head)
python scripts/bench_ab.py \
  --preset thinkingcap-nvfp4 \
  --model bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4

# NemoChonk-Nano-95B-A7B-Preview (MXFP4 + bundled depth=3 MTP, requires mistral_common>=1.13 and 16 GB+ VRAM / 64 GB+ RAM)
python scripts/bench_ab.py \
  --preset nemochonk-nano-95b \
  --model mistralai/NemoChonk-Nano-95B-A7B-Preview

# Inkling 2 Mini (DSpark)
python scripts/bench_ab.py \
  --preset inkling2 \
  --model thinkingmachines/Inkling-2-Mini \
  --pin-budget-gb 32
```

Add `--auto-slots-b` to also measure the extra slots freed by Track 1's pruned FP8 draft head + MLP FP8 (~189 to 235 MiB VRAM freed).

---

## 5. Manual Server Launch Commands

### Qwen4-35B-A3B-NVFP4 (Bundled `1207` MTP `k=4`, Single-Repo Default Winner)

`FREETOKEN_SPEC_PREDICTOR=auto` automatically inspects `--model`, `--speculative-algorithm`, `--profile` (default `default`; pass `--profile gnomon` or `FREETOKEN_PROFILE=gnomon` for `nvfp4_gnomon_v14_C_h8_d97_w512` on stock NVFP4 MTP or `fp8_gnomon_v15_C_h8_d97_w512` on FP8 MTP), and the checkpoint's expert quantization to download the matching predictor (`nvfp4_v9_C_ft_pair_g085_w512` for stock NVFP4 MTP, `v1_scratch` for ThinkingCap NVFP4, `v3_mtp_scratch_h8_w512` for FP8 MTP, `swift_v8c_ft_v3_w512` for Swift FP8, or `v3_h8_w512_base` for DFlash2):

```bash
export FREETOKEN_PIN_BUDGET_GB=44   # 44 for pinned PLE (64 GB+ RAM) or 24 for disk PLE (32 GB RAM)
export FREETOKEN_MTP_FP8=1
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
export FREETOKEN_NVFP4_SKIP_INACTIVE=1
export FREETOKEN_OVERLAP_RESIDENT=1
export FREETOKEN_SPEC_ROW_WEIGHT=1.0
export FREETOKEN_SPEC_FETCH_SCRATCH=4
export FREETOKEN_SPEC_SCRATCH_MIN_ROWS=2
export FREETOKEN_SPEC_MAX_FETCH=4
export FREETOKEN_SPEC_FETCH_FRAC=0.30
export FREETOKEN_SPEC_EMA_BLEND=0.0

python -m freetoken.cli serve \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 30255 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 \
  --memory-ratio 0.86 \
  --num-pages 384 --max-seq-len-override 24576 \
  --ple-backend auto --embed-weights host \
  --expert-load bounded --pretouch-host-banks \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 \
  --moe-demand-copy-stripes 16 \
  --moe-cache-scope unified --moe-cache-auto \
  --speculative-algorithm mtp --speculative-num-steps 4 \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

*(For **`Qwen/Qwen4-35B-A3B-FP8`** or **`ukisai/Swift-Qwen4-35B-A3B-FP8`**, swap `--model`, use `--speculative-num-steps 3`, set `FREETOKEN_PIN_BUDGET_GB=35` on Windows / `38` on Linux (`58` on 96-128 GB+ RAM), and omit `FREETOKEN_MTP_FP8=1` and `FREETOKEN_NVFP4_SKIP_INACTIVE=1`. For optional **DFlash2 `k=7`** on Math-heavy workloads, pass `--speculative-algorithm dflash --speculative-num-steps 7 --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2` with `FREETOKEN_DFLASH_PRUNE_VOCAB=1` and `FREETOKEN_DFLASH_MLP_FP8=1`; `FREETOKEN_SPEC_PREDICTOR=auto` selects the DFlash2 predictor automatically.)*

### NemoChonk-Nano-95B-A7B-Preview (MXFP4 + Bundled Depth=3 MTP, `64 GB+` RAM, Requires `mistral_common>=1.13`)

```bash
export FREETOKEN_PIN_BUDGET_GB=47   # reference 64 GB Windows host (unset on Linux)
export FREETOKEN_MTP_EXPERTS_CPU=1  # 16 GB tier (set 0 on 24/32 GB+ VRAM tiers)
export FREETOKEN_BANK_CUDA_ALLOC=1  # Native Windows WDDM cudaHostAlloc PCIe fix (opt-in on WSL2/Linux)
export FREETOKEN_SPARSE_PREFILL=1
export FREETOKEN_SPEC_PREDICTOR=auto
export FREETOKEN_SPEC_PREFETCH=0
export FREETOKEN_SPEC_STAGE=0
export FREETOKEN_SPEC_EVICT=1
export FREETOKEN_SPEC_EVICT_GLOBAL=1
export FREETOKEN_SPEC_EMA_ONLY=0
export FREETOKEN_SPEC_PREDICT_GRAPH=1
export FREETOKEN_SPEC_AFTER_GRAPH=1
export FREETOKEN_SPEC_TOKEN_GPU_TOPK=2048
export FREETOKEN_SPEC_CONF_STOP=0.0
export FREETOKEN_SPEC_CONF_MIN_ROWS=1
export FREETOKEN_SPEC_HYBRID_3WAY=1
export FREETOKEN_SPEC_ADMIT_GATE=1
export FREETOKEN_SPEC_ADMIT_MARGIN=0.0
export FREETOKEN_SPEC_VICTIM_QUEUE=1
export FREETOKEN_OVERLAP_RESIDENT=1
export FREETOKEN_SPEC_ROW_WEIGHT=1.0
export FREETOKEN_SPEC_FETCH_SCRATCH=4
export FREETOKEN_SPEC_SCRATCH_MIN_ROWS=2
export FREETOKEN_HYBRID_FETCH=recency
export FREETOKEN_SPEC_AUTO_SPLIT=0
export FREETOKEN_MTP_OFFLOAD_SLOTS=0
export FREETOKEN_CPU_MOE_RESERVE_HOST_CORES=0

# 16 GB VRAM (RTX 4080): fixed --moe-cache-size 1216, --moe-hybrid-max-fetch 2, --max-prefill-length 1536 (baseline default;
#   opt-in 16 GB turbo: --max-prefill-length 3072 + FREETOKEN_ML5_PREFILL_TILE=1024 + FREETOKEN_MTP_ROW_SELECT=1 + FREETOKEN_CRELU2_GROUPED_PREFILL=0;
#   tighter baseline: --max-prefill-length 1024 with TILE=0 ROW_SELECT=0 GROUPED=0), --num-pages 16384
# 24 GB / 32 GB VRAM (RTX 4090 / 5090): leave FREETOKEN_MTP_EXPERTS_CPU=0 (auto GPU-resident MTP),
#   use --moe-cache-auto, --max-prefill-length 4096, --moe-hybrid-max-fetch 3 (keep ROW_SELECT=0 and GROUPED=0 by default;
#   separate RTX 5090 WSL2 recipe uses --embed-weights gpu + FREETOKEN_PIN_BUDGET_GB=45, with opt-in GROUPED_PREFILL=1 and mf=6),
#   and raise --num-pages / --max-seq-len-override to 32768 (24 GB) or 65536 (32 GB).
# Plain Linux: omit FREETOKEN_PIN_BUDGET_GB (uncapped).
# Or generate exact flags + env automatically: python tools/predictor_cli.py serve-config --model nemochonk-nano-95b --vram 32
python -m freetoken.cli serve \
  --model mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 --port 30255 \
  --text-model-only --cache-type radix \
  --memory-ratio 0.86 \
  --num-pages 16384 --max-seq-len-override 16384 \
  --max-prefill-length 1536 --embed-weights host \
  --expert-load bounded --pretouch-host-banks \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 \
  --moe-cache-scope unified --moe-cache-size 1216 \
  --speculative-algorithm mtp --speculative-num-steps 3 \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --tool-call-parser mistral_large5 --reasoning-parser mistral
```

*(For zero-download hybrid eviction without a predictor file, unset `FREETOKEN_SPEC_PREDICTOR` and set `FREETOKEN_SPEC_EMA_ONLY=1 FREETOKEN_SPEC_EMA_DECAY=0.96`. On single-order GPU-only `--moe-strategy offload` (`PROMPTS_10`), `v3_premix_default_w256_d96` via `FREETOKEN_SPEC_PREDICTOR=auto` reaches `15.85 tok/s`, `+50.43%` vs. Plain LRU and `+5.70%` vs. pre-PR-#37 `default_v2_d96` with `10/10` normalized parity; pre-PR-#37 `default_v2_d96` remains preserved on HF for `--predictor` override.)*

### Inkling 2 Mini + DSpark (Augur `v17` + Track 1 Lossless)

```bash
export FREETOKEN_PIN_BUDGET_GB=32
export FREETOKEN_DSPARK_CUDAGRAPH=1
export FREETOKEN_SPEC_PREDICTOR=auto
export FREETOKEN_SPEC_ACCEPT_HEAD=auto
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
export FREETOKEN_SPEC_CONF_STOP=0.25
export FREETOKEN_SPEC_CONF_MIN_ROWS=2
# Track 1 (100% lossless)
export FREETOKEN_NVFP4_SKIP_INACTIVE=1
export FREETOKEN_OVERLAP_RESIDENT=1
export FREETOKEN_SPEC_ROW_WEIGHT=1.0
export FREETOKEN_SPEC_FETCH_SCRATCH=4
export FREETOKEN_SPEC_SCRATCH_MIN_ROWS=2
export FREETOKEN_SPEC_MAX_FETCH=4
export FREETOKEN_SPEC_FETCH_FRAC=0.30
export FREETOKEN_DSPARK_PRUNE_VOCAB=1
export FREETOKEN_DSPARK_MLP_FP8=1

python -m freetoken.cli serve \
  --model thinkingmachines/Inkling-2-Mini \
  --host 127.0.0.1 --port 30255 \
  --text-model-only --cache-type radix \
  --kv-cache-dtype fp8_per_token_head \
  --memory-ratio 0.86 \
  --num-pages 65536 --max-seq-len-override 65536 \
  --expert-load bounded --pretouch-host-banks \
  --moe-strategy hybrid --moe-hybrid-max-fetch 2 \
  --moe-cache-scope unified --moe-cache-auto \
  --embed-weights host \
  --speculative-algorithm dspark --speculative-num-steps 7 \
  --max-running-requests 1 --cuda-graph-max-bs 1 \
  --tool-call-parser inkling2
```

*(On Windows PowerShell, set the same variables with `$env:FREETOKEN_... = "..."` before running `python -m freetoken.cli serve ...`.)*

---

## 6. Benchmark Protocol (What to Measure & Report)

For quick local smoke checks on any user machine, run [`scripts/bench_ab.py`](scripts/bench_ab.py) (`12` greedy prompts, Plain LRU vs. Augur). For formal predictor/systems promotion confirmations on our RTX 4080 reference host, Augur uses **Suite v2** ([`docs/benchmark-protocol.md`](docs/benchmark-protocol.md)) via our separate Windows research runner (`bench_qwen4_phase4_278_win.py` and external fixtures outside this checkout): **Track A `Coding-102`** (`102` reqs / `90` sessions: OpenCode `24`, Pi `24`, Gnomon `24` synthetic fixed-trajectory turns across `12` 2-turn sessions, No-Harness `24`, Long-Coding-1024 `6`) as the primary metric, paired with **Track B `General-200`** (`100` Diverse Single + `100` Diverse Multi-Turn) as a **`>= -1.0%` non-regression guardrail** in a concurrent `Full-302` run (`scripts/bench_ab.py` does not implement Suite v2 `--suite` flags or host-specific probe ceilings).

1. **Wait for `/health`** to return ready and send 1 warmup request (`max_tokens=8`, `temperature=0.0`) before timing. On reference-host Suite v2 confirmations, also pass the pre-committed WDDM `probe_ttft` gate (`<= 3.55s` FP8, `<= 2.45s` NVFP4, max 2 attempts) and never discard a scored run.
2. **Keep decoding greedy** (`temperature=0.0`) so arms are comparable and canonical output SHA-256 + completion counts can be audited. Distinguish throughput from task success and output equivalence.
3. **Verify GPU returns to idle** between arms (`nvidia-smi`), match `--moe-cache-size` for pure ML A/B (or report both matched-slots and `--moe-cache-auto`), and on reference-host confirmations log 1 Hz telemetry, check `dc_uids_ok=True` across the scored UID range, and disclose any pre-flight deviation explicitly.
4. **Never report only peak single-request speed or a single pooled average.** Always report:
   - **Per-section & per-harness breakdown** (`Coding-102` primary + `opencode_holdout`, `pi`, `gnomon`, `noharness`, `long_coding_1024`; plus `General-200` guardrail when running `Full-302` / `legacy278`)
   - **Total decode tok/s** (`sum(completion_tokens) / sum(decode_seconds)`), **Median decode tok/s**, **E2E tok/s**, and **Total wall time (s)**
   - **Per-block ABBA deltas (B1 & B2)**, **within-block session-clustered 95% bootstrap CIs** (noted conditional on boots; per-harness CIs noted exploratory/unadjusted), and win counts (`W/N`)
   - **`dc/step`, `AL`, GPU VRAM used (MiB), hot GPU cache slots, and exact hash / completion-count parity**

### Standard Report Format (Give This Back to the User)

```markdown
### Augur Local Benchmark Result (Suite v2)
- **GPU / RAM / OS:** <GPU name> (<VRAM> GB, sm_XX) | <Host RAM> GB RAM | <Windows Native / WSL2 / Linux>
- **Model & Context:** <model> | <24k / 64k> | Hot GPU Cache: <N> slots | Commit: <sha>
- **Workload:** <Coding-102 / Full-302 / bench_ab 12-req>, temperature=0.0, <ABBA blocks & boot summary>

| Arm | Slots | VRAM (MiB) | Med / Tot Decode | E2E (Wall s) | `dc/step` / `AL` | Paired Delta `[95% CI]` (Wins, Parity) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline (`Plain LRU` / Default) | ... | ... | ... / ... | ... (...) | ... / ... | baseline |
| Challenger / Augur | ... | ... | ... / ... | ... (...) | ... / ... | +X.X% `[+A, +B]` (B1/B2, W/N wins, H/N hash) |

| Section / Harness (N reqs) | Baseline Tot | Challenger Tot | Delta `[Session 95% CI]` | Wins |
| :--- | :---: | :---: | :---: | :---: |
| **Coding-102** (OpenCode / Pi / Gnomon / NoH / Long) | ... | ... | +X.X% `[+A, +B]` | W/102 |
| **General-200 Guardrail** *(when run)* | ... | ... | +Y.Y% `[+C, +D]` *(gate `>= -1.0%`)* | W/200 |
```

---

## 7. Common Troubleshooting Checklist

- **`nvcc` missing or `< 13.0`:** Augur checks `nvcc >= 13.0` before JIT compilation. Install CUDA 13 (`conda install -c nvidia/label/cuda-13.0.0 cuda-nvcc cuda-cudart-dev`) and ensure its `bin/` directory is first on `PATH` (or set `CUDA_HOME`).
- **Native Windows VS 2026 MSVC 14.51 + CUDA 13.0.48 `cudafe++` `0xC0000005`:** If CUDA JIT compilation crashes inside `cudafe++` with access violation `0xC0000005` under Visual Studio 2026 Build Tools (MSVC 14.51), use Visual Studio 2022 Build Tools (MSVC 14.4x) or WSL2/Linux until NVIDIA updates `cudafe++` compatibility.
- **Sudden 2x to 5x slowdown on Windows/WSL2:** Check `nvidia-smi`. If `memory.used` is within ~300 MiB of total VRAM, Windows WDDM spilled buffers into system RAM. Lower `--memory-ratio` by `0.03` (e.g. `0.86` -> `0.83`) or set `--moe-cache-size` explicitly.
- **Out of host RAM or OOM killer during startup:** Lower `FREETOKEN_PIN_BUDGET_GB` (leave at least 8 to 12 GB unpinned for the OS).
- **Tool-call JSON truncation in agent demos:** Use `max_tokens >= 4096` (6144 recommended for full HTML/code writes) and validate JSON before appending `tool_calls`.
- **Comparing against another engine (e.g., Strata or llama.cpp):** Always verify decode tok/s against the engine's own server log when tool calls are present, because some servers buffer tool-call JSON into a single SSE chunk.
