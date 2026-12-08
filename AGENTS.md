# AGENTS.md: Setup & Benchmark Guide for Coding Agents

If a user asked you to clone, set up, and benchmark **Augur** on their NVIDIA GPU, follow this guide step by step. Do not guess flags or VRAM budgets. Always inspect the hardware first, pick the matching tier below, and run an apples-to-apples comparison (Plain LRU vs. Augur at the exact same VRAM and cache slot budget).

---

## 1. Check the Machine First

Run these read-only checks before downloading models or starting a server:

```bash
nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader
free -g
df -h .
nvcc --version || true
```

Record:
- **GPU model & total VRAM** (8 GB, 12 GB, 16 GB, 24 GB, 32 GB+)
- **Free VRAM right now** (on Windows + WSL2, desktop apps can hold 1 to 3 GB; if free VRAM is below 85% of total, either close heavy GPU apps or lower `--memory-ratio` to avoid slow WDDM shared-memory spill)
- **Host RAM** (need at least 32 GB RAM for Inkling 2 Mini offloading, 48 to 64 GB RAM for Qwen3.6-35B-A3B-FP8 or Qwen4-35B-A3B-NVFP4 with pinned PLE)
- **Disk space** (need ~25 GB free for Inkling 2 Mini, ~40 GB free for Qwen3.6-35B-A3B-FP8, ~45 GB free for Qwen4-35B-A3B-NVFP4 + DFlash2; on WSL2, put `HF_HUB_CACHE` on a spacious drive rather than a full `C:` drive)

Set `FREETOKEN_PIN_BUDGET_GB` safely based on available host RAM:
- 32 GB RAM: `FREETOKEN_PIN_BUDGET_GB=18`
- 48 GB RAM: `FREETOKEN_PIN_BUDGET_GB=26`
- 64 GB+ RAM: `FREETOKEN_PIN_BUDGET_GB=32` (use `44` for Qwen4-35B-A3B-NVFP4 with `--ple-backend pinned`)

---

## 2. Pick the Model & Flags by GPU VRAM

Augur speeds up **offloaded MoE models** (models whose experts do not all fit in VRAM). If the entire model already fits in VRAM, expert eviction has nothing to offload. Pick the tier that matches the user's GPU:

| GPU VRAM | Example Cards | Recommended Benchmark Model | Context (`--num-pages` / `--max-seq-len-override`) | Memory / Cache Flags | Augur Policy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **8 GB** | RTX 3060 Ti, 3070, 4060 | `thinkingmachines/Inkling-2-Mini` (20.2 GB, best default) **or** `Qwen/Qwen3.6-35B-A3B-FP8` (35.0 GB, `sm_89+` RTX 4060 + 48-64 GB RAM) | Inkling: `16384` (16k) or `24284` (24k)<br/>Qwen3.6: `8448` (8k) or `16384` (16k) | `--memory-ratio 0.84 --moe-cache-auto --embed-weights host` | **Inkling:** `v17` Eviction + Victim Queue + Admit Gate + SpecDec++ (`PREFETCH=0`)<br/>**Qwen3.6 FP8:** `v13` Eviction + Paced Prefetch + 3-Way CPU |
| **12 GB** | RTX 3060 12 GB, 4070, 4070 Super | `thinkingmachines/Inkling-2-Mini` (20.2 GB), `RadixArk/Qwen4-35B-A3B-NVFP4` (43.7 GB, 48-64 GB RAM), **or** `Qwen/Qwen3.6-35B-A3B-FP8` (35.0 GB, `sm_89+`, 48-64 GB RAM) | Inkling: `24284` (24k) or `65536` (64k)<br/>Qwen4: `--num-pages 384` (24k, `page_size=64`)<br/>Qwen3.6: `24448` (24k) | `--memory-ratio 0.86 --moe-cache-auto --embed-weights host` (Inkling strict 64k A/B: pin `--moe-cache-size 1000`; Qwen4 adds `--kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 --ple-backend pinned`) | **Inkling:** `v17` Eviction + Victim Queue + Admit Gate + SpecDec++ (`PREFETCH=0`)<br/>**Qwen4:** DFlash2 + `v3` Eviction + Track 1 Lossless (`conf_stop=0`, `PREFETCH=0`)<br/>**Qwen3.6 FP8:** `v13` Eviction + Paced Prefetch + 3-Way CPU |
| **16 GB** | RTX 4080, 4080 Super, 4060 Ti 16 GB, 5070 Ti | `RadixArk/Qwen4-35B-A3B-NVFP4` (43.7 GB, 24k), `thinkingmachines/Inkling-2-Mini` (24k or 64k), **or** `Qwen/Qwen3.6-35B-A3B-FP8` (35.0 GB, 24k) | Qwen4: `--num-pages 384` (24k, `page_size=64`)<br/>Inkling: `24284` or `65536`<br/>Qwen3.6: `24448` | `--memory-ratio 0.88 --moe-cache-auto --embed-weights host` (Qwen4 uses `--memory-ratio 0.86` on Win/WSL2 + `--kv-cache-dtype nvfp4 --qsa-indexer-dtype fp8 --ple-backend pinned`) | **Qwen4:** DFlash2 + `v3` Eviction + Track 1 Lossless (3-way NVFP4 overlap, row-aware `fetch_scratch`, pruned FP8 draft head + MLP FP8)<br/>**Inkling:** `v17` Eviction + Queue + Admit + SpecDec++ (`PREFETCH=0`)<br/>**Qwen3.6 FP8:** `v13` Eviction + Paced Prefetch + 3-Way CPU |
| **24 GB** | RTX 3090, 4090 | `RadixArk/Qwen4-35B-A3B-NVFP4` (43.7 GB) or `Qwen/Qwen3.6-35B-A3B-FP8` (35.0 GB) *(Inkling 2 Mini fits mostly in 24 GB VRAM already)* | Qwen4: `--num-pages 1024` (64k)<br/>Qwen3.6: `24448` or `65536` | `--memory-ratio 0.88 --moe-cache-auto --embed-weights host` | Qwen4: DFlash2 + `v3` Eviction + Track 1 Lossless \| Qwen3.6: `v13` Eviction + Paced Prefetch + 3-Way CPU |
| **32 GB+** | RTX 5090, A6000 48 GB | `RadixArk/Qwen4-35B-A3B-NVFP4` (128k) or `Qwen/Qwen3.6-35B-A3B-FP8` (64k-128k) | Qwen4: `--num-pages 2048` (128k)<br/>Qwen3.6: `65536` or `131072` | `--memory-ratio 0.88 --moe-cache-auto` | Qwen4: DFlash2 + `v3` Eviction + Track 1 Lossless \| Qwen3.6: `v13` Eviction + Paced Prefetch + 3-Way CPU |

**Honest note for 8 GB cards:** `Qwen/Qwen3.6-35B-A3B-FP8` has a `~4.1 GiB` non-cache GPU base (with `--embed-weights host` + DFlash2), leaving `~2.5-3.2 GiB` (`~800-1,050` expert slots) on an 8 GB `sm_89+` GPU such as an RTX 4060 (needs 48-64 GB host RAM). `RadixArk/Qwen4-35B-A3B-NVFP4` has a `~6.2 GiB` non-cache GPU base (including `754 MiB` DFlash2 + `0.61 GiB` linear state), which leaves almost no MoE cache headroom on 8 GB Windows/WSL2 and risks WDDM spill; use **12 GB+** for Qwen4 (or headless Linux with `--linear-state-cache-ratio 1.0` / smaller context if experimenting on 8 GB).

**Honest note for 24 GB+ cards:** Tell the user up front that `Inkling-2-Mini` (20.2 GB) mostly fits in 24 GB VRAM, so MoE cache eviction will show a much smaller delta there than on 8 to 16 GB cards. For 24 GB cards, benchmark `RadixArk/Qwen4-35B-A3B-NVFP4` (43.7 GB) or `Qwen/Qwen3.6-35B-A3B-FP8` (35.0 GB) so offloading is actually exercised.

---

## 3. Exact Server Launch Commands

### Inkling 2 Mini: Arm A (Plain LRU Baseline)

```bash
export CUDA_VISIBLE_DEVICES=0
export FREETOKEN_PIN_BUDGET_GB=32
export FREETOKEN_DSPARK_CUDAGRAPH=1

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

### Inkling 2 Mini: Arm B (Augur Full)

Use the **exact same command as Arm A**, adding only these environment variables (`auto` automatically downloads & caches the matching pretrained predictor and acceptance head from Hugging Face, or pass `hf://<org>/<repo>/<file.pt>` / a local `.pt` path):

```bash
export FREETOKEN_SPEC_PREDICTOR=auto
export FREETOKEN_SPEC_ACCEPT_HEAD=auto
export FREETOKEN_SPEC_PREFETCH=0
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
```

**Important for fair A/B tests:** Check the startup log line `MoE slot pools: ... slots` for both Arm A and Arm B. If free VRAM fluctuated between runs, pass an explicit `--moe-cache-size N` (matching Arm A's auto slot count) to both arms so both have the exact same GPU expert capacity.

---

## 4. Benchmark Protocol (What to Measure & Report)

1. **Wait for `/health`** to return ready, then send 1 tiny warmup request (`max_tokens=8`, `temperature=0.0`) so CUDA graphs and JIT kernels are compiled before timing starts.
2. **Keep decoding greedy** (`temperature=0.0`) so both arms generate comparable outputs and you can verify lossless output quality.
3. **Run the benchmark suite** (e.g. 20 to 36 real coding/agent prompts, or the repo's built-in harness replay script) against Arm A (Plain LRU), stop the server cleanly, verify GPU memory returns to idle via `nvidia-smi`, then run the exact same suite against Arm B (Augur Full).
4. **Never report only peak single-request speed.** Report:
   - **Median decode tok/s** and **Total decode tok/s** (`sum(completion_tokens) / sum(decode_seconds)`)
   - **End-to-end tok/s** and **Total wall time (s)** (includes prefill / TTFT)
   - **Paired speedup and 95% bootstrap CI** (Arm B vs. Arm A on the same requests, plus win count e.g. `33/36`)
   - **GPU VRAM used (MiB)** and **Hot GPU cache slots** (e.g. `1,606 / 3,072`)

### Standard Report Format (Give This Back to the User)

```markdown
### Augur Local Benchmark Result
- **GPU / RAM:** <GPU name> (<VRAM> GB, sm_XX) | <Host RAM> GB RAM | <OS / WSL2>
- **Model & Context:** <model> | <24k / 64k> | Hot GPU Cache: <N>/3,072 experts (<pct>%)
- **Workload:** <suite name, N requests, temperature=0.0>

| Arm | VRAM (MiB) | Med Decode (tok/s) | Tot Decode (tok/s) | E2E (tok/s) | Wall (s) | Delta vs. LRU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain LRU (Engine Only) | ... | ... | ... | ... | ... | baseline |
| Augur Full (Learned) | ... | ... | ... | ... | ... | +X.X% [CI] (W/N wins) |
```

---

## 5. Optional: Train a Predictor on the User's Own Traces (~30s)

If the user uses a different coding harness, language, or LoRA adapter and wants to adapt Augur to their own traffic:
1. Run the server with trace capture enabled during normal coding sessions (disk-capped, zero impact on output quality).
2. Fine-tune the cache predictor and `310 KB` acceptance head on the captured traces (takes ~30 seconds on one consumer GPU).
3. Re-run the exact Step 4 A/B comparison on held-out requests from the user's workload. Only keep the new checkpoint if it beats Plain LRU on the held-out split.

---

## 6. Common Troubleshooting Checklist

- **Sudden 2x to 5x slowdown on Windows/WSL2:** Check `nvidia-smi`. If `memory.used` is within ~300 MiB of total VRAM, Windows WDDM spilled buffers into system RAM. Lower `--memory-ratio` by `0.03` (e.g. `0.88` -> `0.85`) or set `--moe-cache-size` explicitly.
- **Out of host RAM or OOM killer during startup:** Lower `FREETOKEN_PIN_BUDGET_GB` (leave at least 8 to 12 GB unpinned for the OS and WSL2).
- **Tool-call JSON truncation in agent demos:** Use `max_tokens >= 4096` (6144 recommended for full HTML/code writes) and validate JSON before appending `tool_calls` to conversation history.
- **Comparing against another engine (e.g., Strata or llama.cpp):** Always verify decode tok/s against the engine's own server log when tool calls are present, because some servers buffer tool-call JSON into a single SSE chunk (which inflates client-side SSE decode timing).
