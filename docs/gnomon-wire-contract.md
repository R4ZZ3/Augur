# Gnomon x Augur HTTP/SSE Wire Contract & Auto-PLE Specification

This document defines the wire contract between **Augur (FreeToken)** (`POST /v1/chat/completions`) and **Gnomon** (`gnomonharness`, e.g. `prompt_loop.ts`), plus the engine-level `--ple-backend auto` memory selection policy.

## 1. SSE Keep-Alive Frames

Long multi-turn agentic prompts (16k-32k context) can spend several seconds in prefill before emitting the first completion token. To prevent HTTP client or proxy idle timeouts during long prefills or waits, Augur emits standard SSE comment frames on streaming `/v1/chat/completions` responses:

```text
: keep-alive

```

- **Configuration:** Controlled by `FREETOKEN_SSE_KEEPALIVE_S` (default `5.0` seconds). Setting `FREETOKEN_SSE_KEEPALIVE_S=0` (or any value `<= 0`) disables keep-alive pings.
- **SSE Compliance:** Comment lines starting with `:` are ignored by all RFC-compliant EventSource / SSE parsers and never corrupt JSON `data:` chunks, tool-call deltas, or `finish_reason`.
- **Stream Headers:** Streaming responses include `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
- **Cancellation Safety:** Keep-alive waiting uses a non-cancelling pending task around `events.__anext__()` so timeouts never cancel the underlying generator; client disconnect cleanly cancels the pending task and closes the event stream.

## 2. Request Headers & Parameters

| Header / Field | Direction | Behavior |
|---|---|---|
| `x-session-id` (fallbacks: `x-engine-session-id`, `x-augur-session-id`, `x-opencode-session`) | Client -> Augur | Optional session correlation ID. Sanitized to `[A-Za-z0-9._:/-]` (max 128 chars; CR/LF and unsafe chars stripped) and echoed as `x-augur-session-id` and `augur_telemetry.session_id`. |
| `x-gnomon-cache-priority` (aliases: `x-augur-cache-priority`, `x-cache-priority`) | Client -> Augur | Optional hint validated strictly against `pin` or `ephemeral` (unknown values ignored; precedence `x-gnomon-*` > `x-augur-*` > generic). When supplied and valid, echoed as `x-augur-cache-priority` and `augur_telemetry.cache_priority` (omitted otherwise). Requests tagged `ephemeral` can still read already-in-VRAM warm prefixes for free, but bypass prefix-cache insertion on `radix`, `hybrid_radix`, and `swa_radix`, skip cold NVMe prefix promotion, skip tool-call GDN snapshot copies, and keep `SpecRouteHooks` session EMA isolated. General requests without `ephemeral` are completely unaffected. |
| `x-gnomon-phase` (aliases: `x-augur-agent-phase`, `x-agent-phase`) | Client -> Augur | Optional agent phase hint validated strictly against `explore`, `plan`, `edit`, or `verify` (unknown values ignored; precedence `x-gnomon-*` > `x-augur-*` > generic). When supplied and valid, echoed as `x-augur-agent-phase` and `augur_telemetry.agent_phase` (omitted otherwise). |
| `x-gnomon-compute-budget` (aliases: `x-augur-compute-budget`, `x-compute-budget`) | Client -> Augur | Optional ETP v1 compute-budget hint validated strictly against `low`, `standard`, or `high` (unknown values ignored; precedence `x-gnomon-*` > `x-augur-*` > generic). Currently echo-only: when supplied and valid, echoed as `x-augur-compute-budget` (start + response headers) and `augur_telemetry.compute_budget` (omitted otherwise). |
| `reasoning_effort` | Client -> Augur | Standard OpenAI effort field (`none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh`). Maps cleanly onto the model's `enable_thinking` chat-template toggle. |
| `stream_options.include_usage` | Client -> Augur | Recommended `true` on streaming calls so token usage and `augur_telemetry` ride cleanly on the dedicated final summary chunk before `data: [DONE]`. |

## 3. Server Flags for Full Telemetry

To preserve FreeToken's multi-tenant privacy defaults, prefix-cache hit ratios and per-request timing/MoE counters remain gated behind explicit server opt-in flags:

```bash
python -m freetoken.cli serve \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --ple-backend auto \
  --moe-demand-copy-stripes 16 \
  --enable-cache-report \
  --enable-timings-report
```

- Without `--enable-cache-report`, `cache_hit_ratio` is `null` and `x-augur-cache-hit-ratio` is omitted.
- Without `--enable-timings-report`, `prefill_ms`, `decode_tps`, `spec_accept_rate`, and `moe_demand_copies_per_step` are `null` and their corresponding `x-augur-*` headers are omitted.
- `kv_used_pct`, `moe_slots`, and `session_id` (when supplied) are always reported.
- `--moe-demand-copy-stripes 16` enables `StripedDemandHooks` even without an expert predictor (Plain LRU), ensuring `moe_demand_copies_per_step` is populated on both LRU and predictor runs in single-request mode.

## 4. Response Headers (`x-augur-*`)

Because HTTP response headers are flushed before the first SSE chunk, streaming responses expose start-of-stream capacity/session headers while post-turn metrics ride in the final SSE JSON chunk. Non-streamed responses expose the complete header set plus the same JSON `augur_telemetry` block.

### Start-of-Stream Headers (SSE Responses)

| Header | Example | Description |
|---|---|---|
| `x-augur-session-id` | `gnomon-sess_01` | Sanitized echo of incoming `x-session-id` (omitted if absent or empty after sanitization). |
| `x-augur-kv-used-pct` | `30.00` | Latest reported KV page pool occupancy (%) from `StatsTracker` (may be `0.00` before the first batch or stale between turns). |
| `x-augur-kv-status` | `ok` | Early-warning KV pressure tier (`ok`, `pressure`, `critical`) derived from `FREETOKEN_KV_PRESSURE_PCT` (default `80.0`) and `FREETOKEN_KV_CRITICAL_PCT` (default `95.0`). |
| `x-augur-moe-slots` | `2150` | Active unified GPU MoE expert cache slot count (`0` for dense models). |

### Response Headers (Non-Streamed Responses Only)

Non-streamed responses return a single final header set (no separate start-of-stream value):

| Header | Example | Gate / Notes |
|---|---|---|
| `x-augur-session-id` | `gnomon-sess_01` | Sanitized echo of incoming `x-session-id` (omitted if absent or empty). |
| `x-augur-moe-slots` | `2150` | Active unified GPU MoE expert cache slot count (`0` for dense models). |
| `x-augur-cache-hit-ratio` | `0.8125` | Requires `--enable-cache-report`. |
| `x-augur-prefill-ms` | `125.40` | Requires `--enable-timings-report`. |
| `x-augur-decode-tps` | `64.20` | Requires `--enable-timings-report`. |
| `x-augur-spec-accept-rate` | `0.7500` | Requires `--enable-timings-report`; omitted when speculative decoding is inactive. |
| `x-augur-mean-entropy` | `0.8423` | Optional; requires `--enable-timings-report` and `FREETOKEN_REPORT_ENTROPY=1` (default `0`, raw-logit `T=1.0` Shannon entropy in nats; omitted when unset/absent). |
| `x-augur-max-entropy` | `1.9250` | Optional; requires `--enable-timings-report` and `FREETOKEN_REPORT_ENTROPY=1` (default `0`, peak per-committed-token raw-logit `T=1.0` Shannon entropy in nats; omitted when unset/absent). |
| `x-augur-compute-budget` | `low` | Optional echo of incoming `x-gnomon-compute-budget` (`low`, `standard`, or `high`; omitted when absent or invalid). |
| `x-augur-kv-used-pct` | `42.50` | Pre-free batch KV occupancy (%) at turn completion. |
| `x-augur-moe-demand-copies-per-step` | `18.250` | Requires `--enable-timings-report` and `--max-running-requests 1`; omitted on dense, multi-pool, or `max_running_requests > 1` configurations. |

## 5. End-of-Turn JSON Schema (`augur_telemetry`)

- **Streaming (`stream=true`, `stream_options.include_usage=true`):** Attached once on the final usage chunk (`choices: []`) immediately before `data: [DONE]`.
- **Streaming (`stream=true`, `include_usage=false`):** Attached once on the terminal `finish_reason` chunk.
- **Non-Streamed (`stream=false`):** Attached at the top level of the `chat.completion` JSON body.

```json
{
  "augur_telemetry": {
    "cache_hit_ratio": 0.8125,
    "prefill_ms": 125.4,
    "decode_tps": 64.2,
    "spec_accept_rate": 0.75,
    "kv_used_pct": 42.5,
    "kv_status": "ok",
    "moe_demand_copies_per_step": 18.25,
    "moe_slots": 2150,
    "session_id": "gnomon-sess_01"
  }
}
```

### Field Definitions

- `cache_hit_ratio` (`number | null`): Prefix KV cache hit fraction in `[0.0, 1.0]` computed as `cache_n / (cache_n + prompt_n)`. Gated on `--enable-cache-report`.
- `prefill_ms` (`number | null`): Scheduler prefill duration in milliseconds (`prompt_ms`). Gated on `--enable-timings-report`.
- `decode_tps` (`number | null`): Steady-state decode speed in tokens/sec (`1000 * max(predicted_n - 1, 0) / predicted_ms`). Gated on `--enable-timings-report`.
- `spec_accept_rate` (`number | null`): Fraction of proposed speculative draft tokens accepted (`draft_n_accepted / draft_n`), or `null` when speculative decoding is off. Gated on `--enable-timings-report`.
- `kv_used_pct` (`number`): Pre-free batch KV page pool occupancy percentage (`0.0` to `100.0`) captured immediately before finished-request pages are released. Useful as an early compaction signal for `prompt_loop.ts`.
- `kv_status` (`"ok" | "pressure" | "critical"`): Engine-calibrated KV pressure tier (`>= FREETOKEN_KV_PRESSURE_PCT` -> `"pressure"`, default `80.0`; `>= FREETOKEN_KV_CRITICAL_PCT` -> `"critical"`, default `95.0`). Lets client harnesses compact or escalate before hitting `100.0%` KV saturation without hardcoding VRAM-specific thresholds.
- `moe_demand_copies_per_step` (`number | null`): Mean GPU demand-copy misses per verify/decode step on supported single-request offload paths (`--max-running-requests 1`, single-pool cache), or `null` when unavailable (dense model, multi-pool bypass, `--max-running-requests > 1`, or `--moe-demand-copy-stripes 0` without a predictor). Gated on `--enable-timings-report`.
- `moe_slots` (`integer`): Active GPU MoE expert cache slot capacity.
- `mean_entropy` (`number`, optional): Present only when `--enable-timings-report` is enabled and `FREETOKEN_REPORT_ENTROPY=1` (default `0`) populates a finite non-negative `timings["mean_entropy"]` (mean per-committed-token raw-logit `T=1.0` Shannon entropy in nats; omitted when disabled, `None`, `NaN`, or `±Inf` so default clients stay unchanged).
- `max_entropy` (`number`, optional): Present only when `--enable-timings-report` is enabled and `FREETOKEN_REPORT_ENTROPY=1` (default `0`) populates a finite non-negative `timings["max_entropy"]` (peak per-committed-token raw-logit `T=1.0` Shannon entropy in nats across both plain decode and speculative verify steps; omitted when disabled so default clients stay unchanged).
- `compute_budget` (`string`, optional): Present only when a valid `x-gnomon-compute-budget` (`low`, `standard`, or `high`) header was supplied.
- `session_id` (`string`, optional): Present only when a valid `x-session-id` header was supplied.

### Readiness Probe (`GET /ready`)

`GET /ready` provides a lightweight readiness probe for client harnesses and orchestrators (exempt from `--api-key` and suppressed from default uvicorn access logs alongside `GET /health`):

- **`200 OK`:** `{"ready": true, "state": "serving", "model": "<served_model_name>"}` when `fatal_error` is unset and `maintenance_state == "serving"`.
- **`503 Service Unavailable`:** `{"ready": false, "state": "error"}` if `fatal_error` is set, or `{"ready": false, "state": "<maintenance_state>"}` while loading/rebuilding/draining.

## 6. Engine-Level `--ple-backend auto` Policy

`--ple-backend auto` is the default for Qwen4 per-layer embedding (PLE) tables (explicit `--ple-backend pinned` or `--ple-backend disk` always overrides).

At model load time, `resolve_ple_backend()` inspects:
1. Live host RAM (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` on Linux).
2. Estimated host expert-bank footprint from the resolved checkpoint directory's shard sizes minus PLE and dense GPU weights (supporting both local directories and HF repo IDs resolved to local cache snapshots).
3. Host page-locked (pinned) memory cap (`FREETOKEN_PIN_BUDGET_GB` if set, else 55% of physical RAM on Native Windows, 40% on WSL2, or uncapped on plain Linux).

Selection rule:
- **`pinned` (full RAM):** Selected only when BOTH `avail_ram >= est_experts + PLE + 1 GiB embed + 8 GiB OS headroom` AND `est_experts + PLE <= pin_budget`.
  - Whether a given 64 GB or 128 GB machine picks `pinned` or `disk` depends on live available host RAM and the platform pin cap at startup (for example, a 128 GB workstation with ~110 GiB available RAM qualifies `pinned` for both Qwen4-NVFP4 and Qwen4-FP8).
- **`disk` (direct NVMe streaming):** Selected whenever live available RAM or the platform pin budget cannot safely hold both estimated expert banks and PLE.
  - On NVFP4-sized checkpoints (`est_experts < 25 GiB`) with `>= 30 GiB` total RAM and `>= 26 GiB` available RAM, `auto` enables a `2048 MiB` Hot-PLE RAM cache unless `FREETOKEN_PLE_CACHE_MB` is explicitly set (including `FREETOKEN_PLE_CACHE_MB=0` to disable).
  - On Qwen4-FP8 (`est_experts=33.0 GiB`, `PLE=19.1 GiB`, `ram_need=61.0 GiB`, `pin_need=52.0 GiB`) on 64 GB Windows (`35.0 GiB` pin cap), `auto` selects `disk` with `hot_cache_mb=0` so host RAM stays dedicated to pinned FP8 expert banks.

Actual startup log observed on Native Windows 64 GB RAM serving `Qwen/Qwen4-35B-A3B-FP8`:

```text
PLE backend auto-selected: disk (avail=48.1 GiB vs ram_need=61.0 GiB; pin_need=52.0 GiB vs pin_cap=35.0 GiB; experts=33.0 GiB, PLE=19.1 GiB, hot_cache_mb=0)
```

## 7. Qwen4 `reasoning_effort` Stability & Radix KV Reuse

For multi-turn coding agents (such as `gnomonharness`) relying on warm radix KV prefix reuse across 16k+ token sessions, **pin `reasoning_effort` per session** rather than toggling effort mid-session.

- **Rendered Prompt Equivalence Classes (tested Qwen4 chat template & prompts):** Probing rendered token IDs across `absent`, `none`, `off`, `low`, `medium`, `high`, and `xhigh` on `Qwen/Qwen4-35B-A3B-FP8` collapses into **4 distinct rendered classes**:
  1. `off` (`none` / `off`)
  2. `low`
  3. `high` (`absent` / `medium` / `high`)
  4. `xhigh`
- **Token-9 Prefix Invalidation:** On the tested Qwen4 chat template and prompts, switching `reasoning_effort` between distinct classes changes the rendered system prompt at **token index 9**, invalidating the downstream radix KV prefix cache.
- **Measured Warm-Prefix Cost (Fixed-Trajectory Diagnostic, `Qwen4-FP8`, `2,150` slots):** On ~15.9k warm contexts (`n=2` per condition per Block 2 arm), steady `high -> high` averaged `15,829.5` shared prefix tokens with `15,776` cached (`99.38%`), whereas switching `high -> low/off` dropped to `9` shared tokens and `0` cached (`0.0%`), increasing median prefill duration by **`4,845.2` to `5,027.5 ms`** (`+4.85 to +5.03 s` rounded).
- **Client Recommendation:** Keep `reasoning_effort` constant for the lifetime of a warm multi-turn session. Only change effort at natural cold-prefix boundaries (new session or immediately after context compaction).

## 8. Gnomon vs. General Activation Boundary

All ETP v1 / Gnomon extensions are strictly opt-in so standard OpenAI/Anthropic/general clients see zero behavior or wire-format regressions:

- **Header-gated per request:** `cache_priority`, `agent_phase`, and `compute_budget` activate and echo ONLY when explicitly sent in request headers (`x-gnomon-*` > `x-augur-*` > generic) with valid allowlisted values. Absent or unrecognized values are omitted from headers, `augur_telemetry`, and engine routing.
- **Env-gated telemetry:** `mean_entropy` and `max_entropy` require `FREETOKEN_REPORT_ENTROPY=1` (default `0`) plus `--enable-timings-report`; when unset, zero entropy math runs and neither field is emitted.
- **Cache isolation:** `ephemeral` KV bypass (radix, hybrid-radix, SWA-radix, NVMe restore skip, tool-call GDN snapshot skip, and `SpecRouteHooks` session EMA isolation) triggers ONLY for requests tagged `cache_priority="ephemeral"`. General requests without `ephemeral` retain full prefix caching and NVMe restore behavior.
