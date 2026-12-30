from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import math
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from freetoken.core import SamplingParams
from freetoken.message import TokenizeMsg
from freetoken.tokenizer.effort import EFFORT_SCALE, KNOWN_REASONING_EFFORTS

from .api_models import (
    ChatCompletionRequest,
    CompletionRequest,
    ModelCard,
    ModelList,
    ToolChoiceObject,
)
from .function_call_parser import ToolCallItem
from .request_logger import log_request
from .generation import (
    BACKEND_FAILED,
    DEFAULT_MAX_OUTPUT_TOKENS,
    ContentDelta,
    GenDone,
    GenerationError,
    GenSpec,
    GenUsage,
    ReasoningDelta,
    ToolCallArgsDelta,
    ToolCallsDelta,
    ToolCallStart,
    generate_events,
    generate_full,
    prerender_error,
    render_messages,
    resolve_sampling,
    timings_block,
    submit_generation,
)

#: The wire superset plus "off", DeepSeek's disable synonym that
#: effort_toggle_kwargs has always honored.
_ACCEPTED_EFFORTS = (*KNOWN_REASONING_EFFORTS, "off")
_SESSION_ID_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._:/-]")
_SESSION_ID_VALID_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_SSE_KEEPALIVE_FRAME = b": keep-alive\n\n"


def _sse_keepalive_interval() -> float:
    raw = os.environ.get("FREETOKEN_SSE_KEEPALIVE_S", "5.0").strip()
    try:
        return float(raw)
    except ValueError:
        return 5.0


def _sanitize_session_id(raw: str | None) -> str | None:
    """Telemetry-safe header sanitization (never used as a session-state identity key)."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = _SESSION_ID_UNSAFE_RE.sub("", raw.strip())[:128]
    return cleaned or None


def _validate_session_id(raw: str | None) -> str | None:
    """Strict exact session-state identity contract shared by admission and DELETE.

    Rejects empty, padded, overlong (>128 chars), or out-of-charset keys instead of stripping or
    truncating them into another session's key.
    """
    if not raw or not isinstance(raw, str):
        return None
    if not _SESSION_ID_VALID_RE.fullmatch(raw):
        return None
    return raw


def _kv_thresholds() -> tuple[float, float]:
    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            v = float(raw)
            return v if 0.0 < v <= 100.0 else default
        except ValueError:
            return default

    pressure = _env_float("FREETOKEN_KV_PRESSURE_PCT", 80.0)
    critical = _env_float("FREETOKEN_KV_CRITICAL_PCT", 95.0)
    if critical < pressure:
        critical = pressure
    return pressure, critical


def _kv_status(kv_used_pct: float) -> str:
    pressure, critical = _kv_thresholds()
    if kv_used_pct >= critical:
        return "critical"
    if kv_used_pct >= pressure:
        return "pressure"
    return "ok"


_VALID_CACHE_PRIORITIES = frozenset(("pin", "ephemeral"))
_VALID_AGENT_PHASES = frozenset(("explore", "plan", "edit", "verify"))
_VALID_COMPUTE_BUDGETS = frozenset(("low", "standard", "high"))


def _extract_session_id(request: Request | None) -> str | None:
    if request is None:
        return None
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    return (
        _sanitize_session_id(headers.get("x-session-id"))
        or _sanitize_session_id(headers.get("x-engine-session-id"))
        or _sanitize_session_id(headers.get("x-augur-session-id"))
        or _sanitize_session_id(headers.get("x-opencode-session"))
    )


def _extract_session_state_id(request: Request | None) -> str | None:
    """Extract an exact validated session-state key for DecodeHooks (no aliasing)."""
    if request is None:
        return None
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    for header_name in ("x-session-id", "x-engine-session-id", "x-augur-session-id", "x-opencode-session"):
        raw = headers.get(header_name)
        if isinstance(raw, str) and raw != "":
            # First non-empty session header decides: if invalid/padded/overlong, return None
            # rather than silently falling back to or aliasing another key.
            return _validate_session_id(raw)
    return None


def _extract_cache_priority(request: Request | None) -> str | None:
    if request is None:
        return None
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    for header_name in ("x-gnomon-cache-priority", "x-augur-cache-priority", "x-cache-priority"):
        raw = headers.get(header_name)
        if isinstance(raw, str):
            val = raw.strip().lower()
            if val in _VALID_CACHE_PRIORITIES:
                return val
    return None


def _extract_agent_phase(request: Request | None) -> str | None:
    if request is None:
        return None
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    for header_name in ("x-gnomon-phase", "x-augur-agent-phase", "x-agent-phase"):
        raw = headers.get(header_name)
        if isinstance(raw, str):
            val = raw.strip().lower()
            if val in _VALID_AGENT_PHASES:
                return val
    return None


def _extract_compute_budget(request: Request | None) -> str | None:
    if request is None:
        return None
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    for header_name in ("x-gnomon-compute-budget", "x-augur-compute-budget", "x-compute-budget"):
        raw = headers.get(header_name)
        if isinstance(raw, str):
            val = raw.strip().lower()
            if val in _VALID_COMPUTE_BUDGETS:
                return val
    return None


def _state_moe_slots(state: Any) -> int:
    last = getattr(state, "last_rebuild", None) or {}
    if last.get("moe_cache_size") is not None:
        return int(last["moe_cache_size"])
    pools = getattr(state, "cache_pools", None) or {}
    if pools.get("moe_cache_size"):
        return int(pools["moe_cache_size"])
    config = getattr(state, "config", None)
    if config is None:
        return 0
    try:
        from .model_meta import moe_cache_size as configured_moe_cache_size

        return int(configured_moe_cache_size(config) or 0)
    except Exception:
        val = getattr(config, "moe_cache_size", 0)
        return int(val) if isinstance(val, int) and val > 0 else 0


def _state_kv_used_pct(state: Any) -> float:
    stats = getattr(state, "stats", None)
    if stats is None:
        return 0.0
    total = int(getattr(stats, "kv_total_pages", 0) or 0)
    used = int(getattr(stats, "kv_used_pages", 0) or 0)
    if total <= 0:
        return 0.0
    return round(100.0 * used / total, 2)


def _state_queue_depth(state: Any) -> int:
    stats = getattr(state, "stats", None)
    if stats is not None:
        waiting = getattr(stats, "waiting_requests", None)
        if isinstance(waiting, int) and waiting >= 0:
            return waiting
    ack_map = getattr(state, "ack_map", None)
    if isinstance(ack_map, dict):
        config = getattr(state, "config", None)
        max_running = int(getattr(config, "max_running_req", 1) or 1)
        return max(0, len(ack_map) - max(1, max_running))
    return 0


def _augur_start_headers(state: Any, request: Request | None) -> dict[str, str]:
    kv_pct = _state_kv_used_pct(state)
    headers: dict[str, str] = {
        "x-augur-kv-used-pct": f"{kv_pct:.2f}",
        "x-augur-kv-status": _kv_status(kv_pct),
        "x-augur-moe-slots": str(_state_moe_slots(state)),
        "x-augur-queue-depth": str(_state_queue_depth(state)),
    }
    session_id = _extract_session_id(request)
    if session_id is not None:
        headers["x-augur-session-id"] = session_id
    cache_priority = _extract_cache_priority(request)
    if cache_priority is not None:
        headers["x-augur-cache-priority"] = cache_priority
    agent_phase = _extract_agent_phase(request)
    if agent_phase is not None:
        headers["x-augur-agent-phase"] = agent_phase
    compute_budget = _extract_compute_budget(request)
    if compute_budget is not None:
        headers["x-augur-compute-budget"] = compute_budget
    return headers


def _build_augur_telemetry(
    state: Any,
    timings: dict[str, Any] | None,
    prompt_tokens: int,
    cached_tokens: int,
    session_id: str | None = None,
    *,
    cache_priority: str | None = None,
    agent_phase: str | None = None,
    compute_budget: str | None = None,
) -> dict[str, Any]:
    config = getattr(state, "config", None) if state is not None else None
    cache_report = bool(getattr(config, "enable_cache_report", False))
    timings_report = bool(getattr(config, "enable_timings_report", False))

    cache_hit_ratio: float | None = None
    prefill_ms: float | None = None
    decode_tps: float | None = None
    spec_accept_rate: float | None = None
    kv_used_pct = _state_kv_used_pct(state)
    moe_dc: float | None = None
    queue_ms: float | None = None
    mean_entropy: float | None = None
    max_entropy: float | None = None
    queue_depth = _state_queue_depth(state)

    if cache_report:
        cache_hit_ratio = 0.0
        if timings is not None:
            t_cache = int(timings.get("cache_n", 0) or 0)
            t_prompt = int(timings.get("prompt_n", 0) or 0)
            total_prompt = t_cache + t_prompt
            if total_prompt > 0:
                cache_hit_ratio = round(max(0.0, min(1.0, t_cache / total_prompt)), 4)
            elif prompt_tokens > 0:
                cache_hit_ratio = round(max(0.0, min(1.0, cached_tokens / prompt_tokens)), 4)
        elif prompt_tokens > 0:
            cache_hit_ratio = round(max(0.0, min(1.0, cached_tokens / prompt_tokens)), 4)

    if timings is not None:
        if timings.get("kv_used_pct") is not None:
            kv_used_pct = round(float(timings["kv_used_pct"]), 2)
        if timings_report:
            prefill_ms = round(float(timings.get("prompt_ms", 0.0) or 0.0), 2)
            predicted_n = int(timings.get("predicted_n", 0) or 0)
            predicted_ms = float(timings.get("predicted_ms", 0.0) or 0.0)
            gen_steps = max(predicted_n - 1, 0)
            decode_tps = round(1e3 * gen_steps / predicted_ms, 2) if (predicted_ms > 0.0 and gen_steps > 0) else 0.0
            draft_n = int(timings.get("draft_n", 0) or 0)
            if draft_n > 0:
                draft_acc = int(timings.get("draft_n_accepted", 0) or 0)
                spec_accept_rate = round(max(0.0, min(1.0, draft_acc / draft_n)), 4)
            if timings.get("moe_demand_copies_per_step") is not None:
                moe_dc = round(float(timings["moe_demand_copies_per_step"]), 3)
            if timings.get("queue_ms") is not None:
                queue_ms = round(float(timings["queue_ms"]), 2)
            if timings.get("mean_entropy") is not None:
                val = float(timings["mean_entropy"])
                if math.isfinite(val) and val >= 0.0:
                    mean_entropy = round(val, 4)
            if timings.get("max_entropy") is not None:
                val = float(timings["max_entropy"])
                if math.isfinite(val) and val >= 0.0:
                    max_entropy = round(val, 4)

    telemetry: dict[str, Any] = {
        "cache_hit_ratio": cache_hit_ratio,
        "prefill_ms": prefill_ms,
        "decode_tps": decode_tps,
        "spec_accept_rate": spec_accept_rate,
        "kv_used_pct": kv_used_pct,
        "kv_status": _kv_status(kv_used_pct),
        "moe_demand_copies_per_step": moe_dc,
        "moe_slots": _state_moe_slots(state),
        "queue_depth": queue_depth,
        "queue_ms": queue_ms,
    }
    if mean_entropy is not None:
        telemetry["mean_entropy"] = mean_entropy
    if max_entropy is not None:
        telemetry["max_entropy"] = max_entropy
    if session_id is not None:
        telemetry["session_id"] = session_id
    if cache_priority in _VALID_CACHE_PRIORITIES:
        telemetry["cache_priority"] = cache_priority
    if agent_phase in _VALID_AGENT_PHASES:
        telemetry["agent_phase"] = agent_phase
    if compute_budget in _VALID_COMPUTE_BUDGETS:
        telemetry["compute_budget"] = compute_budget
    return telemetry


def _augur_response_headers(
    start_headers: dict[str, str],
    telemetry: dict[str, Any],
) -> dict[str, str]:
    headers = dict(start_headers)
    headers["x-augur-kv-used-pct"] = f"{telemetry['kv_used_pct']:.2f}"
    headers["x-augur-kv-status"] = str(telemetry.get("kv_status", _kv_status(float(telemetry["kv_used_pct"]))))
    if telemetry.get("cache_hit_ratio") is not None:
        headers["x-augur-cache-hit-ratio"] = f"{telemetry['cache_hit_ratio']:.4f}"
    if telemetry.get("prefill_ms") is not None:
        headers["x-augur-prefill-ms"] = f"{telemetry['prefill_ms']:.2f}"
    if telemetry.get("decode_tps") is not None:
        headers["x-augur-decode-tps"] = f"{telemetry['decode_tps']:.2f}"
    if telemetry.get("spec_accept_rate") is not None:
        headers["x-augur-spec-accept-rate"] = f"{telemetry['spec_accept_rate']:.4f}"
    if telemetry.get("mean_entropy") is not None:
        headers["x-augur-mean-entropy"] = f"{float(telemetry['mean_entropy']):.4f}"
    if telemetry.get("max_entropy") is not None:
        headers["x-augur-max-entropy"] = f"{float(telemetry['max_entropy']):.4f}"
    if telemetry.get("moe_demand_copies_per_step") is not None:
        headers["x-augur-moe-demand-copies-per-step"] = f"{telemetry['moe_demand_copies_per_step']:.3f}"
    if telemetry.get("queue_depth") is not None:
        headers["x-augur-queue-depth"] = str(int(telemetry["queue_depth"]))
    if telemetry.get("queue_ms") is not None:
        headers["x-augur-queue-ms"] = f"{float(telemetry['queue_ms']):.2f}"
    if telemetry.get("cache_priority") in _VALID_CACHE_PRIORITIES:
        headers["x-augur-cache-priority"] = str(telemetry["cache_priority"])
    if telemetry.get("agent_phase") in _VALID_AGENT_PHASES:
        headers["x-augur-agent-phase"] = str(telemetry["agent_phase"])
    if telemetry.get("compute_budget") in _VALID_COMPUTE_BUDGETS:
        headers["x-augur-compute-budget"] = str(telemetry["compute_budget"])
    return headers


def _thinking_type(req: Any) -> str | None:
    """The DeepSeek-wire thinking toggle, or None for absent/foreign shapes
    (which stay ignored, as extra="allow" ignored them before the field existed)."""
    if isinstance(req.thinking, dict):
        value = req.thinking.get("type")
        if value in ("enabled", "disabled"):
            return value
    return None



def chat_request_to_genspec(
    req: ChatCompletionRequest,
    model_sampling: dict[str, Any],
    default_max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    timings_per_token: bool = False,
) -> GenSpec:
    """OpenAI ChatCompletionRequest -> GenSpec (the OpenAI 'to_sampling_params')."""
    from .model_meta import effort_toggle_kwargs

    ctk = req.chat_template_kwargs
    thinking_type = _thinking_type(req)
    if req.reasoning_effort or thinking_type:
        ctk = effort_toggle_kwargs(req.reasoning_effort, ctk, thinking_type=thinking_type)
    return GenSpec(
        messages=render_messages([m.model_dump(exclude_none=True) for m in req.messages]),
        sampling_params=resolve_sampling(
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            min_p=req.min_p,
            max_tokens=req.max_tokens,
            ignore_eos=req.ignore_eos,
            model_sampling=model_sampling,
            stop=req.stop,
            default_max_tokens=default_max_tokens,
            presence_penalty=req.presence_penalty,
            frequency_penalty=req.frequency_penalty,
            timings_per_token=timings_per_token,
        ),
        chat_template_kwargs=ctk,
        template_tools=_tools_for_template(req),
        parser_tools=(_all_tool_dicts(req.tools) if _should_parse_tools(req) else None),
    )


def _all_tool_dicts(tools) -> list[dict[str, Any]]:
    return [t.model_dump(exclude_none=True) for t in (tools or [])]


def _maintenance_gate(state: Any) -> JSONResponse | None:
    """503 while the engine is not serving. Distinguishes the startup "loading" phase from a
    runtime cache "rebuild"/"failed" so clients (and the desktop) get an actionable message.
    None when serving."""
    mstate = getattr(state, "maintenance_state", "serving")
    if mstate == "serving":
        return None
    if mstate == "loading":
        msg = "model is still loading"
    elif mstate == "failed":
        msg = "server unavailable: maintenance failed (restart required)"
    else:
        msg = "server unavailable: cache rebuild in progress"
    return JSONResponse({"error": msg}, status_code=503)


def register_openai_routes(
    app: FastAPI,
    get_state: Callable[[], Any],
    get_model_sampling: Callable[[], dict[str, Any]],
) -> None:
    @app.api_route("/v1", methods=["GET", "POST", "HEAD", "OPTIONS"])
    async def v1_root():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def v1_chat_completions(req: ChatCompletionRequest, request: Request):
        log_request("/v1/chat/completions", req, request)
        state = get_state()
        if (gate := _maintenance_gate(state)) is not None:
            return gate
        return await handle_chat_completion(req, request, state, get_model_sampling())

    @app.post("/v1/completions")
    async def v1_completions(req: CompletionRequest, request: Request):
        log_request("/v1/completions", req, request)
        state = get_state()
        if (gate := _maintenance_gate(state)) is not None:
            return gate
        return await handle_completion(req, request, state, get_model_sampling())

    @app.get("/ready")
    async def ready():
        state = get_state()
        if getattr(state, "fatal_error", None):
            return JSONResponse({"ready": False, "state": "error"}, status_code=503)
        mstate = getattr(state, "maintenance_state", "serving")
        if mstate != "serving":
            return JSONResponse({"ready": False, "state": mstate}, status_code=503)
        return {"ready": True, "state": "serving", "model": _served_model_name(state)}

    @app.get("/v1/models")
    async def v1_models():
        state = get_state()
        model_id = _served_model_name(state)
        ctx = _model_context_length(state)
        efforts, default_effort = await _effort_fields(state)
        return ModelList(data=[ModelCard(
            id=model_id,
            root=state.config.model_path,
            max_model_len=ctx,
            context_length=ctx,
            supported_reasoning_efforts=efforts,
            default_reasoning_effort=default_effort,
        )])

    @app.delete("/v1/sessions/{session_id:path}")
    async def v1_release_session(session_id: str):
        """ETP v1 point-in-time session EMA eviction (idempotent; drain in-flight session turns first)."""
        sid = _validate_session_id(session_id)
        if sid is None:
            return JSONResponse({"released": False, "error": "invalid session_id"}, status_code=400)
        state = get_state()
        evicted = False
        release_fn = getattr(state, "release_session", None)
        if callable(release_fn):
            res = release_fn(sid)
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, dict):
                status = str(res.get("status", "ok"))
                released = bool(res.get("released", status == "ok"))
                evicted = bool(res.get("evicted", False))
                if not released:
                    body: dict[str, Any] = {"released": False, "session_id": sid, "evicted": False}
                    if res.get("error") is not None:
                        body["error"] = str(res["error"])
                    code = 504 if status == "timeout" else 503
                    return JSONResponse(body, status_code=code)
            else:
                evicted = bool(res)
        else:
            hooks = getattr(state, "spec_route_hooks", None)
            hook_release = getattr(hooks, "release_session", None) if hooks is not None else None
            if callable(hook_release):
                evicted = bool(hook_release(sid))
        return {"released": True, "session_id": sid, "evicted": evicted}


async def handle_chat_completion(
    req: ChatCompletionRequest,
    request: Request | None,
    state: Any,
    model_sampling: dict[str, Any],
):
    if req.function_call is not None:
        return create_error_response("function_call is not supported; use tools/tool_choice instead")
    if req.logit_bias is not None:
        return create_error_response("logit_bias is not supported")
    if _response_format_unsupported(req.response_format):
        return create_error_response(
            "response_format json_object/json_schema is not supported (no constrained decoding)",
            param="response_format",
        )
    if req.n != 1:
        return create_error_response("Only n=1 is supported", param="n")
    # Case/whitespace and the "off" disable synonym stay accepted here because
    # effort_toggle_kwargs normalizes and honors them downstream.
    effort = req.reasoning_effort.strip().lower() if isinstance(req.reasoning_effort, str) else None
    if effort and effort not in _ACCEPTED_EFFORTS:
        return create_error_response(
            f"reasoning_effort must be one of {', '.join(_ACCEPTED_EFFORTS)}; "
            f"got {req.reasoning_effort!r}",
            param="reasoning_effort",
        )
    if isinstance(req.thinking, dict):
        thinking_type = req.thinking.get("type")
        if thinking_type is not None and thinking_type not in ("enabled", "disabled"):
            return create_error_response(
                f"thinking.type must be 'enabled' or 'disabled'; got {thinking_type!r}",
                param="thinking",
            )

    try:
        default_max_tokens = (
            getattr(state.config, "max_output_tokens", None) or DEFAULT_MAX_OUTPUT_TOKENS
        )
        spec = chat_request_to_genspec(
            req,
            model_sampling,
            default_max_tokens=default_max_tokens,
            # stamp per-token only when the server opted into timings too; llama.cpp
            # publishes partial timings on streams, so non-stream requests never pay
            timings_per_token=bool(
                req.stream
                and req.timings_per_token
                and getattr(state.config, "enable_timings_report", False)
            ),
        )
    except ValueError as exc:
        return create_error_response(str(exc))

    if req.stream:
        # Non-stream requests already surface render failures as a clean 400
        # through GenerationError; only the stream path needs the pre-check.
        err = await prerender_error(spec, state)
        if err is not None:
            return create_error_response(str(err), code=err.code)

    session_id = _extract_session_id(request)
    session_state_id = _extract_session_state_id(request)
    cache_priority = _extract_cache_priority(request)
    agent_phase = _extract_agent_phase(request)
    compute_budget = _extract_compute_budget(request)
    spec.session_id = session_state_id
    spec.cache_priority = cache_priority
    spec.agent_phase = agent_phase
    start_headers = _augur_start_headers(state, request)

    try:
        uid = await submit_generation(spec, state)
    except GenerationError as exc:
        return create_error_response(str(exc), code=exc.code)

    if req.stream:
        chunks = stream_chat_completion_chunks(
            uid,
            req,
            state,
            spec,
            session_id=session_id,
            cache_priority=cache_priority,
            agent_phase=agent_phase,
            compute_budget=compute_budget,
        )
        if request is not None:
            chunks = state.stream_with_cancellation(chunks, request, uid)
        stream_headers = {
            **start_headers,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        return StreamingResponse(chunks, media_type="text/event-stream", headers=stream_headers)

    try:
        result = await generate_full(uid, spec, state, source="/v1/chat/completions")
    except GenerationError as exc:
        return _reply_error_response(str(exc), exc.code)
    message: dict[str, Any] = {"role": "assistant", "content": result.content}
    if result.reasoning:
        message["reasoning_content"] = result.reasoning
    if result.tool_calls:
        message["tool_calls"] = _tool_calls_to_openai(result.tool_calls)

    telemetry = _build_augur_telemetry(
        state,
        result.timings,
        result.prompt_tokens,
        result.cached_tokens,
        session_id=session_id,
        cache_priority=cache_priority,
        agent_phase=agent_phase,
        compute_budget=compute_budget,
    )
    response: dict[str, Any] = {
        "id": f"chatcmpl-{uid}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": _usage(
            result.prompt_tokens,
            result.completion_tokens,
            _reported_cached(state, result.cached_tokens),
        ),
        "augur_telemetry": telemetry,
    }
    if (timings := timings_block(state, result.timings)) is not None:
        response["timings"] = timings
    if request is not None:
        return JSONResponse(
            content=response,
            headers=_augur_response_headers(start_headers, telemetry),
        )
    return response


async def stream_chat_completion_chunks(
    uid: int,
    req: ChatCompletionRequest,
    state: Any,
    spec: GenSpec | None = None,
    *,
    session_id: str | None = None,
    cache_priority: str | None = None,
    agent_phase: str | None = None,
    compute_budget: str | None = None,
) -> AsyncIterator[bytes]:
    """Format generate_events() into the OpenAI chat.completion.chunk SSE stream."""
    if spec is None:
        spec = chat_request_to_genspec(req, {})
    yield _sse(
        _chat_chunk(
            req,
            uid,
            [{"delta": {"role": "assistant", "content": ""}, "index": 0, "finish_reason": None}],
        )
    )

    timings: dict[str, Any] | None = None
    # timings ride the stream's LAST chunk only: the usage chunk when the client asked
    # for one, otherwise the finish chunk
    include_usage = bool(req.stream_options and req.stream_options.include_usage)
    continuous_usage = include_usage and bool(req.stream_options.continuous_usage_stats)
    keepalive_s = _sse_keepalive_interval()
    # the final usage chunk reads it too, so a stream cut by an error reports what it produced
    usage = GenUsage()

    def emit(chunk: dict[str, Any]) -> bytes:
        if continuous_usage:
            chunk["usage"] = _reported_usage(state, usage)
        # per-token: post-ack chunks carry the ack's snapshot. Request-side gate: the
        # terminal snapshot rides every request, so post-terminal residue must stay clean.
        if req.timings_per_token and (t := timings_block(state, usage.timings)) is not None:
            chunk["timings"] = t
        return _sse(chunk)

    tool_calls_sent = 0
    open_tool: dict[str, Any] | None = None
    events = generate_events(uid, spec, state, source="/v1/chat/completions", usage=usage)
    next_task: asyncio.Task[Any] | None = None
    try:
        while True:
            try:
                if keepalive_s > 0.0:
                    next_task = asyncio.create_task(events.__anext__())
                    while True:
                        done_set, _ = await asyncio.wait({next_task}, timeout=keepalive_s)
                        if next_task in done_set:
                            ev = next_task.result()
                            next_task = None
                            break
                        yield _SSE_KEEPALIVE_FRAME
                else:
                    ev = await events.__anext__()
            except StopAsyncIteration:
                next_task = None
                break
            except GenerationError as exc:
                next_task = None
                # Request failed before producing output — emit an error chunk + [DONE] so the
                # client gets a terminal signal instead of a stalled stream.
                yield _sse(
                    {"error": {"message": str(exc), "type": _reply_error_type(exc.code), "code": exc.code}}
                )
                break
            if isinstance(ev, ReasoningDelta):
                yield emit(
                    _chat_chunk(
                        req,
                        uid,
                        [{"delta": {"reasoning_content": ev.text}, "index": 0, "finish_reason": None}],
                    )
                )
            elif isinstance(ev, ContentDelta):
                yield emit(
                    _chat_chunk(
                        req,
                        uid,
                        [{"delta": {"content": ev.text}, "index": 0, "finish_reason": None}],
                    )
                )
            elif isinstance(ev, ToolCallStart):
                open_tool = {
                    "index": tool_calls_sent,
                    "ordinal": ev.tool_index,
                    "sent": "",
                    "stable": ev.args_prefix_stable,
                }
                yield emit(
                    _chat_chunk(
                        req, uid,
                        [{
                            "delta": {"tool_calls": [{
                                "index": open_tool["index"],
                                "id": _tool_call_id(ev.name, open_tool["index"]),
                                "type": "function",
                                "function": {"name": ev.name, "arguments": ""},
                            }]},
                            "index": 0, "finish_reason": None,
                        }],
                    )
                )
            elif isinstance(ev, ToolCallArgsDelta):
                # Clients concatenate argument fragments, so only prefix-stable
                # fragments stream; otherwise the full arguments arrive at close.
                if open_tool is not None and open_tool["stable"] and ev.fragment:
                    open_tool["sent"] += ev.fragment
                    yield emit(
                        _chat_chunk(
                            req, uid,
                            [{
                                "delta": {"tool_calls": [{
                                    "index": open_tool["index"],
                                    "function": {"arguments": ev.fragment},
                                }]},
                                "index": 0, "finish_reason": None,
                            }],
                        )
                    )
            elif isinstance(ev, ToolCallsDelta):
                for call in ev.calls:
                    if open_tool is not None and open_tool["ordinal"] == call.tool_index:
                        # Close of a ToolCallStart-opened call: send whatever of the
                        # final (authoritative) arguments wasn't streamed yet.
                        final = call.parameters or ""
                        remainder = (
                            final[len(open_tool["sent"]):]
                            if final.startswith(open_tool["sent"])
                            else final if not open_tool["sent"] else ""
                        )
                        if remainder:
                            yield emit(
                                _chat_chunk(
                                    req, uid,
                                    [{
                                        "delta": {"tool_calls": [{
                                            "index": open_tool["index"],
                                            "function": {"arguments": remainder},
                                        }]},
                                        "index": 0, "finish_reason": None,
                                    }],
                                )
                            )
                        open_tool = None
                        tool_calls_sent += 1
                        continue
                    # Standalone complete call (buffered fallback path).
                    for delta in _tool_call_deltas([call], start_index=tool_calls_sent):
                        yield emit(
                            _chat_chunk(
                                req, uid,
                                [{"delta": {"tool_calls": [delta]}, "index": 0, "finish_reason": None}],
                            )
                        )
                    tool_calls_sent += 1
            elif isinstance(ev, GenDone):
                timings = ev.timings
                done = _chat_chunk(req, uid, [{"delta": {}, "index": 0, "finish_reason": ev.finish_reason}])
                if not include_usage:
                    if (t := timings_block(state, timings)) is not None:
                        done["timings"] = t
                    done["augur_telemetry"] = _build_augur_telemetry(
                        state,
                        timings,
                        ev.prompt_tokens,
                        ev.cached_tokens,
                        session_id=session_id,
                        cache_priority=cache_priority,
                        agent_phase=agent_phase,
                        compute_budget=compute_budget,
                    )
                yield emit(done)
    finally:
        if next_task is not None and not next_task.done():
            next_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, GenerationError):
                await next_task
        with contextlib.suppress(asyncio.CancelledError, GeneratorExit):
            await events.aclose()

    if include_usage:
        final: dict[str, Any] = {
            "id": f"chatcmpl-{uid}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": req.model,
            "choices": [],
            "usage": _reported_usage(state, usage),
            "augur_telemetry": _build_augur_telemetry(
                state,
                timings,
                usage.prompt_tokens,
                usage.cached_tokens,
                session_id=session_id,
                cache_priority=cache_priority,
                agent_phase=agent_phase,
                compute_budget=compute_budget,
            ),
        }
        if (t := timings_block(state, timings)) is not None:
            final["timings"] = t
        yield _sse(final)

    yield b"data: [DONE]\n\n"


async def handle_completion(
    req: CompletionRequest,
    request: Request | None,
    state: Any,
    model_sampling: dict[str, Any],
):
    unsupported = _completion_unsupported_reason(req)
    if unsupported is not None:
        return create_error_response(unsupported)
    if req.n != 1:
        return create_error_response("Only n=1 is supported", param="n")
    try:  # surfaces an out-of-range max_tokens as a 400 rather than a 500 from the worker
        default_max_tokens = (
            getattr(state.config, "max_output_tokens", None) or DEFAULT_MAX_OUTPUT_TOKENS
        )
        _resolve_sampling(req, model_sampling, default_max_tokens=default_max_tokens)
    except ValueError as exc:
        return create_error_response(str(exc), param="max_tokens")

    # stamp per-token only when the server opted into timings too; llama.cpp publishes
    # partial timings on streams, so non-stream requests never pay for the snapshots
    timings_pt = bool(
        req.stream
        and req.timings_per_token
        and getattr(state.config, "enable_timings_report", False)
    )
    prompts = [req.prompt] if isinstance(req.prompt, str) else req.prompt
    assert isinstance(prompts, list)
    if not prompts:
        return create_error_response("prompt must not be empty", param="prompt")
    session_id = _extract_session_state_id(request)
    cache_priority = _extract_cache_priority(request)
    agent_phase = _extract_agent_phase(request)
    if req.stream:
        if len(prompts) != 1:
            return create_error_response("Streaming completions only support a single text prompt")
        uid = state.new_user()
        await state.send_one(
            TokenizeMsg(
                uid=uid,
                text=prompts[0],
                sampling_params=_resolve_sampling(
                    req, model_sampling, default_max_tokens=default_max_tokens,
                    timings_per_token=timings_pt,
                ),
                session_id=session_id,
                cache_priority=cache_priority,
                agent_phase=agent_phase,
            )
        )
        chunks = stream_completion_chunks(uid, req, state)
        if request is not None:
            chunks = state.stream_with_cancellation(chunks, request, uid)
        return StreamingResponse(chunks, media_type="text/event-stream")

    choices: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    # with several prompts the timings are the FIRST prompt's own spans, as llama.cpp
    # returns arr[0]; one clock across the sequential loop would mix the later prompts'
    # queue and prefill into the rates
    first_timings: dict[str, Any] | None = None
    for index, prompt in enumerate(prompts):
        uid = state.new_user()
        await state.send_one(
            TokenizeMsg(
                uid=uid,
                text=prompt,
                sampling_params=_resolve_sampling(
                    req, model_sampling, default_max_tokens=default_max_tokens,
                    timings_per_token=timings_pt,
                ),
                session_id=session_id,
                cache_priority=cache_priority,
                agent_phase=agent_phase,
            )
        )
        text = ""
        finish_reason = "stop"
        async for ack in state.wait_for_ack(uid):
            if getattr(ack, "error", None):
                return _reply_error_response(ack.error, getattr(ack, "error_code", None))
            prompt_tokens += ack.prompt_tokens_delta
            completion_tokens += ack.completion_tokens_delta
            cached_tokens += ack.cached_tokens
            text += ack.incremental_output
            if ack.finished:
                if index == 0:
                    first_timings = getattr(ack, "timings", None)
                finish_reason = getattr(ack, "finish_reason", None) or "stop"
                break
        choices.append({"index": index, "text": text, "finish_reason": finish_reason, "logprobs": None})

    response: dict[str, Any] = {
        "id": f"cmpl-{uuid.uuid4().hex}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": choices,
        "usage": _usage(prompt_tokens, completion_tokens, _reported_cached(state, cached_tokens)),
    }
    if (timings := timings_block(state, first_timings)) is not None:
        response["timings"] = timings
    return response


async def stream_completion_chunks(uid: int, req: CompletionRequest, state: Any) -> AsyncIterator[bytes]:
    usage = GenUsage()
    timings: dict[str, Any] | None = None
    include_usage = bool(req.stream_options and req.stream_options.include_usage)
    continuous_usage = include_usage and bool(req.stream_options.continuous_usage_stats)

    def emit(chunk: dict[str, Any]) -> bytes:
        if continuous_usage:
            chunk["usage"] = _reported_usage(state, usage)
        # per-token: same request-side check as the chat stream - the terminal ack carries
        # timings for every request, only the flag decides who gets a block on each chunk
        if req.timings_per_token and (t := timings_block(state, usage.timings)) is not None:
            chunk["timings"] = t
        return _sse(chunk)

    finish_reason = "stop"
    async for ack in state.wait_for_ack(uid):
        if getattr(ack, "error", None):
            code = getattr(ack, "error_code", None)
            yield _sse({"error": {"message": ack.error, "type": _reply_error_type(code), "code": code}})
            yield b"data: [DONE]\n\n"
            return
        usage.prompt_tokens += ack.prompt_tokens_delta
        usage.completion_tokens += ack.completion_tokens_delta
        usage.cached_tokens += ack.cached_tokens
        if getattr(ack, "timings", None) is not None:
            timings = ack.timings
            usage.timings = timings
        if ack.incremental_output:
            yield emit(
                {
                    "id": f"cmpl-{uid}",
                    "object": "text_completion.chunk",
                    "created": int(time.time()),
                    "model": req.model,
                    "choices": [
                        {
                            "text": ack.incremental_output,
                            "index": 0,
                            "finish_reason": None,
                            "logprobs": None,
                        }
                    ],
                }
            )
        if ack.finished:
            finish_reason = getattr(ack, "finish_reason", None) or "stop"
            break

    done_chunk: dict[str, Any] = {
        "id": f"cmpl-{uid}",
        "object": "text_completion.chunk",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{"text": "", "index": 0, "finish_reason": finish_reason, "logprobs": None}],
    }
    if not include_usage and (t := timings_block(state, timings)) is not None:
        # as on the chat stream: the finish chunk is the last one only when no usage
        # chunk follows
        done_chunk["timings"] = t
    yield emit(done_chunk)
    if include_usage:
        final: dict[str, Any] = {
            "id": f"cmpl-{uid}",
            "object": "text_completion.chunk",
            "created": int(time.time()),
            "model": req.model,
            "choices": [],
            "usage": _reported_usage(state, usage),
        }
        if (t := timings_block(state, timings)) is not None:
            final["timings"] = t
        yield _sse(final)
    yield b"data: [DONE]\n\n"


def _reply_error_type(code: str | None) -> str:
    return "server_error" if code == BACKEND_FAILED else "invalid_request_error"


def _reply_error_response(message: str, code: str | None) -> JSONResponse:
    """A failed generation reply: a dead backend is a server fault (500), anything else a bad request."""
    status = 500 if code == BACKEND_FAILED else 400
    return create_error_response(message, status_code=status, err_type=_reply_error_type(code), code=code)


def create_error_response(
    message: str,
    status_code: int = 400,
    err_type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": param,
                "code": code,
            }
        },
    )


def _resolve_sampling(
    req: ChatCompletionRequest | CompletionRequest,
    model_sampling: dict[str, Any],
    default_max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    timings_per_token: bool = False,
) -> SamplingParams:
    return resolve_sampling(
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        min_p=req.min_p,
        max_tokens=req.max_tokens,
        ignore_eos=req.ignore_eos,
        model_sampling=model_sampling,
        stop=req.stop,
        default_max_tokens=default_max_tokens,
        presence_penalty=req.presence_penalty,
        frequency_penalty=req.frequency_penalty,
        timings_per_token=timings_per_token,
    )


def _tools_for_template(req: ChatCompletionRequest) -> list[dict[str, Any]] | None:
    if not _should_parse_tools(req):
        return None

    tools = req.tools or []
    if isinstance(req.tool_choice, ToolChoiceObject):
        selected = req.tool_choice.function.name
        tools = [tool for tool in tools if tool.function.name == selected]

    return [tool.model_dump(exclude_none=True) for tool in tools]


def _should_parse_tools(req: ChatCompletionRequest) -> bool:
    return bool(req.tools) and req.tool_choice != "none"


def _tool_calls_to_openai(calls: list[ToolCallItem]) -> list[dict[str, Any]]:
    result = []
    for index, call in enumerate(calls):
        result.append(
            {
                "id": _tool_call_id(call.name, index),
                "index": index,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.parameters,
                },
            }
        )
    return result


def _tool_call_deltas(calls: list[ToolCallItem], start_index: int = 0) -> list[dict[str, Any]]:
    """OpenAI tool_calls stream deltas. ``start_index`` offsets the slot index so
    calls arriving across multiple ToolCallsDelta events (streamed one per call as
    each closes) don't all collapse into slot 0."""
    deltas: list[dict[str, Any]] = []
    for offset, call in enumerate(calls):
        index = start_index + offset
        call_id = _tool_call_id(call.name, index)
        deltas.append(
            {
                "index": index,
                "id": call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": ""},
            }
        )
        deltas.append({"index": index, "function": {"arguments": call.parameters}})
    return deltas


def _tool_call_id(name: str | None, index: int) -> str:
    prefix = (name or "tool").replace("_", "-")[:24]
    return f"call_{prefix}_{index}_{uuid.uuid4().hex[:8]}"


def _chat_chunk(req: ChatCompletionRequest, uid: int, choices: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uid}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": req.model,
        "choices": choices,
    }


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _reported_cached(state: Any, cached_tokens: int) -> int:
    """The prefix-cache hit to report; 0 unless --enable-cache-report is set."""
    return cached_tokens if getattr(state.config, "enable_cache_report", False) else 0


def _reported_usage(state: Any, usage: GenUsage) -> dict[str, Any]:
    return _usage(usage.prompt_tokens, usage.completion_tokens, _reported_cached(state, usage.cached_tokens))


def _usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    # sglang convention: the details object appears only for a nonzero hit, so a
    # disabled report and a 0-token hit serialize identically.
    if cached_tokens > 0:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return usage


def _response_format_unsupported(response_format: dict[str, Any] | None) -> bool:
    # We have no constrained/guided decoding; only plain text ('text' or unset) is honored.
    return response_format is not None and response_format.get("type") not in (None, "text")


def _completion_unsupported_reason(req: CompletionRequest) -> str | None:
    if _is_token_prompt(req.prompt):
        return "OpenAI token-id prompt inputs are not supported; pass text prompt strings instead"
    if req.logprobs is not None:
        return "logprobs is not supported"
    if req.echo:
        return "echo is not supported"
    if req.suffix is not None:
        return "suffix is not supported"
    if req.logit_bias is not None:
        return "logit_bias is not supported"
    if _response_format_unsupported(req.response_format):
        return "response_format json_object/json_schema is not supported (no constrained decoding)"
    return None


def _is_token_prompt(prompt: Any) -> bool:
    return (
        isinstance(prompt, list)
        and bool(prompt)
        and (
            all(isinstance(item, int) for item in prompt)
            or all(isinstance(item, list) and all(isinstance(token, int) for token in item) for item in prompt)
        )
    )


async def _effort_fields(state: Any) -> tuple[list[str] | None, str | None]:
    """The checkpoint's probed effort vocabulary for /v1/models, or (None, None)
    when there is no frontend tokenizer, it fails to build, or the model has no
    effort knob — a metadata route must never 500 over this."""
    build = getattr(state, "frontend_tokenizer", None)
    if build is None:
        return None, None
    try:
        manager = await asyncio.to_thread(build)
        profile = await asyncio.to_thread(manager.effort_profile)
    except Exception:  # noqa: BLE001 -- metadata only; the generation path reports real faults
        return None, None
    from freetoken.tokenizer.effort import effective_efforts

    served = effective_efforts(profile)
    if not served:
        return None, None
    ordered = sorted(served, key=lambda name: -EFFORT_SCALE.get(name, 0.0))
    return ordered, profile.default


def _served_model_name(state: Any) -> str:
    return getattr(state.config, "served_model_name", None) or state.config.model_path


def _model_context_length(state: Any) -> int | None:
    """The model ceiling, not `min(ceiling, KV budget)`: a rebuild moves the latter, and agents
    read this once at startup."""
    try:  # never 500 a metadata route: max_seq_len walks into the HF config on some builds
        value = int(state.config.max_seq_len)
    except Exception:  # noqa: BLE001
        return None
    return value if value > 0 else None
