from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from freetoken.engine.config import EngineConfig
from freetoken.message import TokenizeMsg, UserReply
from freetoken.models.qwen4_exp.ple_disk import resolve_ple_backend
from freetoken.moe.striped_demand import StripedDemandHooks
from freetoken.server.args import parse_args
from freetoken.server.openai_api import (
    ChatCompletionRequest,
    register_openai_routes,
    stream_chat_completion_chunks,
)

GIB = 1 << 30


class _TelemetryFakeState:
    def __init__(
        self,
        replies: list[UserReply],
        *,
        delay_s: float = 0.0,
        kv_used_pages: int = 120,
        kv_total_pages: int = 400,
        moe_cache_size: int = 2150,
        tool_call_parser: str = "qwen3_coder",
        reasoning_parser: str | None = None,
        enable_cache_report: bool = True,
        enable_timings_report: bool = True,
    ) -> None:
        self.config = SimpleNamespace(
            mm=SimpleNamespace(text_model_only=False, disabled_encoders=frozenset()),
            model_path="/models/qwen4-fp8",
            served_model_name="qwen4-fp8",
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
            enable_cache_report=enable_cache_report,
            enable_timings_report=enable_timings_report,
            moe_cache_size=moe_cache_size,
        )
        self.stats = SimpleNamespace(
            kv_used_pages=kv_used_pages,
            kv_total_pages=kv_total_pages,
        )
        self.cache_pools = {"moe_cache_size": moe_cache_size, "num_pages": kv_total_pages, "page_size": 16}
        self.replies = replies
        self.delay_s = delay_s
        self.sent: TokenizeMsg | None = None
        self.aborted: list[int] = []
        self.wait_gate: asyncio.Event | None = None
        self.late_reply_yielded = False

    def new_user(self) -> int:
        return 77

    async def send_one(self, msg) -> None:
        self.sent = msg

    async def wait_for_ack(self, uid: int):
        assert uid == 77
        for reply in self.replies:
            if self.wait_gate is not None:
                await self.wait_gate.wait()
                self.late_reply_yielded = True
            elif self.delay_s > 0.0:
                await asyncio.sleep(self.delay_s)
            yield reply

    async def stream_with_cancellation(self, chunks, request, uid: int):
        completed = False
        try:
            async for chunk in chunks:
                if await request.is_disconnected():
                    self.aborted.append(uid)
                    return
                yield chunk
            completed = True
        finally:
            if not completed and uid not in self.aborted:
                self.aborted.append(uid)


def _sample_timings(
    *,
    cache_n: int = 800,
    prompt_n: int = 200,
    prompt_ms: float = 125.4,
    predicted_n: int = 51,
    predicted_ms: float = 500.0,
    draft_n: int = 40,
    draft_n_accepted: int = 30,
    kv_used_pct: float = 42.5,
    moe_dc: float | None = 18.25,
) -> dict:
    t = {
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "queue_ms": 1.2,
        "draft_n": draft_n,
        "draft_n_accepted": draft_n_accepted,
        "kv_used_pct": kv_used_pct,
    }
    if moe_dc is not None:
        t["moe_demand_copies_per_step"] = moe_dc
    return t


def _build_client(state: _TelemetryFakeState) -> TestClient:
    app = FastAPI()
    register_openai_routes(app, lambda: state, lambda: {})
    return TestClient(app)


def _parse_raw_sse(raw_text: str) -> tuple[list[str], list[dict | str]]:
    comments: list[str] = []
    events: list[dict | str] = []
    for frame in raw_text.split("\n\n"):
        line = frame.strip()
        if not line:
            continue
        if line.startswith(":"):
            comments.append(line)
        elif line.startswith("data: "):
            payload = line[6:]
            events.append("[DONE]" if payload == "[DONE]" else json.loads(payload))
    return comments, events


def test_sse_keepalive_pings_do_not_corrupt_json_or_finish_reason(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SSE_KEEPALIVE_S", "0.02")
    state = _TelemetryFakeState(
        [
            UserReply(
                uid=77,
                incremental_output="hello ",
                finished=False,
                prompt_tokens_delta=1000,
                cached_tokens=800,
                completion_tokens_delta=1,
            ),
            UserReply(
                uid=77,
                incremental_output="world",
                finished=True,
                finish_reason="stop",
                completion_tokens_delta=50,
                timings=_sample_timings(),
            ),
        ],
        delay_s=0.06,
    )
    client = _build_client(state)
    resp = client.post(
        "/v1/chat/completions",
        headers={"x-session-id": "gnomon-sess_01"},
        json={
            "model": "qwen4-fp8",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp.status_code == 200
    assert resp.headers["x-augur-session-id"] == "gnomon-sess_01"
    assert resp.headers["x-augur-kv-used-pct"] == "30.00"
    assert resp.headers["x-augur-kv-status"] == "ok"
    assert resp.headers["x-augur-moe-slots"] == "2150"
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"

    comments, events = _parse_raw_sse(resp.text)
    assert len(comments) >= 2
    assert all(c == ": keep-alive" for c in comments)
    assert events[-1] == "[DONE]"

    json_events = [e for e in events if isinstance(e, dict)]
    content = "".join(
        c["delta"].get("content", "")
        for e in json_events
        for c in e.get("choices", [])
    )
    assert content == "hello world"
    finish_reasons = [
        c["finish_reason"]
        for e in json_events
        for c in e.get("choices", [])
        if c.get("finish_reason") is not None
    ]
    assert finish_reasons == ["stop"]

    # augur_telemetry rides ONLY on the final usage chunk when include_usage=True.
    carriers = [e for e in json_events if "augur_telemetry" in e]
    assert len(carriers) == 1
    assert carriers[0] is json_events[-1]
    assert carriers[0]["choices"] == []
    telem = carriers[0]["augur_telemetry"]
    assert telem == {
        "cache_hit_ratio": 0.8,
        "prefill_ms": 125.4,
        "decode_tps": 100.0,
        "spec_accept_rate": 0.75,
        "kv_used_pct": 42.5,
        "kv_status": "ok",
        "moe_demand_copies_per_step": 18.25,
        "moe_slots": 2150,
        "session_id": "gnomon-sess_01",
        "queue_depth": 0,
        "queue_ms": 1.2,
    }


def test_sse_telemetry_on_finish_chunk_without_include_usage_and_keepalive_disabled(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SSE_KEEPALIVE_S", "0")
    state = _TelemetryFakeState(
        [
            UserReply(
                uid=77,
                incremental_output="ok",
                finished=True,
                finish_reason="stop",
                prompt_tokens_delta=100,
                cached_tokens=25,
                completion_tokens_delta=11,
                timings=_sample_timings(
                    cache_n=25,
                    prompt_n=75,
                    prompt_ms=40.0,
                    predicted_n=11,
                    predicted_ms=200.0,
                    draft_n=0,
                    draft_n_accepted=0,
                    kv_used_pct=12.34,
                    moe_dc=None,
                ),
            )
        ],
        delay_s=0.02,
    )
    client = _build_client(state)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "qwen4-fp8",
            "stream": True,
            "messages": [{"role": "user", "content": "ping"}],
        },
    )
    assert resp.status_code == 200
    assert "x-augur-session-id" not in resp.headers
    comments, events = _parse_raw_sse(resp.text)
    assert comments == []
    json_events = [e for e in events if isinstance(e, dict)]
    carriers = [e for e in json_events if "augur_telemetry" in e]
    assert len(carriers) == 1
    assert carriers[0]["choices"][0]["finish_reason"] == "stop"
    telem = carriers[0]["augur_telemetry"]
    assert telem["cache_hit_ratio"] == 0.25
    assert telem["decode_tps"] == 50.0
    assert telem["spec_accept_rate"] is None
    assert telem["moe_demand_copies_per_step"] is None
    assert telem["kv_used_pct"] == 12.34
    assert "session_id" not in telem


def test_sse_keepalive_cancels_cleanly_on_early_disconnect(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SSE_KEEPALIVE_S", "0.01")
    state = _TelemetryFakeState(
        [UserReply(uid=77, incremental_output="late", finished=True, finish_reason="stop")],
        delay_s=0.5,
    )
    req = ChatCompletionRequest(
        model="qwen4-fp8",
        stream=True,
        messages=[{"role": "user", "content": "slow"}],
    )

    async def read_two_and_close():
        agen = stream_chat_completion_chunks(77, req, state, session_id="s-cancel")
        first = await agen.__anext__()
        second = await agen.__anext__()
        await agen.aclose()
        return first, second

    first, second = asyncio.run(read_two_and_close())
    assert b'"role": "assistant"' in first
    assert second == b": keep-alive\n\n"


def test_non_stream_headers_telemetry_and_session_sanitization():
    state = _TelemetryFakeState(
        [
            UserReply(
                uid=77,
                incremental_output="done",
                finished=True,
                finish_reason="stop",
                prompt_tokens_delta=1000,
                cached_tokens=800,
                completion_tokens_delta=51,
                timings=_sample_timings(),
            )
        ]
    )
    client = _build_client(state)
    resp = client.post(
        "/v1/chat/completions",
        headers={"x-session-id": "sess/42:abc\r\nX-Injected: evil"},
        json={
            "model": "qwen4-fp8",
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp.status_code == 200
    assert "\r" not in resp.headers["x-augur-session-id"]
    assert "\n" not in resp.headers["x-augur-session-id"]
    assert resp.headers["x-augur-session-id"] == "sess/42:abcX-Injected:evil"
    assert resp.headers["x-augur-cache-hit-ratio"] == "0.8000"
    assert resp.headers["x-augur-prefill-ms"] == "125.40"
    assert resp.headers["x-augur-decode-tps"] == "100.00"
    assert resp.headers["x-augur-spec-accept-rate"] == "0.7500"
    assert resp.headers["x-augur-kv-used-pct"] == "42.50"
    assert resp.headers["x-augur-moe-demand-copies-per-step"] == "18.250"
    assert resp.headers["x-augur-moe-slots"] == "2150"

    body = resp.json()
    assert body["augur_telemetry"]["session_id"] == "sess/42:abcX-Injected:evil"
    assert body["augur_telemetry"]["decode_tps"] == 100.0
    assert body["augur_telemetry"]["moe_demand_copies_per_step"] == 18.25


@pytest.mark.parametrize("effort", ["none", "off", "low", "high", "xhigh"])
def test_reasoning_effort_parity_with_telemetry_headers(effort):
    state = _TelemetryFakeState(
        [
            UserReply(
                uid=77,
                incremental_output="ok",
                finished=True,
                finish_reason="stop",
                prompt_tokens_delta=10,
                completion_tokens_delta=2,
                timings=_sample_timings(draft_n=0, draft_n_accepted=0, moe_dc=None),
            )
        ]
    )
    client = _build_client(state)
    resp = client.post(
        "/v1/chat/completions",
        headers={"x-session-id": f"eff-{effort}"},
        json={
            "model": "qwen4-fp8",
            "reasoning_effort": effort,
            "messages": [{"role": "user", "content": "test"}],
        },
    )
    assert resp.status_code == 200
    assert resp.headers["x-augur-session-id"] == f"eff-{effort}"
    assert "x-augur-spec-accept-rate" not in resp.headers
    assert "x-augur-moe-demand-copies-per-step" not in resp.headers
    assert state.sent is not None
    ctk = state.sent.chat_template_kwargs or {}
    if effort in ("none", "off"):
        assert ctk.get("enable_thinking") is False
    else:
        assert ctk.get("enable_thinking") is True


def test_reporting_opt_outs_hide_cache_and_timings_across_all_paths():
    replies = [
        UserReply(
            uid=77,
            incremental_output="secret",
            finished=True,
            finish_reason="stop",
            prompt_tokens_delta=1000,
            cached_tokens=800,
            completion_tokens_delta=51,
            timings=_sample_timings(),
        )
    ]
    # Non-streamed with both flags disabled (server defaults)
    state_ns = _TelemetryFakeState(replies, enable_cache_report=False, enable_timings_report=False)
    client_ns = _build_client(state_ns)
    resp_ns = client_ns.post(
        "/v1/chat/completions",
        headers={"x-session-id": "optout-1"},
        json={"model": "qwen4-fp8", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp_ns.status_code == 200
    for forbidden in (
        "x-augur-cache-hit-ratio",
        "x-augur-prefill-ms",
        "x-augur-decode-tps",
        "x-augur-spec-accept-rate",
        "x-augur-moe-demand-copies-per-step",
    ):
        assert forbidden not in resp_ns.headers
    telem_ns = resp_ns.json()["augur_telemetry"]
    assert telem_ns["cache_hit_ratio"] is None
    assert telem_ns["prefill_ms"] is None
    assert telem_ns["decode_tps"] is None
    assert telem_ns["spec_accept_rate"] is None
    assert telem_ns["moe_demand_copies_per_step"] is None
    assert telem_ns["kv_used_pct"] == 42.5
    assert telem_ns["moe_slots"] == 2150

    # SSE with both flags disabled
    state_sse = _TelemetryFakeState(replies, enable_cache_report=False, enable_timings_report=False)
    client_sse = _build_client(state_sse)
    resp_sse = client_sse.post(
        "/v1/chat/completions",
        json={
            "model": "qwen4-fp8",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp_sse.status_code == 200
    _, events = _parse_raw_sse(resp_sse.text)
    json_events = [e for e in events if isinstance(e, dict)]
    telem_sse = json_events[-1]["augur_telemetry"]
    assert telem_sse["cache_hit_ratio"] is None
    assert telem_sse["prefill_ms"] is None
    assert telem_sse["decode_tps"] is None
    assert telem_sse["spec_accept_rate"] is None
    assert telem_sse["moe_demand_copies_per_step"] is None


def test_http_client_disconnect_mid_prefill_cancels_cleanly(monkeypatch):
    monkeypatch.setenv("FREETOKEN_SSE_KEEPALIVE_S", "0.01")
    app = FastAPI()
    state = _TelemetryFakeState(
        [UserReply(uid=77, incremental_output="late", finished=True, finish_reason="stop")],
    )
    register_openai_routes(app, lambda: state, lambda: {})

    async def drive_asgi_disconnect():
        state.wait_gate = asyncio.Event()
        body_bytes = json.dumps(
            {"model": "qwen4-fp8", "stream": True, "messages": [{"role": "user", "content": "slow"}]}
        ).encode("utf-8")
        sent_frames: list[bytes] = []
        disconnect_ready = asyncio.Event()
        recv_step = 0

        async def receive():
            nonlocal recv_step
            if recv_step == 0:
                recv_step = 1
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnect_ready.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                if chunk:
                    sent_frames.append(chunk)
                    if len(sent_frames) >= 2:
                        disconnect_ready.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=2.0)
        return sent_frames

    frames = asyncio.run(drive_asgi_disconnect())
    assert any(b": keep-alive\n\n" in f for f in frames)
    assert 77 in state.aborted
    assert state.late_reply_yielded is False


def test_ple_backend_auto_ram_tiering_and_overrides(tmp_path, monkeypatch):
    ple_bytes = int(23.6 * GIB)
    nvfp4_experts = int(18.0 * GIB)
    fp8_experts = int(33.0 * GIB)

    # 128 GB workstation (110 GiB avail, uncapped Linux pin): both NVFP4 and FP8 fit pinned RAM.
    b_nv_128, c_nv_128 = resolve_ple_backend(
        "auto", None, ple_bytes,
        expert_bank_bytes=nvfp4_experts,
        total_ram_bytes=128 * GIB,
        avail_ram_bytes=110 * GIB,
        pin_budget_bytes=None,
        cache_mb_env="",
    )
    b_fp_128, c_fp_128 = resolve_ple_backend(
        "auto", None, ple_bytes,
        expert_bank_bytes=fp8_experts,
        total_ram_bytes=128 * GIB,
        avail_ram_bytes=110 * GIB,
        pin_budget_bytes=None,
        cache_mb_env="",
    )
    assert (b_nv_128, c_nv_128) == ("pinned", 0)
    assert (b_fp_128, c_fp_128) == ("pinned", 0)

    # 64 GB Linux (55 GiB avail, uncapped pin): NVFP4 fits pinned RAM, FP8 streams PLE from disk.
    b_nv_64, c_nv_64 = resolve_ple_backend(
        "auto", None, ple_bytes,
        expert_bank_bytes=nvfp4_experts,
        total_ram_bytes=64 * GIB,
        avail_ram_bytes=55 * GIB,
        pin_budget_bytes=None,
        cache_mb_env="",
    )
    b_fp_64, c_fp_64 = resolve_ple_backend(
        "auto", None, ple_bytes,
        expert_bank_bytes=fp8_experts,
        total_ram_bytes=64 * GIB,
        avail_ram_bytes=55 * GIB,
        pin_budget_bytes=None,
        cache_mb_env="",
    )
    assert (b_nv_64, c_nv_64) == ("pinned", 0)
    assert (b_fp_64, c_fp_64) == ("disk", 0)

    # High available RAM (55 GiB) + tight pin budget (35 GiB, e.g. Windows 55% or FREETOKEN_PIN_BUDGET_GB=35):
    # NVFP4 banks+PLE = 41.6 GiB > 35 GiB pin cap -> must select disk (auto 2048 MiB hot cache) instead of crashing.
    b_pin_cap, c_pin_cap = resolve_ple_backend(
        "auto", None, ple_bytes,
        expert_bank_bytes=nvfp4_experts,
        total_ram_bytes=64 * GIB,
        avail_ram_bytes=55 * GIB,
        pin_budget_bytes=35 * GIB,
        cache_mb_env="",
    )
    assert (b_pin_cap, c_pin_cap) == ("disk", 2048)

    # 32 GB laptop (28 GiB avail): NVFP4 uses disk + auto 2048 MiB hot-PLE cache; FP8 uses disk uncached.
    b_nv_32, c_nv_32 = resolve_ple_backend(
        "auto", None, ple_bytes,
        expert_bank_bytes=nvfp4_experts,
        total_ram_bytes=32 * GIB,
        avail_ram_bytes=28 * GIB,
        pin_budget_bytes=None,
        cache_mb_env="",
    )
    b_fp_32, c_fp_32 = resolve_ple_backend(
        "auto", None, ple_bytes,
        expert_bank_bytes=fp8_experts,
        total_ram_bytes=32 * GIB,
        avail_ram_bytes=28 * GIB,
        pin_budget_bytes=None,
        cache_mb_env="",
    )
    assert (b_nv_32, c_nv_32) == ("disk", 2048)
    assert (b_fp_32, c_fp_32) == ("disk", 0)

    # HF repo ID (non-existent local path) resolves expert sizing via resolved_files parent dir.
    import freetoken.models.qwen4_exp.ple_disk as ple_mod
    monkeypatch.setattr(ple_mod, "_DENSE_GPU_BYTES", 256)
    hf_cache_dir = tmp_path / "hf_snap"
    hf_cache_dir.mkdir()
    shard = hf_cache_dir / "model-00001.safetensors"
    shard.write_bytes(b"\0" * 1024)
    assert ple_mod.estimate_expert_bank_bytes("org/nonexistent-repo-id", 0) == 0
    assert ple_mod.estimate_expert_bank_bytes(
        "org/nonexistent-repo-id", 128, resolved_files=[str(shard)]
    ) == 1024 - 128 - 256

    # Explicit overrides always win.
    assert resolve_ple_backend(
        "pinned", None, ple_bytes,
        expert_bank_bytes=fp8_experts, total_ram_bytes=32 * GIB, avail_ram_bytes=20 * GIB,
        pin_budget_bytes=16 * GIB, cache_mb_env="",
    ) == ("pinned", 0)
    assert resolve_ple_backend(
        "disk", None, ple_bytes,
        expert_bank_bytes=nvfp4_experts, total_ram_bytes=128 * GIB, avail_ram_bytes=110 * GIB,
        pin_budget_bytes=None, cache_mb_env="",
    ) == ("disk", 0)
    assert resolve_ple_backend(
        "auto", None, ple_bytes,
        expert_bank_bytes=nvfp4_experts, total_ram_bytes=32 * GIB, avail_ram_bytes=28 * GIB,
        pin_budget_bytes=None, cache_mb_env="0",
    ) == ("disk", 0)


def test_ple_backend_defaults_and_cli_auto(tmp_path):
    assert EngineConfig.__dataclass_fields__["ple_backend"].default == "auto"
    model_dir = tmp_path / "dummy_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 1024,
            }
        ),
        encoding="utf-8",
    )
    args, _ = parse_args(["--model", str(model_dir)])
    assert args.ple_backend == "auto"
    args_disk, _ = parse_args(["--model", str(model_dir), "--ple-backend", "disk"])
    assert args_disk.ple_backend == "disk"


def test_striped_demand_hooks_demand_copies_per_step():
    class _FakeDemand:
        def __init__(self):
            self.counters = torch.zeros((4, 3), dtype=torch.int64)
        def reset(self):
            self.counters.zero_()

    hooks = StripedDemandHooks(num_layers=4, num_experts=16, stripes=4)
    hooks.demand = _FakeDemand()
    hooks.miss_base = torch.zeros((), dtype=torch.int64)
    hooks.begin_request(uid=10)
    # Prefill causes 10 misses before verify starts.
    hooks.demand.counters[:, 1] = torch.tensor([2, 3, 2, 3], dtype=torch.int64)
    assert hooks.demand_copies_per_step(uid=10) is None
    hooks.before_verify(None, None)
    # Verify step 1 adds 12 misses, step 2 adds 8 misses -> 20 / 2 = 10.0 dc/step.
    hooks.demand.counters[:, 1] += torch.tensor([3, 3, 3, 3], dtype=torch.int64)
    hooks.after_verify(None, None, None)
    hooks.before_verify(None, None)
    hooks.demand.counters[:, 1] += torch.tensor([2, 2, 2, 2], dtype=torch.int64)
    hooks.after_verify(None, None, None)
    assert hooks.demand_copies_per_step(uid=10) == 10.0
    # Multi-request batch or mismatched UID must suppress misattribution.
    assert hooks.demand_copies_per_step(uid=10, active_batch_size=2) is None
    assert hooks.demand_copies_per_step(uid=99, active_batch_size=1) is None
    # Multi-pool bypass must suppress zero/misleading metric.
    hooks._multi_pool = True
    assert hooks.demand_copies_per_step(uid=10) is None
    hooks._multi_pool = False
    # Second UID resets counters cleanly.
    hooks.begin_request(uid=11)
    assert hooks.rounds == 0
    assert hooks.demand_copies_per_step(uid=11) is None
    hooks.before_verify(None, None)
    hooks.demand.counters[:, 1] += torch.tensor([1, 1, 1, 1], dtype=torch.int64)
    hooks.after_verify(None, None, None)
    assert hooks.demand_copies_per_step(uid=11) == 4.0


def test_kv_status_and_opencode_session_fallback(monkeypatch):
    from freetoken.server.openai_api import _extract_session_id, _kv_status

    # Default thresholds: 80% pressure, 95% critical.
    monkeypatch.delenv("FREETOKEN_KV_PRESSURE_PCT", raising=False)
    monkeypatch.delenv("FREETOKEN_KV_CRITICAL_PCT", raising=False)
    assert _kv_status(42.5) == "ok"
    assert _kv_status(80.0) == "pressure"
    assert _kv_status(95.0) == "critical"

    # Custom env overrides.
    monkeypatch.setenv("FREETOKEN_KV_PRESSURE_PCT", "70")
    monkeypatch.setenv("FREETOKEN_KV_CRITICAL_PCT", "90")
    assert _kv_status(69.9) == "ok"
    assert _kv_status(70.0) == "pressure"
    assert _kv_status(90.0) == "critical"

    # Session ID prefers x-session-id, falls back to x-opencode-session.
    req_both = SimpleNamespace(headers={"x-session-id": "sess-primary", "x-opencode-session": "sess-fallback"})
    req_fallback = SimpleNamespace(headers={"x-opencode-session": "opencode-42"})
    req_blank_primary = SimpleNamespace(headers={"x-session-id": " \r\n ", "x-opencode-session": "opencode-43"})
    assert _extract_session_id(req_both) == "sess-primary"
    assert _extract_session_id(req_fallback) == "opencode-42"
    assert _extract_session_id(req_blank_primary) == "opencode-43"


def test_queue_depth_and_queue_ms_headers_and_telemetry():
    from freetoken.server.openai_api import _augur_response_headers, _augur_start_headers, _build_augur_telemetry

    state = _TelemetryFakeState([])
    state.config.max_running_req = 1
    state.ack_map = {1: [], 2: [], 3: []}  # 1 running + 2 waiting -> queue_depth = 2
    req = SimpleNamespace(headers={"x-session-id": "lane-a"})

    start_hdrs = _augur_start_headers(state, req)
    assert start_hdrs["x-augur-queue-depth"] == "2"

    timings = _sample_timings()
    timings["queue_ms"] = 47.5
    telemetry = _build_augur_telemetry(state, timings, prompt_tokens=1000, cached_tokens=800, session_id="lane-a")
    assert telemetry["queue_depth"] == 2
    assert telemetry["queue_ms"] == pytest.approx(47.5)

    resp_hdrs = _augur_response_headers(start_hdrs, telemetry)
    assert resp_hdrs["x-augur-queue-depth"] == "2"
    assert resp_hdrs["x-augur-queue-ms"] == "47.50"


def test_spec_route_hooks_per_session_ema_cache():
    from freetoken.moe.spec_routes import SpecRouteHooks

    hooks = SpecRouteHooks(num_layers=2, num_experts=4, stripes=1, top_k=2, rows=2, record_dir=None, predictor_path=None)
    hooks._session_ema_max = 2
    hooks.demand = SimpleNamespace(reset=lambda: None, counters=torch.zeros(2, 2, dtype=torch.int64))
    hooks.miss_base = torch.zeros(1, dtype=torch.int64)
    hooks.ema = torch.zeros(2, 4)
    hooks.last = torch.zeros(2, 4)
    hooks.anchor = torch.zeros(2, 4)
    hooks.target_hidden = torch.zeros(1, 4)
    hooks.stats = torch.zeros(8, dtype=torch.int64)

    # Session A warms EMA
    hooks.begin_request(1, session_id="sess-A")
    hooks.ema.fill_(0.75)
    hooks.last.fill_(1.0)
    hooks.anchor.fill_(-2.0)
    hooks.rounds = 3

    # Switch to Session B -> A is saved, B starts cold
    hooks.begin_request(2, session_id="sess-B")
    assert float(hooks.ema.sum()) == 0.0
    hooks.ema.fill_(0.25)
    hooks.rounds = 2

    # Switch back to Session A -> restored warm without cold-start reset
    hooks.begin_request(3, session_id="sess-A")
    assert torch.allclose(hooks.ema, torch.full((2, 4), 0.75))
    assert torch.allclose(hooks.last, torch.full((2, 4), 1.0))
    assert torch.allclose(hooks.anchor, torch.full((2, 4), -2.0))
    hooks.rounds = 1

    # Session C saves after 1 round, evicting oldest (sess-B) since max=2 and sess-A was touched
    hooks.begin_request(4, session_id="sess-C")
    hooks.rounds = 1
    hooks.begin_request(5, session_id="sess-D")
    assert "sess-A" in hooks._session_ema
    assert "sess-C" in hooks._session_ema
    assert "sess-B" not in hooks._session_ema

    # Explicit release_session frees cached EMA slot immediately
    assert hooks.release_session("sess-A") is True
    assert "sess-A" not in hooks._session_ema
    assert hooks.release_session("sess-A") is False
    # Active-but-unsaved session also reports True when released
    assert hooks._active_session_id == "sess-D"
    assert "sess-D" not in hooks._session_ema
    assert hooks.release_session("sess-D") is True
    assert hooks._active_session_id is None
    assert hooks.release_session("sess-D") is False


def test_mean_entropy_telemetry_and_header():
    from freetoken.server.openai_api import _augur_response_headers, _build_augur_telemetry

    state = SimpleNamespace(
        config=SimpleNamespace(enable_cache_report=True, enable_timings_report=True, max_running_req=1),
        stats=SimpleNamespace(kv_used_pct=15.0, moe_slots=4096, waiting_requests=0),
    )
    # Omitted when absent (preserves strict payload shape for non-entropy engines)
    tele_none = _build_augur_telemetry(
        state,
        timings={"prompt_ms": 12.0, "predicted_n": 10, "predicted_ms": 100.0},
        prompt_tokens=100,
        cached_tokens=80,
    )
    assert "mean_entropy" not in tele_none
    assert "x-augur-mean-entropy" not in _augur_response_headers({}, tele_none)

    # Non-finite or negative values are ignored (never break JSON serialization)
    for bad in (float("inf"), float("-inf"), float("nan"), -0.1):
        tele_bad = _build_augur_telemetry(
            state,
            timings={"prompt_ms": 12.0, "predicted_n": 10, "predicted_ms": 100.0, "mean_entropy": bad},
            prompt_tokens=100,
            cached_tokens=80,
        )
        assert "mean_entropy" not in tele_bad

    # Valid finite non-negative value is emitted in payload + header
    tele = _build_augur_telemetry(
        state,
        timings={"prompt_ms": 12.0, "predicted_n": 10, "predicted_ms": 100.0, "mean_entropy": 0.84231},
        prompt_tokens=100,
        cached_tokens=80,
        session_id="sess-ent",
    )
    assert tele["mean_entropy"] == 0.8423
    hdrs = _augur_response_headers({}, tele)
    assert hdrs["x-augur-mean-entropy"] == "0.8423"


def test_ready_route_parity_with_health_auth_and_logging():
    import logging
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from freetoken.server.access_log_filter import PollingAccessLogFilter
    from freetoken.server.api_server import install_api_key
    from freetoken.server.openai_api import register_openai_routes

    state = SimpleNamespace(
        fatal_error=None,
        maintenance_state="loading",
        config=SimpleNamespace(model_path="/models/qwen4", served_model_name="Qwen4-35B-A3B-FP8"),
    )
    app = FastAPI()
    install_api_key(app, "secret-token")
    register_openai_routes(app, lambda: state, lambda: {})
    client = TestClient(app)

    # Exempt from --api-key (no 401), returns 503 while loading
    r_load = client.get("/ready")
    assert r_load.status_code == 503
    assert r_load.json() == {"ready": False, "state": "loading"}

    # Fatal backend error takes precedence even if maintenance_state == "serving"
    state.maintenance_state = "serving"
    state.fatal_error = "worker exited"
    r_err = client.get("/ready")
    assert r_err.status_code == 503
    assert r_err.json() == {"ready": False, "state": "error"}

    # Healthy serving returns 200 without needing an API key
    state.fatal_error = None
    r_ok = client.get("/ready")
    assert r_ok.status_code == 200
    assert r_ok.json() == {"ready": True, "state": "serving", "model": "Qwen4-35B-A3B-FP8"}

    # Protected routes still require the API key
    assert client.get("/v1/models").status_code == 401

    # Suppressed from default uvicorn polling access logs
    filt = PollingAccessLogFilter()
    rec = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:12345", "GET", "/ready", "1.1", 200),
        exc_info=None,
    )
    assert filt.filter(rec) is False





def test_session_id_fallback_precedence_and_hint_validation():
    from starlette.requests import Request
    from freetoken.server.openai_api import (
        _extract_agent_phase,
        _extract_cache_priority,
        _extract_session_id,
    )

    def _req(hdrs: dict[str, str]) -> Request:
        return Request({"type": "http", "headers": [(k.lower().encode(), v.encode()) for k, v in hdrs.items()]})

    assert _extract_session_id(_req({"x-session-id": "a", "x-engine-session-id": "b"})) == "a"
    assert _extract_session_id(_req({"x-engine-session-id": "b", "x-augur-session-id": "c"})) == "b"
    assert _extract_session_id(_req({"x-augur-session-id": "c", "x-opencode-session": "d"})) == "c"
    assert _extract_session_id(_req({"x-opencode-session": "d"})) == "d"

    assert _extract_cache_priority(_req({"x-gnomon-cache-priority": "pin"})) == "pin"
    assert _extract_cache_priority(_req({"x-gnomon-cache-priority": " EPHEMERAL "})) == "ephemeral"
    assert _extract_cache_priority(_req({"x-gnomon-cache-priority": "drop-all"})) is None
    assert _extract_cache_priority(_req({})) is None

    assert _extract_agent_phase(_req({"x-gnomon-phase": "edit"})) == "edit"
    assert _extract_agent_phase(_req({"x-gnomon-phase": "VERIFY"})) == "verify"
    assert _extract_agent_phase(_req({"x-gnomon-phase": "unknown"})) is None
    assert _extract_agent_phase(_req({})) is None


def test_cache_priority_and_phase_echo_and_strict_omission():
    from freetoken.server.openai_api import _augur_response_headers, _augur_start_headers, _build_augur_telemetry
    from starlette.requests import Request

    state = SimpleNamespace(
        config=SimpleNamespace(enable_cache_report=False, enable_timings_report=False, moe_cache_size=0),
        stats=SimpleNamespace(kv_used_pages=40, kv_total_pages=100, waiting_requests=0),
    )
    req_absent = Request({"type": "http", "headers": []})
    start_absent = _augur_start_headers(state, req_absent)
    assert "x-augur-cache-priority" not in start_absent
    assert "x-augur-agent-phase" not in start_absent
    tele_absent = _build_augur_telemetry(state, None, 100, 0, session_id=None)
    assert "cache_priority" not in tele_absent
    assert "agent_phase" not in tele_absent
    hdrs_absent = _augur_response_headers(start_absent, tele_absent)
    assert "x-augur-cache-priority" not in hdrs_absent
    assert "x-augur-agent-phase" not in hdrs_absent

    req_present = Request({
        "type": "http",
        "headers": [
            (b"x-engine-session-id", b"sess-gnm-1"),
            (b"x-gnomon-cache-priority", b"ephemeral"),
            (b"x-gnomon-phase", b"verify"),
        ],
    })
    start_present = _augur_start_headers(state, req_present)
    assert start_present["x-augur-session-id"] == "sess-gnm-1"
    assert start_present["x-augur-cache-priority"] == "ephemeral"
    assert start_present["x-augur-agent-phase"] == "verify"
    tele_present = _build_augur_telemetry(
        state, None, 100, 50, session_id="sess-gnm-1", cache_priority="ephemeral", agent_phase="verify"
    )
    assert tele_present["cache_priority"] == "ephemeral"
    assert tele_present["agent_phase"] == "verify"
    hdrs_present = _augur_response_headers({}, tele_present)
    assert hdrs_present["x-augur-cache-priority"] == "ephemeral"
    assert hdrs_present["x-augur-agent-phase"] == "verify"


def test_spec_route_hooks_ephemeral_preserves_session_ema():
    from freetoken.moe.spec_routes import SpecRouteHooks

    hooks = SpecRouteHooks(num_layers=1, num_experts=4, stripes=1, top_k=1, rows=1, record_dir=None, predictor_path=None)
    hooks.ema = torch.zeros(4)
    hooks.last = torch.zeros(4)
    hooks.anchor = torch.zeros(4)
    hooks.target_hidden = torch.zeros(1)
    hooks.stats = torch.zeros(1)
    hooks.uid = -1
    hooks.stage = False
    hooks.demand = SimpleNamespace(reset=lambda: None, counters=torch.zeros(1, 2, dtype=torch.int64))
    hooks.positions = None
    hooks.log_misses = False
    hooks.miss_base = 0
    hooks._finish_request = lambda: None

    hooks.begin_request(1, session_id="sess-primary", phase="edit")
    hooks.ema.fill_(3.25)
    hooks.rounds = 2

    # Ephemeral side-op saves primary EMA first, then does NOT restore or overwrite it
    hooks.begin_request(2, session_id="sess-primary", ephemeral=True, phase="verify")
    assert hooks._active_session_id is None
    assert hooks._active_ephemeral is True
    assert hooks._active_phase == "verify"
    assert torch.allclose(hooks._session_ema["sess-primary"][0], torch.full((4,), 3.25))
    hooks.ema.fill_(99.0)
    hooks.rounds = 1

    # Resuming primary session restores exact 3.25 EMA (99.0 side-op discarded)
    hooks.begin_request(3, session_id="sess-primary", phase="edit")
    assert hooks._active_session_id == "sess-primary"
    assert hooks._active_ephemeral is False
    assert torch.allclose(hooks.ema, torch.full((4,), 3.25))
    assert torch.allclose(hooks._session_ema["sess-primary"][0], torch.full((4,), 3.25))


def test_delete_session_route_and_cache_priority_fallback():
    from freetoken.server.openai_api import _extract_cache_priority
    from starlette.requests import Request

    req_fallback = Request({"type": "http", "headers": [(b"x-cache-priority", b"ephemeral")]})
    assert _extract_cache_priority(req_fallback) == "ephemeral"

    released: list[str] = []
    state = _TelemetryFakeState([])
    state.release_session = lambda sid: (released.append(sid) or len(released) == 1)  # type: ignore[attr-defined]
    client = _build_client(state)

    r1 = client.delete("/v1/sessions/gnm-sess-42")
    assert r1.status_code == 200
    assert r1.json() == {"released": True, "session_id": "gnm-sess-42", "evicted": True}

    # Idempotent: already-evicted session still returns 200 with evicted=False
    r2 = client.delete("/v1/sessions/gnm-sess-42")
    assert r2.status_code == 200
    assert r2.json() == {"released": True, "session_id": "gnm-sess-42", "evicted": False}
    assert released == ["gnm-sess-42", "gnm-sess-42"]

    # Falls back to spec_route_hooks.release_session when state has no direct method
    hook_released: list[str] = []
    state_hook = _TelemetryFakeState([])
    state_hook.spec_route_hooks = SimpleNamespace(release_session=lambda sid: (hook_released.append(sid) or True))  # type: ignore[attr-defined]
    client_hook = _build_client(state_hook)
    r3 = client_hook.delete("/v1/sessions/hook-sess-7")
    assert r3.status_code == 200
    assert r3.json() == {"released": True, "session_id": "hook-sess-7", "evicted": True}
    assert hook_released == ["hook-sess-7"]

    # Whitespace-only x-gnomon-cache-priority falls back cleanly to x-cache-priority
    req_ws = Request({"type": "http", "headers": [(b"x-gnomon-cache-priority", b"   "), (b"x-cache-priority", b"ephemeral")]})
    assert _extract_cache_priority(req_ws) == "ephemeral"


def test_release_session_zmq_ipc_roundtrip_and_failure_modes():
    """End-to-end test of DELETE /v1/sessions/{id} across FrontendManager -> Tokenizer -> Scheduler -> SpecRouteHooks."""
    import asyncio
    from freetoken.message import (
        BaseBackendMsg,
        BaseFrontendMsg,
        BaseTokenizerMsg,
        ReleaseSessionBackendMsg,
        ReleaseSessionMsg,
        ReleaseSessionReply,
        ReleaseSessionResultMsg,
        TokenizeMsg,
        UserMsg,
    )
    from freetoken.core import SamplingParams
    from freetoken.moe.spec_routes import SpecRouteHooks
    from freetoken.scheduler.scheduler import Scheduler
    from freetoken.server.api_server import FrontendManager

    # 1. Wire serialization round-trip for all new ETP v1 message types & metadata fields
    for base_cls, msg in (
        (BaseTokenizerMsg, ReleaseSessionMsg(request_id="r1", session_id="s-1")),
        (BaseTokenizerMsg, ReleaseSessionResultMsg(request_id="r1", session_id="s-1", evicted=True)),
        (BaseBackendMsg, ReleaseSessionBackendMsg(request_id="r1", session_id="s-1")),
        (BaseFrontendMsg, ReleaseSessionReply(request_id="r1", session_id="s-1", evicted=True)),
        (
            BaseTokenizerMsg,
            TokenizeMsg(
                uid=7, text="hi", sampling_params=SamplingParams(),
                session_id="s-1", cache_priority="ephemeral", agent_phase="verify",
            ),
        ),
        (
            BaseBackendMsg,
            UserMsg(
                uid=7, input_ids=torch.tensor([1, 2], dtype=torch.int32), sampling_params=SamplingParams(),
                session_id="s-1", cache_priority="ephemeral", agent_phase="verify",
            ),
        ),
    ):
        decoded = base_cls.decoder(base_cls.encoder(msg))
        assert type(decoded) is type(msg)
        if isinstance(msg, UserMsg):
            assert torch.equal(decoded.input_ids, msg.input_ids)
            assert (decoded.session_id, decoded.cache_priority, decoded.agent_phase) == ("s-1", "ephemeral", "verify")
        else:
            assert decoded == msg

    # 2. Live FrontendManager + Tokenizer passthrough + Scheduler._handle_release_session + SpecRouteHooks
    hooks = SpecRouteHooks(num_layers=1, num_experts=4, stripes=1, top_k=1, rows=1, record_dir=None, predictor_path=None)
    hooks.ema = torch.full((4,), 2.5)
    hooks.last = torch.zeros(4)
    hooks.anchor = torch.zeros(4)
    hooks.target_hidden = torch.zeros(1)
    hooks.stats = torch.zeros(1)
    hooks.uid = 1
    hooks.rounds = 2
    hooks.stage = False
    hooks.demand = SimpleNamespace(reset=lambda: None, counters=torch.zeros(1, 2, dtype=torch.int64))
    hooks.positions = None
    hooks.log_misses = False
    hooks.miss_base = 0
    hooks._finish_request = lambda: None
    hooks._active_session_id = "sess-live"
    hooks._save_session_ema()
    hooks._active_session_id = None
    assert "sess-live" in hooks._session_ema

    reply_q: asyncio.Queue = asyncio.Queue()

    class _FakeScheduler:
        def __init__(self):
            self.engine = SimpleNamespace(decode_hooks=hooks)

        def send_result(self, results):
            for r in results:
                assert isinstance(r, ReleaseSessionResultMsg)
                # Mirror tokenizer/server.py passthrough
                reply_q.put_nowait(
                    ReleaseSessionReply(
                        request_id=r.request_id,
                        session_id=r.session_id,
                        evicted=r.evicted,
                        status=r.status,
                        error=r.error,
                    )
                )

    fake_sched = _FakeScheduler()

    class _FakeSend:
        async def put(self, msg):
            assert isinstance(msg, ReleaseSessionMsg)
            # Mirror tokenizer/server.py passthrough -> Scheduler._handle_release_session
            backend_msg = ReleaseSessionBackendMsg(request_id=msg.request_id, session_id=msg.session_id)
            Scheduler._handle_release_session(fake_sched, backend_msg)

    class _FakeRecv:
        async def get(self):
            return await reply_q.get()

    state = FrontendManager(
        config=SimpleNamespace(model_path="dummy", served_model_name="dummy"),
        send_tokenizer=_FakeSend(),  # type: ignore[arg-type]
        recv_tokenizer=_FakeRecv(),  # type: ignore[arg-type]
        maintenance_state="serving",
    )
    with _build_client(state) as client:
        r1 = client.delete("/v1/sessions/sess-live")
        assert r1.status_code == 200
        assert r1.json() == {"released": True, "session_id": "sess-live", "evicted": True}
        assert "sess-live" not in hooks._session_ema

        # Second DELETE is idempotent and reports evicted=False
        r2 = client.delete("/v1/sessions/sess-live")
        assert r2.status_code == 200
        assert r2.json() == {"released": True, "session_id": "sess-live", "evicted": False}

        # Non-serving backend returns 503 with released=False (never falsely claims released=True)
        state.maintenance_state = "failed"
        state.fatal_error = "worker died"
        r3 = client.delete("/v1/sessions/sess-live")
        assert r3.status_code == 503
        assert r3.json()["released"] is False
        assert r3.json()["evicted"] is False

    # Pending release_session future fails promptly on fail_pending_rebuilds (no hang!)
    async def _check_fail_pending():
        stuck_q: asyncio.Queue = asyncio.Queue()

        class _StuckSend:
            async def put(self, msg):
                pass

        class _StuckRecv:
            async def get(self):
                return await stuck_q.get()

        st = FrontendManager(
            config=SimpleNamespace(model_path="dummy"),
            send_tokenizer=_StuckSend(),  # type: ignore[arg-type]
            recv_tokenizer=_StuckRecv(),  # type: ignore[arg-type]
            maintenance_state="serving",
        )
        task = asyncio.create_task(st.release_session("sess-hang", timeout=10.0))
        await asyncio.sleep(0.02)
        st.fail_pending_rebuilds("backend crashed")
        res = await task
        assert res["released"] is False
        assert res["status"] == "failed"
        assert "backend crashed" in (res["error"] or "")

    asyncio.run(_check_fail_pending())


def test_etp_v1_session_headers_flow_end_to_end_to_decode_hooks():
    """Verify x-session-id / x-cache-priority / x-gnomon-phase flow from HTTP -> TokenizeMsg -> UserMsg -> Req -> DecodeHooks."""
    from freetoken.core import Batch, Req, SamplingParams
    from freetoken.engine.engine import Engine
    from freetoken.moe.routing_recorder import ProfileWindow
    from freetoken.moe.spec_routes import SpecRouteHooks
    from freetoken.message import UserReply
    from freetoken.scheduler.prefill import PrefillManager
    from freetoken.tokenizer.tokenize import TokenizeManager

    # 1. HTTP submission captures session_id, cache_priority (via x-cache-priority fallback), and agent_phase in TokenizeMsg
    captured_msgs: list = []
    state = _TelemetryFakeState([UserReply(uid=77, incremental_output="ok", finished=True, finish_reason="stop", timings=None)])
    orig_send = state.send_one

    async def _cap_send(msg):
        captured_msgs.append(msg)
        await orig_send(msg)

    state.send_one = _cap_send  # type: ignore[method-assign]
    client = _build_client(state)
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": False},
        headers={
            "x-session-id": "sess-e2e",
            "x-cache-priority": "ephemeral",
            "x-gnomon-phase": "verify",
        },
    )
    assert resp.status_code == 200
    assert len(captured_msgs) == 1
    tmsg = captured_msgs[0]
    assert tmsg.session_id == "sess-e2e"
    assert tmsg.cache_priority == "ephemeral"
    assert tmsg.agent_phase == "verify"

    # 2. TokenizeManager preserves metadata onto UserMsg
    class _FakeTok:
        def apply_chat_template(self, messages, **kwargs):
            return "hi"

        def encode(self, text, return_tensors=None, add_special_tokens=True):
            return torch.tensor([[10, 11, 12]], dtype=torch.int32)

    tm = TokenizeManager(_FakeTok())  # type: ignore[arg-type]
    umsg = tm.tokenize([tmsg])[0]
    assert umsg.session_id == "sess-e2e"
    assert umsg.cache_priority == "ephemeral"
    assert umsg.agent_phase == "verify"

    # 3. PrefillManager preserves metadata onto PendingReq
    pm = PrefillManager(cache_manager=None, table_manager=None, decode_manager=None)  # type: ignore[arg-type]
    pm.add_one_req(umsg)
    preq = pm.pending_list[0]
    assert (preq.session_id, preq.cache_priority, preq.agent_phase) == ("sess-e2e", "ephemeral", "verify")

    # 4. Engine._hooks_before_forward passes metadata through ProfileWindow wrapper into SpecRouteHooks.begin_request
    hooks = SpecRouteHooks(num_layers=1, num_experts=4, stripes=1, top_k=1, rows=1, record_dir=None, predictor_path=None)
    hooks.ema = torch.full((4,), 4.0)
    hooks.last = torch.zeros(4)
    hooks.anchor = torch.zeros(4)
    hooks.target_hidden = torch.zeros(1)
    hooks.stats = torch.zeros(1)
    hooks.uid = 99
    hooks.rounds = 2
    hooks.stage = False
    hooks.demand = SimpleNamespace(reset=lambda: None, counters=torch.zeros(1, 2, dtype=torch.int64))
    hooks.positions = None
    hooks.log_misses = False
    hooks.miss_base = 0
    hooks._finish_request = lambda: None
    hooks._active_session_id = "sess-e2e"

    wrapped = ProfileWindow(hooks, requests=frozenset())
    fake_eng = SimpleNamespace(_hooks_uid=-1, _hooks_step=0)
    req = Req(
        input_ids=torch.tensor([10, 11, 12], dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=4,
        uid=100,
        cache_handle=SimpleNamespace(cached_len=0),  # type: ignore[arg-type]
        sampling_params=SamplingParams(),
        session_id="sess-e2e",
        cache_priority="ephemeral",
        agent_phase="verify",
    )
    batch = Batch(reqs=[req], phase="prefill")
    Engine._hooks_before_forward(fake_eng, wrapped, batch)
    assert hooks._active_ephemeral is True
    assert hooks._active_session_id is None
    assert hooks._active_phase == "verify"
    assert "sess-e2e" in hooks._session_ema
    assert wrapped.release_session("sess-e2e") is True
    assert wrapped.release_session("sess-e2e") is False


def test_session_id_exact_identity_slash_collision_and_length():
    """Exact identity contract shared by admission and DELETE: slash IDs work; invalid/overlong IDs never alias."""
    from freetoken.message import UserReply

    released: list[str] = []
    sent_msgs: list = []
    state = _TelemetryFakeState([UserReply(uid=77, incremental_output="ok", finished=True, finish_reason="stop", timings=None)])
    orig_send = state.send_one

    async def _cap_send(msg):
        sent_msgs.append(msg)
        await orig_send(msg)

    state.send_one = _cap_send  # type: ignore[method-assign]
    state.release_session = lambda sid: (released.append(sid) or True)  # type: ignore[attr-defined]
    client = _build_client(state)

    # 1. Real slash ID works at admission AND DELETE (both literal slash and %2F)
    r_admit = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": False},
        headers={"x-session-id": "repo/sess-42"},
    )
    assert r_admit.status_code == 200
    assert sent_msgs[-1].session_id == "repo/sess-42"

    r_del_slash = client.delete("/v1/sessions/repo/sess-42")
    assert r_del_slash.status_code == 200
    assert r_del_slash.json() == {"released": True, "session_id": "repo/sess-42", "evicted": True}

    r_del_pct = client.delete("/v1/sessions/repo%2Fsess-42")
    assert r_del_pct.status_code == 200
    assert r_del_pct.json() == {"released": True, "session_id": "repo/sess-42", "evicted": True}
    assert released == ["repo/sess-42", "repo/sess-42"]

    # 2. Invalid/colliding inputs (sess@42 vs sess42) are rejected BEFORE state lookup and never alias at admission
    r_bad_del = client.delete("/v1/sessions/sess%4042")
    assert r_bad_del.status_code == 400
    assert r_bad_del.json()["released"] is False
    assert released == ["repo/sess-42", "repo/sess-42"]  # state untouched!

    r_bad_admit = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": False},
        headers={"x-session-id": "sess@42"},
    )
    assert r_bad_admit.status_code == 200
    assert sent_msgs[-1].session_id is None  # never aliased into "sess42"

    # 3. Exact 128-char ID succeeds; padded and 129-char inputs never strip/truncate/collide
    exact_128 = "a" * 128
    r_128_admit = client.post(
        "/v1/chat/completions",
        json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": False},
        headers={"x-session-id": exact_128},
    )
    assert r_128_admit.status_code == 200
    assert sent_msgs[-1].session_id == exact_128
    r_128_del = client.delete(f"/v1/sessions/{exact_128}")
    assert r_128_del.status_code == 200
    assert r_128_del.json() == {"released": True, "session_id": exact_128, "evicted": True}

    expected_released = ["repo/sess-42", "repo/sess-42", exact_128]
    assert released == expected_released

    long_x = "a" * 128 + "X"
    long_y = "a" * 128 + "Y"
    for bad_path in (long_x, long_y, "%20sess42%20", "sess42%09", f"{exact_128}%20"):
        r_bad = client.delete(f"/v1/sessions/{bad_path}")
        assert r_bad.status_code == 400, f"expected 400 for {bad_path!r}, got {r_bad.status_code}"
    assert released == expected_released  # state untouched by padded/overlong DELETEs!

    for bad_hdr in (long_x, " sess42 ", "sess42\t", f"{exact_128} "):
        r_hdr = client.post(
            "/v1/chat/completions",
            json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": False},
            headers={"x-session-id": bad_hdr},
        )
        assert r_hdr.status_code == 200
        assert sent_msgs[-1].session_id is None


def test_release_session_blocked_put_fatal_wake_and_missing_ack_504():
    """Single deadline bounds send+reply; backend death wakes blocked put; missing ack yields 504 and ignores late replies."""
    import asyncio
    import time
    from freetoken.message import ReleaseSessionReply
    from freetoken.server.api_server import FrontendManager

    # 1. Blocked put respects 15 ms deadline (does not hang past timeout) and cancels send task cleanly
    async def _check_blocked_put():
        reply_q: asyncio.Queue = asyncio.Queue()
        cancelled = False

        class _BlockedSend:
            async def put(self, msg):
                nonlocal cancelled
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled = True
                    raise

        class _Recv:
            async def get(self):
                return await reply_q.get()

        st = FrontendManager(
            config=SimpleNamespace(model_path="dummy"),
            send_tokenizer=_BlockedSend(),  # type: ignore[arg-type]
            recv_tokenizer=_Recv(),  # type: ignore[arg-type]
            maintenance_state="serving",
        )
        t0 = time.monotonic()
        res = await asyncio.wait_for(st.release_session("sess-blocked", timeout=0.015), timeout=0.25)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.15
        assert res["released"] is False
        assert res["status"] == "timeout"
        assert cancelled is True
        assert st.session_release_futures == {}

    asyncio.run(_check_blocked_put())

    # 2. Backend death (fail_pending_rebuilds) immediately wakes a blocked put
    async def _check_fatal_during_put():
        reply_q: asyncio.Queue = asyncio.Queue()
        put_started = asyncio.Event()
        cancelled = False

        class _BlockedSend:
            async def put(self, msg):
                nonlocal cancelled
                put_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled = True
                    raise

        class _Recv:
            async def get(self):
                return await reply_q.get()

        st = FrontendManager(
            config=SimpleNamespace(model_path="dummy"),
            send_tokenizer=_BlockedSend(),  # type: ignore[arg-type]
            recv_tokenizer=_Recv(),  # type: ignore[arg-type]
            maintenance_state="serving",
        )
        t0 = time.monotonic()
        task = asyncio.create_task(st.release_session("sess-die", timeout=10.0))
        await asyncio.wait_for(put_started.wait(), timeout=0.5)
        st.fail_pending_rebuilds("worker died during put")
        res = await asyncio.wait_for(task, timeout=0.5)
        assert (time.monotonic() - t0) < 0.5
        assert res["released"] is False
        assert res["status"] == "failed"
        assert "worker died during put" in (res["error"] or "")
        assert cancelled is True
        assert st.session_release_futures == {}

    asyncio.run(_check_fatal_during_put())

    # 3. Missing ack -> HTTP 504, waiter cleaned up, and late reply ignored cleanly
    async def _check_missing_ack_and_late_reply():
        reply_q: asyncio.Queue = asyncio.Queue()
        sent_ids: list[str] = []

        class _NoAckSend:
            async def put(self, msg):
                sent_ids.append(msg.request_id)

        class _Recv:
            async def get(self):
                return await reply_q.get()

        st = FrontendManager(
            config=SimpleNamespace(model_path="dummy"),
            send_tokenizer=_NoAckSend(),  # type: ignore[arg-type]
            recv_tokenizer=_Recv(),  # type: ignore[arg-type]
            maintenance_state="serving",
        )
        res = await st.release_session("sess-noack", timeout=0.015)
        assert res["released"] is False
        assert res["status"] == "timeout"
        assert st.session_release_futures == {}
        assert len(sent_ids) == 1
        # Late reply arrives after timeout: listen() must ignore it cleanly without raising
        await reply_q.put(ReleaseSessionReply(request_id=sent_ids[0], session_id="sess-noack", evicted=True))
        await asyncio.sleep(0.02)
        assert st.session_release_futures == {}

    asyncio.run(_check_missing_ack_and_late_reply())

    # HTTP route maps timeout dict to 504 Gateway Timeout
    st_http = _TelemetryFakeState([])

    async def _timeout_release(sid: str):
        return {"released": False, "evicted": False, "status": "timeout", "error": "timed out"}

    st_http.release_session = _timeout_release  # type: ignore[attr-defined]
    r_504 = _build_client(st_http).delete("/v1/sessions/sess-timeout")
    assert r_504.status_code == 504
    assert r_504.json()["released"] is False


def test_scheduler_release_session_tp_rank1_only_failure_reports_failed(monkeypatch):
    """Under TP > 1, a rank-1-only exception must propagate via CPU all_reduce so rank 0 replies failed."""
    import torch.distributed as dist
    from freetoken.message import ReleaseSessionBackendMsg, ReleaseSessionResultMsg
    from freetoken.scheduler.scheduler import Scheduler

    msg = ReleaseSessionBackendMsg(request_id="req-tp", session_id="sess-tp")
    rank0_replies: list = []
    rank1_replies: list = []

    def _boom(_sid: str) -> bool:
        raise RuntimeError("rank-1 hook exploded")

    sched0 = SimpleNamespace(
        config=SimpleNamespace(tp_info=SimpleNamespace(size=2, rank=0)),
        tp_cpu_group="fake-gloo-group",
        engine=SimpleNamespace(decode_hooks=SimpleNamespace(release_session=lambda _sid: True)),
        send_result=lambda res: rank0_replies.extend(res),
    )
    sched1 = SimpleNamespace(
        config=SimpleNamespace(tp_info=SimpleNamespace(size=2, rank=1)),
        tp_cpu_group="fake-gloo-group",
        engine=SimpleNamespace(decode_hooks=SimpleNamespace(release_session=_boom)),
        send_result=lambda res: rank1_replies.extend(res),  # rank 1 drops in real SchedulerIOMixin
    )

    # Simulate exact elementwise MAX reduction across rank 0 ([1, 0]) and rank 1 ([0, 1]) -> [1, 1].
    captured_inputs: list[list[int]] = []

    def _fake_all_reduce(tensor, op=None, group=None):
        assert group == "fake-gloo-group"
        captured_inputs.append(tensor.tolist())
        # Joint MAX of rank 0 [evicted=1, failed=0] and rank 1 [evicted=0, failed=1] is [1, 1].
        tensor.copy_(torch.tensor([1, 1], dtype=tensor.dtype))

    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)
    Scheduler._handle_release_session(sched0, msg)
    Scheduler._handle_release_session(sched1, msg)

    assert captured_inputs == [[1, 0], [0, 1]]
    assert len(rank0_replies) == 1
    rep = rank0_replies[0]
    assert isinstance(rep, ReleaseSessionResultMsg)
    assert rep.status == "failed"
    assert rep.evicted is False
    assert rep.error is not None and "TP worker rank" in rep.error


def test_etp_v1_header_aliases_cache_priority_and_agent_phase():
    from starlette.requests import Request
    from freetoken.server.openai_api import _extract_agent_phase, _extract_cache_priority

    def _req(headers: dict[str, str]) -> Request:
        return Request({"type": "http", "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]})

    # Matching Augur's own echoed header names accepted as ingress aliases
    assert _extract_cache_priority(_req({"x-augur-cache-priority": "ephemeral"})) == "ephemeral"
    assert _extract_agent_phase(_req({"x-augur-agent-phase": "verify"})) == "verify"
    assert _extract_agent_phase(_req({"x-agent-phase": "edit"})) == "edit"

    # Precedence: x-gnomon-* > x-augur-* > generic
    assert _extract_cache_priority(_req({"x-gnomon-cache-priority": "pin", "x-augur-cache-priority": "ephemeral"})) == "pin"
    assert _extract_agent_phase(_req({"x-gnomon-phase": "explore", "x-augur-agent-phase": "verify"})) == "explore"


def test_token_entropy_and_reqstats_mean_entropy_flow():
    import math
    from freetoken.core import ReqStats
    from freetoken.engine.sample import token_entropy
    from freetoken.server.openai_api import _augur_response_headers, _build_augur_telemetry

    # Peaked distribution -> ~0.0 nats; uniform over K=4 -> ~ln(4) nats; -inf masked -> ~ln(2) (no NaN)
    peaked = torch.tensor([[100.0, -100.0, -100.0, -100.0]])
    uniform = torch.zeros((1, 4))
    masked = torch.tensor([[0.0, float("-inf"), 0.0, float("-inf")]])
    assert float(token_entropy(peaked).item()) < 1e-4
    assert abs(float(token_entropy(uniform).item()) - math.log(4.0)) < 1e-5
    masked_h = float(token_entropy(masked).item())
    assert math.isfinite(masked_h) and abs(masked_h - math.log(2.0)) < 1e-5

    # Default ReqStats omits mean_entropy completely (zero wire change when opt-in env is off)
    rs_default = ReqStats(enqueued_at=0.0, first_chunk_at=0.01, first_token_at=0.02, last_token_at=0.12)
    t_def = rs_default.finish(10)
    assert t_def is not None and "mean_entropy" not in t_def

    # Populated entropy accumulates weighted mean and ignores non-finite/negative values
    rs = ReqStats(enqueued_at=0.0, first_chunk_at=0.01, first_token_at=0.02, last_token_at=0.12)
    rs.add_entropy(0.2, 2)
    rs.add_entropy(0.8, 2)
    rs.add_entropy(float("nan"), 5)
    rs.add_entropy(-1.0, 5)
    t_ent = rs.finish(4)
    assert t_ent is not None and abs(t_ent["mean_entropy"] - 0.5) < 1e-9

    state = SimpleNamespace(
        config=SimpleNamespace(enable_cache_report=True, enable_timings_report=True, max_running_req=1),
        stats=SimpleNamespace(kv_used_pct=12.0, moe_slots=4096, waiting_requests=0),
    )
    tele = _build_augur_telemetry(state, t_ent, prompt_tokens=100, cached_tokens=50, session_id="s-ent")
    assert tele["mean_entropy"] == 0.5
    assert tele["max_entropy"] == 0.8
    hdrs = _augur_response_headers({}, tele)
    assert hdrs["x-augur-mean-entropy"] == "0.5000"
    assert hdrs["x-augur-max-entropy"] == "0.8000"


def test_max_entropy_peak_tracking_and_compute_budget_headers():
    from starlette.requests import Request
    from freetoken.core import ReqStats
    from freetoken.server.openai_api import (
        _augur_response_headers,
        _augur_start_headers,
        _build_augur_telemetry,
        _extract_compute_budget,
    )

    def _req(headers: dict[str, str]) -> Request:
        return Request({"type": "http", "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]})

    # Verify-step peak tracking: mean=0.45, peak=1.25 (ignores invalid peak/values)
    rs = ReqStats(enqueued_at=0.0, first_chunk_at=0.01, first_token_at=0.02, last_token_at=0.12)
    rs.add_entropy(0.20, 2, peak=0.35)
    rs.add_entropy(0.70, 2, peak=1.25)
    rs.add_entropy(0.10, 1, peak=float("inf"))
    rs.add_entropy(float("nan"), 3, peak=9.0)
    t = rs.finish(5)
    assert t is not None
    assert abs(t["max_entropy"] - 1.25) < 1e-9

    # Default ReqStats omits max_entropy completely
    rs_empty = ReqStats(enqueued_at=0.0, first_chunk_at=0.01, first_token_at=0.02, last_token_at=0.12)
    t_empty = rs_empty.finish(5)
    assert t_empty is not None and "max_entropy" not in t_empty

    # Compute budget precedence: x-gnomon-* > x-augur-* > generic; rejects unknown values
    assert _extract_compute_budget(_req({"x-gnomon-compute-budget": "low"})) == "low"
    assert _extract_compute_budget(_req({"x-augur-compute-budget": "high"})) == "high"
    assert _extract_compute_budget(_req({"x-compute-budget": "standard"})) == "standard"
    assert (
        _extract_compute_budget(
            _req({"x-gnomon-compute-budget": "low", "x-augur-compute-budget": "high"})
        )
        == "low"
    )
    assert _extract_compute_budget(_req({"x-gnomon-compute-budget": "unlimited"})) is None

    state = SimpleNamespace(
        config=SimpleNamespace(enable_cache_report=True, enable_timings_report=True, max_running_req=1),
        stats=SimpleNamespace(kv_used_pages=10, kv_total_pages=100, waiting_requests=0),
        cache_pools={"moe_cache_size": 1024},
    )
    start_h = _augur_start_headers(state, _req({"x-gnomon-compute-budget": "low"}))
    assert start_h["x-augur-compute-budget"] == "low"
    tele = _build_augur_telemetry(
        state,
        t,
        prompt_tokens=100,
        cached_tokens=50,
        session_id="s-cb",
        compute_budget="low",
    )
    assert tele["compute_budget"] == "low"
    resp_h = _augur_response_headers(start_h, tele)
    assert resp_h["x-augur-compute-budget"] == "low"
    assert resp_h["x-augur-max-entropy"] == "1.2500"


def test_ephemeral_cache_priority_bypasses_radix_prefix_cache():
    from freetoken.core import Req
    from freetoken.scheduler.cache import CacheManager

    page_size = 4
    num_pages = 16
    page_table = torch.zeros((4, 32), dtype=torch.int32)
    cm = CacheManager(num_pages=num_pages, page_size=page_size, page_table=page_table, type="radix")

    # 1. Insert a warm pinned session prefix (8 tokens = 2 pages)
    pin_ids = torch.arange(10, 18, dtype=torch.int32)
    pin_match = cm.prefix_cache.match_prefix(pin_ids)
    pin_req = Req(
        input_ids=pin_ids,
        table_idx=0,
        cached_len=0,
        output_len=1,
        uid=1,
        sampling_params=SimpleNamespace(),
        cache_handle=pin_match.cuda_handle,
        cache_priority="pin",
    )
    cm.lock(pin_req.cache_handle)
    cm.allocate_paged([pin_req])
    pin_req.cached_len = 8
    cm.cache_req(pin_req, finished=True)
    assert cm.prefix_cache.match_prefix(pin_ids).cuda_handle.cached_len == 8
    pages_after_pin = len(cm.free_slots)

    # 2. Run a burst of unique ephemeral requests (both unfinished chunk & finished)
    for idx in range(6):
        eph_ids = torch.arange(100 + idx * 16, 108 + idx * 16, dtype=torch.int32)
        m = cm.prefix_cache.match_prefix(eph_ids)
        assert m.cuda_handle.cached_len == 0
        eph_req = Req(
            input_ids=eph_ids,
            table_idx=1,
            cached_len=0,
            output_len=1,
            uid=10 + idx,
            sampling_params=SimpleNamespace(),
            cache_handle=m.cuda_handle,
            cache_priority="ephemeral",
        )
        cm.lock(eph_req.cache_handle)
        cm.allocate_paged([eph_req])
        eph_req.cached_len = 8
        cm.cache_req(eph_req, finished=False)
        # Unfinished ephemeral must NOT insert into prefix cache
        assert cm.prefix_cache.match_prefix(eph_ids).cuda_handle.cached_len == 0
        cm.cache_req(eph_req, finished=True)
        # Finished ephemeral must NOT insert and must return all its pages
        assert cm.prefix_cache.match_prefix(eph_ids).cuda_handle.cached_len == 0
        assert len(cm.free_slots) == pages_after_pin

    # 3. Also test ephemeral request sharing a 4-token prefix with pin_ids (must NOT free pin pages)
    shared_ids = torch.cat([pin_ids[:4], torch.arange(500, 504, dtype=torch.int32)])
    sm = cm.prefix_cache.match_prefix(shared_ids)
    assert sm.cuda_handle.cached_len == 4
    page_table[2, :4] = sm.cuda_handle.get_matched_indices()
    s_req = Req(
        input_ids=shared_ids,
        table_idx=2,
        cached_len=4,
        output_len=1,
        uid=99,
        sampling_params=SimpleNamespace(),
        cache_handle=sm.cuda_handle,
        cache_priority="ephemeral",
    )
    cm.lock(s_req.cache_handle)
    cm.allocate_paged([s_req])
    s_req.cached_len = 8
    cm.cache_req(s_req, finished=False)
    assert cm.prefix_cache.match_prefix(shared_ids).cuda_handle.cached_len == 4
    cm.cache_req(s_req, finished=True)
    assert cm.prefix_cache.match_prefix(shared_ids).cuda_handle.cached_len == 4
    assert len(cm.free_slots) == pages_after_pin

    # 4. Warm pin prefix remains 100% intact and tree integrity holds
    assert cm.prefix_cache.match_prefix(pin_ids).cuda_handle.cached_len == 8
    cm.check_integrity()


def test_general_client_isolation_omits_etp_fields_and_invalid_peak_fallback():
    from starlette.requests import Request
    from freetoken.core import ReqStats
    from freetoken.server.openai_api import (
        _augur_response_headers,
        _augur_start_headers,
        _build_augur_telemetry,
    )

    # Standard OpenAI client: no x-gnomon-* / x-augur-* headers, FREETOKEN_REPORT_ENTROPY off
    plain_req = Request({"type": "http", "headers": []})
    state = SimpleNamespace(
        config=SimpleNamespace(enable_cache_report=True, enable_timings_report=True, max_running_req=1),
        stats=SimpleNamespace(kv_used_pages=10, kv_total_pages=100, waiting_requests=0),
        cache_pools={"moe_cache_size": 1024},
    )
    rs = ReqStats(enqueued_at=0.0, first_chunk_at=0.01, first_token_at=0.02, last_token_at=0.12)
    timings = rs.finish(5)
    assert timings is not None
    assert "mean_entropy" not in timings and "max_entropy" not in timings

    start_h = _augur_start_headers(state, plain_req)
    tele = _build_augur_telemetry(state, timings, prompt_tokens=100, cached_tokens=50)
    resp_h = _augur_response_headers(start_h, tele)

    for key in ("mean_entropy", "max_entropy", "compute_budget", "cache_priority", "agent_phase", "session_id"):
        assert key not in tele
    for hdr in (
        "x-augur-mean-entropy",
        "x-augur-max-entropy",
        "x-augur-compute-budget",
        "x-augur-cache-priority",
        "x-augur-agent-phase",
        "x-augur-session-id",
    ):
        assert hdr not in start_h
        assert hdr not in resp_h

    # Invariant check: valid value + invalid peak falls back to value so max_entropy >= mean_entropy
    rs_bad_peak = ReqStats(enqueued_at=0.0, first_chunk_at=0.01, first_token_at=0.02, last_token_at=0.12)
    rs_bad_peak.add_entropy(0.50, 2, peak=float("nan"))
    rs_bad_peak.add_entropy(0.30, 1, peak=float("inf"))
    t_bp = rs_bad_peak.finish(3)
    assert t_bp is not None
    assert abs(t_bp["max_entropy"] - 0.50) < 1e-9
    assert t_bp["max_entropy"] >= t_bp["mean_entropy"]


def test_ephemeral_cache_priority_bypasses_hybrid_radix_and_nvme():
    from freetoken.core import Req
    from freetoken.scheduler.cache import CacheManager

    class _FakeLinearStatePool:
        def __init__(self, num_slots: int = 12) -> None:
            self.num_slots = num_slots
            self.padding_slot = 0
            self._free_slots = list(range(1, num_slots))
            self.copy_calls: list[tuple[int, int]] = []

        @property
        def num_free_slots(self) -> int:
            return len(self._free_slots)

        def alloc(self, n: int) -> list[int]:
            assert len(self._free_slots) >= n
            return [self._free_slots.pop() for _ in range(n)]

        def free(self, slots: list[int]) -> None:
            for s in slots:
                assert s not in self._free_slots and s != self.padding_slot
                self._free_slots.append(s)

        def copy_from(self, src: int, dst: int) -> None:
            self.copy_calls.append((src, dst))

    class _SpyNvmeStore:
        def __init__(self) -> None:
            self.lookup_calls = 0

        def lookup(self, ids: torch.Tensor, min_len: int = 0):
            self.lookup_calls += 1
            return None

    page_size = 4
    num_pages = 16
    page_table = torch.zeros((4, 32), dtype=torch.int32)
    lsp = _FakeLinearStatePool(num_slots=12)
    nvme = _SpyNvmeStore()
    cm = CacheManager(
        num_pages=num_pages,
        page_size=page_size,
        page_table=page_table,
        type="hybrid_radix",
        linear_state_pool=lsp,
        nvme_store=nvme,
    )

    # 1. General/pin request inserts normally and is allowed to check NVMe
    pin_ids = torch.arange(10, 18, dtype=torch.int32)
    pin_mr = cm.match_req(SimpleNamespace(input_ids=pin_ids, input_len=len(pin_ids), cache_priority="pin"))
    assert nvme.lookup_calls == 1
    pin_req = Req(
        input_ids=pin_ids,
        table_idx=0,
        cached_len=0,
        output_len=1,
        uid=1,
        sampling_params=SimpleNamespace(),
        cache_handle=pin_mr.cuda_handle,
        cache_priority="pin",
    )
    pin_req.linear_slot_idx = lsp.alloc(1)[0]
    pin_req.mamba_ping_pong = tuple(lsp.alloc(2))
    cm.lock(pin_req.cache_handle)
    cm.allocate_paged([pin_req])
    pin_req.cached_len = 8
    cm.cache_req(pin_req, finished=True)
    assert cm.prefix_cache.match_prefix(pin_ids).cached_len == 8
    pages_after_pin = len(cm.free_slots)
    slots_after_pin = lsp.num_free_slots
    assert slots_after_pin == 10  # 11 allocatable - 1 donated tree snapshot

    # 2. Ephemeral burst: skips NVMe lookup, skips tool-call GDN snapshot copy,
    #    bypasses hybrid_radix insert on both unfinished & finished, and frees all 3 GDN slots + KV pages
    for idx in range(4):
        eph_ids = torch.arange(100 + idx * 16, 108 + idx * 16, dtype=torch.int32)
        mr = cm.match_req(SimpleNamespace(input_ids=eph_ids, input_len=len(eph_ids), cache_priority="ephemeral"))
        assert nvme.lookup_calls == 1  # NVMe promotion skipped for ephemeral
        assert mr.cuda_handle.cached_len == 0
        eph_req = Req(
            input_ids=eph_ids,
            table_idx=1,
            cached_len=0,
            output_len=1,
            uid=20 + idx,
            sampling_params=SimpleNamespace(),
            cache_handle=mr.cuda_handle,
            cache_priority="ephemeral",
        )
        eph_req.linear_slot_idx = lsp.alloc(1)[0]
        eph_req.mamba_ping_pong = tuple(lsp.alloc(2))
        cm.lock(eph_req.cache_handle)
        cm.allocate_paged([eph_req])
        eph_req.cached_len = 8
        eph_req.mamba_last_track_seqlen = 4
        cm.cache_req(eph_req, finished=False)
        assert eph_req.mamba_last_track_seqlen is None
        assert cm.prefix_cache.match_prefix(eph_ids).cached_len == 0
        eph_req.toolcall_anchor_len = 8
        cm.snapshot_toolcall_anchor([eph_req])
        assert len(lsp.copy_calls) == 0  # no wasted GPU copy for ephemeral
        cm.cache_req(eph_req, finished=True)
        assert cm.prefix_cache.match_prefix(eph_ids).cached_len == 0
        assert len(cm.free_slots) == pages_after_pin
        assert lsp.num_free_slots == slots_after_pin

    # 3. Shared-prefix ephemeral request reuses warm pin prefix without freeing it
    shared_ids = torch.cat([pin_ids[:8], torch.arange(500, 504, dtype=torch.int32)])
    sm = cm.match_req(SimpleNamespace(input_ids=shared_ids, input_len=len(shared_ids), cache_priority="ephemeral"))
    assert nvme.lookup_calls == 1
    assert sm.cuda_handle.cached_len == 8
    page_table[2, :8] = sm.cuda_handle.get_matched_indices()
    s_req = Req(
        input_ids=shared_ids,
        table_idx=2,
        cached_len=8,
        output_len=1,
        uid=99,
        sampling_params=SimpleNamespace(),
        cache_handle=sm.cuda_handle,
        cache_priority="ephemeral",
    )
    s_req.linear_slot_idx = lsp.alloc(1)[0]
    s_req.mamba_ping_pong = tuple(lsp.alloc(2))
    cm.lock(s_req.cache_handle)
    cm.allocate_paged([s_req])
    s_req.cached_len = 12
    cm.cache_req(s_req, finished=True)
    assert cm.prefix_cache.match_prefix(shared_ids).cached_len == 8
    assert len(cm.free_slots) == pages_after_pin
    assert lsp.num_free_slots == slots_after_pin

    # 4. General request (cache_priority=None) still checks NVMe normally
    cm.match_req(SimpleNamespace(input_ids=torch.arange(700, 708, dtype=torch.int32), input_len=8, cache_priority=None))
    assert nvme.lookup_calls == 2
    assert cm.prefix_cache.match_prefix(pin_ids).cached_len == 8
    cm.check_integrity()


def test_ephemeral_cache_priority_bypasses_swa_radix_two_tier():
    from freetoken.core import Req
    from freetoken.scheduler.cache import CacheManager

    class _FakeSwaPool:
        def __init__(self, full_tokens: int, swa_tokens: int = 65, tier2_rows: int = 65) -> None:
            self.swa_paged = True
            self.swa_num_tokens = swa_tokens
            self.window_states = (SimpleNamespace(name="tier2", window=4),)
            self._full_to_swa = torch.zeros(full_tokens + 8, dtype=torch.int64)
            self._swa_free = torch.arange(1, swa_tokens, dtype=torch.int32)
            self._t2_map = torch.zeros(full_tokens + 8, dtype=torch.int64)
            self._t2_free = torch.arange(1, tier2_rows, dtype=torch.int32)
            self._t2_cap = tier2_rows - 1

        def alloc_swa(self, full_indices: torch.Tensor) -> None:
            n = int(full_indices.numel())
            if n == 0:
                return
            assert n <= self._swa_free.numel()
            self._full_to_swa[full_indices.to(torch.int64)] = self._swa_free[:n].to(torch.int64)
            self._swa_free = self._swa_free[n:]

        def free_swa(self, full_indices: torch.Tensor) -> None:
            if full_indices.numel() == 0:
                return
            fi = full_indices.to(torch.int64)
            rows = self._full_to_swa[fi]
            rows = rows[rows > 0]
            if rows.numel():
                self._swa_free = torch.cat([self._swa_free, rows.to(torch.int32)])
            self._full_to_swa[fi] = 0

        def swa_available_size(self) -> int:
            return int(self._swa_free.numel())

        def alloc_window(self, level: int, full_indices: torch.Tensor) -> None:
            if level == 1:
                return self.alloc_swa(full_indices)
            assert level == 2
            n = int(full_indices.numel())
            if n == 0:
                return
            assert n <= self._t2_free.numel()
            self._t2_map[full_indices.to(torch.int64)] = self._t2_free[:n].to(torch.int64)
            self._t2_free = self._t2_free[n:]

        def free_window(self, level: int, full_indices: torch.Tensor) -> None:
            if level == 1:
                return self.free_swa(full_indices)
            assert level == 2
            if full_indices.numel() == 0:
                return
            fi = full_indices.to(torch.int64)
            rows = self._t2_map[fi]
            rows = rows[rows > 0]
            if rows.numel():
                self._t2_free = torch.cat([self._t2_free, rows.to(torch.int32)])
            self._t2_map[fi] = 0

        def window_available_size(self, level: int) -> int:
            return self.swa_available_size() if level == 1 else int(self._t2_free.numel())

        def window_capacity(self, level: int) -> int:
            return (self.swa_num_tokens - 1) if level == 1 else self._t2_cap

    page_size = 4
    num_pages = 16
    page_table = torch.zeros((4, 32), dtype=torch.int32)
    swa_pool = _FakeSwaPool(full_tokens=num_pages * page_size)
    cm = CacheManager(
        num_pages=num_pages,
        page_size=page_size,
        page_table=page_table,
        type="swa_radix",
        swa_pool=swa_pool,
        sliding_window_size=8,
    )

    # 1. Insert warm pin prefix (8 tokens = 2 pages across full + tier-1 SWA + tier-2 state)
    pin_ids = torch.arange(10, 18, dtype=torch.int32)
    pin_mr = cm.match_req(SimpleNamespace(input_ids=pin_ids, input_len=len(pin_ids), cache_priority="pin"))
    pin_req = Req(
        input_ids=pin_ids,
        table_idx=0,
        cached_len=0,
        output_len=1,
        uid=1,
        sampling_params=SimpleNamespace(),
        cache_handle=pin_mr.cuda_handle,
        cache_priority="pin",
    )
    cm.lock(pin_req.cache_handle)
    cm.allocate_paged([pin_req])
    pin_req.cached_len = 8
    cm.cache_req(pin_req, finished=True)
    assert cm.prefix_cache.match_prefix(pin_ids).cached_len == 8
    pages_after_pin = len(cm.free_slots)
    swa_after_pin = swa_pool.swa_available_size()
    t2_after_pin = swa_pool.window_available_size(2)

    # 2. Ephemeral burst (unfinished + finished) must not insert and must return all 3 pool tiers
    for idx in range(4):
        eph_ids = torch.arange(100 + idx * 16, 108 + idx * 16, dtype=torch.int32)
        mr = cm.match_req(SimpleNamespace(input_ids=eph_ids, input_len=len(eph_ids), cache_priority="ephemeral"))
        assert mr.cuda_handle.cached_len == 0
        eph_req = Req(
            input_ids=eph_ids,
            table_idx=1,
            cached_len=0,
            output_len=1,
            uid=30 + idx,
            sampling_params=SimpleNamespace(),
            cache_handle=mr.cuda_handle,
            cache_priority="ephemeral",
        )
        cm.lock(eph_req.cache_handle)
        cm.allocate_paged([eph_req])
        eph_req.cached_len = 8
        cm.cache_req(eph_req, finished=False)
        assert cm.prefix_cache.match_prefix(eph_ids).cached_len == 0
        cm.cache_req(eph_req, finished=True)
        assert cm.prefix_cache.match_prefix(eph_ids).cached_len == 0
        assert len(cm.free_slots) == pages_after_pin
        assert swa_pool.swa_available_size() == swa_after_pin
        assert swa_pool.window_available_size(2) == t2_after_pin

    # 3. Shared-prefix ephemeral request preserves warm pin prefix and leaks 0 slots
    shared_ids = torch.cat([pin_ids[:4], torch.arange(500, 504, dtype=torch.int32)])
    sm = cm.match_req(SimpleNamespace(input_ids=shared_ids, input_len=len(shared_ids), cache_priority="ephemeral"))
    assert sm.cuda_handle.cached_len == 4
    page_table[2, :4] = sm.cuda_handle.get_matched_indices()
    s_req = Req(
        input_ids=shared_ids,
        table_idx=2,
        cached_len=4,
        output_len=1,
        uid=99,
        sampling_params=SimpleNamespace(),
        cache_handle=sm.cuda_handle,
        cache_priority="ephemeral",
    )
    cm.lock(s_req.cache_handle)
    cm.allocate_paged([s_req])
    s_req.cached_len = 8
    cm.cache_req(s_req, finished=False)
    assert cm.prefix_cache.match_prefix(shared_ids).cached_len == 4
    cm.cache_req(s_req, finished=True)
    assert cm.prefix_cache.match_prefix(shared_ids).cached_len == 4
    assert len(cm.free_slots) == pages_after_pin
    assert swa_pool.swa_available_size() == swa_after_pin
    assert swa_pool.window_available_size(2) == t2_after_pin

    # 4. Exact pool conservation across full, tier-1 SWA, and tier-2 state rows
    assert cm.prefix_cache.match_prefix(pin_ids).cached_len == 8
    cm.check_integrity()
