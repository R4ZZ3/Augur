"""Unit tests verifying NemoChonk (Mistral Large 5) shortcut_moe reads pre-mixer / pre-attention states."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from freetoken.models.mistral_large5.model import (
    DecoderLayer,
    WideConnection,
    _read_streams,
)
from freetoken.models.mistral_large5.mtp import MistralLarge5MTPDraft


class _ScaleNorm:
    def __init__(self, scale: float):
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _ConstAttention:
    """Returns a large deterministic update so pre-mixer vs post-mixer streams differ sharply."""

    def __init__(self, shift: float = 3.5):
        self.shift = shift

    def forward(self, normed: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return torch.full_like(normed, self.shift)


def _make_stub_decoder_layer(n_streams: int = 4, hidden: int = 16) -> tuple[DecoderLayer, dict[str, torch.Tensor]]:
    torch.manual_seed(123)
    layer = DecoderLayer.__new__(DecoderLayer)
    layer.args = SimpleNamespace(num_residual_streams=n_streams, hidden_size=hidden)
    layer.attention_connection = WideConnection(n=n_streams, max_forget=0.1)
    layer.attention_connection.reader.read_logit = torch.linspace(-0.5, 0.5, n_streams)
    layer.attention_connection.writer.write_logit = torch.full((n_streams,), 1.2)
    layer.attention_connection.writer.discount.retention_logit = torch.full((n_streams,), 0.4)
    layer.attention_norm = _ScaleNorm(0.9)
    layer.attention = _ConstAttention(shift=4.0)

    layer.ffn_connection = WideConnection(n=n_streams, max_forget=0.1)
    layer.ffn_connection.reader.read_logit = torch.linspace(0.3, -0.3, n_streams)
    layer.ffn_connection.writer.write_logit = torch.full((n_streams,), 0.2)
    layer.ffn_connection.writer.discount.retention_logit = torch.full((n_streams,), 0.5)
    layer.ffn_norm = _ScaleNorm(1.1)

    layer.routed_expert_norm = object()  # non-None sentinel enabling shortcut MoE branch
    layer.shortcut_moe_reader = SimpleNamespace(read_logit=torch.tensor([0.7, -0.4, 0.2, -0.9], dtype=torch.float32))
    layer.shortcut_moe_pre_norm = _ScaleNorm(0.75)

    captured: dict[str, torch.Tensor] = {}

    def _capture_moe(ffn_in: torch.Tensor, shortcut_in: torch.Tensor):
        captured["ffn_in"] = ffn_in.detach().clone()
        captured["shortcut_in"] = shortcut_in.detach().clone()
        return shortcut_in * 0.1, ffn_in * 0.2

    layer._moe_forward = _capture_moe
    return layer, captured


@torch.inference_mode()
@pytest.mark.parametrize("T", [4, 600])
@pytest.mark.parametrize("inplace_streams", [False, True])
def test_decoder_layer_shortcut_moe_reads_pre_mixer_streams(T: int, inplace_streams: bool):
    n_streams, hidden = 4, 16
    layer, captured = _make_stub_decoder_layer(n_streams=n_streams, hidden=hidden)
    torch.manual_seed(7)
    pre_streams = torch.randn(T, n_streams * hidden, dtype=torch.bfloat16)

    # Expected shortcut_in comes strictly from pre-mixer streams BEFORE attention_connection.write
    factors = torch.sigmoid(layer.shortcut_moe_reader.read_logit.float())
    expected_sx = _read_streams(pre_streams.view(T, n_streams, hidden), factors).to(pre_streams.dtype)
    expected_shortcut = layer.shortcut_moe_pre_norm.forward(expected_sx)

    # Compute post-mixer streams separately to verify shortcut_in does NOT match post-mixer
    x_attn, _ = layer.attention_connection.unpack(pre_streams.clone())
    mixer_out = layer.attention.forward(layer.attention_norm.forward(x_attn))
    post_streams = layer.attention_connection.write(pre_streams.clone(), mixer_out, inplace=False)
    post_sx = _read_streams(post_streams.view(T, n_streams, hidden), factors).to(post_streams.dtype)
    post_shortcut = layer.shortcut_moe_pre_norm.forward(post_sx)
    assert (post_shortcut.float() - expected_shortcut.float()).abs().max().item() > 1.0

    # Expected ffn_in comes from post-mixer streams
    ffn_x, _ = layer.ffn_connection.unpack(post_streams)
    expected_ffn_in = layer.ffn_norm.forward(ffn_x)

    input_clone = pre_streams.clone()
    out = layer.forward(input_clone, inplace_streams=inplace_streams)
    assert out.shape == (T, n_streams * hidden)
    if T > 512 and inplace_streams:
        # Prove WideConnection.write genuinely aliased/mutated streams in-place while shortcut_in stayed pre-mixer
        assert out.data_ptr() == input_clone.data_ptr()
    assert torch.equal(captured["shortcut_in"], expected_shortcut)
    assert torch.equal(captured["ffn_in"], expected_ffn_in)


@pytest.mark.parametrize("output_rows", [None, torch.tensor([2], dtype=torch.int64), torch.tensor([0, 3], dtype=torch.int64)])
def test_mtp_draft_shortcut_moe_reads_pre_attention_x(output_rows: torch.Tensor | None):
    hidden = 16
    torch.manual_seed(19)
    draft = MistralLarge5MTPDraft.__new__(MistralLarge5MTPDraft)
    draft.mtp_norm_e = _ScaleNorm(1.0)
    draft.mtp_norm_h = _ScaleNorm(1.0)
    w_proj = torch.randn(hidden, 2 * hidden) * 0.2
    draft.mtp_linear = SimpleNamespace(forward=lambda z: z @ w_proj.t())
    draft.mtp_norm = _ScaleNorm(1.0)

    captured: dict[str, torch.Tensor] = {}

    class _Layer:
        attention_norm = _ScaleNorm(0.9)
        attention = _ConstAttention(shift=5.0)
        ffn_norm = _ScaleNorm(1.1)
        shortcut_moe_pre_norm = _ScaleNorm(0.8)

        def _moe_forward(self, ffn_in: torch.Tensor, shortcut_in: torch.Tensor):
            captured["ffn_in"] = ffn_in.detach().clone()
            captured["shortcut_in"] = shortcut_in.detach().clone()
            return shortcut_in * 0.1, ffn_in * 0.2

    layer = _Layer()
    draft.layers = SimpleNamespace(op_list=[layer])

    embeds = torch.randn(4, hidden)
    prev_h = torch.randn(4, hidden)
    x_pre = draft.mtp_linear.forward(torch.cat([embeds, prev_h], dim=-1))
    s_post = x_pre + layer.attention.forward(layer.attention_norm.forward(x_pre))

    out = draft.forward_hidden(embeds, prev_h, output_rows=output_rows)
    if output_rows is not None:
        exp_x = x_pre.index_select(0, output_rows)
        exp_s = s_post.index_select(0, output_rows)
    else:
        exp_x = x_pre
        exp_s = s_post

    expected_shortcut = layer.shortcut_moe_pre_norm.forward(exp_x)
    expected_ffn = layer.ffn_norm.forward(exp_s)
    # Post-attention shortcut would differ by ~4.0 everywhere
    assert (layer.shortcut_moe_pre_norm.forward(exp_s) - expected_shortcut).abs().max().item() > 3.0
    assert torch.allclose(captured["shortcut_in"], expected_shortcut, atol=1e-6)
    assert torch.allclose(captured["ffn_in"], expected_ffn, atol=1e-6)
    assert out.shape == exp_s.shape


@torch.inference_mode()
def test_decoder_layer_premixer_overlap_order_and_bit_exact(monkeypatch):
    """Pre-mixer overlap must launch routed MoE before mixer and finish after shared_experts, bit-exact."""
    import freetoken.models.mistral_large5.model as ml5_mod

    n_streams, hidden = 4, 16
    layer, _ = _make_stub_decoder_layer(n_streams=n_streams, hidden=hidden)
    events: list[str] = []

    orig_attn = layer.attention.forward

    def _trace_attn(normed, *a, **kw):
        events.append("mixer")
        return orig_attn(normed, *a, **kw)

    layer.attention = SimpleNamespace(forward=_trace_attn)
    layer.args = SimpleNamespace(
        num_residual_streams=n_streams, hidden_size=hidden, activation_tanh_clamp_scale=7.0
    )
    torch.manual_seed(42)
    w1 = torch.randn(32, hidden, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(hidden, 32, dtype=torch.bfloat16) * 0.1
    layer.shared_experts = SimpleNamespace(w1=SimpleNamespace(weight=w1), w2=SimpleNamespace(weight=w2))

    orig_crelu2 = ml5_mod._crelu2

    def _trace_crelu2(x, body, lim):
        events.append("shared")
        return orig_crelu2(x, body, lim)

    monkeypatch.setattr(ml5_mod, "_crelu2", _trace_crelu2)
    monkeypatch.setattr(ml5_mod, "get_global_ctx", lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=False)))

    def _begin(shortcut_in):
        events.append("begin_routed")
        return shortcut_in * 0.1

    def _finish(handle):
        events.append("finish_routed")
        return handle

    def _serial_moe(ffn_in, shortcut_in):
        shared = _trace_crelu2(ffn_in, layer.shared_experts, layer.args.activation_tanh_clamp_scale)
        return shortcut_in * 0.1, shared

    layer._begin_moe_routed = _begin
    layer._finish_moe_routed = _finish
    layer._moe_forward = _serial_moe

    torch.manual_seed(99)
    inp = torch.randn(4, n_streams * hidden, dtype=torch.bfloat16)

    layer._premixer_overlap = False
    events.clear()
    out_serial = layer.forward(inp.clone())
    assert events == ["mixer", "shared"]

    layer._premixer_overlap = True
    events.clear()
    out_overlap = layer.forward(inp.clone())
    assert events == ["begin_routed", "mixer", "shared", "finish_routed"]
    assert torch.equal(out_overlap, out_serial)


@torch.inference_mode()
def test_mtp_draft_premixer_overlap_order_and_bit_exact(monkeypatch):
    import freetoken.core as core_mod
    import freetoken.models.mistral_large5.model as ml5_mod

    hidden = 16
    torch.manual_seed(19)
    draft = MistralLarge5MTPDraft.__new__(MistralLarge5MTPDraft)
    draft.mtp_norm_e = _ScaleNorm(1.0)
    draft.mtp_norm_h = _ScaleNorm(1.0)
    w_proj = torch.randn(hidden, 2 * hidden, dtype=torch.bfloat16) * 0.2
    draft.mtp_linear = SimpleNamespace(forward=lambda z: z @ w_proj.t())
    draft.mtp_norm = _ScaleNorm(1.0)
    w1 = torch.randn(32, hidden, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(hidden, 32, dtype=torch.bfloat16) * 0.1
    events: list[str] = []

    orig_crelu2 = ml5_mod._crelu2

    def _trace_crelu2(x, body, lim):
        events.append("shared")
        return orig_crelu2(x, body, lim)

    monkeypatch.setattr(ml5_mod, "_crelu2", _trace_crelu2)
    monkeypatch.setattr(core_mod, "get_global_ctx", lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=False)))

    class _Layer:
        _premixer_overlap = False
        args = SimpleNamespace(activation_tanh_clamp_scale=7.0)
        attention_norm = _ScaleNorm(0.9)
        ffn_norm = _ScaleNorm(1.1)
        shortcut_moe_pre_norm = _ScaleNorm(0.8)
        shared_experts = SimpleNamespace(w1=SimpleNamespace(weight=w1), w2=SimpleNamespace(weight=w2))

        class attention:
            @staticmethod
            def forward(normed):
                events.append("attn")
                return torch.full_like(normed, 5.0)

        def _begin_moe_routed(self, shortcut_in):
            events.append("begin_routed")
            return shortcut_in * 0.1

        def _finish_moe_routed(self, handle):
            events.append("finish_routed")
            return handle

        def _moe_forward(self, ffn_in, shortcut_in):
            shared = _trace_crelu2(ffn_in, self.shared_experts, self.args.activation_tanh_clamp_scale)
            return shortcut_in * 0.1, shared

    layer = _Layer()
    draft.layers = SimpleNamespace(op_list=[layer])

    embeds = torch.randn(4, hidden, dtype=torch.bfloat16)
    prev_h = torch.randn(4, hidden, dtype=torch.bfloat16)

    layer._premixer_overlap = False
    events.clear()
    out_serial = draft.forward_hidden(embeds, prev_h, output_rows=None)
    assert events == ["attn", "shared"]

    layer._premixer_overlap = True
    events.clear()
    out_overlap = draft.forward_hidden(embeds, prev_h, output_rows=None)
    assert events == ["begin_routed", "attn", "shared", "finish_routed"]
    assert torch.equal(out_overlap, out_serial)

    # Also verify output_rows (FREETOKEN_MTP_ROW_SELECT=1) stacks with _premixer_overlap bit-exactly:
    # attention still sees all 4 rows, while routed/shared MoE run only on the selected 1 row.
    seen_shapes: dict[str, int] = {}
    orig_attn_fwd = layer.attention.forward
    orig_begin = layer._begin_moe_routed

    def _rec_attn(normed):
        seen_shapes["attn_rows"] = int(normed.shape[0])
        return orig_attn_fwd(normed)

    def _rec_begin(shortcut_in):
        seen_shapes["routed_rows"] = int(shortcut_in.shape[0])
        return orig_begin(shortcut_in)

    layer.attention = SimpleNamespace(forward=_rec_attn)
    layer._begin_moe_routed = _rec_begin
    sel = torch.tensor([2], dtype=torch.int64)

    layer._premixer_overlap = False
    events.clear()
    out_sel_serial = draft.forward_hidden(embeds, prev_h, output_rows=sel)
    assert events == ["attn", "shared"]

    layer._premixer_overlap = True
    events.clear()
    seen_shapes.clear()
    out_sel_overlap = draft.forward_hidden(embeds, prev_h, output_rows=sel)
    assert events == ["begin_routed", "attn", "shared", "finish_routed"]
    assert seen_shapes == {"routed_rows": 1, "attn_rows": 4}
    assert torch.equal(out_sel_overlap, out_sel_serial)

    # Empty output_rows must still run attention on all rows and return empty [0, hidden].
    events.clear()
    seen_shapes.clear()
    out_empty = draft.forward_hidden(embeds, prev_h, output_rows=torch.empty((0,), dtype=torch.int64))
    assert events == ["attn"]
    assert seen_shapes == {"attn_rows": 4}
    assert out_empty.shape == (0, hidden)


def test_offload_moe_begin_finish_hook_compatibility(monkeypatch):
    """Verify begin_decode_routed/finish_decode_routed handles sync-only, wrapped, None/multi-pool, and true split hooks."""
    import freetoken.layers.moe as moe_mod
    from freetoken.layers.moe import OffloadMoELayer
    from freetoken.moe.decode_hooks import DecodeHooks
    from freetoken.moe.routing_recorder import ProfileWindow

    class _SyncOnlyHooks(DecodeHooks):
        def __init__(self):
            self.counts = {"observe": 0, "copy_missing": 0, "begin_copy": 0}

        def observe(self, layer_id, hidden, router_logits, topk_ids):
            self.counts["observe"] += 1

        def copy_missing(self, cache, layer_id):
            self.counts["copy_missing"] += 1
            return True

        def begin_copy(self, cache, layer_id):
            self.counts["begin_copy"] += 1
            raise RuntimeError("DecodeHooks cannot split its copy")

    class _MultiPoolSplitHooks(DecodeHooks):
        supports_split_copy = True

        def __init__(self):
            self.counts = {"observe": 0, "copy_missing": 0, "begin_copy": 0}

        def observe(self, layer_id, hidden, router_logits, topk_ids):
            self.counts["observe"] += 1

        def copy_missing(self, cache, layer_id):
            self.counts["copy_missing"] += 1
            return True

        def begin_copy(self, cache, layer_id):
            self.counts["begin_copy"] += 1
            return None

    class _TrueSplitHooks(DecodeHooks):
        supports_split_copy = True

        def __init__(self):
            self.counts = {"observe": 0, "copy_missing": 0, "begin_copy": 0, "join": 0}

        def observe(self, layer_id, hidden, router_logits, topk_ids):
            self.counts["observe"] += 1

        def copy_missing(self, cache, layer_id):
            self.counts["copy_missing"] += 1
            return True

        def begin_copy(self, cache, layer_id):
            self.counts["begin_copy"] += 1
            return lambda: self.counts.__setitem__("join", self.counts["join"] + 1)

    class _FakeExecutor:
        def __init__(self):
            self.submits = 0
            self.syncs = 0

        def decode_submit(self, layer_id, x, w, ids):
            self.submits += 1
            return x * 0.25

        def decode_sync(self, pending, add_to=None):
            self.syncs += 1
            return pending if add_to is None else (add_to + pending)

    def _run_case(hooks, *, decode_target: str, overlap_resident: bool):
        monkeypatch.setattr(moe_mod, "_OVERLAP_RESIDENT", overlap_resident)
        monkeypatch.setattr(moe_mod, "_HYBRID_OVERLAP", True)
        ensure_calls = {"n": 0}
        cache_copy_calls = {"n": 0}
        ex = _FakeExecutor()
        slot_for_id = [torch.tensor([0, 1, -1, -1], dtype=torch.int32)]

        class _FakeCache:
            def __init__(self):
                self.decode_hooks = hooks
                self.decode_target = decode_target
                self.cpu_executor = ex
                self.slot_for_id = slot_for_id
                self.bank_schema = ("gate_up",)

            def is_cpu_layer(self, layer_id):
                return False

            def ensure_experts(self, layer_id, topk_ids):
                ensure_calls["n"] += 1

            def ensure_experts_hybrid(self, layer_id, topk_ids, topk_weights, clamp=False):
                ensure_calls["n"] += 1
                return topk_ids, topk_weights, topk_ids

            def copy_missing(self):
                cache_copy_calls["n"] += 1

            def pool_bank_views(self, layer_id):
                return (torch.zeros(1),)

            def alphas_for_slots(self, layer_id):
                return None

        layer = OffloadMoELayer.__new__(OffloadMoELayer)
        layer.layer_id = 0
        layer.offload_cache = _FakeCache()
        layer.apply_router_weight_on_input = False
        layer.quant_method = SimpleNamespace(kernel=SimpleNamespace(supports_inactive_slots=True))
        layer._expert_gemm = lambda cache, x, w, ids, **kw: x * 0.5
        layer._maybe_all_reduce = lambda t: t

        x = torch.ones((2, 8), dtype=torch.bfloat16)
        w = torch.ones((2, 2), dtype=torch.float32)
        ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32)
        handle = layer.begin_decode_routed(x, w, ids)
        out = layer.finish_decode_routed(handle)
        return out, ensure_calls["n"], cache_copy_calls["n"]

    # 1. Sync-only hook (bare & wrapped in ProfileWindow): never calls begin_copy, calls copy_missing once
    for target, ov in [("hybrid", False), ("gpu", False), ("gpu", True)]:
        h_sync = _SyncOnlyHooks()
        _, ens, ccopy = _run_case(h_sync, decode_target=target, overlap_resident=ov)
        assert (ens, ccopy) == (1, 0)
        assert h_sync.counts == {"observe": 1, "copy_missing": 1, "begin_copy": 0}

        h_inner = _SyncOnlyHooks()
        h_wrap = ProfileWindow(h_inner, frozenset({1}))
        assert h_wrap.supports_split_copy is False
        _, ens_w, ccopy_w = _run_case(h_wrap, decode_target=target, overlap_resident=ov)
        assert (ens_w, ccopy_w) == (1, 0)
        assert h_inner.counts == {"observe": 1, "copy_missing": 1, "begin_copy": 0}

    # 2. Multi-pool / None-returning split hook: calls begin_copy once, falls back to copy_missing once
    for target, ov in [("hybrid", False), ("gpu", False), ("gpu", True)]:
        h_mp = _MultiPoolSplitHooks()
        _, ens, ccopy = _run_case(h_mp, decode_target=target, overlap_resident=ov)
        assert (ens, ccopy) == (1, 0)
        assert h_mp.counts == {"observe": 1, "copy_missing": 1, "begin_copy": 1}

    # 3. True split hook (bare & wrapped in ProfileWindow): begin_copy once, join once, copy_missing 0
    for target, ov in [("hybrid", False), ("gpu", False), ("gpu", True)]:
        h_sp = _TrueSplitHooks()
        _, ens, ccopy = _run_case(h_sp, decode_target=target, overlap_resident=ov)
        assert (ens, ccopy) == (1, 0)
        assert h_sp.counts == {"observe": 1, "copy_missing": 0, "begin_copy": 1, "join": 1}

        h_sp_in = _TrueSplitHooks()
        h_sp_wrap = ProfileWindow(h_sp_in, frozenset({1}))
        assert h_sp_wrap.supports_split_copy is True
        _, ens_w, ccopy_w = _run_case(h_sp_wrap, decode_target=target, overlap_resident=ov)
        assert (ens_w, ccopy_w) == (1, 0)
        assert h_sp_in.counts == {"observe": 1, "copy_missing": 0, "begin_copy": 1, "join": 1}


def test_windows_leave_background_priority_safe(monkeypatch):
    from freetoken.server.launch import _leave_background_priority_windows

    monkeypatch.delenv("FREETOKEN_WIN_DISABLE_ECOQOS", raising=False)
    res_def = _leave_background_priority_windows()
    assert isinstance(res_def, bool)
    monkeypatch.setenv("FREETOKEN_WIN_DISABLE_ECOQOS", "1")
    res_eco = _leave_background_priority_windows()
    assert isinstance(res_eco, bool)


def test_mistral_large5_speculative_token_map_keep_rows(tmp_path, monkeypatch):
    """Verify --speculative-token-map slicing and MTPProposer._draft_token remapping on a synthetic 512x64 head."""
    import numpy as np
    from freetoken.distributed import info as dist_info
    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.spec.mtp.proposer import MTPProposer, read_token_map

    monkeypatch.setattr(dist_info, "_TP_INFO", dist_info.DistributedInfo(0, 1))
    vocab_size, dim = 512, 64
    keep_ids = np.arange(0, 256, 2, dtype="<i4")  # 128 distinct even token IDs (non-identity mapping)
    map_path = tmp_path / "draft_vocab_128.bin"
    map_path.write_bytes(keep_ids.tobytes())

    loaded_ids = read_token_map(str(map_path), vocab_size)
    assert loaded_ids.tolist() == keep_ids.tolist()

    head = ParallelLMHead(num_embeddings=vocab_size, embedding_dim=dim, tie_word_embeddings=False, quant_config=None)
    torch.manual_seed(17)
    with torch.no_grad():
        head.weight.copy_(torch.randn(vocab_size, dim, dtype=torch.bfloat16) * 0.1)
        # Force known non-identity winners in the kept subset:
        # sub_idx=37 -> full token ID 74, sub_idx=91 -> full token ID 182.
        w_row0 = torch.randn(dim, dtype=torch.bfloat16)
        w_row1 = torch.randn(dim, dtype=torch.bfloat16)
        head.weight[74].copy_(w_row0 * 8.0)
        head.weight[182].copy_(w_row1 * 8.0)

    fake_model = SimpleNamespace(lm_head=head)
    fake_cfg = SimpleNamespace(speculative_token_map=str(map_path), model_config=SimpleNamespace(quant=None))
    MTPProposer.prepare_target(fake_cfg, fake_model)
    assert head.kept_rows is not None
    kept_head, hot_ids = head.kept_rows
    assert hot_ids.tolist() == keep_ids.tolist()

    x = torch.stack([w_row0, w_row1], dim=0)
    full_logits = head.logits(x)
    sub_logits = kept_head.logits(x)
    assert torch.equal(sub_logits, full_logits[:, hot_ids])
    assert sub_logits.argmax(dim=-1).tolist() == [37, 91]

    # Exercise MTPProposer._draft_token and _draft_token_and_prob directly to catch any dropped hot_ids remap.
    proposer = object.__new__(MTPProposer)
    proposer.lm_head = kept_head
    proposer.hot_ids = hot_ids
    proposer.draft = SimpleNamespace(head_input=lambda h: h)
    drafted = proposer._draft_token(x)
    drafted_with_prob, _ = proposer._draft_token_and_prob(x)
    assert drafted.tolist() == [74, 182]
    assert drafted_with_prob.tolist() == [74, 182]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton fused_recurrent GDP verify test")
@pytest.mark.parametrize("inplace_final_state", [False, True])
def test_gdp_verify_store_final_state_false_bit_exact_and_no_mutation(inplace_final_state):
    """Verify store_final_state=False skips dead state writes bit-exactly without mutating initial_state."""
    from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule

    dev = torch.device("cuda")
    torch.manual_seed(123)
    T, hk, hv, dk, dv = 12, 16, 32, 128, 128
    q = torch.randn((1, T, hk, dk), dtype=torch.bfloat16, device=dev) * 0.2
    k = torch.randn((1, T, hk, dk), dtype=torch.bfloat16, device=dev) * 0.2
    v = torch.randn((1, T, hv, dv), dtype=torch.bfloat16, device=dev) * 0.2
    g = -torch.rand((1, T, hv), dtype=torch.float32, device=dev) * 0.5
    beta = torch.rand((1, T, hv), dtype=torch.float32, device=dev)
    h0_base = torch.randn((2, hv, dv, dk), dtype=torch.float32, device=dev) * 0.1
    cu = torch.tensor([0, T], dtype=torch.int64, device=dev)
    ssm_idx = torch.full((1, T), 1, dtype=torch.int64, device=dev)

    h0_ref_in = h0_base.clone()
    o_ref, ht_ref = fused_recurrent_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, scale=dk**-0.5,
        initial_state=h0_ref_in, inplace_final_state=inplace_final_state, cu_seqlens=cu,
        ssm_state_indices=ssm_idx, use_qk_l2norm_in_kernel=True, store_final_state=True,
    )
    assert ht_ref is not None
    if not inplace_final_state:
        assert torch.equal(h0_ref_in, h0_base)

    h0_fast = h0_base.clone()
    o_fast, ht_fast = fused_recurrent_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, scale=dk**-0.5,
        initial_state=h0_fast, inplace_final_state=inplace_final_state, cu_seqlens=cu,
        ssm_state_indices=ssm_idx, use_qk_l2norm_in_kernel=True, store_final_state=False,
    )
    assert ht_fast is None
    assert torch.equal(h0_fast, h0_base)
    assert torch.equal(o_fast, o_ref)
