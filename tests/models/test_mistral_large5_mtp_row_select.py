"""Unit tests for single-layer MTP tokenwise FFN/MoE row selection."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from freetoken.models.mistral_large5.mtp import MistralLarge5MTPDraft


class _IdentityNorm:
    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _LinearOp:
    def __init__(self, w: torch.Tensor):
        self.w = w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w.t()


class _FakeAttn:
    """Records every KV row written so we prove row selection never drops attention/KV writes."""

    def __init__(self, hidden: int):
        self.kv_log: list[torch.Tensor] = []
        self.w = torch.randn(hidden, hidden) * 0.1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.kv_log.append(x.detach().clone())
        # Causal prefix mean so every row depends on all earlier rows
        csum = x.cumsum(dim=0)
        denom = torch.arange(1, x.shape[0] + 1, dtype=x.dtype, device=x.device).unsqueeze(1)
        return (csum / denom) @ self.w.t()


class _FakeLayer:
    def __init__(self, hidden: int):
        self.attention_norm = _IdentityNorm(0.9)
        self.attention = _FakeAttn(hidden)
        self.ffn_norm = _IdentityNorm(1.1)
        self.shortcut_moe_pre_norm = _IdentityNorm(0.8)
        self.w_routed = torch.randn(hidden, hidden) * 0.1
        self.w_shared = torch.randn(hidden, hidden) * 0.1
        self.moe_calls: list[int] = []

    def _moe_forward(self, ffn_in: torch.Tensor, shortcut_in: torch.Tensor):
        self.moe_calls.append(int(ffn_in.shape[0]))
        routed = torch.relu(shortcut_in @ self.w_routed.t())
        shared = torch.relu(ffn_in @ self.w_shared.t())
        return routed, shared


def _make_stub_draft(hidden: int = 16) -> tuple[MistralLarge5MTPDraft, _FakeLayer]:
    torch.manual_seed(42)
    draft = MistralLarge5MTPDraft.__new__(MistralLarge5MTPDraft)
    draft.mtp_norm_e = _IdentityNorm(1.0)
    draft.mtp_norm_h = _IdentityNorm(1.0)
    draft.mtp_linear = _LinearOp(torch.randn(hidden, 2 * hidden) * 0.1)
    layer = _FakeLayer(hidden)
    draft.layers = SimpleNamespace(op_list=[layer])
    draft.mtp_norm = _IdentityNorm(1.05)
    return draft, layer


@pytest.mark.parametrize("emitted", [0, 1, 2, 3])
def test_forward_hidden_row_select_exact_all_accept_counts(emitted: int):
    draft, layer = _make_stub_draft(hidden=16)
    embeds = torch.randn(4, 16)
    prev_h = torch.randn(4, 16)

    full = draft.forward_hidden(embeds, prev_h)
    kv_full = layer.attention.kv_log[-1]
    assert layer.moe_calls[-1] == 4

    idx = torch.tensor([emitted], dtype=torch.int64)
    sel = draft.forward_hidden(embeds, prev_h, output_rows=idx)
    kv_sel = layer.attention.kv_log[-1]

    # Attention/KV saw ALL 4 rows identically
    assert torch.equal(kv_sel, kv_full)
    # MoE ran on ONLY 1 row instead of 4
    assert layer.moe_calls[-1] == 1
    assert sel.shape == (1, 16)
    assert torch.allclose(sel, full[idx], atol=1e-6, rtol=0.0)


def test_forward_hidden_empty_output_rows_skips_moe_completely():
    draft, layer = _make_stub_draft(hidden=16)
    embeds = torch.randn(12, 16)
    prev_h = torch.randn(12, 16)

    full = draft.forward_hidden(embeds, prev_h)
    kv_full = layer.attention.kv_log[-1]
    calls_before = len(layer.moe_calls)

    empty_idx = torch.empty((0,), dtype=torch.int64)
    out = draft.forward_hidden(embeds, prev_h, output_rows=empty_idx)
    kv_sel = layer.attention.kv_log[-1]

    assert out.shape == (0, 16)
    assert torch.equal(kv_sel, kv_full)
    # Zero MoE calls on intermediate prefill chunks!
    assert len(layer.moe_calls) == calls_before
    # Also test multi-row selection (e.g. bs=2 finals)
    multi_idx = torch.tensor([3, 11], dtype=torch.int64)
    out_m = draft.forward_hidden(embeds, prev_h, output_rows=multi_idx)
    assert layer.moe_calls[-1] == 2
    assert torch.allclose(out_m, full[multi_idx], atol=1e-6, rtol=0.0)


class _StubEmbed:
    def __init__(self, vocab: int, hidden: int):
        self.w = torch.randn(vocab, hidden) * 0.2

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.w[ids.long()]


class _StubLMHead:
    def __init__(self, vocab: int, hidden: int):
        self.w = torch.randn(vocab, hidden) * 0.2

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.w.t()


class _StubBackend:
    def prepare_metadata(self, batch):
        batch.attn_metadata = SimpleNamespace(stub=True)


def _make_stub_proposer(monkeypatch, *, hidden: int = 16, vocab: int = 32, k: int = 3):
    from freetoken.core import Context, set_global_ctx
    from freetoken.spec.mtp.proposer import MTPProposer

    draft, layer = _make_stub_draft(hidden=hidden)
    draft._embed_tokens = _StubEmbed(vocab, hidden)
    draft.head_input = lambda h: h

    proposer = MTPProposer.__new__(MTPProposer)
    proposer.draft = draft
    proposer.lm_head = _StubLMHead(vocab, hidden)
    proposer.hot_ids = None
    proposer.k = k
    proposer.mrope = False
    proposer.device = torch.device("cpu")
    proposer.kv = SimpleNamespace(stub="draft_kv")
    proposer.extend_backend = _StubBackend()
    proposer.chain_backend = _StubBackend()
    proposer.extend_graphs = None
    proposer.chain_graphs = None
    proposer.suffix_cache = None
    proposer._prefill_state = {}
    proposer._prefill_sink = None
    proposer.relay = SimpleNamespace(
        hidden=torch.zeros(4, hidden),
        d1=torch.zeros(4, dtype=torch.int64),
        p1=torch.zeros(4, dtype=torch.float32),
        carry=torch.zeros(4, hidden),
    )
    proposer.verify_hidden = torch.zeros(16, hidden)
    proposer.picked_rows = torch.zeros(4, dtype=torch.int64)
    proposer.ctx = SimpleNamespace(page_table=torch.arange(64, dtype=torch.int32).view(1, 64).expand(4, 64).clone())

    # Replace pin_memory().to(...) and make_device_tensor for CPU-only test environments and bind global context via monkeypatch
    import freetoken.core as ft_core
    from freetoken.spec.mtp import proposer as proposer_mod

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(
        proposer_mod,
        "make_device_tensor",
        lambda data, dtype, device: torch.tensor(data, dtype=dtype, device=device),
    )
    gctx = Context(page_size=1)
    gctx.kv_cache = SimpleNamespace(stub="target_kv")
    gctx.attn_backend = _StubBackend()
    gctx.page_table = proposer.ctx.page_table
    monkeypatch.setattr(ft_core, "_GLOBAL_CTX", gctx)
    return proposer, layer, gctx


def _make_req(uid: int, table_idx: int, cached_len: int, device_len: int, prompt_len: int):
    return SimpleNamespace(
        uid=uid,
        table_idx=table_idx,
        cached_len=cached_len,
        device_len=device_len,
        prompt_len=prompt_len,
        mrope_delta=0,
        mrope_positions_full=None,
    )


def test_proposer_on_prefill_mixed_final_intermediate_and_cached_resume(monkeypatch):
    """Exercise real MTPProposer.on_prefill across mixed intermediate+final, continuation carry, and cached resume."""
    from freetoken.core import Batch

    proposer_off, layer_off, _ = _make_stub_proposer(monkeypatch)
    proposer_on, layer_on, _ = _make_stub_proposer(monkeypatch)

    # Sync weights identically between row-select OFF and ON proposers
    proposer_on.draft.embed_tokens.w.copy_(proposer_off.draft.embed_tokens.w)
    proposer_on.lm_head.w.copy_(proposer_off.lm_head.w)
    proposer_on.draft.mtp_linear.w.copy_(proposer_off.draft.mtp_linear.w)
    layer_on.attention.w.copy_(layer_off.attention.w)
    layer_on.w_routed.copy_(layer_off.w_routed)
    layer_on.w_shared.copy_(layer_off.w_shared)

    # Step 1: Mixed batch - req A is an intermediate chunk [0, 5) of prompt_len=8; req B is a cached final [4, 7) of prompt_len=7.
    req_a1 = _make_req(uid=10, table_idx=0, cached_len=0, device_len=5, prompt_len=8)
    req_b = _make_req(uid=11, table_idx=1, cached_len=4, device_len=7, prompt_len=7)
    batch1 = Batch(reqs=[req_a1, req_b], phase="prefill")
    batch1.padded_reqs = [req_a1, req_b]
    batch1.input_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int64)
    hidden1 = torch.randn(8, 16)
    next_toks1 = torch.tensor([9, 10], dtype=torch.int64)

    for prop, flag in ((proposer_off, "0"), (proposer_on, "1")):
        monkeypatch.setenv("FREETOKEN_MTP_ROW_SELECT", flag)
        sink = prop.feature_sink(batch1)
        sink.hidden = hidden1
        prop.on_prefill(batch1, next_toks1)

    # Row-select OFF ran MoE on all 4 + 3 = 7 drafted rows; ON ran MoE on ONLY 1 final row (req B) while KV saw all 7!
    assert layer_off.moe_calls == [7]
    assert layer_on.moe_calls == [1]
    assert torch.allclose(layer_on.attention.kv_log[-1], layer_off.attention.kv_log[-1], atol=1e-6)
    assert torch.allclose(proposer_on.relay.hidden[1], proposer_off.relay.hidden[1], atol=1e-6)
    assert torch.equal(proposer_on.relay.d1[1], proposer_off.relay.d1[1])
    assert torch.allclose(proposer_on.relay.p1[1], proposer_off.relay.p1[1], atol=1e-6)

    # Step 2: Intermediate-only chunk for req C [0, 4) of prompt_len=10 -> ZERO MoE calls when row_select=1!
    req_c1 = _make_req(uid=12, table_idx=2, cached_len=0, device_len=4, prompt_len=10)
    batch2 = Batch(reqs=[req_c1], phase="prefill")
    batch2.padded_reqs = [req_c1]
    batch2.input_ids = torch.tensor([11, 12, 13, 14], dtype=torch.int64)
    hidden2 = torch.randn(4, 16)
    next_toks2 = torch.tensor([15], dtype=torch.int64)
    for prop, flag in ((proposer_off, "0"), (proposer_on, "1")):
        monkeypatch.setenv("FREETOKEN_MTP_ROW_SELECT", flag)
        sink = prop.feature_sink(batch2)
        sink.hidden = hidden2
        prop.on_prefill(batch2, next_toks2)
    assert layer_off.moe_calls[-1] == 3
    assert len(layer_on.moe_calls) == 1  # ZERO new MoE calls!
    assert torch.allclose(layer_on.attention.kv_log[-1], layer_off.attention.kv_log[-1], atol=1e-6)

    # Step 3: Continuation final chunk for req A [5, 8) of prompt_len=8 (frontier = 4 == s - 1 carry clone!)
    req_a2 = _make_req(uid=10, table_idx=0, cached_len=5, device_len=8, prompt_len=8)
    batch3 = Batch(reqs=[req_a2], phase="prefill")
    batch3.padded_reqs = [req_a2]
    batch3.input_ids = torch.tensor([16, 17, 18], dtype=torch.int64)
    hidden3 = torch.randn(3, 16)
    next_toks3 = torch.tensor([19], dtype=torch.int64)
    for prop, flag in ((proposer_off, "0"), (proposer_on, "1")):
        monkeypatch.setenv("FREETOKEN_MTP_ROW_SELECT", flag)
        sink = prop.feature_sink(batch3)
        sink.hidden = hidden3
        prop.on_prefill(batch3, next_toks3)
    assert layer_off.moe_calls[-1] == 4
    assert layer_on.moe_calls[-1] == 1
    assert torch.allclose(layer_on.attention.kv_log[-1], layer_off.attention.kv_log[-1], atol=1e-6)
    assert torch.allclose(proposer_on.relay.hidden[0], proposer_off.relay.hidden[0], atol=1e-6)
    assert torch.equal(proposer_on.relay.d1[0], proposer_off.relay.d1[0])


def test_proposer_post_verify_eager_and_graph_replay(monkeypatch):
    """Exercise real MTPProposer.post_verify + _extend_forward under eager and graph-replay paths."""
    from freetoken.core import Batch

    proposer_off, layer_off, gctx = _make_stub_proposer(monkeypatch, k=3)
    proposer_on, layer_on, _ = _make_stub_proposer(monkeypatch, k=3)
    proposer_on.draft.embed_tokens.w.copy_(proposer_off.draft.embed_tokens.w)
    proposer_on.lm_head.w.copy_(proposer_off.lm_head.w)
    proposer_on.draft.mtp_linear.w.copy_(proposer_off.draft.mtp_linear.w)
    layer_on.attention.w.copy_(layer_off.attention.w)
    layer_on.w_routed.copy_(layer_off.w_routed)
    layer_on.w_shared.copy_(layer_off.w_shared)

    req = _make_req(uid=20, table_idx=0, cached_len=8, device_len=12, prompt_len=8)
    vbatch = Batch(reqs=[req], phase="verify", rows_per_req=4)
    vbatch.padded_reqs = [req]
    vbatch.positions = torch.tensor([8, 9, 10, 11], dtype=torch.int32)
    vbatch.out_loc = torch.tensor([8, 9, 10, 11], dtype=torch.int32)
    out_tokens = torch.tensor([[3, 4, 5, 6]], dtype=torch.int64)
    vh = torch.randn(4, 16)
    proposer_off.verify_hidden[:4].copy_(vh)
    proposer_on.verify_hidden[:4].copy_(vh)

    # Eager post_verify across accepted counts 0..3
    for acc in (0, 1, 2, 3):
        emitted = torch.tensor([acc], dtype=torch.int64)
        monkeypatch.setenv("FREETOKEN_MTP_ROW_SELECT", "0")
        proposer_off.post_verify(vbatch, out_tokens, emitted)
        monkeypatch.setenv("FREETOKEN_MTP_ROW_SELECT", "1")
        proposer_on.post_verify(vbatch, out_tokens, emitted)
        assert layer_off.moe_calls[-1] == 4
        assert layer_on.moe_calls[-1] == 1
        assert torch.allclose(proposer_on.relay.hidden[0], proposer_off.relay.hidden[0], atol=1e-6)
        assert torch.equal(proposer_on.relay.d1[0], proposer_off.relay.d1[0])

    # Graph-replay path: GraphRunner calls _extend_forward() inside forward_batch using captured picked_rows
    replayed = []

    class _FakeGraphs:
        graph_map = {1: object()}

        def can_use_cuda_graph(self, draft):
            return True

        def replay(self, draft):
            from freetoken.core import get_global_ctx

            replayed.append(int(proposer_on.picked_rows[0].item()))
            with get_global_ctx().forward_batch(draft, kv_cache=proposer_on.kv, attn_backend=proposer_on.extend_backend, hide_target_state=True):
                return proposer_on._extend_forward()

    proposer_on.extend_graphs = _FakeGraphs()
    monkeypatch.setenv("FREETOKEN_MTP_ROW_SELECT", "1")
    proposer_on.post_verify(vbatch, out_tokens, torch.tensor([2], dtype=torch.int64))
    assert replayed == [2]
    assert layer_on.moe_calls[-1] == 1
    # Match against acc=2 reference
    monkeypatch.setenv("FREETOKEN_MTP_ROW_SELECT", "0")
    proposer_off.post_verify(vbatch, out_tokens, torch.tensor([2], dtype=torch.int64))
    assert torch.allclose(proposer_on.relay.hidden[0], proposer_off.relay.hidden[0], atol=1e-6)
    assert torch.equal(proposer_on.relay.d1[0], proposer_off.relay.d1[0])
