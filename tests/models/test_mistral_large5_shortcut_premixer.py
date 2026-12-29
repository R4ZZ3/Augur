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
