"""Inkling 2 Mini DSpark draft model (``mtp.safetensors``).

3-layer dense transformer over DFlare-mixed target-feature K/V ([5, 23, 41, 48])
followed by the recurrent ``rnn_hidden`` Markov head (matching vLLM's
``vllm/models/inkling2/nvidia/dspark.py``).

Includes fused Triton kernels for the bidirectional block attention over
pre-allocated context KV slabs and the Markov RNN gate step, enabling full
CUDA-graph capture of ``draft_one`` with zero per-step allocations.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

from freetoken.kernel.triton.fp8_pertensor_linear import fp8_pertensor_linear
from freetoken.models.dflash.model import _quantize_fp8_rows
from freetoken.models.loader import iter_weight_files

_LOG2E = 1.4426950408889634


@dataclass(frozen=True)
class Inkling2DSparkConfig:
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    local_layer_ids: frozenset[int]
    sliding_window_size: int
    block_size: int
    markov_rank: int
    target_layer_ids: tuple[int, ...]
    vocab_size: int
    unpadded_vocab_size: int
    final_logit_softcapping: float


def parse_config(hf_config: Any) -> Inkling2DSparkConfig:
    mtp = getattr(hf_config, "mtp_config", None)
    if mtp is None:
        raise ValueError("checkpoint has no mtp_config (DSpark draft)")
    text = getattr(hf_config, "text_config", hf_config)

    def _g(obj: Any, key: str, default: Any = None) -> Any:
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

    return Inkling2DSparkConfig(
        hidden_size=int(_g(mtp, "hidden_size", 2304)),
        num_layers=int(_g(mtp, "num_hidden_layers", 3)),
        num_heads=int(_g(mtp, "num_attention_heads", 24)),
        num_kv_heads=int(_g(mtp, "num_key_value_heads", 8)),
        head_dim=int(_g(mtp, "head_dim", 128)),
        intermediate_size=int(_g(mtp, "intermediate_size", 9216)),
        max_position_embeddings=int(_g(mtp, "max_position_embeddings", 1048576)),
        rms_norm_eps=float(_g(mtp, "rms_norm_eps", 1e-6)),
        rope_theta=float(_g(mtp, "rope_theta", 1_000_000.0)),
        local_layer_ids=frozenset(int(i) for i in _g(mtp, "local_layer_ids", (0, 2))),
        sliding_window_size=int(_g(mtp, "sliding_window_size", 1024)),
        block_size=int(_g(mtp, "block_size", 8)),
        markov_rank=int(_g(mtp, "markov_rank", 256)),
        target_layer_ids=tuple(int(i) for i in _g(mtp, "target_layer_ids", (5, 23, 41, 48))),
        vocab_size=int(_g(text, "vocab_size", 201024)),
        unpadded_vocab_size=int(_g(text, "unpadded_vocab_size", 200058)),
        final_logit_softcapping=float(_g(text, "final_logit_softcapping", 30.0)),
    )


# ---------------------------------------------------------------------------
# Fused Triton kernels for CUDA-graphable DSpark drafting
# ---------------------------------------------------------------------------


@triton.jit
def _markov_gate_kernel(
    raw_ptr,
    state_ptr,
    new_state_ptr,
    latent_ptr,
    R: tl.constexpr,
):
    """Fused Markov RNN gate update reproducing exact bf16 intermediate roundings.

    raw: [3*R] fp32; state: [R] bf16 -> new_state: [R] bf16, latent: [R] bf16.
    """
    offs = tl.arange(0, R)
    g_raw = tl.load(raw_ptr + offs).to(tl.bfloat16).to(tl.float32)
    c_raw = tl.load(raw_ptr + R + offs).to(tl.bfloat16).to(tl.float32)
    o_raw = tl.load(raw_ptr + 2 * R + offs).to(tl.bfloat16).to(tl.float32)
    st = tl.load(state_ptr + offs).to(tl.float32)

    gate = tl.sigmoid(g_raw).to(tl.bfloat16).to(tl.float32)
    cand = tl.extra.cuda.libdevice.tanh(c_raw).to(tl.bfloat16).to(tl.float32)
    new_st = (gate * st + (1.0 - gate) * cand).to(tl.bfloat16)
    lat = tl.extra.cuda.libdevice.tanh(o_raw).to(tl.bfloat16)

    tl.store(new_state_ptr + offs, new_st)
    tl.store(latent_ptr + offs, lat)


@triton.jit
def _dspark_attn_stage1(
    q_ptr,
    ctx_k_ptr,
    ctx_v_ptr,
    blk_k_ptr,
    blk_v_ptr,
    ctx_len_ptr,
    part_acc_ptr,
    part_ml_ptr,
    qk_scale,
    stride_qb,
    stride_qh,
    stride_ck,
    stride_ckh,
    stride_cv,
    stride_cvh,
    stride_bk,
    stride_bkh,
    stride_bv,
    stride_bvh,
    B: tl.constexpr,
    GROUP: tl.constexpr,
    M_PAD: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """Bidirectional block GQA over pre-allocated context KV slab + current block K/V.

    Reads ``ctx_len`` from GPU memory so the kernel is 100% CUDA-graphable across
    arbitrary sequence lengths without slicing or concatenating KV tensors.
    """
    kv_head = tl.program_id(0)
    split = tl.program_id(1)

    ctx_len = tl.load(ctx_len_ptr)
    if WINDOW > 0:
        lo = tl.maximum(ctx_len - WINDOW, 0)
    else:
        lo = 0
    ctx_span = ctx_len - lo

    per = tl.cdiv(ctx_span, SPLITS)
    per = tl.cdiv(per, BLOCK_N) * BLOCK_N
    s_lo = lo + split * per
    s_hi = tl.minimum(s_lo + per, ctx_len)

    offs_m = tl.arange(0, M_PAD)
    tok_idx = offs_m // GROUP
    g_idx = offs_m % GROUP
    mask_m = tok_idx < B
    q_row = tl.minimum(tok_idx, B - 1)
    heads = kv_head * GROUP + g_idx
    part = (q_row * HQ + heads) * SPLITS + split

    # Split 0 always handles the B block keys even when ctx_len == 0
    has_ctx = s_lo < s_hi
    if (not has_ctx) and (split != 0):
        tl.store(part_ml_ptr + part * 2, tl.full((M_PAD,), -float("inf"), tl.float32), mask=mask_m)
        tl.store(part_ml_ptr + part * 2 + 1, tl.zeros((M_PAD,), tl.float32), mask=mask_m)
        return

    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + q_row[:, None] * stride_qb + heads[:, None] * stride_qh + offs_d[None, :], mask=mask_m[:, None], other=0.0)

    m_i = tl.full((M_PAD,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((M_PAD,), dtype=tl.float32)
    acc = tl.zeros((M_PAD, D), dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    ck_base = ctx_k_ptr + kv_head * stride_ckh
    cv_base = ctx_v_ptr + kv_head * stride_cvh
    for start in tl.range(s_lo, s_hi, BLOCK_N):
        k_pos = start + offs_n
        mask_n = k_pos < s_hi
        k = tl.load(ck_base + k_pos[None, :] * stride_ck + offs_d[:, None], mask=mask_n[None, :], other=0.0)
        s = tl.dot(q, k) * qk_scale
        s = tl.where(mask_n[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        v = tl.load(cv_base + k_pos[:, None] * stride_cv + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    if split == 0:
        offs_b = tl.arange(0, 16)
        mask_b = offs_b < B
        k_b = tl.load(blk_k_ptr + offs_b[None, :] * stride_bk + kv_head * stride_bkh + offs_d[:, None], mask=mask_b[None, :], other=0.0)
        s_b = tl.dot(q, k_b) * qk_scale
        s_b = tl.where(mask_b[None, :], s_b, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s_b, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p_b = tl.math.exp2(s_b - m_new[:, None])
        v_b = tl.load(blk_v_ptr + offs_b[:, None] * stride_bv + kv_head * stride_bvh + offs_d[None, :], mask=mask_b[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p_b.to(v_b.dtype), v_b)
        l_i = l_i * alpha + tl.sum(p_b, axis=1)
        m_i = m_new

    tl.store(part_acc_ptr + part[:, None] * D + offs_d[None, :], acc, mask=mask_m[:, None])
    tl.store(part_ml_ptr + part * 2, m_i, mask=mask_m)
    tl.store(part_ml_ptr + part * 2 + 1, l_i, mask=mask_m)


@triton.jit
def _dspark_attn_stage2(
    part_acc_ptr,
    part_ml_ptr,
    out_ptr,
    stride_ob,
    HQ: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_s = tl.arange(0, SPLITS)
    offs_d = tl.arange(0, D)
    part = (b * HQ + h) * SPLITS + offs_s
    m_s = tl.load(part_ml_ptr + part * 2)
    l_s = tl.load(part_ml_ptr + part * 2 + 1)
    acc_s = tl.load(part_acc_ptr + part[:, None] * D + offs_d[None, :], mask=(m_s > -float("inf"))[:, None], other=0.0)
    m = tl.max(m_s, axis=0)
    w = tl.math.exp2(m_s - m)
    acc = tl.sum(acc_s * w[:, None], axis=0)
    l = tl.sum(l_s * w, axis=0)
    out = (acc / l).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + b * stride_ob + h * D + offs_d, out)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, positions: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [T, H, D], cos/sin: [max_pos, D//2] fp32
    pos = positions.long()
    c = cos.index_select(0, pos).unsqueeze(1)
    s = sin.index_select(0, pos).unsqueeze(1)
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    return torch.cat([o1, o2], dim=-1).to(x.dtype)


def _build_rope(max_pos: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().contiguous(), freqs.sin().contiguous()


class _DSparkLayer:
    def __init__(self, weights: dict[str, torch.Tensor], idx: int, cfg: Inkling2DSparkConfig, *, mlp_fp8: bool = False) -> None:
        p = f"layers.{idx}."
        self.is_local = idx in cfg.local_layer_ids
        self.window = cfg.sliding_window_size
        self.eps = cfg.rms_norm_eps
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.mlp_fp8 = mlp_fp8
        self.dflare_norm = weights[p + "dflare_norm.weight"]
        self.input_ln = weights[p + "input_layernorm.weight"]
        self.post_ln = weights[p + "post_attention_layernorm.weight"]
        self.q_proj = weights[p + "self_attn.q_proj.weight"]
        self.k_proj = weights[p + "self_attn.k_proj.weight"]
        self.v_proj = weights[p + "self_attn.v_proj.weight"]
        self.k_proj_ctx = weights[p + "self_attn.k_proj_ctx.weight"]
        self.v_proj_ctx = weights[p + "self_attn.v_proj_ctx.weight"]
        self.o_proj = weights[p + "self_attn.o_proj.weight"]
        self.q_norm = weights[p + "self_attn.q_norm.weight"]
        self.k_norm = weights[p + "self_attn.k_norm.weight"]
        self.k_norm_ctx = weights[p + "self_attn.k_norm_ctx.weight"]
        if mlp_fp8:
            self.gate_proj, self.gate_scale = _quantize_fp8_rows(weights.pop(p + "mlp.gate_proj.weight"))
            self.up_proj, self.up_scale = _quantize_fp8_rows(weights.pop(p + "mlp.up_proj.weight"))
            self.down_proj, self.down_scale = _quantize_fp8_rows(weights.pop(p + "mlp.down_proj.weight"))
            self._mlp_bytes = (
                self.gate_proj.nbytes + self.gate_scale.nbytes
                + self.up_proj.nbytes + self.up_scale.nbytes
                + self.down_proj.nbytes + self.down_scale.nbytes
            )
        else:
            self.gate_proj = weights[p + "mlp.gate_proj.weight"]
            self.up_proj = weights[p + "mlp.up_proj.weight"]
            self.down_proj = weights[p + "mlp.down_proj.weight"]
            self.gate_scale = self.up_scale = self.down_scale = None
            self._mlp_bytes = 0
        self.splits = 4 if self.is_local else 8
        self._sm_scale = self.head_dim**-0.5

    def _mlp(self, h2: torch.Tensor) -> torch.Tensor:
        if self.mlp_fp8:
            g = fp8_pertensor_linear(h2, self.gate_proj, self.gate_scale, None).float()
            u = fp8_pertensor_linear(h2, self.up_proj, self.up_scale, None).float()
            return fp8_pertensor_linear((F.silu(g) * u).to(h2.dtype), self.down_proj, self.down_scale, None)
        mlp = F.silu(F.linear(h2, self.gate_proj).float()) * F.linear(h2, self.up_proj).float()
        return F.linear(mlp.to(h2.dtype), self.down_proj)

    def project_ctx_kv(self, ctx: torch.Tensor, positions: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = F.linear(ctx, self.k_proj_ctx).view(-1, self.num_kv_heads, self.head_dim)
        v = F.linear(ctx, self.v_proj_ctx).view(-1, self.num_kv_heads, self.head_dim)
        k = _rmsnorm(k, self.k_norm_ctx, self.eps)
        k = _apply_rope(k, positions, cos, sin)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, H], ctx_k/ctx_v: [C, Hkv, D]
        h = _rmsnorm(x, self.input_ln, self.eps)
        q = _rmsnorm(F.linear(h, self.q_proj).view(-1, self.num_heads, self.head_dim), self.q_norm, self.eps)
        k = _rmsnorm(F.linear(h, self.k_proj).view(-1, self.num_kv_heads, self.head_dim), self.k_norm, self.eps)
        v = F.linear(h, self.v_proj).view(-1, self.num_kv_heads, self.head_dim)
        q = _apply_rope(q, positions, cos, sin)
        k = _apply_rope(k, positions, cos, sin)

        if self.is_local and ctx_k.shape[0] > self.window:
            ctx_k = ctx_k[-self.window :]
            ctx_v = ctx_v[-self.window :]
        full_k = torch.cat([ctx_k, k], dim=0) if ctx_k.shape[0] > 0 else k
        full_v = torch.cat([ctx_v, v], dim=0) if ctx_v.shape[0] > 0 else v

        # Bidirectional block attention: [1, Hq, B, D] x [1, Hkv, C+B, D]
        q_t = q.transpose(0, 1).unsqueeze(0)
        k_t = full_k.transpose(0, 1).unsqueeze(0)
        v_t = full_v.transpose(0, 1).unsqueeze(0)
        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, enable_gqa=(self.num_heads != self.num_kv_heads))
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(x.shape[0], -1)
        x = x + F.linear(attn_out, self.o_proj)

        h2 = _rmsnorm(x, self.post_ln, self.eps)
        x = x + self._mlp(h2)
        return x

    def forward_slab(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        ctx_k_slab: torch.Tensor,
        ctx_v_slab: torch.Tensor,
        ctx_len_gpu: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        part_acc: torch.Tensor,
        part_ml: torch.Tensor,
        attn_out: torch.Tensor,
    ) -> torch.Tensor:
        """CUDA-graph-safe forward using pre-allocated KV slabs and Triton split-K attention."""
        B = x.shape[0]
        h = _rmsnorm(x, self.input_ln, self.eps)
        q = _rmsnorm(F.linear(h, self.q_proj).view(B, self.num_heads, self.head_dim), self.q_norm, self.eps)
        k = _rmsnorm(F.linear(h, self.k_proj).view(B, self.num_kv_heads, self.head_dim), self.k_norm, self.eps)
        v = F.linear(h, self.v_proj).view(B, self.num_kv_heads, self.head_dim)
        q = _apply_rope(q, positions, cos, sin)
        k = _apply_rope(k, positions, cos, sin)

        group = self.num_heads // self.num_kv_heads
        m_pad = max(16, triton.next_power_of_2(B * group))
        splits = self.splits
        _dspark_attn_stage1[(self.num_kv_heads, splits)](
            q, ctx_k_slab, ctx_v_slab, k, v, ctx_len_gpu, part_acc, part_ml,
            self._sm_scale * _LOG2E,
            q.stride(0), q.stride(1),
            ctx_k_slab.stride(0), ctx_k_slab.stride(1),
            ctx_v_slab.stride(0), ctx_v_slab.stride(1),
            k.stride(0), k.stride(1),
            v.stride(0), v.stride(1),
            B=B, GROUP=group, M_PAD=m_pad, HQ=self.num_heads, D=self.head_dim,
            BLOCK_N=64, SPLITS=splits, WINDOW=self.window if self.is_local else 0,
            num_warps=4, num_stages=2,
        )
        _dspark_attn_stage2[(B, self.num_heads)](
            part_acc, part_ml, attn_out, attn_out.stride(0),
            HQ=self.num_heads, D=self.head_dim, SPLITS=splits,
            num_warps=2,
        )
        x = x + F.linear(attn_out, self.o_proj)

        h2 = _rmsnorm(x, self.post_ln, self.eps)
        x = x + self._mlp(h2)
        return x


class Inkling2DSparkDraftModel:
    """Resident Inkling 2 Mini DSpark draft weights and forward methods."""

    def __init__(self, config: Inkling2DSparkConfig, target_model: Any, weights: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype) -> None:
        self.config = config
        self.device = device
        self.dtype = dtype
        mlp_fp8 = os.environ.get("FREETOKEN_DSPARK_MLP_FP8", "0") == "1"
        self.layers = [_DSparkLayer(weights, i, config, mlp_fp8=mlp_fp8) for i in range(config.num_layers)]
        self.norm = weights["norm.weight"]
        self.mask_embed = weights["mask_embed"]
        self.fuse_alpha = torch.softmax(weights["fuse_weight"].float(), dim=-1).contiguous()
        # Markov RNN head
        self.markov_dflare_norm = weights["markov_head.dflare_norm.weight"]
        self.markov_w1 = weights["markov_head.markov_w1.weight"]
        self.rnn_proj_w = weights["markov_head.rnn_proj.weight"]
        self.rnn_proj_b = weights["markov_head.rnn_proj.bias"].float()
        self.hidden_out_w = weights["markov_head.hidden_out.weight"]
        self.hidden_out_b = weights["markov_head.hidden_out.bias"]
        # Shared target modules
        self._normed_embedding = target_model.model._normed_embedding
        self._lm_head = target_model.lm_head
        self.fold_weight: torch.Tensor | None = None
        self.fold_bias: torch.Tensor | None = None
        # Optional pruned 32K+1K FP8 draft vocab head (100% lossless: target verify stays full vocab)
        self._draft_vocab_ids: torch.Tensor | None = None
        self._draft_lm_w: torch.Tensor | None = None
        self._draft_lm_s: torch.Tensor | None = None
        self._draft_base_count: int = 0
        self._draft_dyn_cap: int = 0
        self._draft_dyn_cursor: int = 0
        self._draft_id_set: set[int] = set()
        self._draft_dyn_ring: list[int] = []
        if os.environ.get("FREETOKEN_DSPARK_PRUNE_VOCAB", "0") == "1":
            self._init_pruned_draft_head()
        else:
            self._fold_markov_head()
        # Pre-allocate RoPE up to 32768 so CUDA-graphed draft_one never reallocates cos/sin
        self.cos, self.sin = _build_rope(32768, config.head_dim, config.rope_theta, device)
        self._blk_arange = torch.arange(config.block_size, dtype=torch.int32, device=device)
        max_splits = max(l.splits for l in self.layers)
        self._part_acc = torch.empty((config.block_size * config.num_heads * max_splits, config.head_dim), dtype=torch.float32, device=device)
        self._part_ml = torch.empty((config.block_size * config.num_heads * max_splits, 2), dtype=torch.float32, device=device)
        self._attn_out = torch.empty((config.block_size, config.num_heads * config.head_dim), dtype=dtype, device=device)
        self._use_cudagraph = os.environ.get("FREETOKEN_DSPARK_CUDAGRAPH", "1") != "0"
        self._graph_cache: dict[tuple[int, ...], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]] = {}
        self._meta_cpu = torch.empty((2,), dtype=torch.int32, pin_memory=True)
        extra_bytes = sum(l._mlp_bytes for l in self.layers)
        if self.fold_weight is not None and self.fold_bias is not None:
            extra_bytes += self.fold_weight.nbytes + self.fold_bias.nbytes
        if self._draft_lm_w is not None and self._draft_lm_s is not None:
            extra_bytes += self._draft_lm_w.nbytes + self._draft_lm_s.nbytes
        self._bytes = sum(t.nbytes for t in weights.values()) + extra_bytes

    @torch.no_grad()
    def _init_pruned_draft_head(self) -> None:
        lm_w = self._lm_head.weight  # [V, H]
        V_eff = min(int(self.config.unpadded_vocab_size), int(lm_w.shape[0]))
        base_n = min(int(os.environ.get("FREETOKEN_DSPARK_BASE_VOCAB", "32768")), max(V_eff - 1024, 1024))
        dyn_n = min(1024, max(V_eff - base_n, 0))
        vocab_file = Path(__file__).resolve().parents[2] / "spec" / "dspark" / "inkling2_draft_vocab_32k.pt"
        if vocab_file.exists():
            raw_ids = [int(i) for i in torch.load(vocab_file, map_location="cpu").tolist() if 0 <= int(i) < V_eff]
            seen = set(raw_ids)
            for tid in range(V_eff):
                if len(raw_ids) >= base_n + dyn_n:
                    break
                if tid not in seen:
                    raw_ids.append(tid)
                    seen.add(tid)
            ids_list = raw_ids[: base_n + dyn_n]
        else:
            # BPE / o200k-style merge-ordered vocabulary: low token IDs are highest-frequency tokens.
            ids_list = list(range(base_n + dyn_n))
        self._draft_base_count = base_n
        self._draft_dyn_cap = dyn_n
        self._draft_dyn_cursor = 0
        self._draft_id_set = set(ids_list)
        self._draft_dyn_ring = list(ids_list[base_n:])
        self._draft_vocab_ids = torch.tensor(ids_list, dtype=torch.int64, device=self.device)
        sub_w = lm_w.index_select(0, self._draft_vocab_ids)
        self._draft_lm_w, self._draft_lm_s = _quantize_fp8_rows(sub_w)
        # Fold Markov head ONLY for the 33,792 active draft rows (16.5 MiB vs 98.2 MiB!)
        proj = self.hidden_out_w.double()
        bias = self.hidden_out_b.double()
        n_rows = sub_w.shape[0]
        r = self.config.markov_rank
        self.fold_weight = lm_w.new_empty((n_rows, r))
        self.fold_bias = lm_w.new_empty((n_rows,))
        for start in range(0, n_rows, 4096):
            sl = slice(start, min(start + 4096, n_rows))
            hw = sub_w[sl].double()
            self.fold_weight[sl].copy_(hw @ proj)
            self.fold_bias[sl].copy_(hw @ bias)

    @torch.no_grad()
    def update_draft_context_tokens(self, token_ids: list[int] | tuple[int, ...]) -> None:
        if self._draft_vocab_ids is None or self._draft_dyn_cap <= 0:
            return
        V_eff = min(int(self.config.unpadded_vocab_size), int(self._lm_head.weight.shape[0]))
        new_ids: list[int] = []
        id_set = self._draft_id_set
        for tid in token_ids:
            it = int(tid)
            if 0 <= it < V_eff and it not in id_set:
                new_ids.append(it)
                id_set.add(it)
        if not new_ids:
            return
        if len(new_ids) > self._draft_dyn_cap:
            for dropped in new_ids[:-self._draft_dyn_cap]:
                id_set.discard(dropped)
            new_ids = new_ids[-self._draft_dyn_cap:]
        slots: list[int] = []
        for it in new_ids:
            pos = self._draft_dyn_cursor
            old = self._draft_dyn_ring[pos]
            if old != it:
                id_set.discard(old)
            self._draft_dyn_ring[pos] = it
            slots.append(self._draft_base_count + pos)
            self._draft_dyn_cursor = (pos + 1) % self._draft_dyn_cap
        s_idx = torch.tensor(slots, dtype=torch.int64, device=self.device)
        t_idx = torch.tensor(new_ids, dtype=torch.int64, device=self.device)
        sub_w = self._lm_head.weight.index_select(0, t_idx)
        wq, sc = _quantize_fp8_rows(sub_w)
        assert self._draft_lm_w is not None and self._draft_lm_s is not None
        assert self.fold_weight is not None and self.fold_bias is not None
        self._draft_vocab_ids.index_copy_(0, s_idx, t_idx)
        self._draft_lm_w.view(torch.uint8).index_copy_(0, s_idx, wq.view(torch.uint8))
        self._draft_lm_s.index_copy_(0, s_idx, sc)
        hw = sub_w.float()
        self.fold_weight.index_copy_(0, s_idx, (hw @ self.hidden_out_w.float()).to(self.fold_weight.dtype))
        self.fold_bias.index_copy_(0, s_idx, (hw @ self.hidden_out_b.float()).to(self.fold_bias.dtype))

    @torch.no_grad()
    def _fold_markov_head(self) -> None:
        lm_w = self._lm_head.weight  # [V, H]
        V = lm_w.shape[0]
        r = self.config.markov_rank
        proj = self.hidden_out_w.double()
        bias = self.hidden_out_b.double()
        self.fold_weight = lm_w.new_empty((V, r))
        self.fold_bias = lm_w.new_empty((V,))
        for start in range(0, V, 4096):
            sl = slice(start, min(start + 4096, V))
            hw = lm_w[sl].double()
            self.fold_weight[sl].copy_(hw @ proj)
            self.fold_bias[sl].copy_(hw @ bias)

    def ensure_rope(self, max_pos: int) -> None:
        if self.cos is None or self.cos.shape[0] < max_pos:
            self.cos, self.sin = _build_rope(max(max_pos, 32768), self.config.head_dim, self.config.rope_theta, self.device)
            self._graph_cache.clear()

    @classmethod
    def load(cls, config: Inkling2DSparkConfig, target_model: Any, model_path: str, device: torch.device, dtype: torch.dtype) -> Inkling2DSparkDraftModel:
        p = Path(model_path)
        if p.is_file():
            mtp_path = p
        elif p.is_dir():
            mtp_path = p / "mtp.safetensors"
        else:
            first_weight = Path(next(iter(iter_weight_files(model_path))))
            mtp_path = first_weight.parent / "mtp.safetensors"
        if not mtp_path.exists():
            raise FileNotFoundError(f"Inkling2 DSpark weights not found at {mtp_path}")
        weights: dict[str, torch.Tensor] = {}
        with safe_open(str(mtp_path), framework="pt", device=str(device)) as f:
            for k in f.keys():
                weights[k] = f.get_tensor(k).to(dtype=dtype)
        return cls(config, target_model, weights, device, dtype)

    def mix(self, features: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        # features: [T, taps * H] -> [T, taps, H]
        taps = len(self.config.target_layer_ids)
        x = features.view(features.shape[0], taps, self.config.hidden_size).float()
        alpha = self.fuse_alpha[row].view(1, taps, 1)
        mixed = (x * alpha).sum(dim=1)
        inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + self.config.rms_norm_eps)
        return (mixed * inv * norm_w.float()).to(self.dtype)

    def project_context(self, features: torch.Tensor, positions: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        self.ensure_rope(int(positions.max().item()) + 16 if positions.numel() else 4096)
        assert self.cos is not None and self.sin is not None
        out = []
        for i, layer in enumerate(self.layers):
            ctx = self.mix(features, i, layer.dflare_norm)
            out.append(layer.project_ctx_kv(ctx, positions, self.cos, self.sin))
        return out

    def _draft_greedy_body(
        self,
        anchor_id: torch.Tensor,
        meta_gpu: torch.Tensor,
        ctx_slabs: list[tuple[torch.Tensor, torch.Tensor]],
        last_features: torch.Tensor,
        out_tokens: torch.Tensor,
        out_hidden: torch.Tensor,
        out_probs: torch.Tensor,
    ) -> None:
        """CUDA-graph-capturable greedy draft body over pre-allocated KV slabs."""
        cfg = self.config
        B = cfg.block_size
        k = B - 1
        r = cfg.markov_rank
        start_pos_gpu = meta_gpu[0:1]
        ctx_len_gpu = meta_gpu[1:2]
        positions = start_pos_gpu + self._blk_arange  # [B] int32

        x = self.mask_embed.unsqueeze(0).expand(B, -1).clone()
        x[0:1].copy_(self._normed_embedding.forward(anchor_id))

        for i, layer in enumerate(self.layers):
            ck_slab, cv_slab = ctx_slabs[i]
            x = layer.forward_slab(
                x, positions, ck_slab, cv_slab, ctx_len_gpu, self.cos, self.sin,
                self._part_acc, self._part_ml, self._attn_out,
            )
        hidden = _rmsnorm(x, self.norm, cfg.rms_norm_eps)  # [B, H]
        out_hidden.copy_(hidden)

        pred_h = hidden[1:]  # [k, H]
        pruned = self._draft_vocab_ids is not None
        if pruned:
            assert self._draft_lm_w is not None and self._draft_lm_s is not None
            base_logits = fp8_pertensor_linear(pred_h, self._draft_lm_w, self._draft_lm_s, None)  # [k, V_sub]
        else:
            base_logits = F.linear(pred_h, self._lm_head.weight)  # [k, V]

        f_rnn = self.mix(last_features.view(1, -1), -1, self.markov_dflare_norm)  # [1, H]
        ctx_in = torch.cat([pred_h, f_rnn.expand(k, -1)], dim=-1)  # [k, 2H]
        rnn_ctx = torch.addmm(self.rnn_proj_b, ctx_in, self.rnn_proj_w[:, 2 * r :].T, out_dtype=torch.float32)  # [k, 3r]
        rnn_w_rec = self.rnn_proj_w[:, : 2 * r]

        state = torch.zeros((1, r), dtype=self.dtype, device=self.device)
        new_state = torch.empty((1, r), dtype=self.dtype, device=self.device)
        latent = torch.empty((1, r), dtype=self.dtype, device=self.device)
        prev_tok = anchor_id.long()
        softcap = cfg.final_logit_softcapping

        assert self.fold_weight is not None and self.fold_bias is not None
        for step in range(k):
            rec_in = torch.cat([state, self.markov_w1.index_select(0, prev_tok)], dim=-1)  # [1, 2r]
            raw = torch.addmm(rnn_ctx[step : step + 1], rec_in, rnn_w_rec.T, out_dtype=torch.float32)
            _markov_gate_kernel[(1,)](raw, state, new_state, latent, R=r, num_warps=2)
            state, new_state = new_state, state
            bias = torch.addmm(self.fold_bias, latent, self.fold_weight.T)  # [1, V_sub or V] bf16
            if pruned:
                raw_logits = base_logits[step : step + 1] + bias
            else:
                raw_logits = (base_logits[step : step + 1] + bias)[:, : cfg.unpadded_vocab_size]
            top_vals, top_idx = torch.topk(raw_logits, 16, dim=-1)
            tok = self._draft_vocab_ids.index_select(0, top_idx[:, 0]) if pruned else top_idx[:, 0]
            tv = top_vals.float()
            if softcap > 0:
                tv = torch.tanh(tv / softcap) * softcap
            p = torch.softmax(tv, dim=-1)[:, 0]
            out_tokens[step : step + 1].copy_(tok)
            out_probs[step : step + 1].copy_(p)
            prev_tok = tok

    @torch.no_grad()
    def draft_one_slab(
        self,
        anchor_id: torch.Tensor,
        start_pos: int,
        ctx_slabs: list[tuple[torch.Tensor, torch.Tensor]],
        ctx_len: int,
        last_features: torch.Tensor,
        temperature: float,
        greedy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast CUDA-graphed draft_one for greedy decoding over pre-allocated KV slabs."""
        cfg = self.config
        self.ensure_rope(start_pos + cfg.block_size + 16)
        if not greedy or not self._use_cudagraph:
            ctx_kv = [(bk[:ctx_len], bv[:ctx_len]) for bk, bv in ctx_slabs]
            return self.draft_one(anchor_id, start_pos, ctx_kv, last_features, temperature, greedy)

        key = tuple(t.data_ptr() for pair in ctx_slabs for t in pair)
        entry = self._graph_cache.get(key)
        if entry is None:
            # Cap cache size so released/reallocated slabs don't accumulate stale graphs
            if len(self._graph_cache) >= 8:
                self._graph_cache.clear()
            B = cfg.block_size
            k = B - 1
            io = {
                "anchor": torch.zeros((1,), dtype=torch.int64, device=self.device),
                "meta": torch.zeros((2,), dtype=torch.int32, device=self.device),
                "last_feat": torch.zeros_like(last_features),
                "tokens": torch.empty((k,), dtype=torch.int64, device=self.device),
                "hidden": torch.empty((B, cfg.hidden_size), dtype=self.dtype, device=self.device),
                "probs": torch.empty((k,), dtype=torch.float32, device=self.device),
            }
            io["anchor"].copy_(anchor_id.view(1))
            self._meta_cpu[0] = start_pos
            self._meta_cpu[1] = ctx_len
            io["meta"].copy_(self._meta_cpu, non_blocking=True)
            io["last_feat"].copy_(last_features)
            # Warmup once on current stream before capture (compiles Triton kernels & allocates cuBLAS workspaces)
            self._draft_greedy_body(
                io["anchor"], io["meta"], ctx_slabs, io["last_feat"],
                io["tokens"], io["hidden"], io["probs"],
            )
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._draft_greedy_body(
                    io["anchor"], io["meta"], ctx_slabs, io["last_feat"],
                    io["tokens"], io["hidden"], io["probs"],
                )
            self._graph_cache[key] = (g, io)
            return io["tokens"], io["hidden"], io["probs"]

        g, io = entry
        io["anchor"].copy_(anchor_id.view(1))
        self._meta_cpu[0] = start_pos
        self._meta_cpu[1] = ctx_len
        io["meta"].copy_(self._meta_cpu, non_blocking=True)
        io["last_feat"].copy_(last_features)
        g.replay()
        return io["tokens"], io["hidden"], io["probs"]

    @torch.no_grad()
    def draft_one(
        self,
        anchor_id: torch.Tensor,
        start_pos: int,
        ctx_kv: list[tuple[torch.Tensor, torch.Tensor]],
        last_features: torch.Tensor,
        temperature: float,
        greedy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draft k = block_size - 1 tokens for one request (eager reference path).
        Returns (draft_tokens [k], hidden [block, H], max_probs [k]).
        """
        cfg = self.config
        B = cfg.block_size
        k = B - 1
        self.ensure_rope(start_pos + B + 16)
        assert self.cos is not None and self.sin is not None

        positions = torch.arange(start_pos, start_pos + B, dtype=torch.int32, device=self.device)
        x = self.mask_embed.unsqueeze(0).expand(B, -1).clone()
        x[0] = self._normed_embedding.forward(anchor_id.view(1))[0]

        for i, layer in enumerate(self.layers):
            ck, cv = ctx_kv[i]
            x = layer.forward(x, positions, ck, cv, self.cos, self.sin)
        hidden = _rmsnorm(x, self.norm, cfg.rms_norm_eps)  # [B, H]

        # Base logits for prediction slots 1..k
        pred_h = hidden[1:]  # [k, H]
        pruned = self._draft_vocab_ids is not None
        if pruned:
            assert self._draft_lm_w is not None and self._draft_lm_s is not None
            base_logits = fp8_pertensor_linear(pred_h, self._draft_lm_w, self._draft_lm_s, None)  # [k, V_sub]
        else:
            base_logits = F.linear(pred_h, self._lm_head.weight)  # [k, V]

        # Markov RNN head
        f_rnn = self.mix(last_features.view(1, -1), -1, self.markov_dflare_norm)  # [1, H]
        r = cfg.markov_rank
        ctx_in = torch.cat([pred_h, f_rnn.expand(k, -1)], dim=-1)  # [k, 2H]
        rnn_ctx = torch.addmm(self.rnn_proj_b, ctx_in, self.rnn_proj_w[:, 2 * r :].T, out_dtype=torch.float32)  # [k, 3r]
        rnn_w_rec = self.rnn_proj_w[:, : 2 * r]

        state = torch.zeros((1, r), dtype=self.dtype, device=self.device)
        new_state = torch.empty((1, r), dtype=self.dtype, device=self.device)
        latent = torch.empty((1, r), dtype=self.dtype, device=self.device)
        prev_tok = anchor_id.view(1).long()
        tokens = torch.empty((k,), dtype=torch.int64, device=self.device)
        probs = torch.empty((k,), dtype=torch.float32, device=self.device)
        softcap = cfg.final_logit_softcapping

        assert self.fold_weight is not None and self.fold_bias is not None
        for step in range(k):
            rec_in = torch.cat([state, self.markov_w1.index_select(0, prev_tok)], dim=-1)  # [1, 2r]
            raw = torch.addmm(rnn_ctx[step : step + 1], rec_in, rnn_w_rec.T, out_dtype=torch.float32)
            _markov_gate_kernel[(1,)](raw, state, new_state, latent, R=r, num_warps=2)
            state, new_state = new_state, state
            bias = torch.addmm(self.fold_bias, latent, self.fold_weight.T)  # [1, V_sub or V] bf16
            if pruned:
                raw_logits = base_logits[step : step + 1] + bias
            else:
                raw_logits = (base_logits[step : step + 1] + bias)[:, : cfg.unpadded_vocab_size]
            if greedy:
                top_vals, top_idx = torch.topk(raw_logits, 16, dim=-1)
                tok = self._draft_vocab_ids.index_select(0, top_idx[:, 0]) if pruned else top_idx[:, 0]
                tv = top_vals.float()
                if softcap > 0:
                    tv = torch.tanh(tv / softcap) * softcap
                p = torch.softmax(tv, dim=-1)[:, 0]
            else:
                logits = raw_logits.float()
                if softcap > 0:
                    logits = torch.tanh(logits / softcap) * softcap
                p_dist = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
                idx_s = torch.multinomial(p_dist, 1).squeeze(-1)
                p = p_dist.gather(-1, idx_s.unsqueeze(-1)).squeeze(-1)
                tok = self._draft_vocab_ids.index_select(0, idx_s) if pruned else idx_s
            tokens[step] = tok[0]
            probs[step] = p[0]
            prev_tok = tok

        return tokens, hidden, probs
