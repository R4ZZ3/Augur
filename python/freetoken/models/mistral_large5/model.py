"""Mistral Large 5 decoder (NemoChonk-Nano-95B-A7B-Preview bring-up).

Dense and shared linears are plain bf16 ``torch.matmul`` over private fused
buffers; the mxfp4 routed experts run on the engine's offload expert banks
(host banks plus the GPU slot cache, ``moe/fused_crelu2`` for the compute).
The GDP recurrence runs through the engine fla kernels expanded into
``num_householder`` gated-delta-rule steps per token. Full-attention blocks
run the lightning indexer: prefill attends the KV pool through
``ml5_sparse_mqa`` over the indexer's top-k rows, decode stays dense (the BSA
index pool does not pair with hybrid-linear models yet). The vision tower
lives in ``vision.py``; the MTP draft in ``mtp.py``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from freetoken.attention.linear import build_fla_metadata
from freetoken.core import get_global_ctx
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen, causal_conv1d_verify
from freetoken.kernel.fla import chunk_gated_delta_rule, rms_norm_gated
from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule
from freetoken.kernel.triton.dsv4.indexer import indexer_topk_streaming
from freetoken.kernel.triton.ml5_sparse_mqa import ml5_sparse_mqa
from freetoken.layers import (
    BaseOP,
    OPList,
    ParallelLMHead,
    RMSNorm,
    VocabParallelEmbedding,
    iter_ops,
    make_moe_layer,
)
from freetoken.layers.quantization.configs import Mxfp4Config
from freetoken.models.blocks import BaseLLMModel, embed_input_ids

from .config import MistralLarge5Args
from .vision import VisionEncoder

# ML5_DENSE=1 forces the dense MQA path (indexer bypassed) for A/B debugging
_ML5_DENSE = os.environ.get("ML5_DENSE", "") == "1"
# Opt-in short-prefill indexer skip (same causal key set, chronological order vs score order).
# Decode/verify always uses forward_keys_only() because q_idx/w_idx are discarded there.
_ML5_SDSA_SKIP_Q = os.environ.get("FREETOKEN_ML5_SDSA_SKIP_Q", "0") == "1"
_ML5_FUSED_GDP_PREP = os.environ.get("FREETOKEN_ML5_FUSED_GDP_PREP", "0") == "1"
_ML5_FUSED_ROUTER = os.environ.get("FREETOKEN_ML5_FUSED_ROUTER", "0") == "1"
_ML5_FUSED_CRELU2_ACT = os.environ.get("FREETOKEN_ML5_FUSED_CRELU2_ACT", "0") == "1"


class ParamBag(BaseOP):
    """Named tensor bundle so checkpoint key paths map onto attribute paths."""

    weight: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor

    def __init__(self, **params: torch.Tensor):
        super().__init__()
        for name, tensor in params.items():
            setattr(self, name, tensor)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class _FFNBody(BaseOP):
    """Two-matrix clamped relu^2 FFN body: w1 up, w2 down, no gate multiply."""

    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.w1 = ParamBag(weight=torch.empty(inter, hidden, dtype=torch.bfloat16))
        self.w2 = ParamBag(weight=torch.empty(hidden, inter, dtype=torch.bfloat16))


def _crelu2(x: torch.Tensor, body: _FFNBody, clamp: float) -> torch.Tensor:
    total = x.shape[0]
    tile = _ml5_prefill_tile()
    if tile > 0 and total > tile:
        out = torch.empty_like(x)
        w1_t = body.w1.weight.t()
        w2_t = body.w2.weight.t()
        step = min(512, tile)
        for s in range(0, total, step):
            e = min(total, s + step)
            h = torch.matmul(x[s:e], w1_t)
            h = torch.clamp(h.float(), 0.0, clamp).square_().to(x.dtype)
            out[s:e] = torch.matmul(h, w2_t)
        return out
    h = torch.matmul(x, body.w1.weight.t())
    if total <= 512:
        if _ML5_FUSED_CRELU2_ACT and h.is_cuda:
            from freetoken.kernel.triton.ml5_router_gdp import ml5_crelu2_act

            h = ml5_crelu2_act(h, clamp)
        else:
            h = torch.clamp(h.float(), 0.0, clamp).square_().to(x.dtype)
        return torch.matmul(h, body.w2.weight.t())
    # Keep original W1/W2 GEMM M-dimension identical; tile only the FP32 clamp/square epilogue.
    for s in range(0, total, 512):
        e = min(total, s + 512)
        h[s:e] = torch.clamp(h[s:e].float(), 0.0, clamp).square_().to(x.dtype)
    return torch.matmul(h, body.w2.weight.t())


def _ml5_prefill_tile() -> int:
    raw = os.environ.get("FREETOKEN_ML5_PREFILL_TILE", "0").strip()
    tile = int(raw) if raw else 0
    if tile < 0 or (tile > 0 and tile % 64 != 0):
        raise ValueError(f"FREETOKEN_ML5_PREFILL_TILE must be 0 or a positive multiple of 64 (got {tile})")
    return tile


def _read_streams(streams: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    """Weighted sum over the residual-stream dim, one stream at a time.

    Materializing streams.float() costs a full fp32 copy of the
    [T, n, hidden] wide residual on every read; accumulating per stream
    keeps the transient at one [T, hidden] fp32 buffer (and tiles at 512
    tokens on prefill so peak transient stays ~6 MiB even at T=4096).
    """
    total = streams.shape[0]
    if total <= 512:
        acc = streams[:, 0].float() * factors[0]
        for i in range(1, streams.shape[1]):
            acc = acc + streams[:, i].float() * factors[i]
        return acc
    out = torch.empty((total, streams.shape[2]), dtype=streams.dtype, device=streams.device)
    for s in range(0, total, 512):
        e = min(total, s + 512)
        acc = streams[s:e, 0].float() * factors[0]
        for i in range(1, streams.shape[1]):
            acc = acc + streams[s:e, i].float() * factors[i]
        out[s:e] = acc.to(streams.dtype)
    return out


class WideReader(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.n = n
        self.read_logit = torch.empty(n, dtype=torch.float32)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        res = _read_streams(streams, torch.sigmoid(self.read_logit.float()))
        return res if res.dtype == streams.dtype else res.to(streams.dtype)


class WideDiscount(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.retention_logit = torch.empty(n, dtype=torch.float32)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class WideWriter(BaseOP):
    def __init__(self, n: int):
        super().__init__()
        self.write_logit = torch.empty(n, dtype=torch.float32)
        self.discount = WideDiscount(n)

    def forward(self) -> None:  # pragma: no cover - data holder
        raise NotImplementedError


class WideConnection(BaseOP):
    """Per-stream sigmoid read / write / retention of the wide residual."""

    def __init__(self, n: int, max_forget: float):
        super().__init__()
        self.n = n
        self.max_forget = max_forget
        self.reader = WideReader(n)
        self.writer = WideWriter(n)

    def unpack(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        total, _ = streams.shape
        x = self.reader.forward(streams.view(total, self.n, -1))
        return x, streams

    def write(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        extra: torch.Tensor | None = None,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        total, _ = streams.shape
        dim = update.shape[1]
        flat = streams.view(total, self.n, dim)
        retention = 1.0 - self.max_forget * torch.sigmoid(
            -self.writer.discount.retention_logit.float()
        )
        write = 2.0 * torch.sigmoid(self.writer.write_logit.float())
        if total <= 512:
            if extra is not None:
                update = update + extra
            out = (
                flat.float() * retention[None, :, None]
                + update.float()[:, None, :] * write[None, :, None]
            )
            return out.to(streams.dtype).reshape(total, self.n * dim)
        can_inplace = (
            inplace
            and not torch.is_grad_enabled()
            and streams.is_contiguous()
            and streams.untyped_storage().data_ptr() != update.untyped_storage().data_ptr()
            and (extra is None or streams.untyped_storage().data_ptr() != extra.untyped_storage().data_ptr())
        )
        out = streams if can_inplace else torch.empty_like(streams)
        out_v = out.view(total, self.n, dim)
        ret_b = retention[None, :, None]
        w_b = write[None, :, None]
        for s in range(0, total, 512):
            e = min(total, s + 512)
            u = update[s:e] if extra is None else (update[s:e] + extra[s:e])
            out_v[s:e] = (flat[s:e].float() * ret_b + u.float()[:, None, :] * w_b).to(streams.dtype)
        return out


_GDP_CU_CACHE: dict[tuple[int, int, str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}


def _cached_gdp_cu(length: int, nh: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (length, nh, device.type, device.index)
    cached = _GDP_CU_CACHE.get(key)
    if cached is None:
        cu = torch.tensor([0, length], dtype=torch.int64, device=device)
        cached = (cu, cu * nh)
        _GDP_CU_CACHE[key] = cached
    return cached


class GatedDeltaProduct(BaseOP):
    """Gated DeltaProduct mixer: wqkv|gate GEMM -> depthwise conv -> nh
    householder gated-delta steps per token -> gated RMSNorm -> o_proj."""

    def __init__(self, args: MistralLarge5Args, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.hidden = args.hidden_size
        self.hk = args.linear_num_key_heads
        self.hv = args.linear_num_value_heads
        self.dk = args.linear_key_head_dim
        self.dv = args.linear_value_head_dim
        self.nh = args.linear_num_householder
        self.conv_k = args.linear_conv_kernel_dim
        self.eps = args.linear_norm_eps
        h, hk, hv, dk, dv, nh = self.hidden, args.linear_num_key_heads, args.linear_num_value_heads, args.linear_key_head_dim, args.linear_value_head_dim, args.linear_num_householder
        self.q_dim, self.k_dim, self.v_dim = hk * dk, hk * nh * dk, hv * nh * dv
        self.gate_dim = hv * dv

        self.wq = ParamBag(weight=torch.empty(self.q_dim, h, dtype=torch.bfloat16))
        self.wk = ParamBag(weight=torch.empty(self.k_dim, h, dtype=torch.bfloat16))
        self.wv = ParamBag(weight=torch.empty(self.v_dim, h, dtype=torch.bfloat16))
        self.wo_gate = ParamBag(weight=torch.empty(self.gate_dim, h, dtype=torch.bfloat16))
        self.wo = ParamBag(weight=torch.empty(h, self.gate_dim, dtype=torch.bfloat16))
        self.q_conv1d = ParamBag(weight=torch.empty(self.q_dim, self.conv_k, dtype=torch.bfloat16))
        self.k_conv1d = ParamBag(weight=torch.empty(self.k_dim, self.conv_k, dtype=torch.bfloat16))
        self.v_conv1d = ParamBag(weight=torch.empty(self.v_dim, self.conv_k, dtype=torch.bfloat16))
        self.o_norm = ParamBag(weight=torch.empty(hv * dv, dtype=torch.bfloat16))
        self.w_decay = ParamBag(weight=torch.empty(hv, h, dtype=torch.bfloat16))
        self.w_beta = ParamBag(weight=torch.empty(hv * nh, h, dtype=torch.bfloat16))
        self.decay = ParamBag(
            A_log=torch.empty(hv, dtype=torch.bfloat16),
            dt_bias=torch.empty(hv, dtype=torch.bfloat16),
        )

    def _finalize(self) -> None:
        dev = self.wo.weight.device
        self._wqkv_gate = torch.cat(
            [self.wq.weight, self.wk.weight, self.wv.weight, self.wo_gate.weight], dim=0
        ).to(dev)
        self._conv_w = torch.cat(
            [self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight], dim=0
        ).contiguous().to(dev)  # [conv_dim, kernel]: the causal_conv1d kernels want the weight 2D
        self._decay_beta = torch.cat([self.w_decay.weight, self.w_beta.weight], dim=0).to(dev)
        self._a_log = self.decay.A_log.float().to(dev)
        self._dt_bias = self.decay.dt_bias.float().to(dev)
        self._wo = self.wo.weight
        # Free the unconcatenated source tensors so 16 GB GPUs do not keep ~3.5 GiB duplicated
        _empty = torch.empty(0, device="meta")
        self.wq.weight = _empty
        self.wk.weight = _empty
        self.wv.weight = _empty
        self.wo_gate.weight = _empty
        self.q_conv1d.weight = _empty
        self.k_conv1d.weight = _empty
        self.v_conv1d.weight = _empty
        self.w_decay.weight = _empty
        self.w_beta.weight = _empty

    def _forward_prefill_tiled(self, x: torch.Tensor, pool: Any, fla: Any, li: int, tile: int) -> torch.Tensor:
        """Tile single-request GDP prefill along sequence dim (multiple of CHUNK_SIZE=64)
        so 3x householder expansion stays bounded at `tile`-token VRAM even for 2k-4k prefills."""
        from freetoken.kernel.fla.chunk import CHUNK_SIZE

        total, device = x.shape[0], x.device
        hk, hv, dk, dv, nh = self.hk, self.hv, self.dk, self.dv, self.nh
        if fla.fresh_state_indices is not None:
            pool.recurrent_states[li].index_fill_(0, fla.fresh_state_indices, 0.0)
        boundary_row = ((total - 1) // CHUNK_SIZE) * CHUNK_SIZE if fla.track_dst is not None else -1
        km1 = int(pool.conv_states.shape[-1])
        true_init = torch.ones((1,), dtype=torch.bool, device=device)
        idx_i32 = fla.cache_indices.to(torch.int32)
        out = torch.empty_like(x)
        for s in range(0, total, tile):
            e = min(total, s + tile)
            L = e - s
            xs = x[s:e]
            qkvg = torch.matmul(xs, self._wqkv_gate.t())
            mixed_full, gate = torch.split(
                qkvg, [self.q_dim + self.k_dim + self.v_dim, self.gate_dim], dim=-1
            )
            want_track = fla.track_dst is not None and s < boundary_row <= e
            track_conv_win: torch.Tensor | None = None
            local_b = boundary_row - s if want_track else -1
            if want_track:
                track_conv_win = mixed_full[local_b - km1 : local_b].transpose(0, 1).unsqueeze(0).contiguous()
            gate = gate.clone()
            conv_in = mixed_full.transpose(0, 1).contiguous()
            del qkvg, mixed_full
            cu_sub, cu_sub_nh = _cached_gdp_cu(L, nh, device)
            has_init_sub = fla.has_initial_state if s == 0 else true_init
            mixed = causal_conv1d_varlen(
                conv_in, self._conv_w, pool.conv_states[li],
                cu_sub, fla.cache_indices, has_init_sub,
            ).transpose(0, 1)
            del conv_in
            qf, kf, vf = torch.split(mixed, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
            q = qf.reshape(L, hk, dk)
            k = kf.reshape(L, hk, nh, dk)
            v = vf.reshape(L, hv, nh, dv)
            decay_beta = torch.matmul(xs, self._decay_beta.t())
            a_raw, b_raw = torch.split(decay_beta, [hv, hv * nh], dim=-1)
            g = -self._a_log.exp() * F.softplus(a_raw.float() + self._dt_bias)
            beta = b_raw.float().sigmoid().reshape(L, hv, nh)
            del decay_beta, a_raw, b_raw

            q_e = q.new_zeros(L, nh, hk, dk)
            q_e[:, -1] = q
            k_e = k.transpose(1, 2).contiguous()
            v_e = v.transpose(1, 2).contiguous()
            k_dtype = k_e.dtype
            del mixed, qf, kf, vf, q, k, v
            g_e = torch.zeros(L, nh, hv, dtype=torch.float32, device=device)
            g_e[:, 0] = g
            b_e = beta.transpose(1, 2)
            del g, beta

            o, _, h = chunk_gated_delta_rule(
                q=q_e.reshape(1, L * nh, hk, dk),
                k=k_e.reshape(1, L * nh, hk, dk),
                v=v_e.reshape(1, L * nh, hv, dv),
                g=g_e.reshape(1, L * nh, hv),
                beta=b_e.reshape(1, L * nh, hv),
                scale=dk**-0.5,
                initial_state=pool.recurrent_states[li],
                initial_state_indices=idx_i32,
                cu_seqlens=cu_sub_nh,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            del q_e, k_e, v_e, g_e, b_e
            core = o[0].reshape(L, nh, hv, dv)[:, -1].contiguous()
            if want_track:
                rec = pool.recurrent_states[li]
                if local_b < L:
                    h_row = (local_b // CHUNK_SIZE) * nh
                    rec.index_copy_(0, fla.track_dst, h[0, h_row : h_row + 1].to(rec.dtype))
                else:
                    # Tile ends exactly at boundary_row: round tracked snapshot through k_dtype
                    # (matching untiled `h` dtype) while preserving full live FP32 state in track_src.
                    rec.index_copy_(0, fla.track_dst, rec.index_select(0, fla.track_src).to(k_dtype).to(rec.dtype))
                assert track_conv_win is not None
                pool.conv_states[li].index_copy_(
                    0, fla.track_dst, track_conv_win.to(pool.conv_states[li].dtype)
                )
            del o, h, track_conv_win
            core = core.reshape(L, hv * dv)
            gated = rms_norm_gated(
                x=core, weight=self.o_norm.weight, bias=None, z=gate,
                eps=self.eps, group_size=dv, norm_before_gate=False,
                is_rms_norm=True, activation="silu",
            )
            out[s:e] = torch.matmul(gated, self._wo.t())
            del core, gate, gated
        return out

    def forward(self, x: torch.Tensor, pool: Any) -> torch.Tensor:
        batch = get_global_ctx().batch
        total, device = x.shape[0], x.device
        hk, hv, dk, dv, nh = self.hk, self.hv, self.dk, self.dv, self.nh
        fla = batch.fla_metadata
        if fla is None:
            fla = build_fla_metadata(batch, device, pool)
            batch.fla_metadata = fla
        li = pool.local_index(self.layer_id)
        reqs = getattr(batch, "reqs", None) or getattr(batch, "padded_reqs", ())
        if batch.is_prefill and len(reqs) == 1:
            tile = _ml5_prefill_tile()
            if tile > 0 and total > tile:
                return self._forward_prefill_tiled(x, pool, fla, li, tile)

        qkvg = torch.matmul(x, self._wqkv_gate.t())
        mixed_full, gate = torch.split(
            qkvg, [self.q_dim + self.k_dim + self.v_dim, self.gate_dim], dim=-1
        )
        verify = not batch.is_prefill and batch.phase == "verify"
        track_conv_win: torch.Tensor | None = None
        if batch.is_prefill:
            if fla.track_dst is not None:
                track_conv_win = mixed_full[fla.track_conv_src].transpose(-1, -2).contiguous()
            gate = gate.clone()
            conv_in = mixed_full.transpose(0, 1).contiguous()
            del qkvg, mixed_full
            mixed = causal_conv1d_varlen(
                conv_in, self._conv_w, pool.conv_states[li],
                fla.cu_seqlens, fla.cache_indices, fla.has_initial_state,
            ).transpose(0, 1)
            del conv_in
        elif verify:
            bs = fla.cu_seqlens.numel() - 1
            x_conv = mixed_full.reshape(bs, total // bs, -1).transpose(1, 2)
            mixed = causal_conv1d_verify(
                x_conv, pool.conv_states[li], self._conv_w, fla.cache_indices, fla.verify_scratch.conv_window[li]
            ).transpose(1, 2).reshape(total, -1)
        else:
            mixed = causal_conv1d_decode(
                mixed_full, pool.conv_states[li], self._conv_w, fla.cache_indices
            )

        decay_beta = torch.matmul(x, self._decay_beta.t())
        if _ML5_FUSED_GDP_PREP and not batch.is_prefill and mixed.is_cuda:
            from freetoken.kernel.triton.ml5_router_gdp import ml5_gdp_prep

            bs = fla.cu_seqlens.numel() - 1 if verify else 1
            if verify:
                stash_k, stash_v, stash_g, stash_beta = fla.verify_scratch.input_stash(li)
                q_e, k_e, v_e, g_e, b_e = ml5_gdp_prep(
                    mixed, decay_beta, self._a_log, self._dt_bias,
                    hk=hk, hv=hv, nh=nh, dk=dk, dv=dv,
                    stash_k=stash_k, stash_v=stash_v, stash_g=stash_g, stash_beta=stash_beta,
                    bs=bs,
                )
                ssm_idx = fla.cache_indices.view(-1, 1)
            else:
                q_e, k_e, v_e, g_e, b_e = ml5_gdp_prep(
                    mixed, decay_beta, self._a_log, self._dt_bias,
                    hk=hk, hv=hv, nh=nh, dk=dk, dv=dv,
                )
                ssm_idx = fla.cache_indices.view(-1, 1).repeat_interleave(nh, dim=1)
            core = fused_recurrent_gated_delta_rule(
                q=q_e.reshape(1, total * nh, hk, dk),
                k=k_e.reshape(1, total * nh, hk, dk),
                v=v_e.reshape(1, total * nh, hv, dv),
                g=g_e.reshape(1, total * nh, hv),
                beta=b_e.reshape(1, total * nh, hv),
                scale=dk**-0.5,
                initial_state=pool.recurrent_states[li],
                inplace_final_state=not verify,
                cu_seqlens=fla.cu_seqlens.to(torch.int64) * nh,
                ssm_state_indices=ssm_idx,
                use_qk_l2norm_in_kernel=True,
                store_final_state=not verify,
            )[0].reshape(total, nh, hv, dv)[:, -1]
            core = core.reshape(total, hv * dv)
            gated = rms_norm_gated(
                x=core, weight=self.o_norm.weight, bias=None, z=gate,
                eps=self.eps, group_size=dv, norm_before_gate=False,
                is_rms_norm=True, activation="silu",
            )
            return torch.matmul(gated, self._wo.t())

        qf, kf, vf = torch.split(mixed, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q = qf.reshape(total, hk, dk)
        k = kf.reshape(total, hk, nh, dk)
        v = vf.reshape(total, hv, nh, dv)
        a_raw, b_raw = torch.split(decay_beta, [hv, hv * nh], dim=-1)
        g = -self._a_log.exp() * F.softplus(a_raw.float() + self._dt_bias)  # [T, hv]
        beta = b_raw.float().sigmoid().reshape(total, hv, nh)  # [T, hv, nh]

        # householder expansion: nh delta-rule steps per token, laid out as
        # [tokens, steps, heads, dim] then flattened to [tokens*steps, ...]; only the
        # last step reads the state with q, only the first step applies the decay.
        q_e = q.new_zeros(total, nh, hk, dk)
        q_e[:, -1] = q
        if batch.is_prefill:
            k_e = k.transpose(1, 2).contiguous()  # [total, nh, hk, dk]
            v_e = v.transpose(1, 2).contiguous()  # [total, nh, hv, dv]
            del mixed, qf, kf, vf, q, k, v
        else:
            k_e = k.transpose(1, 2)  # [total, nh, hk, dk]: one key per step
            v_e = v.transpose(1, 2)  # [total, nh, hv, dv]
        g_e = torch.zeros(total, nh, hv, dtype=torch.float32, device=device)
        g_e[:, 0] = g
        b_e = beta.transpose(1, 2)  # [total, nh, hv]

        if batch.is_prefill:
            if fla.fresh_state_indices is not None:
                pool.recurrent_states[li].index_fill_(0, fla.fresh_state_indices, 0.0)
            o, _, h = chunk_gated_delta_rule(
                q=q_e.reshape(1, total * nh, hk, dk),
                k=k_e.reshape(1, total * nh, hk, dk),
                v=v_e.reshape(1, total * nh, hv, dv),
                g=g_e.reshape(1, total * nh, hv),
                beta=b_e.reshape(1, total * nh, hv),
                scale=dk**-0.5,
                initial_state=pool.recurrent_states[li],
                initial_state_indices=fla.cache_indices.to(torch.int32),
                cu_seqlens=fla.cu_seqlens.to(torch.int64) * nh,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            del q_e, k_e, v_e, g_e, b_e
            core = o[0].reshape(total, nh, hv, dv)[:, -1].contiguous()
            if fla.track_dst is not None:
                rec = pool.recurrent_states[li]
                rec.index_copy_(0, fla.track_dst, h[0, fla.track_h_row].to(rec.dtype))
                assert track_conv_win is not None
                pool.conv_states[li].index_copy_(
                    0, fla.track_dst, track_conv_win.to(pool.conv_states[li].dtype)
                )
            del o, h, track_conv_win
        else:
            if verify:
                bs = fla.cu_seqlens.numel() - 1
                r_steps = (total // bs) * nh
                stash_k, stash_v, stash_g, stash_beta = fla.verify_scratch.input_stash(li)
                k_f32 = k_e.float()
                k_norm = k_f32 * torch.rsqrt((k_f32 * k_f32).sum(dim=-1, keepdim=True) + 1e-6)
                stash_k[:bs, :r_steps].copy_(k_norm.reshape(bs, r_steps, hk, dk))
                stash_v[:bs, :r_steps].copy_(v_e.float().reshape(bs, r_steps, hv, dv))
                stash_g[:bs, :r_steps].copy_(g_e.reshape(bs, r_steps, hv))
                stash_beta[:bs, :r_steps].copy_(b_e.reshape(bs, r_steps, hv))
                ssm_idx = fla.cache_indices.view(-1, 1)
            else:
                # the kernel indexes this per householder step (i_t runs over steps
                # since cu_seqlens is step-scaled); one slot per token must repeat
                ssm_idx = fla.cache_indices.view(-1, 1).repeat_interleave(nh, dim=1)
            core = fused_recurrent_gated_delta_rule(
                q=q_e.reshape(1, total * nh, hk, dk),
                k=k_e.reshape(1, total * nh, hk, dk),
                v=v_e.reshape(1, total * nh, hv, dv),
                g=g_e.reshape(1, total * nh, hv),
                beta=b_e.reshape(1, total * nh, hv),
                scale=dk**-0.5,
                initial_state=pool.recurrent_states[li],
                inplace_final_state=not verify,
                cu_seqlens=fla.cu_seqlens.to(torch.int64) * nh,
                ssm_state_indices=ssm_idx,
                use_qk_l2norm_in_kernel=True,
                store_final_state=not verify,
            )[0].reshape(total, nh, hv, dv)[:, -1]

        core = core.reshape(total, hv * dv)
        gated = rms_norm_gated(
            x=core, weight=self.o_norm.weight, bias=None, z=gate,
            eps=self.eps, group_size=dv, norm_before_gate=False,
            is_rms_norm=True, activation="silu",
        )
        return torch.matmul(gated, self._wo.t())


class _IndexerLayerNorm(BaseOP):
    """Plain LayerNorm with the checkpoint's own weight/bias parameter names."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = torch.ones(dim, dtype=torch.bfloat16)
        self.bias = torch.zeros(dim, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)


class Indexer(BaseOP):
    """Lightning indexer of one full-attention block (checkpoint keys under
    ``attention.indexer.``). Only leader blocks own one; ``shared`` blocks reuse the
    leader's picks and ``off`` blocks never call it."""

    def __init__(self, hidden: int, n_heads: int, head_dim: int, norm_eps: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_input_norm = _IndexerLayerNorm(hidden)
        self.wq_b = ParamBag(weight=torch.empty(n_heads * head_dim, hidden, dtype=torch.bfloat16))
        self.wk = ParamBag(weight=torch.empty(head_dim, hidden, dtype=torch.bfloat16))
        self.k_norm = _IndexerLayerNorm(head_dim, eps=norm_eps)
        self.weights_proj = ParamBag(weight=torch.empty(n_heads, hidden, dtype=torch.bfloat16))
        # folded into the per-head gate so indexer_logits needs no extra scale
        self._wscale = 1.0 / (head_dim * n_heads) ** 0.5

    def _finalize(self) -> None:
        self._wq_b = self.wq_b.weight
        self._wk = self.wk.weight
        self._wproj = self.weights_proj.weight

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.q_input_norm.forward(x)
        q_idx = torch.matmul(q, self._wq_b.t()).view(-1, self.n_heads, self.head_dim)
        k_idx = self.k_norm.forward(torch.matmul(x, self._wk.t()))
        w = torch.matmul(x, self._wproj.t()).float() * self._wscale
        return q_idx, k_idx, w

    def forward_keys_only(self, x: torch.Tensor) -> torch.Tensor:
        """Compute only indexer keys ``k_idx`` when ``q_idx`` and ``w`` are not consumed."""
        return self.k_norm.forward(torch.matmul(x, self._wk.t()))


class _SparseState:
    """Per-forward scratch shared between a full block's indexer and its shared blocks."""

    def __init__(self):
        self.sel: dict[int, torch.Tensor] = {}
        self.sel_remaining: dict[int, int] = {}
        self.slabs: dict[int, torch.Tensor] = {}


class SparseMQA(BaseOP):
    """NoPE multi-query attention for the ``*`` blocks.

    Dense path always available (backend). When the checkpoint carries a DSA config the
    full-attention blocks additionally run the lightning indexer and, on prefill, attend
    the KV pool through ``ml5_sparse_mqa`` over the indexer's top-k rows (mirrors the
    reference's sparse attention; decode keeps the dense backend, matching upstream DSA
    graph practice). ``shared`` blocks reuse the leading ``full`` block's picks.
    """

    def __init__(self, args: MistralLarge5Args, layer_id: int, block_idx: int = -1,
                 sharing: str = "off", leader: int = -1):
        super().__init__()
        self.layer_id = layer_id
        self.hidden = args.hidden_size
        self.n_heads = args.num_heads
        self.head_dim = args.head_dim
        self.n_kv = args.num_kv_heads
        h, d, nq, nkv = self.hidden, args.head_dim, args.num_heads, args.num_kv_heads
        self.wq = ParamBag(weight=torch.empty(nq * d, h, dtype=torch.bfloat16))
        self.wk = ParamBag(weight=torch.empty(nkv * d, h, dtype=torch.bfloat16))
        self.wv = ParamBag(weight=torch.empty(nkv * d, h, dtype=torch.bfloat16))
        self.wo = ParamBag(weight=torch.empty(h, nq * d, dtype=torch.bfloat16))
        self.block_idx = block_idx
        self.sharing = sharing
        self.leader = leader
        self.sel_followers = 0  # shared blocks consuming this leader's picks
        self.topk = args.index_topk
        self.idx_heads = args.index_n_heads
        self.idx_dim = args.index_head_dim
        self.is_leader = sharing == "full" and self.topk > 0 and not _ML5_DENSE
        self.sparse = sharing in ("full", "shared") and self.topk > 0 and not _ML5_DENSE
        self.indexer = (
            Indexer(h, self.idx_heads, self.idx_dim, args.index_norm_eps)
            if self.is_leader else None
        )

    def _finalize(self) -> None:
        dev = self.wo.weight.device
        self._wqkv = torch.cat([self.wq.weight, self.wk.weight, self.wv.weight], dim=0).to(dev)
        self._wo = self.wo.weight
        _empty = torch.empty(0, device="meta")
        self.wq.weight = _empty
        self.wk.weight = _empty
        self.wv.weight = _empty
        if self.indexer is not None:
            self.indexer._finalize()

    def _select_all_causal(self, batch: Any, device: torch.device) -> torch.Tensor:
        """Exact causal selection when every request has ``device_len <= self.topk``."""
        page_table = get_global_ctx().page_table
        total = sum(int(req.extend_len) for req in batch.reqs)
        sel = torch.full((total, self.topk), -1, dtype=torch.int32, device=device)
        off = 0
        for req in batch.reqs:
            el, dl = int(req.extend_len), int(req.device_len)
            rows = page_table[req.table_idx, :dl].int()
            start_pos = dl - el
            col_idx = torch.arange(dl, device=device).unsqueeze(0)
            live = (start_pos + torch.arange(1, el + 1, device=device)).unsqueeze(1)
            sel[off:off + el, :dl] = torch.where(col_idx < live, rows.unsqueeze(0), -1)
            off += el
        return sel

    def _select(self, q_idx: torch.Tensor, w_idx: torch.Tensor,
                slab: torch.Tensor, batch: Any) -> torch.Tensor:
        """Top-k KV row ids per query token, causal within each request."""
        page_table = get_global_ctx().page_table
        total = q_idx.shape[0]
        sel = torch.full((total, self.topk), -1, dtype=torch.int32, device=q_idx.device)
        off = 0
        for req in batch.reqs:
            el, dl = int(req.extend_len), int(req.device_len)
            rows = page_table[req.table_idx, :dl].long()
            k_hist = slab[rows]
            picks = indexer_topk_streaming(
                q_idx[off:off + el].unsqueeze(0),
                k_hist.unsqueeze(0),
                w_idx[off:off + el].unsqueeze(0),
                start_pos=dl - el,
                seqlen=el,
                topk=self.topk,
            )[0]
            gathered = rows.unsqueeze(0).expand(el, -1).gather(1, picks.clamp(min=0))
            sel[off:off + el] = gathered.int().masked_fill(picks < 0, -1)
            off += el
        return sel

    def _slab_for(self, state: _SparseState, leader: SparseMQA, kv_cache: Any) -> torch.Tensor:
        slab = state.slabs.get(leader.block_idx)
        if slab is None:
            slab = torch.zeros(kv_cache.num_rows, leader.idx_dim, dtype=torch.bfloat16,
                               device=self._wqkv.device)
            state.slabs[leader.block_idx] = slab
        return slab

    def forward_prefill_selected(self, x: torch.Tensor, output_rows: torch.Tensor) -> torch.Tensor:
        """State-only prefill attention for dense NoPE MQA (e.g. MTP draft).

        Always projects and stores K/V for all ``T`` prompt rows so KV state stays exact,
        then computes Q, attention, and ``W_o`` strictly on ``output_rows`` (returning an
        empty ``(0, H)`` tensor immediately on non-final prefill chunks).
        """
        ctx = get_global_ctx()
        batch = ctx.batch
        kv_cache = ctx.kv_cache
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv * self.head_dim
        if kv_cache.kv_format.quantized and output_rows.numel() > 0:
            return self.forward(x).index_select(0, output_rows)
        kv = torch.matmul(x, self._wqkv[q_dim:].t())
        k, v = torch.split(kv, [kv_dim, kv_dim], dim=-1)
        kv_cache.store_kv(k.contiguous(), v.contiguous(), batch.out_loc, self.layer_id)
        if output_rows.numel() == 0:
            return x.new_empty((0, self.hidden))
        row_ids = output_rows.tolist()
        req_spans: list[tuple[int, int, Any]] = []
        off = 0
        for req in batch.reqs:
            el = int(req.extend_len)
            req_spans.append((off, off + el, req))
            off += el
        resolved: list[tuple[Any, int]] = []
        for r_idx in row_ids:
            owner = None
            r_off = 0
            for s0, s1, req in req_spans:
                if s0 <= r_idx < s1:
                    owner = req
                    r_off = s0
                    break
            if owner is None:
                raise IndexError(f"output_row {r_idx} out of prefill batch bounds [0, {off})")
            resolved.append((owner, int(owner.device_len) - int(owner.extend_len) + (r_idx - r_off) + 1))
        x_sel = x.index_select(0, output_rows)
        q_sel = torch.matmul(x_sel, self._wqkv[:q_dim].t()).reshape(x_sel.shape[0], self.n_heads, self.head_dim)
        k_rows, v_rows = kv_cache.kv_rows(self.layer_id)
        page_table = ctx.page_table
        out_heads = torch.empty((len(row_ids), self.n_heads, self.head_dim), dtype=x.dtype, device=x.device)
        scale = 1.0 / (self.head_dim ** 0.5)
        rep = self.n_heads // self.n_kv
        for out_i, (owner, hist_len) in enumerate(resolved):
            slots = page_table[owner.table_idx, :hist_len].long()
            k_h = k_rows[slots].view(hist_len, self.n_kv, self.head_dim).permute(1, 0, 2).unsqueeze(0)
            v_h = v_rows[slots].view(hist_len, self.n_kv, self.head_dim).permute(1, 0, 2).unsqueeze(0)
            q_h = q_sel[out_i : out_i + 1].permute(1, 0, 2).unsqueeze(0)
            if rep > 1:
                if self.n_kv == 1:
                    # Zero-copy strided broadcast for MQA (avoids ~180 MiB repeat_interleave copy on 12k prompts)
                    k_h = k_h.expand(1, self.n_heads, hist_len, self.head_dim)
                    v_h = v_h.expand(1, self.n_heads, hist_len, self.head_dim)
                else:
                    k_h = k_h.repeat_interleave(rep, dim=1)
                    v_h = v_h.repeat_interleave(rep, dim=1)
            o_h = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=False, scale=scale)
            out_heads[out_i] = o_h[0, :, 0, :]
        return torch.matmul(out_heads.reshape(len(row_ids), -1), self._wo.t())

    def forward(self, x: torch.Tensor, state: _SparseState | None = None,
                leader: SparseMQA | None = None) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        total = x.shape[0]
        kv_cache = ctx.kv_cache
        reqs = getattr(batch, "reqs", None) or getattr(batch, "padded_reqs", ())
        if (
            self.sparse
            and state is not None
            and leader is not None
            and batch.is_prefill
            and not kv_cache.kv_format.quantized
            and len(reqs) == 1
            and self.indexer is not None
            and self.sel_followers == 0
        ):
            tile = _ml5_prefill_tile()
            if tile > 0 and total > tile:
                req = reqs[0]
                el, dl = int(req.extend_len), int(req.device_len)
                slab = self._slab_for(state, leader, kv_cache)
                k_rows, v_rows = kv_cache.kv_rows(self.layer_id)
                page_table = ctx.page_table
                scale = 1.0 / self.head_dim**0.5
                out = torch.empty_like(x)
                for s in range(0, total, tile):
                    e = min(total, s + tile)
                    L = e - s
                    xs = x[s:e]
                    qkv = torch.matmul(xs, self._wqkv.t())
                    q, k, v = torch.split(
                        qkv,
                        [self.n_heads * self.head_dim, self.n_kv * self.head_dim, self.n_kv * self.head_dim],
                        dim=-1,
                    )
                    q = q.reshape(L, self.n_heads, self.head_dim).contiguous()
                    loc = batch.out_loc[s:e]
                    kv_cache.store_kv(k.contiguous(), v.contiguous(), loc, self.layer_id)
                    del qkv, k, v
                    hist_len = dl - el + e
                    if _ML5_SDSA_SKIP_Q and hist_len <= self.topk:
                        k_idx = self.indexer.forward_keys_only(xs)
                        slab[loc] = k_idx
                        rows = page_table[req.table_idx, :hist_len].int()
                        col_idx = torch.arange(hist_len, device=xs.device).unsqueeze(0)
                        live = (dl - el + s + torch.arange(1, L + 1, device=xs.device)).unsqueeze(1)
                        sel_sub = torch.full((L, self.topk), -1, dtype=torch.int32, device=xs.device)
                        sel_sub[:, :hist_len] = torch.where(col_idx < live, rows.unsqueeze(0), -1)
                        del k_idx
                    else:
                        q_idx, k_idx, w_idx = self.indexer.forward(xs)
                        slab[loc] = k_idx
                        rows = page_table[req.table_idx, :hist_len].long()
                        picks = indexer_topk_streaming(
                            q_idx.unsqueeze(0),
                            slab[rows].unsqueeze(0),
                            w_idx.unsqueeze(0),
                            start_pos=dl - el + s,
                            seqlen=L,
                            topk=self.topk,
                        )[0]
                        gathered = rows.unsqueeze(0).expand(L, -1).gather(1, picks.clamp(min=0))
                        sel_sub = gathered.int().masked_fill(picks < 0, -1)
                        del q_idx, k_idx, w_idx, picks, gathered
                    o_sub = ml5_sparse_mqa(q, k_rows, v_rows, sel_sub, scale)
                    out[s:e] = torch.matmul(o_sub.reshape(L, -1), self._wo.t())
                    del q, sel_sub, o_sub
                return out
        qkv = torch.matmul(x, self._wqkv.t())
        q, k, v = torch.split(
            qkv,
            [self.n_heads * self.head_dim, self.n_kv * self.head_dim, self.n_kv * self.head_dim],
            dim=-1,
        )
        q = q.reshape(total, self.n_heads, self.head_dim)
        if (
            self.sparse
            and state is not None
            and leader is not None
            and batch.is_prefill
            and not kv_cache.kv_format.quantized
        ):
            sel = state.sel.get(leader.block_idx)
            if self.indexer is not None:
                slab = self._slab_for(state, leader, kv_cache)
                if _ML5_SDSA_SKIP_Q and batch.reqs and all(int(r.device_len) <= self.topk for r in batch.reqs):
                    k_idx = self.indexer.forward_keys_only(x)
                    slab[batch.out_loc] = k_idx
                    sel = self._select_all_causal(batch, x.device)
                else:
                    q_idx, k_idx, w_idx = self.indexer.forward(x)
                    slab[batch.out_loc] = k_idx
                    sel = self._select(q_idx, w_idx, slab, batch)
                if self.sel_followers:
                    state.sel[leader.block_idx] = sel
                    state.sel_remaining[leader.block_idx] = self.sel_followers
            else:
                slab = state.slabs[leader.block_idx]
            kv_cache.store_kv(k.contiguous(), v.contiguous(), batch.out_loc, self.layer_id)
            k_rows, v_rows = kv_cache.kv_rows(self.layer_id)
            o = ml5_sparse_mqa(q, k_rows, v_rows, sel, 1.0 / self.head_dim**0.5)
            if self.indexer is None:
                # shared block: free the leader's picks after the last consumer
                remaining = state.sel_remaining.get(leader.block_idx, 0) - 1
                if remaining > 0:
                    state.sel_remaining[leader.block_idx] = remaining
                else:
                    state.sel.pop(leader.block_idx, None)
                    state.sel_remaining.pop(leader.block_idx, None)
            return torch.matmul(o.reshape(total, -1), self._wo.t())
        if self.indexer is not None and state is not None and leader is not None:
            # decode inside a captured graph: keep dense attention, keep the index rows fresh
            # (q_idx/w_idx are unused here, so always compute keys only via the exact same _wk + k_norm)
            k_idx = self.indexer.forward_keys_only(x)
            slab = state.slabs.get(leader.block_idx)
            if slab is not None:
                slab[batch.out_loc] = k_idx
        o = ctx.attn_backend.forward(
            q, k.contiguous(), v.contiguous(), self.layer_id, batch
        )
        return torch.matmul(o.reshape(total, -1), self._wo.t())


class ClampedReLU2FeedForward(BaseOP):
    """Dense FFN: checkpoint path is ``ffn.ffn.w{1,2}``."""

    def __init__(self, hidden: int, inter: int, clamp: float):
        super().__init__()
        self.clamp = clamp
        self.ffn = _FFNBody(hidden, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _crelu2(x, self.ffn, self.clamp)


class DecoderLayer(BaseOP):
    _premixer_overlap: bool = False
    _fused_wide_conn: bool = False

    def __init__(self, args: MistralLarge5Args, layer_id: int, config: Any, moe_id: int,
                 mqa_dsa: tuple[int, str, int] | None = None):
        super().__init__()
        self.layer_id = layer_id
        self.args = args
        n = args.num_residual_streams
        mixer = args.block_mixers[layer_id]
        ffn = args.block_ffns[layer_id]
        h = args.hidden_size
        self.attention_norm = RMSNorm(h, eps=args.norm_eps)
        self.attention_connection = WideConnection(n, args.wide_residual_max_forget)
        if mixer == "linear_attention":
            self.attention = GatedDeltaProduct(args, layer_id)
            self._uses_linear_pool = True
        else:
            b, sh, ld = mqa_dsa or (-1, "off", -1)
            self.attention = SparseMQA(args, layer_id, b, sh, ld)
            self._uses_linear_pool = False
        self.ffn: ClampedReLU2FeedForward | None = None
        self.ffn_norm: RMSNorm | None = None
        self.ffn_connection: WideConnection | None = None
        self.routed_expert_norm: RMSNorm | None = None
        self._premixer_overlap = os.environ.get("FREETOKEN_ML5_PREMIXER_OVERLAP", "0") == "1"
        self._fused_wide_conn = os.environ.get("FREETOKEN_ML5_FUSED_WIDE_CONN", "0") == "1"
        if ffn == "moe":
            # the latent-moe parameters sit directly on the layer: the checkpoint
            # keys are layers.N.gate / routed_expert_* / shared_experts.w{1,2}
            self.gate = ParamBag(weight=torch.empty(args.num_experts, h, dtype=torch.bfloat16))
            self.router_biases = torch.empty(args.num_experts, dtype=torch.float32)
            self.routed_expert_down_proj = ParamBag(
                weight=torch.empty(args.expert_latent_size, h, dtype=torch.bfloat16)
            )
            self.routed_expert_norm = RMSNorm(args.expert_latent_size, eps=args.norm_eps)
            self.routed_expert_up_proj = ParamBag(
                weight=torch.empty(h, args.expert_latent_size, dtype=torch.bfloat16)
            )
            self.shared_experts = _FFNBody(h, args.moe_intermediate_size)
            self.experts = make_moe_layer(
                config,
                layer_id=moe_id,
                num_experts=args.num_experts,
                top_k=args.num_experts_per_tok,
                hidden_size=args.expert_latent_size,
                intermediate_size=args.moe_intermediate_size,
                renormalize=False,
                activation="clamped_relu2_no_mul",
                limit=args.activation_tanh_clamp_scale,
                quant_config=Mxfp4Config({}),
                prefix=f"model.layers.{layer_id}.experts",
            )
            self.ffn_norm = RMSNorm(h, eps=args.norm_eps)
            self.ffn_connection = WideConnection(n, args.wide_residual_max_forget)
            self.shortcut_moe_pre_norm = RMSNorm(h, eps=args.norm_eps)
            self.shortcut_moe_reader = ParamBag(
                read_logit=torch.empty(args.num_residual_streams, dtype=torch.float32)
            )
        elif ffn == "dense":
            self.ffn = ClampedReLU2FeedForward(
                h, args.intermediate_size, args.activation_tanh_clamp_scale
            )
            self.ffn_norm = RMSNorm(h, eps=args.norm_eps)
            self.ffn_connection = WideConnection(n, args.wide_residual_max_forget)

    def _route_shortcut(self, shortcut_in: torch.Tensor):
        args = self.args
        if (
            _ML5_FUSED_ROUTER
            and shortcut_in.is_cuda
            and 1 <= shortcut_in.shape[0] <= 4
            and not get_global_ctx().batch.is_prefill
        ):
            from freetoken.kernel.triton.ml5_router_gdp import ml5_router_logits, ml5_router_sigmoid_topk

            logits = ml5_router_logits(shortcut_in, self.gate.weight)
            weights, ids = ml5_router_sigmoid_topk(
                logits, self.router_biases, args.num_experts_per_tok, args.routed_scale
            )
            down = torch.matmul(shortcut_in, self.routed_expert_down_proj.weight.t())
            return logits, down, weights, ids
        logits = torch.matmul(shortcut_in.float(), self.gate.weight.t().float())
        probs = torch.sigmoid(logits + self.router_biases)
        weights, ids = probs.topk(args.num_experts_per_tok, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True) * args.routed_scale
        del probs
        down = torch.matmul(shortcut_in, self.routed_expert_down_proj.weight.t())
        return logits, down, weights.float().contiguous(), ids.to(torch.int32).contiguous()

    def _begin_moe_routed(self, shortcut_in: torch.Tensor):
        assert self.routed_expert_norm is not None and self.shared_experts is not None
        logits, down, weights, ids = self._route_shortcut(shortcut_in)
        return self.experts.begin_decode_routed(
            down, weights, ids,
            router_logits=logits, observe_hidden=shortcut_in,
        )

    def _finish_moe_routed(self, pending_routed) -> torch.Tensor:
        assert self.routed_expert_norm is not None
        routed = self.experts.finish_decode_routed(pending_routed)
        routed = self.routed_expert_norm.forward(routed)
        return torch.matmul(routed, self.routed_expert_up_proj.weight.t())

    def _moe_forward(self, ffn_in: torch.Tensor, shortcut_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        args = self.args
        assert self.routed_expert_norm is not None and self.shared_experts is not None
        # the shared branch first: routed_forward may overwrite its input
        shared = _crelu2(
            ffn_in, self.shared_experts, args.activation_tanh_clamp_scale
        )
        # the router and down proj read the normed SHORTCUT read, not the
        # ffn-connection read (reference input_reads: WideRead(shortcut_wide_
        # residual, shortcut_norm, routed_expert_down_proj))
        logits, down, weights, ids = self._route_shortcut(shortcut_in)
        routed = self.experts.routed_forward(
            down, weights, ids,
            router_logits=logits, observe_hidden=shortcut_in,
        )
        del logits, down, weights, ids
        routed = self.routed_expert_norm.forward(routed)
        routed = torch.matmul(routed, self.routed_expert_up_proj.weight.t())
        return routed, shared

    def _can_use_fused_wide(self, streams: torch.Tensor, norm: Any) -> bool:
        return (
            self._fused_wide_conn
            and streams.is_cuda
            and streams.is_contiguous()
            and hasattr(norm, "weight")
            and hasattr(norm, "eps")
        )

    def _wide_write(
        self,
        conn: WideConnection,
        streams: torch.Tensor,
        update: torch.Tensor,
        extra: torch.Tensor | None = None,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        if self._fused_wide_conn and streams.is_cuda and streams.is_contiguous() and update.is_contiguous() and (extra is None or extra.is_contiguous()):
            from freetoken.kernel.triton.ml5_wide_conn import wide_write

            return wide_write(
                streams,
                update,
                conn.writer.write_logit,
                conn.writer.discount.retention_logit,
                conn.max_forget,
                conn.n,
                extra,
                inplace=inplace,
            )
        return conn.write(streams, update, extra, inplace=inplace)

    def _read_shortcut_in(self, streams: torch.Tensor, *, inplace_streams: bool = False) -> torch.Tensor:
        if self._can_use_fused_wide(streams, self.shortcut_moe_pre_norm):
            from freetoken.kernel.triton.ml5_wide_conn import wide_read_rmsnorm

            return wide_read_rmsnorm(
                streams,
                self.shortcut_moe_reader.read_logit,
                self.shortcut_moe_pre_norm.weight,
                self.shortcut_moe_pre_norm.eps,
                self.args.num_residual_streams,
            )
        sx = _read_streams(
            streams.view(-1, self.args.num_residual_streams, self.args.hidden_size),
            torch.sigmoid(self.shortcut_moe_reader.read_logit.float()),
        )
        if sx.dtype != streams.dtype:
            sx = sx.to(streams.dtype)
        shortcut_in = self.shortcut_moe_pre_norm.forward(sx)
        if inplace_streams:
            del sx
        return shortcut_in

    def forward(self, streams: torch.Tensor, state: _SparseState | None = None,
                leaders: dict[int, SparseMQA] | None = None, *, inplace_streams: bool = False) -> torch.Tensor:
        has_shortcut_moe = (
            self.ffn_norm is not None
            and self.ffn_connection is not None
            and self.routed_expert_norm is not None
        )
        use_premixer = bool(has_shortcut_moe and self._premixer_overlap and not get_global_ctx().batch.is_prefill)
        pending_routed = None
        if (
            use_premixer
            and self._can_use_fused_wide(streams, self.attention_norm)
            and self._can_use_fused_wide(streams, self.shortcut_moe_pre_norm)
        ):
            from freetoken.kernel.triton.ml5_wide_conn import wide_dual_read_rmsnorm

            normed, shortcut_in = wide_dual_read_rmsnorm(
                streams,
                self.attention_connection.reader.read_logit,
                self.attention_norm.weight,
                self.attention_norm.eps,
                self.shortcut_moe_reader.read_logit,
                self.shortcut_moe_pre_norm.weight,
                self.shortcut_moe_pre_norm.eps,
                self.attention_connection.n,
            )
            pending_routed = self._begin_moe_routed(shortcut_in)
            if inplace_streams:
                del shortcut_in
        else:
            if self._can_use_fused_wide(streams, self.attention_norm):
                from freetoken.kernel.triton.ml5_wide_conn import wide_read_rmsnorm

                normed = wide_read_rmsnorm(
                    streams,
                    self.attention_connection.reader.read_logit,
                    self.attention_norm.weight,
                    self.attention_norm.eps,
                    self.attention_connection.n,
                )
            else:
                x, streams = self.attention_connection.unpack(streams)
                normed = self.attention_norm.forward(x)
                if inplace_streams:
                    del x
            if use_premixer:
                # Launch router + lat_down + async CPU AVX-512 MoE & PCIe H2D BEFORE the
                # mixer (GDP/SparseMQA) and shared_experts so GPU attention + shared FFN
                # overlap with CPU/PCIe expert execution (100% lossless / bit-exact).
                shortcut_in = self._read_shortcut_in(streams, inplace_streams=inplace_streams)
                pending_routed = self._begin_moe_routed(shortcut_in)
                if inplace_streams:
                    del shortcut_in
        if isinstance(self.attention, GatedDeltaProduct):
            mixer_out = self.attention.forward(normed, get_global_ctx().linear_state_pool)
        else:
            if state is not None and leaders is not None and self.attention.sparse:
                leader = leaders[self.attention.leader] if self.attention.leader >= 0 else None
                mixer_out = self.attention.forward(normed, state, leader)
            else:
                mixer_out = self.attention.forward(normed)
        if inplace_streams:
            del normed
        shortcut_in: torch.Tensor | None = None
        if has_shortcut_moe and pending_routed is None:
            # Pre-mixer wide read for the shortcut MoE branch (shortcut_moe_pos1):
            # read pre-mixer streams BEFORE attention_connection.write updates them.
            shortcut_in = self._read_shortcut_in(streams, inplace_streams=inplace_streams)
        streams = self._wide_write(self.attention_connection, streams, mixer_out, inplace=inplace_streams)
        if inplace_streams:
            del mixer_out
        if self.ffn_norm is None or self.ffn_connection is None:
            return streams
        if self._can_use_fused_wide(streams, self.ffn_norm):
            from freetoken.kernel.triton.ml5_wide_conn import wide_read_rmsnorm

            ffn_in = wide_read_rmsnorm(
                streams,
                self.ffn_connection.reader.read_logit,
                self.ffn_norm.weight,
                self.ffn_norm.eps,
                self.ffn_connection.n,
            )
            streams_r = streams
        else:
            ffn_x, streams_r = self.ffn_connection.unpack(streams)
            ffn_in = self.ffn_norm.forward(ffn_x)
            if inplace_streams:
                del ffn_x
        if pending_routed is not None:
            assert self.shared_experts is not None
            shared = _crelu2(
                ffn_in, self.shared_experts, self.args.activation_tanh_clamp_scale
            )
            if inplace_streams:
                del ffn_in
            routed = self._finish_moe_routed(pending_routed)
            return self._wide_write(self.ffn_connection, streams_r, routed, shared, inplace=inplace_streams)
        if shortcut_in is not None:
            routed, shared = self._moe_forward(ffn_in, shortcut_in)
            if inplace_streams:
                del ffn_in, shortcut_in
            return self._wide_write(self.ffn_connection, streams_r, routed, shared, inplace=inplace_streams)
        assert self.ffn is not None
        ffn_out = self.ffn.forward(ffn_in)
        if inplace_streams:
            del ffn_in
        return self._wide_write(self.ffn_connection, streams_r, ffn_out, inplace=inplace_streams)


class MistralLarge5Model(BaseOP):
    def __init__(self, args: MistralLarge5Args, config: Any):
        super().__init__()
        self.n = args.num_residual_streams
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=args.vocab_size,
            embedding_dim=args.hidden_size,
            quant_config=config.quant,
            prefix="model.embed_tokens",
        )
        moe_ids = iter(
            range(sum(ffn == "moe" for ffn in args.block_ffns))
        )
        # DSA wiring: one indexer per "full" block; "shared" blocks reuse the leading
        # full block's picks; "off" (or no dsa config) stays dense.
        self._mqa_dsa: dict[int, tuple[int, str, int]] = {}
        self._leaders: dict[int, SparseMQA] = {}
        cur_full = -1
        full_seq = 0
        for li, mixer in enumerate(args.block_mixers):
            if mixer != "full_attention":
                continue
            b = sum(
                1 for j in range(li + 1)
                if args.block_mixers[j] in ("linear_attention", "full_attention")
            ) - 1
            # index_sharing is per full block, not per block: nano has 40 blocks
            # but only 8 indexer entries, one per full_attention layer in order.
            sh = args.index_sharing[full_seq] if args.index_sharing else "full"
            full_seq += 1
            if sh == "shared" and cur_full < 0:
                sh = "off"
            if sh == "full":
                cur_full = b
            self._mqa_dsa[li] = (b, sh, cur_full if sh == "shared" else b)
        self.layers = OPList([
            DecoderLayer(args, i, config, next(moe_ids) if ffn == "moe" else -1,
                         self._mqa_dsa.get(i))
            for i, ffn in enumerate(args.block_ffns)
        ])
        for layer in self.layers.op_list:
            if isinstance(layer.attention, SparseMQA) and layer.attention.is_leader:
                self._leaders[layer.attention.block_idx] = layer.attention
        for layer in self.layers.op_list:
            attn = layer.attention
            if isinstance(attn, SparseMQA) and attn.sharing == "shared" and attn.leader >= 0:
                self._leaders[attn.leader].sel_followers += 1
        self.norm = RMSNorm(args.hidden_size, eps=args.norm_eps)
        self.wide_residual_readout = WideReader(args.num_residual_streams)
        self._fused_wide_conn = os.environ.get("FREETOKEN_ML5_FUSED_WIDE_CONN", "0") == "1"
        self._sparse_state = _SparseState() if self._leaders else None

    def forward(self, input_ids: torch.Tensor, batch: Any) -> torch.Tensor:
        x = embed_input_ids(self.embed_tokens, input_ids, batch)
        streams = x.repeat(1, self.n)
        del x
        # Private owned prefill allocation (`streams = x.repeat(...)`): safe for in-place
        # tiled wide-residual updates when T > 512 (no retained layer taps, decode untouched).
        inplace_streams = bool(batch.is_prefill and streams.shape[0] > 512)
        state = self._sparse_state
        if state is not None:
            state.sel.clear()
            state.sel_remaining.clear()
        for layer in self.layers.op_list:
            streams = layer.forward(streams, state, self._leaders, inplace_streams=inplace_streams)
        if self._fused_wide_conn and streams.is_cuda and streams.is_contiguous():
            from freetoken.kernel.triton.ml5_wide_conn import wide_read_rmsnorm

            out = wide_read_rmsnorm(
                streams,
                self.wide_residual_readout.read_logit,
                self.norm.weight,
                self.norm.eps,
                self.n,
            )
            del streams
            return out
        total = streams.shape[0]
        x = self.wide_residual_readout.forward(streams.view(total, self.n, -1))
        del streams
        return self.norm.forward(x)


class MistralLarge5ForConditionalGeneration(BaseLLMModel):
    # GDP expands each token by num_householder (3x) before the fla chunk kernel, so an
    # 8192-token prefill chunk peaks at ~1.5 GiB of transient q/k/w/h buffers and OOMs
    # under --moe-cache-auto's (1-memory_ratio) activation headroom; cap the chunk so
    # the peak stays inside the reserve.
    max_prefill_chunk = 4096
    supports_lm_head_2bit_screen = True

    def __init__(self, config):
        self.config = config
        args = self.args = config.ml5_args
        self.model = MistralLarge5Model(args, config)
        self.lm_head = ParallelLMHead(
            num_embeddings=args.vocab_size,
            embedding_dim=args.hidden_size,
            tie_word_embeddings=False,
            quant_config=config.quant,
            prefix="lm_head",
        )
        if args.vision_config:
            self.vision_tower = VisionEncoder(args)
        super().__init__()

    def place_encoder_weights(self, mode: str) -> None:
        self.vision_tower.place_weights(mode)

    def encode(self, item: Any) -> torch.Tensor:
        return self.vision_tower.encode(item)

    def load_state_dict(self, state_dict, **kwargs):  # type: ignore[override]
        import gc

        result = super().load_state_dict(state_dict, **kwargs)
        for module in iter_ops(self):
            finalize = getattr(module, "_finalize", None)
            if finalize is not None:
                finalize()
        if isinstance(state_dict, dict):
            state_dict.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result

    def forward_hidden(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        x = self.model.forward(batch.input_ids, batch)
        if (features := batch.features) is not None:
            features.final_hidden(x)
        if batch.is_prefill:
            indices = batch.attn_metadata.get_last_indices(batch.size)
            x = x[indices].contiguous()
            del indices
        return x

    def forward(self) -> torch.Tensor:
        logits = self.lm_head.logits(self.forward_hidden())
        if self.args.unemb_logits_in_fp32:
            logits = logits.float()
        return logits


__all__ = [
    "GatedDeltaProduct",
    "MistralLarge5ForConditionalGeneration",
    "MistralLarge5Model",
    "SparseMQA",
    "WideConnection",
]
