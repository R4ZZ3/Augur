"""Clamped relu^2 routed experts (Mistral Large 5 latent MoE, mxfp4 banks).

Entry point for the ``crelu2`` MXFP4 kernel: the two GEMMs run on the same
capture-safe per-route grouped GEMV as the ds_fp4 offload path (e2m1 + e8m0
dequant inline, fixed launch geometry, no host sync); only the activation
between them differs -- ``clamp(x, 0, limit)^2`` with no gate branch, instead
of the gated swiglu.
"""
from __future__ import annotations

import os

import torch

from freetoken.moe.fused import moe_align_block_size
from freetoken.moe.fused_ds_fp4 import _GROUPED_MIN_ROUTES, _grouped_decode, _grouped_prefill


def _crelu2_routes(
    x: torch.Tensor,             # [T, H] compute dtype
    topk_ids: torch.Tensor,      # [T, top_k] int32 -> cache slot (-1 = inactive/skip)
    topk_weights: torch.Tensor,  # [T, top_k] fp32 (incl. route_scale)
    gate_up: torch.Tensor,       # [S, I, H//2] uint8 e2m1 pairs
    gate_up_scale: torch.Tensor,  # [S, I, H//32] e8m0
    down: torch.Tensor,          # [S, H, I//2] uint8 e2m1 pairs
    down_scale: torch.Tensor,    # [S, H, I//32] e8m0
    limit: float,
) -> torch.Tensor:
    gate_up_out = _grouped_decode(
        x, gate_up, gate_up_scale, topk_ids, None,
        a_row_is_route=False, mul_routed_weight=False,
    )  # [T, top_k, I]
    # in-place epilogue on the GEMV output: an 8k-token prefill costs ~1.3 GB per
    # fp32/bf16 copy of [T, top_k, I], and three of them do not fit a 32 GB card
    h = gate_up_out.clamp_(0.0, limit).square_()
    return _grouped_decode(
        h.reshape(-1, gate_up.shape[1]), down, down_scale, topk_ids, topk_weights,
        a_row_is_route=True, mul_routed_weight=True,
    )  # [T, top_k, H]


def routed_experts_crelu2(
    x: torch.Tensor,             # [T, H] compute dtype
    topk_ids: torch.Tensor,      # [T, top_k] int32 -> cache slot
    topk_weights: torch.Tensor,  # [T, top_k] fp32 (incl. route_scale)
    gate_up: torch.Tensor,       # [S, I, H//2] uint8 e2m1 pairs
    gate_up_scale: torch.Tensor,  # [S, I, H//32] e8m0
    down: torch.Tensor,          # [S, H, I//2] uint8 e2m1 pairs
    down_scale: torch.Tensor,    # [S, H, I//32] e8m0
    limit: float,
) -> torch.Tensor:
    """Route [T, top_k] ids into the [S, ...] banks and return [T, hidden]."""
    T = x.shape[0]
    # Sub-chunk large prefills so [chunk, top_k, I] stays <= ~42 MiB on 16 GB WDDM GPUs
    # (avoids spiking past 16 GiB into Windows shared-RAM paging on 1.5k-8k extends).
    if T > 512:
        out_full = torch.empty_like(x)
        for s in range(0, T, 512):
            e = min(T, s + 512)
            out_full[s:e] = routed_experts_crelu2(
                x[s:e], topk_ids[s:e], topk_weights[s:e],
                gate_up, gate_up_scale, down, down_scale, limit,
            )
        return out_full
    out = _crelu2_routes(x, topk_ids, topk_weights, gate_up, gate_up_scale, down, down_scale, limit)
    return out.sum(dim=1).to(x.dtype)


def routed_experts_crelu2_split(
    x: torch.Tensor,             # [T, H] compute dtype
    topk_ids: torch.Tensor,      # [T, top_k] int32 -> cache slot (-1 = CPU/inactive)
    topk_weights: torch.Tensor,  # [T, top_k] fp32 (incl. route_scale)
    gate_up: torch.Tensor,       # [S, I, H//2] uint8 e2m1 pairs
    gate_up_scale: torch.Tensor,  # [S, I, H//32] e8m0
    down: torch.Tensor,          # [S, H, I//2] uint8 e2m1 pairs
    down_scale: torch.Tensor,    # [S, H, I//32] e8m0
    limit: float,
    resident: torch.Tensor,      # [T * top_k] int32 (nonzero = resident before demand copy)
    join,                        # callable waiting for async PCIe demand copy
) -> torch.Tensor:
    """Two-pass split crelu2 decode for 3-way overlap (Pass-1 resident || PCIe fetch || CPU -> Pass-2 fetched).

    Bit-identical to :func:`routed_experts_crelu2`: ``_grouped_decode`` skips ``slot == -1`` routes
    without reading their storage, and combining per-route outputs before ``sum(dim=1)`` preserves
    exact reduction order across routes.
    """
    res_mask = resident.view_as(topk_ids) != 0
    neg_one = topk_ids.new_full((), -1)
    slots_p1 = torch.where(res_mask, topk_ids, neg_one)
    routes1 = _crelu2_routes(x, slots_p1, topk_weights, gate_up, gate_up_scale, down, down_scale, limit)
    join()
    slots_p2 = torch.where(res_mask, neg_one, topk_ids)
    routes2 = _crelu2_routes(x, slots_p2, topk_weights, gate_up, gate_up_scale, down, down_scale, limit)
    routes = torch.where(res_mask.unsqueeze(-1), routes1, routes2)
    return routes.sum(dim=1).to(x.dtype)


_CRELU2_GROUPED_MIN_ROUTES = 1280
_VALID_PREFILL_BM = (16, 32, 64)


def _routed_experts_crelu2_prefill_chunk(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    limit: float,
    num_rows: int,
    cfg: dict,
) -> torch.Tensor:
    T, top_k = topk_ids.shape
    H = x.shape[1]
    I = gate_up.shape[1]
    routes = T * top_k
    sorted_ids, expert_ids, ntpp = moe_align_block_size(topk_ids, cfg["BLOCK_SIZE_M"], num_rows)
    tw = topk_weights.float().reshape(-1).contiguous()

    gate_up_out = torch.empty((T, top_k, I), dtype=x.dtype, device=x.device)
    _grouped_prefill(
        x.contiguous(), gate_up, gate_up_scale, gate_up_out, tw,
        sorted_ids, expert_ids, ntpp, routes, top_k, False, cfg,
    )
    gate_up_out.clamp_(0.0, limit).square_()
    down_out = torch.empty((T, top_k, H), dtype=x.dtype, device=x.device)
    _grouped_prefill(
        gate_up_out.reshape(routes, I), down, down_scale, down_out, tw,
        sorted_ids, expert_ids, ntpp, routes, 1, True, cfg,
    )
    return down_out.sum(dim=1).to(x.dtype)


def routed_experts_crelu2_prefill(
    x: torch.Tensor,             # [T, H] compute dtype
    topk_ids: torch.Tensor,      # [T, top_k] int -> bank row in [0, num_rows) or -1 inactive
    topk_weights: torch.Tensor,  # [T, top_k] fp32 (incl. route_scale)
    gate_up: torch.Tensor,       # [S, I, H//2] uint8 e2m1 pairs
    gate_up_scale: torch.Tensor,  # [S, I, H//32] e8m0
    down: torch.Tensor,          # [S, H, I//2] uint8 e2m1 pairs
    down_scale: torch.Tensor,    # [S, H, I//32] e8m0
    limit: float,
    num_rows: int,
) -> torch.Tensor:
    """Grouped-GEMM prefill counterpart of :func:`routed_experts_crelu2`.

    Reuses ``_prefill_dsfp4_moe_kernel`` (Tensor-Core grouped GEMM with inline
    integer E2M1 + E8M0 BF16 dequant) so each expert weight is read once per
    M-tile instead of once per route. Validates ``num_rows``, bank capacities,
    and positive ID upper bounds fail-closed BEFORE any kernel launch, narrowing,
    or GEMV fallback; falls back to GEMV only for short chunks, non-bf16 inputs,
    or negative inactive slots (``-1``). Sub-chunks T > 1024 once after a single
    parent validation pass to bound 16 GB WDDM peak transient VRAM to ~100 MiB.
    """
    bank_caps = (
        int(gate_up.shape[0]),
        int(gate_up_scale.shape[0]),
        int(down.shape[0]),
        int(down_scale.shape[0]),
    )
    min_cap = min(bank_caps)
    if num_rows <= 0 or num_rows > min_cap or len(set(bank_caps)) != 1:
        raise ValueError(f"invalid num_rows={num_rows} for bank capacities {bank_caps}")

    if topk_ids.numel() > 0:
        id_max = int(topk_ids.max().item())
        if id_max >= num_rows:
            raise ValueError(f"expert id {id_max} out of range for num_rows={num_rows}")
        has_neg = int(topk_ids.min().item()) < 0
    else:
        has_neg = False

    T, top_k = topk_ids.shape
    min_routes = int(os.environ.get("FREETOKEN_CRELU2_GROUPED_MIN_ROUTES", str(_CRELU2_GROUPED_MIN_ROUTES)))
    if x.dtype != torch.bfloat16 or has_neg or T * top_k < min_routes:
        return routed_experts_crelu2(
            x, topk_ids.to(torch.int32).contiguous(), topk_weights,
            gate_up, gate_up_scale, down, down_scale, limit,
        )

    bm = int(os.environ.get("FREETOKEN_CRELU2_PREFILL_BM", "16"))
    if bm not in _VALID_PREFILL_BM:
        raise ValueError(f"FREETOKEN_CRELU2_PREFILL_BM must be one of {_VALID_PREFILL_BM}, got {bm}")
    cfg = dict(
        BLOCK_SIZE_M=bm, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=8,
        num_warps=8, num_stages=1,
    )
    ids_i32 = topk_ids.to(torch.int32).contiguous()
    if T > 1024:
        out_full = torch.empty_like(x)
        for s in range(0, T, 1024):
            e = min(T, s + 1024)
            out_full[s:e] = _routed_experts_crelu2_prefill_chunk(
                x[s:e], ids_i32[s:e], topk_weights[s:e],
                gate_up, gate_up_scale, down, down_scale, limit, num_rows, cfg,
            )
        return out_full

    return _routed_experts_crelu2_prefill_chunk(
        x, ids_i32, topk_weights,
        gate_up, gate_up_scale, down, down_scale, limit, num_rows, cfg,
    )


__all__ = ["routed_experts_crelu2", "routed_experts_crelu2_prefill", "routed_experts_crelu2_split"]
