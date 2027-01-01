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
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as tl_libdevice

from freetoken.kernel.triton.dsv4.fused_moe import (
    _e2m1_to_f32_reg,
    _e8m0_to_f32_reg,
    _fp4_bf16_bits,
)
from freetoken.moe.fused import moe_align_block_size
from freetoken.moe.fused_ds_fp4 import _GROUPED_MIN_ROUTES, _compute_type, _grouped_decode, _grouped_prefill


@triton.jit
def _prefill_crelu2_down_col_kernel(
    a_ptr,             # [routes, I] bf16
    packed_ptr,        # [S, I, H // 2] uint8 (tile-16 split)
    scale_ptr,         # [S, I // 32, H] uint8 (e8m0 codes)
    c_ptr,             # [routes, H] bf16
    topk_weights_ptr,  # [routes] fp32
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    num_experts,
    EM,
    num_valid_tokens,
    stride_am, stride_ak,
    stride_pe, stride_pi, stride_phb,
    stride_se, stride_sb, stride_sh,
    stride_cm, stride_ch,
    BLOCK_SIZE_M: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = H // 64  # 2 tiles of 32 outputs = 32 contiguous bytes along H//2
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_tok = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    token_ids = tl.load(sorted_token_ids_ptr + offs_tok)
    token_mask = token_ids < num_valid_tokens

    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_expert < 0 or off_expert >= num_experts:
        return

    offs_32b = tl.arange(0, 32)
    tile_id = offs_32b // 16
    lane_16 = offs_32b - tile_id * 16
    h_base = pid_n * 64
    h_lo = h_base + tile_id * 32 + lane_16
    h_hi = h_base + tile_id * 32 + 16 + lane_16
    byte_cols = pid_n * 32 + offs_32b

    packed_e = packed_ptr + off_expert * stride_pe
    scale_e = scale_ptr + off_expert * stride_se
    offs_32k = tl.arange(0, 32)

    acc_lo = tl.zeros((BLOCK_SIZE_M, 32), dtype=tl.float32)
    acc_hi = tl.zeros((BLOCK_SIZE_M, 32), dtype=tl.float32)
    nb = I // 32
    for b in range(0, nb):
        a_ptrs = a_ptr + token_ids[:, None] * stride_am + (b * 32 + offs_32k[None, :]) * stride_ak
        a_tile = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0).to(tl.bfloat16)
        p_ptrs = packed_e + (b * 32 + offs_32k[:, None]) * stride_pi + byte_cols[None, :] * stride_phb
        bytes_ = tl.load(p_ptrs).to(tl.int32)
        sc_base = scale_e + b * stride_sb
        sc_lo = tl.minimum(tl.maximum(tl.load(sc_base + h_lo * stride_sh).to(tl.int32), 2), 254)
        sc_hi = tl.minimum(tl.maximum(tl.load(sc_base + h_hi * stride_sh).to(tl.int32), 2), 254)
        sh_lo = (sc_lo - 127) << 7
        sh_hi = (sc_hi - 127) << 7
        w_lo = _fp4_bf16_bits(bytes_ & 0xF, sh_lo[None, :]).to(tl.int16).to(tl.bfloat16, bitcast=True)
        w_hi = _fp4_bf16_bits((bytes_ >> 4) & 0xF, sh_hi[None, :]).to(tl.int16).to(tl.bfloat16, bitcast=True)
        acc_lo = tl.dot(a_tile, w_lo, acc=acc_lo)
        acc_hi = tl.dot(a_tile, w_hi, acc=acc_hi)

    tw = tl.load(topk_weights_ptr + token_ids, mask=token_mask, other=0.0)
    acc_lo = (acc_lo * tw[:, None]).to(tl.bfloat16)
    acc_hi = (acc_hi * tw[:, None]).to(tl.bfloat16)
    tl.store(c_ptr + token_ids[:, None] * stride_cm + h_lo[None, :] * stride_ch, acc_lo, mask=token_mask[:, None])
    tl.store(c_ptr + token_ids[:, None] * stride_cm + h_hi[None, :] * stride_ch, acc_hi, mask=token_mask[:, None])


def _grouped_prefill_down_col(
    a: torch.Tensor,               # [T * top_k, I] bf16
    down_col: torch.Tensor,        # [S, I, H // 2] uint8
    down_scale_col: torch.Tensor,  # [S, I // 32, H] e8m0
    slots: torch.Tensor,           # [T, top_k] int32 (non-negative)
    topk_weights: torch.Tensor,    # [T, top_k] fp32
    *,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    ntpp: torch.Tensor | None = None,
    bm: int = 16,
    tw: torch.Tensor | None = None,
) -> torch.Tensor:
    T, top_k = slots.shape
    S = int(down_col.shape[0])
    I = int(down_col.shape[1])
    H = int(down_col.shape[2]) * 2
    routes = T * top_k
    if sorted_ids is None or expert_ids is None or ntpp is None:
        sorted_ids, expert_ids, ntpp = moe_align_block_size(slots, bm, S)
    if tw is None:
        tw = topk_weights.float().reshape(-1).contiguous()
    out = torch.empty((T, top_k, H), dtype=torch.bfloat16, device=a.device)
    c_flat = out.view(routes, H)
    scale_u8 = down_scale_col.view(torch.uint8)
    em = int(sorted_ids.shape[0])
    grid = (triton.cdiv(em, bm) * (H // 64),)
    _prefill_crelu2_down_col_kernel[grid](
        a.contiguous(), down_col, scale_u8, c_flat, tw,
        sorted_ids, expert_ids, ntpp,
        H, I, S, em, routes,
        a.stride(0), a.stride(1),
        down_col.stride(0), down_col.stride(1), down_col.stride(2),
        scale_u8.stride(0), scale_u8.stride(1), scale_u8.stride(2),
        c_flat.stride(0), c_flat.stride(1),
        BLOCK_SIZE_M=bm,
        GROUP_SIZE_M=8,
        num_warps=4,
        num_stages=2,
    )
    return out


@triton.jit
def _decode_crelu2_down_col_kernel(
    a_ptr,             # [M * TOP_K, I] activated route inputs
    packed_ptr,        # [S, I, H // 2] uint8 (tile-16 split: low=h0..h0+15, high=h0+16..h0+31)
    scale_ptr,         # [S, I // 32, H] uint8 (e8m0 codes)
    c_ptr,             # [M, TOP_K, H] output
    topk_weights_ptr,  # [M, TOP_K] fp32
    topk_ids_ptr,      # [M, TOP_K] int32 -> cache slot (-1 = inactive)
    total_routes,
    H,
    I,
    stride_am, stride_ak,
    stride_pe, stride_pi, stride_phb,
    stride_se, stride_sb, stride_sh,
    stride_cm, stride_ck, stride_ch,
    stride_tw_m, stride_tw_k,
    stride_tid_m, stride_tid_k,
    TOP_K: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,  # number of 32-output tiles per CTA (4 -> 128 outputs = 64 coalesced bytes)
    compute_type: tl.constexpr,
    SPARSE_SKIP: tl.constexpr = False,
):
    route_id = tl.program_id(0)
    cta_h = tl.program_id(1)
    token_id = route_id // TOP_K
    route_k = route_id - token_id * TOP_K

    B_BYTES: tl.constexpr = TILES_PER_CTA * 16  # 64 contiguous bytes per channel i
    offs_b = tl.arange(0, B_BYTES)
    tile_id = offs_b // 16
    lane_16 = offs_b - tile_id * 16
    h_base = cta_h * (TILES_PER_CTA * 32)
    h_lo = h_base + tile_id * 32 + lane_16
    h_hi = h_base + tile_id * 32 + 16 + lane_16

    slot = tl.load(topk_ids_ptr + token_id * stride_tid_m + route_k * stride_tid_k).to(tl.int64)
    c_base = c_ptr + token_id * stride_cm + route_k * stride_ck
    if slot < 0:
        z = tl.zeros((B_BYTES,), dtype=compute_type)
        tl.store(c_base + h_lo * stride_ch, z, mask=route_id < total_routes)
        tl.store(c_base + h_hi * stride_ch, z, mask=route_id < total_routes)
        return

    a_base = a_ptr + route_id * stride_am
    packed_slot = packed_ptr + slot * stride_pe
    scale_slot = scale_ptr + slot * stride_se
    byte_cols = cta_h * B_BYTES + offs_b
    p_col_base = packed_slot + byte_cols * stride_phb

    acc_lo = tl.zeros((B_BYTES,), dtype=tl.float32)
    acc_hi = tl.zeros((B_BYTES,), dtype=tl.float32)
    nb = I // 32
    if SPARSE_SKIP:
        for b in range(0, nb):
            blk_lo = tl.zeros((B_BYTES,), dtype=tl.float32)
            blk_hi = tl.zeros((B_BYTES,), dtype=tl.float32)
            any_nz = 0
            for k_in in range(32):
                a_i = tl.load(a_base + (b * 32 + k_in) * stride_ak).to(tl.float32)
                if a_i != 0.0:
                    any_nz = 1
                    bytes_ = tl.load(p_col_base + (b * 32 + k_in) * stride_pi, eviction_policy="evict_first").to(tl.int32)
                    blk_lo += _e2m1_to_f32_reg(bytes_ & 0xF) * a_i
                    blk_hi += _e2m1_to_f32_reg((bytes_ >> 4) & 0xF) * a_i
            if any_nz != 0:
                sc_base = scale_slot + b * stride_sb
                sc_lo = _e8m0_to_f32_reg(tl.load(sc_base + h_lo * stride_sh, eviction_policy="evict_first").to(tl.int32))
                sc_hi = _e8m0_to_f32_reg(tl.load(sc_base + h_hi * stride_sh, eviction_policy="evict_first").to(tl.int32))
                acc_lo += blk_lo * sc_lo
                acc_hi += blk_hi * sc_hi
    else:
        offs_32 = tl.arange(0, 32)
        for b in range(0, nb):
            a_blk = tl.load(a_base + (b * 32 + offs_32) * stride_ak).to(tl.float32)
            bytes_ = tl.load(p_col_base[None, :] + (b * 32 + offs_32[:, None]) * stride_pi).to(tl.int32)
            blk_lo = tl.sum(_e2m1_to_f32_reg(bytes_ & 0xF) * a_blk[:, None], axis=0)
            blk_hi = tl.sum(_e2m1_to_f32_reg((bytes_ >> 4) & 0xF) * a_blk[:, None], axis=0)
            sc_base = scale_slot + b * stride_sb
            sc_lo = _e8m0_to_f32_reg(tl.load(sc_base + h_lo * stride_sh).to(tl.int32))
            sc_hi = _e8m0_to_f32_reg(tl.load(sc_base + h_hi * stride_sh).to(tl.int32))
            acc_lo += blk_lo * sc_lo
            acc_hi += blk_hi * sc_hi

    weight = tl.load(topk_weights_ptr + token_id * stride_tw_m + route_k * stride_tw_k)
    acc_lo = acc_lo * weight
    acc_hi = acc_hi * weight
    tl.store(c_base + h_lo * stride_ch, acc_lo.to(compute_type), mask=route_id < total_routes)
    tl.store(c_base + h_hi * stride_ch, acc_hi.to(compute_type), mask=route_id < total_routes)


@triton.jit
def _decode_crelu2_down_col_splitk_kernel(
    a_ptr,             # [M * TOP_K, I] activated route inputs
    packed_ptr,        # [S, I, H // 2] uint8 (tile-16 split)
    scale_ptr,         # [S, I // 32, H] uint8 (e8m0 codes)
    partial_ptr,       # [M * TOP_K, SPLIT_K, H] fp32 partial sums
    topk_weights_ptr,  # [M, TOP_K] fp32
    topk_ids_ptr,      # [M, TOP_K] int32 -> cache slot (-1 = inactive)
    total_routes,
    H,
    I,
    stride_am, stride_ak,
    stride_pe, stride_pi, stride_phb,
    stride_se, stride_sb, stride_sh,
    stride_pm, stride_pk, stride_ph,
    stride_tw_m, stride_tw_k,
    stride_tid_m, stride_tid_k,
    TOP_K: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SPARSE_SKIP: tl.constexpr = False,
):
    route_id = tl.program_id(0)
    cta_h = tl.program_id(1)
    sk = tl.program_id(2)
    token_id = route_id // TOP_K
    route_k = route_id - token_id * TOP_K

    B_BYTES: tl.constexpr = TILES_PER_CTA * 16
    offs_b = tl.arange(0, B_BYTES)
    tile_id = offs_b // 16
    lane_16 = offs_b - tile_id * 16
    h_base = cta_h * (TILES_PER_CTA * 32)
    h_lo = h_base + tile_id * 32 + lane_16
    h_hi = h_base + tile_id * 32 + 16 + lane_16

    slot = tl.load(topk_ids_ptr + token_id * stride_tid_m + route_k * stride_tid_k).to(tl.int64)
    p_out = partial_ptr + route_id * stride_pm + sk * stride_pk
    if slot < 0:
        z = tl.zeros((B_BYTES,), dtype=tl.float32)
        tl.store(p_out + h_lo * stride_ph, z, mask=route_id < total_routes)
        tl.store(p_out + h_hi * stride_ph, z, mask=route_id < total_routes)
        return

    nb = I // 32
    b_per_sk = tl.cdiv(nb, SPLIT_K)
    b_start = tl.minimum(nb, sk * b_per_sk)
    b_end = tl.minimum(nb, b_start + b_per_sk)

    a_base = a_ptr + route_id * stride_am
    packed_slot = packed_ptr + slot * stride_pe
    scale_slot = scale_ptr + slot * stride_se
    byte_cols = cta_h * B_BYTES + offs_b
    p_col_base = packed_slot + byte_cols * stride_phb

    acc_lo = tl.zeros((B_BYTES,), dtype=tl.float32)
    acc_hi = tl.zeros((B_BYTES,), dtype=tl.float32)
    if SPARSE_SKIP:
        for b in range(b_start, b_end):
            blk_lo = tl.zeros((B_BYTES,), dtype=tl.float32)
            blk_hi = tl.zeros((B_BYTES,), dtype=tl.float32)
            any_nz = 0
            for k_in in range(32):
                a_i = tl.load(a_base + (b * 32 + k_in) * stride_ak).to(tl.float32)
                if a_i != 0.0:
                    any_nz = 1
                    bytes_ = tl.load(p_col_base + (b * 32 + k_in) * stride_pi, eviction_policy="evict_first").to(tl.int32)
                    blk_lo += _e2m1_to_f32_reg(bytes_ & 0xF) * a_i
                    blk_hi += _e2m1_to_f32_reg((bytes_ >> 4) & 0xF) * a_i
            if any_nz != 0:
                sc_base = scale_slot + b * stride_sb
                sc_lo = _e8m0_to_f32_reg(tl.load(sc_base + h_lo * stride_sh, eviction_policy="evict_first").to(tl.int32))
                sc_hi = _e8m0_to_f32_reg(tl.load(sc_base + h_hi * stride_sh, eviction_policy="evict_first").to(tl.int32))
                acc_lo += blk_lo * sc_lo
                acc_hi += blk_hi * sc_hi
    else:
        offs_32 = tl.arange(0, 32)
        for b in range(b_start, b_end):
            a_blk = tl.load(a_base + (b * 32 + offs_32) * stride_ak).to(tl.float32)
            bytes_ = tl.load(p_col_base[None, :] + (b * 32 + offs_32[:, None]) * stride_pi).to(tl.int32)
            blk_lo = tl.sum(_e2m1_to_f32_reg(bytes_ & 0xF) * a_blk[:, None], axis=0)
            blk_hi = tl.sum(_e2m1_to_f32_reg((bytes_ >> 4) & 0xF) * a_blk[:, None], axis=0)
            sc_base = scale_slot + b * stride_sb
            sc_lo = _e8m0_to_f32_reg(tl.load(sc_base + h_lo * stride_sh).to(tl.int32))
            sc_hi = _e8m0_to_f32_reg(tl.load(sc_base + h_hi * stride_sh).to(tl.int32))
            acc_lo += blk_lo * sc_lo
            acc_hi += blk_hi * sc_hi

    weight = tl.load(topk_weights_ptr + token_id * stride_tw_m + route_k * stride_tw_k)
    tl.store(p_out + h_lo * stride_ph, acc_lo * weight, mask=route_id < total_routes)
    tl.store(p_out + h_hi * stride_ph, acc_hi * weight, mask=route_id < total_routes)


@triton.jit
def _reduce_down_col_splitk_kernel(
    partial_ptr,  # [total_routes, SPLIT_K, H] fp32
    out_ptr,      # [total_routes, H] compute_type
    H,
    stride_pm, stride_pk, stride_ph,
    stride_om, stride_oh,
    SPLIT_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    compute_type: tl.constexpr,
):
    route_id = tl.program_id(0)
    cta_h = tl.program_id(1)
    h_offs = cta_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base = partial_ptr + route_id * stride_pm + h_offs * stride_ph
    for sk in tl.static_range(0, SPLIT_K):
        acc += tl.load(base + sk * stride_pk, mask=mask, other=0.0)
    tl.store(out_ptr + route_id * stride_om + h_offs * stride_oh, acc.to(compute_type), mask=mask)


@triton.jit
def _decode_crelu2_gate_up_shared_kernel(
    a_ptr,             # [M, K] compute_type (1 <= M <= 4)
    packed_ptr,        # [S, N, K // 2] uint8
    scale_ptr,         # [S, N, K // 32] uint8
    out_ptr,           # [M * TOP_K, N] compute_type (post-crelu2)
    nz_mask_ptr,       # [M * TOP_K, N // 32] int32 bitmask (bit j = lane j != 0)
    topk_ids_ptr,      # [M * TOP_K] int32 contiguous -> cache slot (-1 = inactive)
    total_routes,
    N,
    K,
    limit,
    stride_am, stride_ak,
    stride_pe, stride_pn, stride_pkb,
    stride_se, stride_sn, stride_sblk,
    stride_or, stride_on,
    stride_nm_r, stride_nm_b,
    BLOCK_SIZE_N: tl.constexpr,   # 32 -> matches 32-bit nz_mask word
    BLOCK_SIZE_KB: tl.constexpr,  # 128 / 64 / 32 / 16 bytes
    TOP_K: tl.constexpr,
    MAX_R: tl.constexpr,          # next pow2 of total_routes
    M_TOKENS: tl.constexpr,       # 1..4
    compute_type: tl.constexpr,
):
    route_id = tl.program_id(0)
    n_block_id = tl.program_id(1)
    offs_n = n_block_id * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_n < N

    slot = tl.load(topk_ids_ptr + route_id).to(tl.int32)
    if slot < 0:
        tl.store(
            out_ptr + route_id * stride_or + offs_n * stride_on,
            tl.zeros((BLOCK_SIZE_N,), dtype=compute_type),
            mask=(route_id < total_routes) & n_mask,
        )
        tl.store(nz_mask_ptr + route_id * stride_nm_r + n_block_id * stride_nm_b, tl.full((), 0, tl.int32))
        return

    # Deduplicate colliding tokens (1 <= M_TOKENS <= 4) so each unique slot loads W_gate_up[slot] ONCE.
    # Duplicate slots within the same token (synthetic edge case) run independently without merging.
    my_tok = route_id // TOP_K
    r_offs = tl.arange(0, MAX_R)
    r_valid = r_offs < total_routes
    all_slots = tl.load(topk_ids_ptr + r_offs, mask=r_valid, other=-2)
    same = r_valid & (all_slots == slot)
    tok_of_r = r_offs // TOP_K
    dup_in_my_tok = tl.sum((same & (tok_of_r == my_tok) & (r_offs < route_id)).to(tl.int32), axis=0) > 0
    if not dup_in_my_tok:
        has_earlier_tok = tl.sum((same & (tok_of_r < my_tok)).to(tl.int32), axis=0) > 0
        if has_earlier_tok:
            return

    INF_R: tl.constexpr = 0x7FFFFFFF
    if dup_in_my_tok:
        h0 = my_tok == 0
        r0 = route_id
        h1 = my_tok == 1
        r1 = route_id
        h2 = my_tok == 2
        r2 = route_id
        h3 = my_tok == 3
        r3 = route_id
    else:
        m0 = same & (tok_of_r == 0)
        h0 = tl.sum(m0.to(tl.int32), axis=0) > 0
        r0 = tl.min(tl.where(m0, r_offs, INF_R), axis=0)

        h1 = tl.full((), False, tl.int1)
        r1 = tl.full((), 0, tl.int32)
        if M_TOKENS > 1:
            m1 = same & (tok_of_r == 1)
            h1 = tl.sum(m1.to(tl.int32), axis=0) > 0
            r1 = tl.min(tl.where(m1, r_offs, INF_R), axis=0)

        h2 = tl.full((), False, tl.int1)
        r2 = tl.full((), 0, tl.int32)
        if M_TOKENS > 2:
            m2 = same & (tok_of_r == 2)
            h2 = tl.sum(m2.to(tl.int32), axis=0) > 0
            r2 = tl.min(tl.where(m2, r_offs, INF_R), axis=0)

        h3 = tl.full((), False, tl.int1)
        r3 = tl.full((), 0, tl.int32)
        if M_TOKENS > 3:
            m3 = same & (tok_of_r == 3)
            h3 = tl.sum(m3.to(tl.int32), axis=0) > 0
            r3 = tl.min(tl.where(m3, r_offs, INF_R), axis=0)

    NB: tl.constexpr = BLOCK_SIZE_KB // 16
    offs_kb = tl.arange(0, BLOCK_SIZE_KB)
    offs_nb = tl.arange(0, NB)
    K_BYTES = K // 2

    acc0 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)

    slot64 = slot.to(tl.int64)
    packed_slot = packed_ptr + slot64 * stride_pe
    scale_slot = scale_ptr + slot64 * stride_se

    for kb_start in range(0, K_BYTES // BLOCK_SIZE_KB):
        byte_idx = kb_start * BLOCK_SIZE_KB + offs_kb
        p_ptrs = packed_slot + offs_n[:, None] * stride_pn + byte_idx[None, :] * stride_pkb
        bytes_ = tl.load(p_ptrs, mask=n_mask[:, None], other=0, eviction_policy="evict_first").to(tl.int32)
        b_lo = _e2m1_to_f32_reg(bytes_ & 0xF)
        b_hi = _e2m1_to_f32_reg((bytes_ >> 4) & 0xF)

        sblk = kb_start * NB + offs_nb
        codes = tl.load(
            scale_slot + offs_n[:, None] * stride_sn + sblk[None, :] * stride_sblk,
            mask=n_mask[:, None], other=0, eviction_policy="evict_first",
        ).to(tl.int32)
        sc = _e8m0_to_f32_reg(codes)

        if h0:
            a_lo = tl.load(a_ptr + (2 * byte_idx) * stride_ak).to(tl.float32)
            a_hi = tl.load(a_ptr + (2 * byte_idx + 1) * stride_ak).to(tl.float32)
            prod = b_lo * a_lo[None, :] + b_hi * a_hi[None, :]
            acc0 += tl.sum(tl.sum(tl.reshape(prod, (BLOCK_SIZE_N, NB, 16)), axis=2) * sc, axis=1)
        if M_TOKENS > 1:
            if h1:
                a_lo = tl.load(a_ptr + stride_am + (2 * byte_idx) * stride_ak).to(tl.float32)
                a_hi = tl.load(a_ptr + stride_am + (2 * byte_idx + 1) * stride_ak).to(tl.float32)
                prod = b_lo * a_lo[None, :] + b_hi * a_hi[None, :]
                acc1 += tl.sum(tl.sum(tl.reshape(prod, (BLOCK_SIZE_N, NB, 16)), axis=2) * sc, axis=1)
        if M_TOKENS > 2:
            if h2:
                a_lo = tl.load(a_ptr + 2 * stride_am + (2 * byte_idx) * stride_ak).to(tl.float32)
                a_hi = tl.load(a_ptr + 2 * stride_am + (2 * byte_idx + 1) * stride_ak).to(tl.float32)
                prod = b_lo * a_lo[None, :] + b_hi * a_hi[None, :]
                acc2 += tl.sum(tl.sum(tl.reshape(prod, (BLOCK_SIZE_N, NB, 16)), axis=2) * sc, axis=1)
        if M_TOKENS > 3:
            if h3:
                a_lo = tl.load(a_ptr + 3 * stride_am + (2 * byte_idx) * stride_ak).to(tl.float32)
                a_hi = tl.load(a_ptr + 3 * stride_am + (2 * byte_idx + 1) * stride_ak).to(tl.float32)
                prod = b_lo * a_lo[None, :] + b_hi * a_hi[None, :]
                acc3 += tl.sum(tl.sum(tl.reshape(prod, (BLOCK_SIZE_N, NB, 16)), axis=2) * sc, axis=1)

    bit_shift = tl.full((BLOCK_SIZE_N,), 1, tl.int32) << tl.arange(0, BLOCK_SIZE_N)
    if h0:
        # Match gate_up_out.clamp_(0.0, limit).square_() rounding in compute_type
        v = tl.minimum(tl.maximum(acc0.to(compute_type).to(tl.float32), 0.0), limit).to(compute_type).to(tl.float32)
        act = (v * v).to(compute_type)
        tl.store(out_ptr + r0 * stride_or + offs_n * stride_on, act, mask=n_mask)
        mw = tl.sum(tl.where((act.to(tl.float32) != 0.0) & n_mask, bit_shift, 0), axis=0)
        tl.store(nz_mask_ptr + r0 * stride_nm_r + n_block_id * stride_nm_b, mw)
    if M_TOKENS > 1:
        if h1:
            v = tl.minimum(tl.maximum(acc1.to(compute_type).to(tl.float32), 0.0), limit).to(compute_type).to(tl.float32)
            act = (v * v).to(compute_type)
            tl.store(out_ptr + r1 * stride_or + offs_n * stride_on, act, mask=n_mask)
            mw = tl.sum(tl.where((act.to(tl.float32) != 0.0) & n_mask, bit_shift, 0), axis=0)
            tl.store(nz_mask_ptr + r1 * stride_nm_r + n_block_id * stride_nm_b, mw)
    if M_TOKENS > 2:
        if h2:
            v = tl.minimum(tl.maximum(acc2.to(compute_type).to(tl.float32), 0.0), limit).to(compute_type).to(tl.float32)
            act = (v * v).to(compute_type)
            tl.store(out_ptr + r2 * stride_or + offs_n * stride_on, act, mask=n_mask)
            mw = tl.sum(tl.where((act.to(tl.float32) != 0.0) & n_mask, bit_shift, 0), axis=0)
            tl.store(nz_mask_ptr + r2 * stride_nm_r + n_block_id * stride_nm_b, mw)
    if M_TOKENS > 3:
        if h3:
            v = tl.minimum(tl.maximum(acc3.to(compute_type).to(tl.float32), 0.0), limit).to(compute_type).to(tl.float32)
            act = (v * v).to(compute_type)
            tl.store(out_ptr + r3 * stride_or + offs_n * stride_on, act, mask=n_mask)
            mw = tl.sum(tl.where((act.to(tl.float32) != 0.0) & n_mask, bit_shift, 0), axis=0)
            tl.store(nz_mask_ptr + r3 * stride_nm_r + n_block_id * stride_nm_b, mw)


@triton.jit
def _decode_crelu2_down_col_ffs_kernel(
    a_ptr,             # [M * TOP_K, I] activated route inputs
    nz_mask_ptr,       # [M * TOP_K, I // 32] int32 bitmask
    packed_ptr,        # [S, I, H // 2] uint8
    scale_ptr,         # [S, I // 32, H] uint8
    c_ptr,             # [M, TOP_K, H] output
    topk_weights_ptr,  # [M, TOP_K] fp32
    topk_ids_ptr,      # [M, TOP_K] int32 -> cache slot (-1 = inactive)
    total_routes,
    H,
    I,
    stride_am, stride_ak,
    stride_nm_r, stride_nm_b,
    stride_pe, stride_pi, stride_phb,
    stride_se, stride_sb, stride_sh,
    stride_cm, stride_ck, stride_ch,
    stride_tw_m, stride_tw_k,
    stride_tid_m, stride_tid_k,
    TOP_K: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    compute_type: tl.constexpr,
):
    route_id = tl.program_id(0)
    cta_h = tl.program_id(1)
    token_id = route_id // TOP_K
    route_k = route_id - token_id * TOP_K

    B_BYTES: tl.constexpr = TILES_PER_CTA * 16
    offs_b = tl.arange(0, B_BYTES)
    tile_id = offs_b // 16
    lane_16 = offs_b - tile_id * 16
    h_base = cta_h * (TILES_PER_CTA * 32)
    h_lo = h_base + tile_id * 32 + lane_16
    h_hi = h_base + tile_id * 32 + 16 + lane_16

    slot = tl.load(topk_ids_ptr + token_id * stride_tid_m + route_k * stride_tid_k).to(tl.int64)
    c_base = c_ptr + token_id * stride_cm + route_k * stride_ck
    if slot < 0:
        z = tl.zeros((B_BYTES,), dtype=compute_type)
        tl.store(c_base + h_lo * stride_ch, z, mask=route_id < total_routes)
        tl.store(c_base + h_hi * stride_ch, z, mask=route_id < total_routes)
        return

    a_base = a_ptr + route_id * stride_am
    nm_base = nz_mask_ptr + route_id * stride_nm_r
    packed_slot = packed_ptr + slot * stride_pe
    scale_slot = scale_ptr + slot * stride_se
    byte_cols = cta_h * B_BYTES + offs_b
    p_col_base = packed_slot + byte_cols * stride_phb

    acc_lo = tl.zeros((B_BYTES,), dtype=tl.float32)
    acc_hi = tl.zeros((B_BYTES,), dtype=tl.float32)
    nb = I // 32
    for b in range(0, nb):
        m = tl.load(nm_base + b * stride_nm_b)
        if m != 0:
            blk_lo = tl.zeros((B_BYTES,), dtype=tl.float32)
            blk_hi = tl.zeros((B_BYTES,), dtype=tl.float32)
            while m != 0:
                k_in = tl_libdevice.ffs(m) - 1
                m = m & (m - 1)
                idx_i = b * 32 + k_in
                a_i = tl.load(a_base + idx_i * stride_ak).to(tl.float32)
                bytes_ = tl.load(p_col_base + idx_i * stride_pi, eviction_policy="evict_first").to(tl.int32)
                blk_lo += _e2m1_to_f32_reg(bytes_ & 0xF) * a_i
                blk_hi += _e2m1_to_f32_reg((bytes_ >> 4) & 0xF) * a_i
            sc_base = scale_slot + b * stride_sb
            sc_lo = _e8m0_to_f32_reg(tl.load(sc_base + h_lo * stride_sh, eviction_policy="evict_first").to(tl.int32))
            sc_hi = _e8m0_to_f32_reg(tl.load(sc_base + h_hi * stride_sh, eviction_policy="evict_first").to(tl.int32))
            acc_lo += blk_lo * sc_lo
            acc_hi += blk_hi * sc_hi

    weight = tl.load(topk_weights_ptr + token_id * stride_tw_m + route_k * stride_tw_k)
    tl.store(c_base + h_lo * stride_ch, (acc_lo * weight).to(compute_type), mask=route_id < total_routes)
    tl.store(c_base + h_hi * stride_ch, (acc_hi * weight).to(compute_type), mask=route_id < total_routes)


@triton.jit
def _decode_crelu2_down_col_splitk_ffs_kernel(
    a_ptr,             # [M * TOP_K, I] activated route inputs
    nz_mask_ptr,       # [M * TOP_K, I // 32] int32 bitmask
    packed_ptr,        # [S, I, H // 2] uint8
    scale_ptr,         # [S, I // 32, H] uint8
    partial_ptr,       # [M * TOP_K, SPLIT_K, H] fp32 partial sums
    topk_weights_ptr,  # [M, TOP_K] fp32
    topk_ids_ptr,      # [M, TOP_K] int32 -> cache slot (-1 = inactive)
    total_routes,
    H,
    I,
    stride_am, stride_ak,
    stride_nm_r, stride_nm_b,
    stride_pe, stride_pi, stride_phb,
    stride_se, stride_sb, stride_sh,
    stride_pm, stride_pk, stride_ph,
    stride_tw_m, stride_tw_k,
    stride_tid_m, stride_tid_k,
    TOP_K: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    route_id = tl.program_id(0)
    cta_h = tl.program_id(1)
    sk = tl.program_id(2)
    token_id = route_id // TOP_K
    route_k = route_id - token_id * TOP_K

    B_BYTES: tl.constexpr = TILES_PER_CTA * 16
    offs_b = tl.arange(0, B_BYTES)
    tile_id = offs_b // 16
    lane_16 = offs_b - tile_id * 16
    h_base = cta_h * (TILES_PER_CTA * 32)
    h_lo = h_base + tile_id * 32 + lane_16
    h_hi = h_base + tile_id * 32 + 16 + lane_16

    slot = tl.load(topk_ids_ptr + token_id * stride_tid_m + route_k * stride_tid_k).to(tl.int64)
    p_out = partial_ptr + route_id * stride_pm + sk * stride_pk
    if slot < 0:
        z = tl.zeros((B_BYTES,), dtype=tl.float32)
        tl.store(p_out + h_lo * stride_ph, z, mask=route_id < total_routes)
        tl.store(p_out + h_hi * stride_ph, z, mask=route_id < total_routes)
        return

    nb = I // 32
    b_per_sk = tl.cdiv(nb, SPLIT_K)
    b_start = tl.minimum(nb, sk * b_per_sk)
    b_end = tl.minimum(nb, b_start + b_per_sk)

    a_base = a_ptr + route_id * stride_am
    nm_base = nz_mask_ptr + route_id * stride_nm_r
    packed_slot = packed_ptr + slot * stride_pe
    scale_slot = scale_ptr + slot * stride_se
    byte_cols = cta_h * B_BYTES + offs_b
    p_col_base = packed_slot + byte_cols * stride_phb

    acc_lo = tl.zeros((B_BYTES,), dtype=tl.float32)
    acc_hi = tl.zeros((B_BYTES,), dtype=tl.float32)
    for b in range(b_start, b_end):
        m = tl.load(nm_base + b * stride_nm_b)
        if m != 0:
            blk_lo = tl.zeros((B_BYTES,), dtype=tl.float32)
            blk_hi = tl.zeros((B_BYTES,), dtype=tl.float32)
            while m != 0:
                k_in = tl_libdevice.ffs(m) - 1
                m = m & (m - 1)
                idx_i = b * 32 + k_in
                a_i = tl.load(a_base + idx_i * stride_ak).to(tl.float32)
                bytes_ = tl.load(p_col_base + idx_i * stride_pi, eviction_policy="evict_first").to(tl.int32)
                blk_lo += _e2m1_to_f32_reg(bytes_ & 0xF) * a_i
                blk_hi += _e2m1_to_f32_reg((bytes_ >> 4) & 0xF) * a_i
            sc_base = scale_slot + b * stride_sb
            sc_lo = _e8m0_to_f32_reg(tl.load(sc_base + h_lo * stride_sh, eviction_policy="evict_first").to(tl.int32))
            sc_hi = _e8m0_to_f32_reg(tl.load(sc_base + h_hi * stride_sh, eviction_policy="evict_first").to(tl.int32))
            acc_lo += blk_lo * sc_lo
            acc_hi += blk_hi * sc_hi

    weight = tl.load(topk_weights_ptr + token_id * stride_tw_m + route_k * stride_tw_k)
    tl.store(p_out + h_lo * stride_ph, acc_lo * weight, mask=route_id < total_routes)
    tl.store(p_out + h_hi * stride_ph, acc_hi * weight, mask=route_id < total_routes)


@triton.jit
def _reduce_down_col_splitk_sum_kernel(
    partial_ptr,  # [T * TOP_K, SPLIT_K, H] fp32
    out_ptr,      # [T, H] compute_type
    H,
    stride_pm, stride_pk, stride_ph,
    stride_om, stride_oh,
    TOP_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    compute_type: tl.constexpr,
):
    """Fused split-K + TOP_K route-sum epilogue for single-pass routed_experts_crelu2."""
    tok = tl.program_id(0)
    cta_h = tl.program_id(1)
    h_offs = cta_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H
    tok_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(0, TOP_K):
        route_id = tok * TOP_K + k
        base = partial_ptr + route_id * stride_pm + h_offs * stride_ph
        r_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for sk in tl.static_range(0, SPLIT_K):
            r_acc += tl.load(base + sk * stride_pk, mask=mask, other=0.0)
        # Preserve exact per-route compute_type rounding before sum(dim=1)
        tok_sum += r_acc.to(compute_type).to(tl.float32)
    tl.store(out_ptr + tok * stride_om + h_offs * stride_oh, tok_sum.to(compute_type), mask=mask)


def _crelu2_fused_decode_down_col(
    x: torch.Tensor,              # [T, H] compute dtype (1 <= T <= 4)
    topk_ids: torch.Tensor,       # [T, top_k] int32 -> cache slot (-1 = inactive)
    topk_weights: torch.Tensor,   # [T, top_k] fp32
    gate_up: torch.Tensor,        # [S, I, H // 2] uint8
    gate_up_scale: torch.Tensor,  # [S, I, H // 32] e8m0
    down_col: torch.Tensor,       # [S, I, H // 2] uint8
    down_scale_col: torch.Tensor, # [S, I // 32, H] e8m0
    limit: float,
) -> torch.Tensor:
    """3-kernel fused crelu2 decode (shared colliding gate_up+crelu2+nz_mask -> ffs down_col -> fused sum)."""
    T, top_k = topk_ids.shape
    I = int(gate_up.shape[1])
    H = int(x.shape[1])
    total_routes = T * top_k
    k_bytes = H // 2
    bkb = 128 if (k_bytes % 128 == 0) else (64 if (k_bytes % 64 == 0) else (32 if (k_bytes % 32 == 0) else 16))
    ids_flat = topk_ids.reshape(-1).contiguous()
    act_flat = torch.empty((total_routes, I), dtype=x.dtype, device=x.device)
    nz_mask = torch.empty((total_routes, I // 32), dtype=torch.int32, device=x.device)
    gu_s_u8 = gate_up_scale.view(torch.uint8)
    ctype = _compute_type(x.dtype)
    _decode_crelu2_gate_up_shared_kernel[(total_routes, I // 32)](
        x, gate_up, gu_s_u8, act_flat, nz_mask, ids_flat,
        total_routes, I, H, float(limit),
        x.stride(0), x.stride(1),
        gate_up.stride(0), gate_up.stride(1), gate_up.stride(2),
        gu_s_u8.stride(0), gu_s_u8.stride(1), gu_s_u8.stride(2),
        act_flat.stride(0), act_flat.stride(1),
        nz_mask.stride(0), nz_mask.stride(1),
        BLOCK_SIZE_N=32,
        BLOCK_SIZE_KB=bkb,
        TOP_K=top_k,
        MAX_R=max(2, triton.next_power_of_2(total_routes)),
        M_TOKENS=T,
        compute_type=ctype,
        num_warps=4,
    )
    dn_s_u8 = down_scale_col.view(torch.uint8)
    tiles_per_cta = 4 if (H % 128 == 0) else (2 if (H % 64 == 0) else 1)
    nb = I // 32
    split_k = 8 if (total_routes <= 128 and nb >= 16) else (4 if (total_routes <= 128 and nb >= 8) else 1)
    if split_k > 1:
        partial = torch.empty((total_routes, split_k, H), dtype=torch.float32, device=x.device)
        _decode_crelu2_down_col_splitk_ffs_kernel[(total_routes, H // (tiles_per_cta * 32), split_k)](
            act_flat, nz_mask, down_col, dn_s_u8, partial, topk_weights, topk_ids,
            total_routes, H, I,
            act_flat.stride(0), act_flat.stride(1),
            nz_mask.stride(0), nz_mask.stride(1),
            down_col.stride(0), down_col.stride(1), down_col.stride(2),
            dn_s_u8.stride(0), dn_s_u8.stride(1), dn_s_u8.stride(2),
            partial.stride(0), partial.stride(1), partial.stride(2),
            topk_weights.stride(0), topk_weights.stride(1),
            topk_ids.stride(0), topk_ids.stride(1),
            TOP_K=top_k,
            TILES_PER_CTA=tiles_per_cta,
            SPLIT_K=split_k,
            num_warps=2 if tiles_per_cta == 4 else 4,
        )
        out = torch.empty((T, H), dtype=x.dtype, device=x.device)
        _reduce_down_col_splitk_sum_kernel[(T, triton.cdiv(H, 128))](
            partial, out, H,
            partial.stride(0), partial.stride(1), partial.stride(2),
            out.stride(0), out.stride(1),
            TOP_K=top_k,
            SPLIT_K=split_k,
            BLOCK_H=128,
            compute_type=ctype,
            num_warps=4,
        )
        return out
    routes_out = torch.empty((T, top_k, H), dtype=x.dtype, device=x.device)
    _decode_crelu2_down_col_ffs_kernel[(total_routes, H // (tiles_per_cta * 32))](
        act_flat, nz_mask, down_col, dn_s_u8, routes_out, topk_weights, topk_ids,
        total_routes, H, I,
        act_flat.stride(0), act_flat.stride(1),
        nz_mask.stride(0), nz_mask.stride(1),
        down_col.stride(0), down_col.stride(1), down_col.stride(2),
        dn_s_u8.stride(0), dn_s_u8.stride(1), dn_s_u8.stride(2),
        routes_out.stride(0), routes_out.stride(1), routes_out.stride(2),
        topk_weights.stride(0), topk_weights.stride(1),
        topk_ids.stride(0), topk_ids.stride(1),
        TOP_K=top_k,
        TILES_PER_CTA=tiles_per_cta,
        compute_type=ctype,
        num_warps=2 if tiles_per_cta == 4 else 4,
    )
    return routes_out.sum(dim=1).to(x.dtype)


def _grouped_decode_down_col(
    a: torch.Tensor,             # [T * top_k, I]
    down_col: torch.Tensor,      # [S, I, H // 2] uint8
    down_scale_col: torch.Tensor,  # [S, I // 32, H] e8m0
    slots: torch.Tensor,         # [T, top_k] int32
    topk_weights: torch.Tensor,  # [T, top_k] fp32
) -> torch.Tensor:
    T, top_k = slots.shape
    I = int(down_col.shape[1])
    H = int(down_col.shape[2]) * 2
    assert H % 32 == 0 and I % 32 == 0, (H, I)
    tiles_per_cta = 4 if (H % 128 == 0) else (2 if (H % 64 == 0) else 1)
    total_routes = T * top_k
    out = torch.empty((T, top_k, H), dtype=a.dtype, device=a.device)
    scale_u8 = down_scale_col.view(torch.uint8)
    nb = I // 32
    # Decode/verify (small total_routes, e.g. 10-40) under-occupies wide GPUs without split-K
    # (for NemoChonk H=768, I=4096: grid=(40, 6)=240 CTAs at T=4 and (10, 6)=60 CTAs at T=1).
    # Splitting K=8 raises occupancy to 1,920 / 480 CTAs (~960 KiB fp32 partials at 40 routes,
    # 1.63x-2.26x faster on RTX 4080 microbenches) while larger prefill GEMV fallbacks stay single-pass.
    sparse_skip = os.environ.get("FREETOKEN_CRELU2_GPU_SPARSE_DOWN", "0").strip().lower() in ("1", "true", "yes", "on")
    split_k = 8 if (total_routes <= 128 and nb >= 16) else (4 if (total_routes <= 128 and nb >= 8) else 1)
    if split_k > 1:
        partial = torch.empty((total_routes, split_k, H), dtype=torch.float32, device=a.device)
        grid = (total_routes, H // (tiles_per_cta * 32), split_k)
        _decode_crelu2_down_col_splitk_kernel[grid](
            a, down_col, scale_u8, partial, topk_weights, slots,
            total_routes, H, I,
            a.stride(0), a.stride(1),
            down_col.stride(0), down_col.stride(1), down_col.stride(2),
            scale_u8.stride(0), scale_u8.stride(1), scale_u8.stride(2),
            partial.stride(0), partial.stride(1), partial.stride(2),
            topk_weights.stride(0), topk_weights.stride(1),
            slots.stride(0), slots.stride(1),
            TOP_K=top_k,
            TILES_PER_CTA=tiles_per_cta,
            SPLIT_K=split_k,
            SPARSE_SKIP=sparse_skip,
            num_warps=2 if tiles_per_cta == 4 else 4,
        )
        out_flat = out.view(total_routes, H)
        rgrid = (total_routes, triton.cdiv(H, 128))
        _reduce_down_col_splitk_kernel[rgrid](
            partial, out_flat, H,
            partial.stride(0), partial.stride(1), partial.stride(2),
            out_flat.stride(0), out_flat.stride(1),
            SPLIT_K=split_k,
            BLOCK_H=128,
            compute_type=_compute_type(a.dtype),
            num_warps=4,
        )
        return out
    grid = (total_routes, H // (tiles_per_cta * 32))
    _decode_crelu2_down_col_kernel[grid](
        a, down_col, scale_u8, out, topk_weights, slots,
        total_routes, H, I,
        a.stride(0), a.stride(1),
        down_col.stride(0), down_col.stride(1), down_col.stride(2),
        scale_u8.stride(0), scale_u8.stride(1), scale_u8.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        topk_weights.stride(0), topk_weights.stride(1),
        slots.stride(0), slots.stride(1),
        TOP_K=top_k,
        TILES_PER_CTA=tiles_per_cta,
        compute_type=_compute_type(a.dtype),
        SPARSE_SKIP=sparse_skip,
        num_warps=2 if tiles_per_cta == 4 else 4,
    )
    return out


def _is_down_col_major(down: torch.Tensor, down_scale: torch.Tensor, gate_up: torch.Tensor, h_dim: int) -> bool:
    inter = int(gate_up.shape[1])
    if inter == h_dim:
        return False
    col_w = int(down.shape[1]) == inter and int(down.shape[2]) * 2 == h_dim
    col_s = int(down_scale.shape[1]) * 32 == inter and int(down_scale.shape[2]) == h_dim
    if col_w != col_s:
        raise ValueError(
            f"Inconsistent down / down_scale layout: down={tuple(down.shape)}, "
            f"down_scale={tuple(down_scale.shape)}, gate_up={tuple(gate_up.shape)}, H={h_dim}"
        )
    return col_w


def _crelu2_routes(
    x: torch.Tensor,             # [T, H] compute dtype
    topk_ids: torch.Tensor,      # [T, top_k] int32 -> cache slot (-1 = inactive/skip)
    topk_weights: torch.Tensor,  # [T, top_k] fp32 (incl. route_scale)
    gate_up: torch.Tensor,       # [S, I, H//2] uint8 e2m1 pairs
    gate_up_scale: torch.Tensor,  # [S, I, H//32] e8m0
    down: torch.Tensor,          # [S, H, I//2] or [S, I, H//2] uint8 e2m1 pairs
    down_scale: torch.Tensor,    # [S, H, I//32] or [S, I//32, H] e8m0
    limit: float,
    *,
    allow_inactive: bool = True,
) -> torch.Tensor:
    gate_up_out = _grouped_decode(
        x, gate_up, gate_up_scale, topk_ids, None,
        a_row_is_route=False, mul_routed_weight=False,
    )  # [T, top_k, I]
    # in-place epilogue on the GEMV output: an 8k-token prefill costs ~1.3 GB per
    # fp32/bf16 copy of [T, top_k, I], and three of them do not fit a 32 GB card
    h = gate_up_out.clamp_(0.0, limit).square_()
    if _is_down_col_major(down, down_scale, gate_up, int(x.shape[1])):
        h_flat = h.reshape(-1, gate_up.shape[1])
        if (
            not allow_inactive
            and x.dtype == torch.bfloat16
            and x.shape[0] >= 32
            and int(x.shape[1]) % 64 == 0
        ):
            return _grouped_prefill_down_col(h_flat, down, down_scale, topk_ids, topk_weights)
        return _grouped_decode_down_col(h_flat, down, down_scale, topk_ids, topk_weights)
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
    down: torch.Tensor,          # [S, H, I//2] or [S, I, H//2] uint8 e2m1 pairs
    down_scale: torch.Tensor,    # [S, H, I//32] or [S, I//32, H] e8m0
    limit: float,
    *,
    is_prefill: bool = False,
    _validated_allow_inactive: bool | None = None,
    _validated_num_experts: int | None = None,
) -> torch.Tensor:
    """Route [T, top_k] ids into the [S, ...] banks and return [T, hidden].

    When ``down`` is column-major (``FREETOKEN_CPU_MOE_SPARSE_WDOWN=1``), prefill calls
    with validated non-negative slots (``T >= 32``, ``BF16``, ``H % 64 == 0``) use the
    Tensor-Core ``_grouped_prefill_down_col`` kernel even when ``FREETOKEN_CRELU2_GROUPED_PREFILL=0``.
    Decode calls (``is_prefill=False``) never perform host scalar reads so CUDA-graph capture stays safe.
    """
    if _validated_allow_inactive is None:
        if is_prefill and _is_down_col_major(down, down_scale, gate_up, int(x.shape[1])):
            bank_caps = (
                int(gate_up.shape[0]),
                int(gate_up_scale.shape[0]),
                int(down.shape[0]),
                int(down_scale.shape[0]),
            )
            min_cap = min(bank_caps)
            if min_cap <= 0 or len(set(bank_caps)) != 1:
                raise ValueError(f"invalid bank capacities {bank_caps}")
            if topk_ids.numel() > 0:
                id_max = int(topk_ids.max().item())
                if id_max >= min_cap:
                    raise ValueError(f"expert id {id_max} out of range for bank capacity {min_cap}")
                allow_inactive = int(topk_ids.min().item()) < 0
            else:
                allow_inactive = False
        else:
            allow_inactive = True
    else:
        allow_inactive = _validated_allow_inactive
        if is_prefill and not allow_inactive:
            bank_caps = (
                int(gate_up.shape[0]),
                int(gate_up_scale.shape[0]),
                int(down.shape[0]),
                int(down_scale.shape[0]),
            )
            min_cap = min(bank_caps)
            if min_cap <= 0 or len(set(bank_caps)) != 1:
                raise ValueError(f"invalid bank capacities {bank_caps}")
            if _validated_num_experts is not None and (
                int(_validated_num_experts) <= 0 or int(_validated_num_experts) > min_cap
            ):
                raise ValueError(
                    f"invalid bank capacities {bank_caps} for num_experts={_validated_num_experts}"
                )

    T = x.shape[0]
    if (
        not is_prefill
        and 1 <= T <= 4
        and x.is_cuda
        and os.environ.get("FREETOKEN_CRELU2_GPU_SPARSE_DOWN", "0").strip().lower() in ("1", "true", "yes", "on")
        and _is_down_col_major(down, down_scale, gate_up, int(x.shape[1]))
        and int(gate_up.shape[1]) % 32 == 0
        and int(x.shape[1]) % 32 == 0
        and (int(x.shape[1]) // 2) % 16 == 0
    ):
        return _crelu2_fused_decode_down_col(
            x, topk_ids, topk_weights, gate_up, gate_up_scale, down, down_scale, limit,
        )
    # Sub-chunk large prefills so [chunk, top_k, I] stays <= ~42 MiB on 16 GB WDDM GPUs
    # (avoids spiking past 16 GiB into Windows shared-RAM paging on 1.5k-8k extends).
    if T > 512:
        out_full = torch.empty_like(x)
        for s in range(0, T, 512):
            e = min(T, s + 512)
            out_full[s:e] = routed_experts_crelu2(
                x[s:e], topk_ids[s:e], topk_weights[s:e],
                gate_up, gate_up_scale, down, down_scale, limit,
                is_prefill=is_prefill,
                _validated_allow_inactive=allow_inactive,
                _validated_num_experts=_validated_num_experts,
            )
        return out_full
    out = _crelu2_routes(
        x, topk_ids, topk_weights, gate_up, gate_up_scale, down, down_scale, limit,
        allow_inactive=allow_inactive,
    )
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
    if _is_down_col_major(down, down_scale, gate_up, H):
        down_out = _grouped_prefill_down_col(
            gate_up_out.reshape(routes, I), down, down_scale, topk_ids, topk_weights,
            sorted_ids=sorted_ids, expert_ids=expert_ids, ntpp=ntpp,
            bm=cfg["BLOCK_SIZE_M"], tw=tw,
        )
        return down_out.sum(dim=1).to(x.dtype)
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
    *,
    _validated_nonneg: bool = False,
) -> torch.Tensor:
    """Grouped-GEMM prefill counterpart of :func:`routed_experts_crelu2`.

    Reuses ``_prefill_dsfp4_moe_kernel`` (Tensor-Core grouped GEMM with inline
    integer E2M1 + E8M0 BF16 dequant) so each expert weight is read once per
    M-tile instead of once per route. Validates ``num_rows``, bank capacities,
    and positive ID upper bounds fail-closed BEFORE any kernel launch, narrowing,
    or GEMV fallback; falls back to GEMV only for short chunks, non-bf16 inputs,
    or negative inactive slots (``-1``). Sub-chunks T > 512 once after a single
    parent validation pass to bound 16 GB WDDM peak transient VRAM to ~50-60 MiB.
    When ``_validated_nonneg=True`` (used by dense whole-layer router prefill where
    ``topk_ids`` is guaranteed in ``[0, num_rows)``), host ``.item()`` syncs are
    omitted so double-buffered prefill overlap never stalls on the host thread.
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

    if _validated_nonneg:
        has_neg = False
    elif topk_ids.numel() > 0:
        id_max = int(topk_ids.max().item())
        if id_max >= num_rows:
            raise ValueError(f"expert id {id_max} out of range for num_rows={num_rows}")
        has_neg = int(topk_ids.min().item()) < 0
    else:
        has_neg = False

    T, top_k = topk_ids.shape
    min_routes = int(os.environ.get("FREETOKEN_CRELU2_GROUPED_MIN_ROUTES", str(_CRELU2_GROUPED_MIN_ROUTES)))
    col_unsupported = _is_down_col_major(down, down_scale, gate_up, int(x.shape[1])) and (int(x.shape[1]) % 64 != 0)
    if x.dtype != torch.bfloat16 or has_neg or T * top_k < min_routes or col_unsupported:
        return routed_experts_crelu2(
            x, topk_ids.to(torch.int32).contiguous(), topk_weights,
            gate_up, gate_up_scale, down, down_scale, limit,
            is_prefill=(not has_neg),
            _validated_allow_inactive=has_neg,
        )

    bm = int(os.environ.get("FREETOKEN_CRELU2_PREFILL_BM", "16"))
    if bm not in _VALID_PREFILL_BM:
        raise ValueError(f"FREETOKEN_CRELU2_PREFILL_BM must be one of {_VALID_PREFILL_BM}, got {bm}")
    cfg = dict(
        BLOCK_SIZE_M=bm, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=8,
        num_warps=8, num_stages=1,
    )
    ids_i32 = topk_ids.to(torch.int32).contiguous()
    if T > 512:
        out_full = torch.empty_like(x)
        for s in range(0, T, 512):
            e = min(T, s + 512)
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
