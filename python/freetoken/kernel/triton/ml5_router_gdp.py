"""Fused Triton kernels for Mistral Large 5 (NemoChonk) MoE router and GDP verify preparation.

Eliminates:
  1. 28 layers/step of ``self.gate.weight.t().float()`` full FP32 weight casts (~168 MB/step)
     via a coalesced BF16-weight FP32-accumulate router GEMV kernel (zero extra VRAM).
  2. 32 layers/step of ~21 tiny eager PyTorch ops in ``GatedDeltaProduct.forward`` (~672 launches/step)
     by fusing decay/beta computation, householder expansion, k L2-norm, and verify-scratch stashing
     into two CUDA-graph-safe Triton kernels.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as tl_libdevice


@triton.jit
def _ml5_router_logits_kernel(
    X_PTR,        # [M, H] bf16
    W_PTR,        # [E, H] bf16
    OUT_PTR,      # [M, E] fp32
    E,
    M: tl.constexpr,
    H: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Direct BF16-weight FP32-accumulate router GEMV [M, E] for M in 1..4 (1 launch, 0 copies)."""
    pid_e = tl.program_id(0)
    e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    k_offs = tl.arange(0, BLOCK_K)

    acc0 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_E,), dtype=tl.float32)

    w_row_base = e_offs[:, None].to(tl.int64) * H
    for k0 in range(0, H, BLOCK_K):
        ks = k0 + k_offs
        km = ks < H
        w = tl.load(W_PTR + w_row_base + ks[None, :], mask=e_mask[:, None] & km[None, :], other=0.0).to(tl.float32)
        x0 = tl.load(X_PTR + ks, mask=km, other=0.0).to(tl.float32)
        acc0 += tl.sum(w * x0[None, :], axis=1)
        if M > 1:
            x1 = tl.load(X_PTR + H + ks, mask=km, other=0.0).to(tl.float32)
            acc1 += tl.sum(w * x1[None, :], axis=1)
        if M > 2:
            x2 = tl.load(X_PTR + 2 * H + ks, mask=km, other=0.0).to(tl.float32)
            acc2 += tl.sum(w * x2[None, :], axis=1)
        if M > 3:
            x3 = tl.load(X_PTR + 3 * H + ks, mask=km, other=0.0).to(tl.float32)
            acc3 += tl.sum(w * x3[None, :], axis=1)

    tl.store(OUT_PTR + e_offs, acc0, mask=e_mask)
    if M > 1:
        tl.store(OUT_PTR + E + e_offs, acc1, mask=e_mask)
    if M > 2:
        tl.store(OUT_PTR + 2 * E + e_offs, acc2, mask=e_mask)
    if M > 3:
        tl.store(OUT_PTR + 3 * E + e_offs, acc3, mask=e_mask)


def ml5_router_logits(x: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
    """Compute FP32 router logits ``x @ gate_weight.t()`` directly from BF16 weights (0 extra VRAM).

    Falls back to ``torch.matmul(x.float(), gate_weight.t().float())`` for non-BF16 or M > 4.
    """
    if (
        x.ndim != 2
        or gate_weight.ndim != 2
        or not (x.is_cuda and gate_weight.is_cuda)
        or x.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or x.device != gate_weight.device
        or x.shape[1] != gate_weight.shape[1]
    ):
        return torch.matmul(x.float(), gate_weight.t().float())
    M, H = x.shape
    E = gate_weight.shape[0]
    if M == 0 or M > 4 or not gate_weight.is_contiguous():
        return torch.matmul(x.float(), gate_weight.t().float())
    x_c = x.contiguous()
    out = torch.empty((M, E), dtype=torch.float32, device=x.device)
    BLOCK_E = 8
    BLOCK_K = 256
    grid = (triton.cdiv(E, BLOCK_E),)
    _ml5_router_logits_kernel[grid](
        x_c,
        gate_weight,
        out,
        E,
        M=M,
        H=H,
        BLOCK_E=BLOCK_E,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    return out


@triton.jit
def _ml5_router_sigmoid_topk_kernel(
    LOGITS_PTR,   # [M, E] fp32
    BIAS_PTR,     # [E] fp32
    W_OUT_PTR,    # [M, TOP_K] fp32
    ID_OUT_PTR,   # [M, TOP_K] int32
    routed_scale,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused sigmoid(logits + bias) -> topk(TOP_K) -> renorm * routed_scale (1 launch, CUDA-graph safe).

    Keeps selected weights and IDs strictly in registers until normalized, sanitizes NaNs,
    guarantees every emitted expert ID is a distinct valid index in ``[0, E)``, and applies
    deterministic lowest-index tie breaking on equal probabilities.
    """
    tok = tl.program_id(0)
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    logits = tl.load(LOGITS_PTR + tok.to(tl.int64) * E + e_offs, mask=e_mask, other=-1e9)
    bias = tl.load(BIAS_PTR + e_offs, mask=e_mask, other=0.0)
    raw_p = 1.0 / (1.0 + tl_libdevice.exp(-(logits + bias)))
    # Replace NaN / non-finite values with 0.0 so selection always consumes a valid ID in [0, E)
    probs = tl.where(e_mask & (raw_p == raw_p), raw_p, 0.0)
    avail = e_mask
    k_offs = tl.arange(0, BLOCK_K)
    w_vec = tl.zeros((BLOCK_K,), dtype=tl.float32)
    id_vec = tl.zeros((BLOCK_K,), dtype=tl.int32)
    w_sum = tl.full((), 0.0, tl.float32)
    for k in tl.static_range(0, TOP_K):
        cand = tl.where(avail, probs, -1.0)
        best_val = tl.max(cand, axis=0)
        matched = avail & (cand == best_val)
        best_idx = tl.min(tl.where(matched, e_offs, BLOCK_E), axis=0)
        fallback_idx = tl.min(tl.where(avail, e_offs, E - 1), axis=0)
        best_idx = tl.where(best_idx < E, best_idx, fallback_idx)
        sel_val = tl.where(best_val >= 0.0, best_val, 0.0)
        w_vec = tl.where(k_offs == k, sel_val, w_vec)
        id_vec = tl.where(k_offs == k, best_idx.to(tl.int32), id_vec)
        w_sum += sel_val
        avail = avail & (e_offs != best_idx)
    scale = tl.where(w_sum > 0.0, routed_scale / w_sum, 0.0)
    km = k_offs < TOP_K
    tl.store(W_OUT_PTR + tok.to(tl.int64) * TOP_K + k_offs, w_vec * scale, mask=km)
    tl.store(ID_OUT_PTR + tok.to(tl.int64) * TOP_K + k_offs, id_vec, mask=km)


def ml5_router_sigmoid_topk(
    logits: torch.Tensor,
    router_biases: torch.Tensor,
    top_k: int,
    routed_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid + bias + topk + renorm for small decode/verify batches (CUDA-graph safe)."""
    if (
        logits.ndim != 2
        or router_biases.ndim != 1
        or not (logits.is_cuda and router_biases.is_cuda)
        or logits.dtype != torch.float32
        or router_biases.dtype != torch.float32
        or logits.device != router_biases.device
        or logits.shape[1] != router_biases.shape[0]
        or logits.shape[0] == 0
        or top_k <= 0
        or top_k > logits.shape[1]
        or logits.shape[1] > 1024
        or top_k > 16
    ):
        probs = torch.sigmoid(logits + router_biases)
        weights, ids = probs.topk(top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True) * routed_scale
        return weights.float().contiguous(), ids.to(torch.int32).contiguous()
    M, E = logits.shape
    logits_c = logits.contiguous()
    bias_c = router_biases.contiguous()
    w_out = torch.empty((M, top_k), dtype=torch.float32, device=logits.device)
    id_out = torch.empty((M, top_k), dtype=torch.int32, device=logits.device)
    _ml5_router_sigmoid_topk_kernel[(M,)](
        logits_c,
        bias_c,
        w_out,
        id_out,
        float(routed_scale),
        E=E,
        BLOCK_E=triton.next_power_of_2(E),
        TOP_K=top_k,
        BLOCK_K=max(16, triton.next_power_of_2(top_k)),
        num_warps=4,
    )
    return w_out, id_out


@triton.jit
def _ml5_crelu2_act_kernel(
    X_PTR,
    OUT_PTR,
    N,
    limit,
    BLOCK: tl.constexpr,
    compute_type: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.minimum(tl.maximum(x, 0.0), limit)
    tl.store(OUT_PTR + offs, (v * v).to(compute_type), mask=mask)


def ml5_crelu2_act(h: torch.Tensor, clamp: float) -> torch.Tensor:
    """Bit-exact 1-launch ``torch.clamp(h.float(), 0.0, clamp).square_().to(h.dtype)``."""
    if not h.is_cuda or h.dtype not in (torch.bfloat16, torch.float16) or h.numel() == 0:
        return torch.clamp(h.float(), 0.0, clamp).square_().to(h.dtype)
    h_c = h.contiguous()
    out = torch.empty_like(h_c)
    n = h_c.numel()
    BLOCK = 1024
    ctype = tl.bfloat16 if h_c.dtype == torch.bfloat16 else tl.float16
    _ml5_crelu2_act_kernel[(triton.cdiv(n, BLOCK),)](
        h_c,
        out,
        n,
        float(clamp),
        BLOCK=BLOCK,
        compute_type=ctype,
        num_warps=4,
    )
    return out


@triton.jit
def _gdp_verify_prep_gb_kernel(
    DB_PTR,         # [total, hv + hv * nh] bf16
    A_LOG_PTR,      # [hv] fp32
    DT_BIAS_PTR,    # [hv] fp32
    G_OUT_PTR,      # [total, nh, hv] fp32
    B_OUT_PTR,      # [total, nh, hv] fp32
    STASH_G_PTR,    # [bs, r_steps, hv] fp32 (contiguous row-major [total*nh, hv])
    STASH_B_PTR,    # [bs, r_steps, hv] fp32
    stride_db_t,
    stride_sg_row,
    stride_sb_row,
    HV: tl.constexpr,
    NH: tl.constexpr,
    BLOCK_HV: tl.constexpr,
    WRITE_STASH: tl.constexpr,
):
    """Fused decay/beta + householder expansion + optional verify-scratch stash for GDP."""
    pid_t = tl.program_id(0)
    h_offs = tl.arange(0, BLOCK_HV)
    h_mask = h_offs < HV

    db_base = pid_t.to(tl.int64) * stride_db_t
    a_raw = tl.load(DB_PTR + db_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    a_log = tl.load(A_LOG_PTR + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(DT_BIAS_PTR + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    # Match PyTorch F.softplus(z) and exp(a_log) via exact IEEE CUDA libdevice (avoids log(1+exp(z)) cancellation for z << 0)
    z = a_raw + dt_bias
    sp = tl.where(z > 20.0, z, tl_libdevice.log1p(tl_libdevice.exp(z)))
    g_val = -tl_libdevice.exp(a_log) * sp

    zeros = tl.zeros((BLOCK_HV,), dtype=tl.float32)
    for s in tl.static_range(NH):
        # b_raw layout is [total, hv, nh] after a_raw [total, hv]
        b_raw = tl.load(DB_PTR + db_base + HV + h_offs * NH + s, mask=h_mask, other=0.0).to(tl.float32)
        b_val = 1.0 / (1.0 + tl_libdevice.exp(-b_raw))
        g_s = g_val if s == 0 else zeros

        row_idx = pid_t.to(tl.int64) * NH + s
        out_off = row_idx * HV + h_offs
        tl.store(G_OUT_PTR + out_off, g_s, mask=h_mask)
        tl.store(B_OUT_PTR + out_off, b_val, mask=h_mask)
        if WRITE_STASH:
            tl.store(STASH_G_PTR + row_idx * stride_sg_row + h_offs, g_s, mask=h_mask)
            tl.store(STASH_B_PTR + row_idx * stride_sb_row + h_offs, b_val, mask=h_mask)


@triton.jit
def _gdp_verify_prep_qkv_kernel(
    MIXED_PTR,      # [total, q_dim + k_dim + v_dim] bf16
    QE_PTR,         # [total, nh, hk, dk] bf16
    KE_PTR,         # [total, nh, hk, dk] bf16
    VE_PTR,         # [total, nh, hv, dv] bf16
    STASH_K_PTR,    # [total * nh, hk, dk] fp32 (row-major within [:bs, :r_steps])
    STASH_V_PTR,    # [total * nh, hv, dv] fp32
    stride_m_t,
    stride_sk_row,
    stride_sv_row,
    Q_DIM: tl.constexpr,
    K_DIM: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    NH: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_STASH: tl.constexpr,
):
    """Fused householder Q/K/V transpose + Q zero-pad + K L2-norm + verify-scratch stash.

    Grid: ``(total * NH, HK + HV)``.
      - ``pid_h < HK``: handles Q (zero for s < NH-1, copy q for s == NH-1) and K (transpose + L2-norm stash).
      - ``pid_h >= HK``: handles V (transpose + fp32 stash).
    """
    pid_ts = tl.program_id(0)
    pid_h = tl.program_id(1)
    t = pid_ts // NH
    s = pid_ts - t * NH
    m_base = t.to(tl.int64) * stride_m_t

    if pid_h < HK:
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < DK
        # Q_e[t, s, pid_h, :]
        q_dst = (pid_ts.to(tl.int64) * HK + pid_h) * DK + d_offs
        if s == NH - 1:
            q_src = m_base + pid_h * DK + d_offs
            qv = tl.load(MIXED_PTR + q_src, mask=d_mask, other=0.0)
            tl.store(QE_PTR + q_dst, qv, mask=d_mask)
        else:
            tl.store(QE_PTR + q_dst, tl.zeros((BLOCK_D,), dtype=QE_PTR.dtype.element_ty), mask=d_mask)

        # K_e[t, s, pid_h, :] <- mixed[t, Q_DIM + (pid_h * NH + s) * DK + :]
        k_src = m_base + Q_DIM + (pid_h * NH + s) * DK + d_offs
        kv = tl.load(MIXED_PTR + k_src, mask=d_mask, other=0.0)
        tl.store(KE_PTR + q_dst, kv, mask=d_mask)
        if WRITE_STASH:
            kf = kv.to(tl.float32)
            inv = tl_libdevice.rsqrt(tl.sum(kf * kf, axis=0) + 1e-6)
            kn = kf * inv
            sk_dst = pid_ts.to(tl.int64) * stride_sk_row + pid_h * DK + d_offs
            tl.store(STASH_K_PTR + sk_dst, kn, mask=d_mask)
    else:
        vh = pid_h - HK
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < DV
        v_src = m_base + Q_DIM + K_DIM + (vh * NH + s) * DV + d_offs
        vv = tl.load(MIXED_PTR + v_src, mask=d_mask, other=0.0)
        v_dst = (pid_ts.to(tl.int64) * HV + vh) * DV + d_offs
        tl.store(VE_PTR + v_dst, vv, mask=d_mask)
        if WRITE_STASH:
            sv_dst = pid_ts.to(tl.int64) * stride_sv_row + vh * DV + d_offs
            tl.store(STASH_V_PTR + sv_dst, vv.to(tl.float32), mask=d_mask)


def ml5_gdp_prep(
    mixed: torch.Tensor,          # [total, q_dim + k_dim + v_dim] bf16
    decay_beta: torch.Tensor,     # [total, hv + hv * nh] bf16
    a_log: torch.Tensor,          # [hv] fp32
    dt_bias: torch.Tensor,        # [hv] fp32
    *,
    hk: int,
    hv: int,
    nh: int,
    dk: int,
    dv: int,
    stash_k: torch.Tensor | None = None,
    stash_v: torch.Tensor | None = None,
    stash_g: torch.Tensor | None = None,
    stash_beta: torch.Tensor | None = None,
    bs: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused GDP householder prep returning ``(q_e, k_e, v_e, g_e, b_e)`` and optionally filling verify stash."""
    total = mixed.shape[0]
    dev = mixed.device
    if bs <= 0 or total % bs != 0:
        raise ValueError(f"ml5_gdp_prep requires bs > 0 and total % bs == 0, got total={total}, bs={bs}")
    q_dim = hk * dk
    k_dim = hk * nh * dk
    v_dim = hv * nh * dv
    if mixed.ndim != 2 or mixed.shape != (total, q_dim + k_dim + v_dim) or not mixed.is_cuda:
        raise ValueError(f"mixed shape {tuple(mixed.shape)} does not match GDP geometry")
    if decay_beta.ndim != 2 or decay_beta.shape != (total, hv + hv * nh) or decay_beta.device != dev:
        raise ValueError(f"decay_beta shape {tuple(decay_beta.shape)} does not match GDP geometry")
    if a_log.ndim != 1 or a_log.shape != (hv,) or a_log.device != dev:
        raise ValueError(f"a_log must be shape ({hv},) on {dev}, got {tuple(a_log.shape)} on {a_log.device}")
    if dt_bias.ndim != 1 or dt_bias.shape != (hv,) or dt_bias.device != dev:
        raise ValueError(f"dt_bias must be shape ({hv},) on {dev}, got {tuple(dt_bias.shape)} on {dt_bias.device}")

    stashes = (stash_k, stash_v, stash_g, stash_beta)
    has_any_stash = any(s is not None for s in stashes)
    has_all_stash = all(s is not None for s in stashes)
    if has_any_stash and not has_all_stash:
        raise ValueError("ml5_gdp_prep requires either all four verify stashes or none")

    r_steps = (total // bs) * nh
    direct_stash = False
    if has_all_stash:
        assert stash_k is not None and stash_v is not None and stash_g is not None and stash_beta is not None
        expected_tail = (
            (stash_k, "stash_k", (hk, dk)),
            (stash_v, "stash_v", (hv, dv)),
            (stash_g, "stash_g", (hv,)),
            (stash_beta, "stash_beta", (hv,)),
        )
        for st, sname, tail in expected_tail:
            if st.device != dev:
                raise ValueError(f"{sname} must be on {dev}, got {st.device}")
            if st.dtype != torch.float32:
                raise ValueError(f"{sname} must be float32, got {st.dtype}")
            if st.ndim != 2 + len(tail) or tuple(st.shape[2:]) != tail:
                raise ValueError(f"{sname} trailing dims must be {tail}, got shape {tuple(st.shape)}")
            if st.shape[0] < bs or st.shape[1] < r_steps:
                raise ValueError(
                    f"{sname} capacity {tuple(st.shape[:2])} is smaller than required ({bs}, {r_steps})"
                )
        direct_stash = all(
            st.is_contiguous() and (bs == 1 or st.shape[1] == r_steps)
            for st in (stash_k, stash_v, stash_g, stash_beta)
        )

    mixed_c = mixed.contiguous()
    db_c = decay_beta.contiguous()

    q_e = torch.empty((total, nh, hk, dk), dtype=mixed_c.dtype, device=dev)
    k_e = torch.empty((total, nh, hk, dk), dtype=mixed_c.dtype, device=dev)
    v_e = torch.empty((total, nh, hv, dv), dtype=mixed_c.dtype, device=dev)
    g_e = torch.empty((total, nh, hv), dtype=torch.float32, device=dev)
    b_e = torch.empty((total, nh, hv), dtype=torch.float32, device=dev)

    _gdp_verify_prep_gb_kernel[(total,)](
        db_c,
        a_log.contiguous(),
        dt_bias.contiguous(),
        g_e,
        b_e,
        stash_g if direct_stash else g_e,
        stash_beta if direct_stash else b_e,
        db_c.stride(0),
        stash_g.stride(1) if direct_stash else hv,
        stash_beta.stride(1) if direct_stash else hv,
        HV=hv,
        NH=nh,
        BLOCK_HV=triton.next_power_of_2(hv),
        WRITE_STASH=direct_stash,
        num_warps=2,
    )
    block_d = triton.next_power_of_2(max(dk, dv))
    _gdp_verify_prep_qkv_kernel[(total * nh, hk + hv)](
        mixed_c,
        q_e,
        k_e,
        v_e,
        stash_k if direct_stash else g_e,
        stash_v if direct_stash else g_e,
        mixed_c.stride(0),
        stash_k.stride(1) if direct_stash else hk * dk,
        stash_v.stride(1) if direct_stash else hv * dv,
        Q_DIM=q_dim,
        K_DIM=k_dim,
        HK=hk,
        HV=hv,
        NH=nh,
        DK=dk,
        DV=dv,
        BLOCK_D=block_d,
        WRITE_STASH=direct_stash,
        num_warps=4,
    )
    if not direct_stash and stash_k is not None and stash_v is not None and stash_g is not None and stash_beta is not None:
        k_f32 = k_e.float()
        k_norm = k_f32 * torch.rsqrt((k_f32 * k_f32).sum(dim=-1, keepdim=True) + 1e-6)
        stash_k[:bs, :r_steps].copy_(k_norm.reshape(bs, r_steps, hk, dk))
        stash_v[:bs, :r_steps].copy_(v_e.float().reshape(bs, r_steps, hv, dv))
        stash_g[:bs, :r_steps].copy_(g_e.reshape(bs, r_steps, hv))
        stash_beta[:bs, :r_steps].copy_(b_e.reshape(bs, r_steps, hv))
    return q_e, k_e, v_e, g_e, b_e
