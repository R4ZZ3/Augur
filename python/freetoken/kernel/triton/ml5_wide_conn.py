"""Fused Triton WideConnection read+RMSNorm and write+retain kernels for Mistral Large 5 (NemoChonk).

Eliminates ~400+ tiny eager PyTorch elementwise/broadcast/cast kernels per decode/verify step
across NemoChonk's 40 decoder layers (80 sublayer read/write boundaries + 28 shortcut MoE reads
+ final readout) with zero transient FP32 wide-residual allocations.

Note: Programmatic Dependent Launch (PDL) is gated behind ``is_sm90_supported()`` and is not
exercised on Ada (sm_89) GPUs.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from freetoken.utils.arch import is_rocm, is_sm90_supported


def _pdl_enabled() -> bool:
    return (not is_rocm()) and is_sm90_supported()


def _read_num_warps(T: int) -> int:
    return 4 if T >= 1024 else 8


@triton.jit
def _wide_read_rmsnorm_kernel(
    STREAMS_PTR,
    READ_LOGIT_PTR,
    NORM_W_PTR,
    OUT_PTR,
    eps: tl.constexpr,
    H: tl.constexpr,
    N_STREAMS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid_t = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    row_base = pid_t.to(tl.int64) * (N_STREAMS * H)

    if ENABLE_PDL:
        gdc_wait()

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in tl.static_range(N_STREAMS):
        f = tl.sigmoid(tl.load(READ_LOGIT_PTR + i).to(tl.float32))
        s = tl.load(STREAMS_PTR + row_base + i * H + cols, mask=mask, other=0.0).to(tl.float32)
        acc = acc + s * f

    # Match eager WideReader -> RMSNorm precision (cast summed stream to input dtype before RMSNorm)
    x = acc.to(OUT_PTR.dtype.element_ty).to(tl.float32)
    w = tl.load(NORM_W_PTR + cols, mask=mask, other=0.0).to(tl.float32)
    if ENABLE_PDL:
        gdc_launch_dependents()

    inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    y = x * inv * w
    tl.store(OUT_PTR + pid_t.to(tl.int64) * H + cols, y.to(OUT_PTR.dtype.element_ty), mask=mask)


@triton.jit
def _wide_dual_read_rmsnorm_kernel(
    STREAMS_PTR,
    READ_LOGIT_A_PTR,
    NORM_W_A_PTR,
    OUT_A_PTR,
    READ_LOGIT_B_PTR,
    NORM_W_B_PTR,
    OUT_B_PTR,
    eps_a: tl.constexpr,
    eps_b: tl.constexpr,
    H: tl.constexpr,
    N_STREAMS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Single-pass read of [T, N_STREAMS, H] producing both attention_norm(read_a) and shortcut_norm(read_b)."""
    pid_t = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    row_base = pid_t.to(tl.int64) * (N_STREAMS * H)

    if ENABLE_PDL:
        gdc_wait()

    acc_a = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in tl.static_range(N_STREAMS):
        fa = tl.sigmoid(tl.load(READ_LOGIT_A_PTR + i).to(tl.float32))
        fb = tl.sigmoid(tl.load(READ_LOGIT_B_PTR + i).to(tl.float32))
        s = tl.load(STREAMS_PTR + row_base + i * H + cols, mask=mask, other=0.0).to(tl.float32)
        acc_a = acc_a + s * fa
        acc_b = acc_b + s * fb

    xa = acc_a.to(OUT_A_PTR.dtype.element_ty).to(tl.float32)
    xb = acc_b.to(OUT_B_PTR.dtype.element_ty).to(tl.float32)
    wa = tl.load(NORM_W_A_PTR + cols, mask=mask, other=0.0).to(tl.float32)
    wb = tl.load(NORM_W_B_PTR + cols, mask=mask, other=0.0).to(tl.float32)
    if ENABLE_PDL:
        gdc_launch_dependents()

    inv_a = tl.math.rsqrt(tl.sum(xa * xa, axis=0) / H + eps_a)
    inv_b = tl.math.rsqrt(tl.sum(xb * xb, axis=0) / H + eps_b)
    out_off = pid_t.to(tl.int64) * H + cols
    tl.store(OUT_A_PTR + out_off, (xa * inv_a * wa).to(OUT_A_PTR.dtype.element_ty), mask=mask)
    tl.store(OUT_B_PTR + out_off, (xb * inv_b * wb).to(OUT_B_PTR.dtype.element_ty), mask=mask)


@triton.jit
def _wide_write_kernel(
    STREAMS_PTR,
    UPDATE_PTR,
    EXTRA_PTR,
    WRITE_LOGIT_PTR,
    RETENTION_LOGIT_PTR,
    OUT_PTR,
    max_forget: tl.constexpr,
    H: tl.constexpr,
    N_STREAMS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    u_off = pid_t.to(tl.int64) * H + cols
    row_base = pid_t.to(tl.int64) * (N_STREAMS * H)

    if ENABLE_PDL:
        gdc_wait()

    u_raw = tl.load(UPDATE_PTR + u_off, mask=mask, other=0.0)
    if HAS_EXTRA:
        ex_raw = tl.load(EXTRA_PTR + u_off, mask=mask, other=0.0)
        # Match eager `update = update + extra` in input dtype before float cast
        u = (u_raw + ex_raw).to(tl.float32)
    else:
        u = u_raw.to(tl.float32)

    if ENABLE_PDL:
        gdc_launch_dependents()

    for i in tl.static_range(N_STREAMS):
        ret_logit = tl.load(RETENTION_LOGIT_PTR + i).to(tl.float32)
        w_logit = tl.load(WRITE_LOGIT_PTR + i).to(tl.float32)
        ret = 1.0 - max_forget * tl.sigmoid(-ret_logit)
        w = 2.0 * tl.sigmoid(w_logit)
        s_off = row_base + i * H + cols
        s = tl.load(STREAMS_PTR + s_off, mask=mask, other=0.0).to(tl.float32)
        y = s * ret + u * w
        tl.store(OUT_PTR + s_off, y.to(OUT_PTR.dtype.element_ty), mask=mask)


def _validate_read_args(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    n_streams: int,
    H: int,
) -> None:
    if not (streams.is_cuda and streams.is_contiguous()):
        raise ValueError("streams must be a contiguous CUDA tensor")
    if read_logit.device != streams.device or not read_logit.is_contiguous() or read_logit.numel() != n_streams:
        raise ValueError(
            f"read_logit must be a contiguous tensor of {n_streams} elements on {streams.device}, "
            f"got shape={tuple(read_logit.shape)} device={read_logit.device}"
        )
    if norm_weight.device != streams.device or not norm_weight.is_contiguous() or norm_weight.numel() != H:
        raise ValueError(
            f"norm_weight must be a contiguous tensor of {H} elements on {streams.device}, "
            f"got shape={tuple(norm_weight.shape)} device={norm_weight.device}"
        )


def wide_read_rmsnorm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    n_streams: int,
) -> torch.Tensor:
    """Fused ``RMSNorm(WideReader(streams))`` over contiguous ``[T, n_streams * H]``."""
    T, flat = streams.shape
    H = flat // n_streams
    if flat != n_streams * H:
        raise ValueError(f"streams width {flat} is not divisible by n_streams={n_streams}")
    _validate_read_args(streams, read_logit, norm_weight, n_streams, H)
    out = torch.empty((T, H), dtype=streams.dtype, device=streams.device)
    if T == 0:
        return out
    block_h = triton.next_power_of_2(H)
    pdl = _pdl_enabled()
    _wide_read_rmsnorm_kernel[(T,)](
        streams,
        read_logit,
        norm_weight,
        out,
        eps=float(eps),
        H=H,
        N_STREAMS=n_streams,
        BLOCK_H=block_h,
        ENABLE_PDL=pdl,
        **({} if is_rocm() else {"launch_pdl": pdl}),
        num_warps=_read_num_warps(T),
    )
    return out


def wide_dual_read_rmsnorm(
    streams: torch.Tensor,
    read_logit_a: torch.Tensor,
    norm_weight_a: torch.Tensor,
    eps_a: float,
    read_logit_b: torch.Tensor,
    norm_weight_b: torch.Tensor,
    eps_b: float,
    n_streams: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass read of ``streams`` producing both ``norm_a(read_a)`` and ``norm_b(read_b)``."""
    T, flat = streams.shape
    H = flat // n_streams
    if flat != n_streams * H:
        raise ValueError(f"streams width {flat} is not divisible by n_streams={n_streams}")
    _validate_read_args(streams, read_logit_a, norm_weight_a, n_streams, H)
    _validate_read_args(streams, read_logit_b, norm_weight_b, n_streams, H)
    out_a = torch.empty((T, H), dtype=streams.dtype, device=streams.device)
    out_b = torch.empty((T, H), dtype=streams.dtype, device=streams.device)
    if T == 0:
        return out_a, out_b
    block_h = triton.next_power_of_2(H)
    pdl = _pdl_enabled()
    _wide_dual_read_rmsnorm_kernel[(T,)](
        streams,
        read_logit_a,
        norm_weight_a,
        out_a,
        read_logit_b,
        norm_weight_b,
        out_b,
        eps_a=float(eps_a),
        eps_b=float(eps_b),
        H=H,
        N_STREAMS=n_streams,
        BLOCK_H=block_h,
        ENABLE_PDL=pdl,
        **({} if is_rocm() else {"launch_pdl": pdl}),
        num_warps=_read_num_warps(T),
    )
    return out_a, out_b


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    n_streams: int,
    extra: torch.Tensor | None = None,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Fused ``WideConnection.write`` over contiguous ``[T, n_streams * H]``."""
    T, flat = streams.shape
    H = flat // n_streams
    if flat != n_streams * H or not (streams.is_cuda and streams.is_contiguous()):
        raise ValueError(f"streams must be contiguous CUDA [T, {n_streams}*H], got shape={tuple(streams.shape)}")
    if update.shape != (T, H) or update.device != streams.device or not update.is_contiguous():
        raise ValueError(
            f"update must be contiguous {(T, H)} on {streams.device}, "
            f"got shape={tuple(update.shape)} device={update.device}"
        )
    if write_logit.device != streams.device or not write_logit.is_contiguous() or write_logit.numel() != n_streams:
        raise ValueError(f"write_logit must be contiguous ({n_streams},) on {streams.device}")
    if retention_logit.device != streams.device or not retention_logit.is_contiguous() or retention_logit.numel() != n_streams:
        raise ValueError(f"retention_logit must be contiguous ({n_streams},) on {streams.device}")
    if extra is not None and (extra.shape != (T, H) or extra.device != streams.device or not extra.is_contiguous()):
        raise ValueError(
            f"extra must be contiguous {(T, H)} on {streams.device}, "
            f"got shape={tuple(extra.shape)} device={extra.device}"
        )
    can_inplace = (
        inplace
        and not torch.is_grad_enabled()
        and streams.untyped_storage().data_ptr() != update.untyped_storage().data_ptr()
        and (extra is None or streams.untyped_storage().data_ptr() != extra.untyped_storage().data_ptr())
    )
    out = streams if can_inplace else torch.empty_like(streams)
    if T == 0:
        return out
    block_h = min(1024, triton.next_power_of_2(H))
    grid = (T, triton.cdiv(H, block_h))
    pdl = _pdl_enabled()
    _wide_write_kernel[grid](
        streams,
        update,
        extra if extra is not None else update,
        write_logit,
        retention_logit,
        out,
        max_forget=float(max_forget),
        H=H,
        N_STREAMS=n_streams,
        HAS_EXTRA=(extra is not None),
        BLOCK_H=block_h,
        ENABLE_PDL=pdl,
        **({} if is_rocm() else {"launch_pdl": pdl}),
        num_warps=4,
    )
    return out
