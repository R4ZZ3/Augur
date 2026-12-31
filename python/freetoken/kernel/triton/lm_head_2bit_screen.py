"""Opt-in 2-bit Tensor-Core screener + FP32 rescoring of shortlisted BF16 LM-head rows.

NemoChonk's untied BF16 ``lm_head`` is ``[262144, 3072]`` (1.50 GiB), read on every target verify
(M=4) and full-vocab MTP draft (M=1 x 3) step. This module builds a compact GPU 2-bit asymmetric
per-group screener (~216 MiB for G=128 or ~240 MiB for G=64 on 262K x 3072, ~6.4-7.1x smaller than
BF16) without modifying the original BF16 ``lm_head.weight``:

  1. Score all V rows across M=1..16 hidden rows simultaneously with a coalesced int32-packed
     2-bit Tensor-Core Triton kernel (FP16 ``tl.dot`` with FP32 accumulation).
  2. Select the top-K candidate rows (default K=512, minimum 16) per row on GPU with zero host syncs.
  3. Compute FP32 dot products against the unmodified BF16 ``lm_head.weight`` on only those K
     shortlisted rows, returning BF16-tie-matched argmax or top-k logits + ids.

Accuracy semantics:
  - In ``draft`` mode (``FREETOKEN_LM_HEAD_2BIT_SCREEN=draft`` with ``--speculative-token-map none``),
    only full-vocab MTP drafting uses screening while target verification runs unmodified full BF16
    ``lm_head.logits``. Target verification semantics are preserved unchanged.
  - In target+draft mode (``FREETOKEN_LM_HEAD_2BIT_SCREEN=1``), target greedy steps use approximate
    2-bit pre-screening followed by FP32 rescoring of the shortlisted BF16 rows. Because 2-bit
    quantization has no worst-case exactness bound on adversarial weight outliers, target screening
    is strictly opt-in and does not guarantee bit-exact equivalence to full BF16 ``lm_head`` on
    arbitrary inputs. Target non-greedy sampling, penalties, entropy reporting, draft-prob rejection,
    or M > 4 dynamically fall back to full FP32 ``lm_head.logits(x)`` without CUDA-graph recapture.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_DEFAULT_GROUP_SIZE = 128
_BLOCK_V = 64


@triton.jit
def _lm_head_2bit_tc_screen_kernel(
    X_T_PTR,         # [H, 16] bf16 (cols 0..M-1 valid, rest 0)
    X_GSUM_PTR,      # [NG, 16] fp32 (per-group sum of x)
    Q_PTR,           # [V_BLOCKS, NG, SUBS, 4, BLOCK_V] int32 (16 x 2-bit codes per int32)
    S_PTR,           # [V_BLOCKS, NG, BLOCK_V] fp16
    Z_PTR,           # [V_BLOCKS, NG, BLOCK_V] fp16
    OUT_PTR,         # [M, V] fp16
    V,
    M: tl.constexpr,
    H: tl.constexpr,
    NG: tl.constexpr,
    SUBS: tl.constexpr,      # G // 64 (1 for G=64, 2 for G=128)
    BLOCK_V: tl.constexpr,
):
    """Coalesced int32-packed 2-bit Tensor-Core LM-head screener for M in 1..16."""
    pid_vb = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_V)
    v_offs = pid_vb * BLOCK_V + lanes
    m_offs = tl.arange(0, 16)
    k16 = tl.arange(0, 16)
    shifts = (k16 * 2).to(tl.int32)

    acc = tl.zeros((BLOCK_V, 16), dtype=tl.float32)
    q_vb_base = pid_vb.to(tl.int64) * (NG * SUBS * 4 * BLOCK_V)
    sz_vb_base = pid_vb.to(tl.int64) * (NG * BLOCK_V)

    for g in range(NG):
        gdot = tl.zeros((BLOCK_V, 16), dtype=tl.float32)
        for sub in tl.static_range(SUBS):
            q_sub_base = q_vb_base + (g * SUBS + sub) * (4 * BLOCK_V)
            h_sub = (g * SUBS + sub) * 64
            for j in tl.static_range(4):
                wj = tl.load(Q_PTR + q_sub_base + j * BLOCK_V + lanes)
                qj = ((wj[:, None] >> shifts[None, :]) & 3).to(tl.float16)
                xj = tl.load(X_T_PTR + (h_sub + j * 16 + k16)[:, None] * 16 + m_offs[None, :])
                gdot = tl.dot(qj, xj, gdot)

        sz_off = sz_vb_base + g * BLOCK_V + lanes
        sc = tl.load(S_PTR + sz_off).to(tl.float32)
        zp = tl.load(Z_PTR + sz_off).to(tl.float32)
        xg = tl.load(X_GSUM_PTR + g * 16 + m_offs)
        acc = acc + gdot * sc[:, None] + zp[:, None] * xg[None, :]

    out_ptrs = OUT_PTR + m_offs[None, :] * V + v_offs[:, None]
    out_mask = (m_offs[None, :] < M) & (v_offs[:, None] < V)
    tl.store(out_ptrs, acc.to(tl.float16), mask=out_mask)


@triton.jit
def _bf16_rescore_exact_kernel(
    X_PTR,           # [M, H] bf16
    W_PTR,           # [V, H] bf16 (unmodified full LM head weight)
    IDS_PTR,         # [M, K] int64 candidate vocab ids
    OUT_PTR,         # [M, K] fp32 exact dot products
    K,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute exact FP32 dot product of x[m] against W_bf16[ids[m, k]] for one candidate row."""
    pid_k = tl.program_id(0)
    pid_m = tl.program_id(1)
    vid = tl.load(IDS_PTR + pid_m * K + pid_k).to(tl.int64)
    x_row = X_PTR + pid_m.to(tl.int64) * H
    w_row = W_PTR + vid * H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        xv = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_row + offs, mask=mask, other=0.0).to(tl.float32)
        acc = acc + xv * wv
    tl.store(OUT_PTR + pid_m * K + pid_k, tl.sum(acc, axis=0))


class LMHead2BitScreener:
    """Compact 2-bit Tensor-Core GPU screener paired with exact BF16 rescoring against ``lm_head.weight``."""

    def __init__(
        self,
        weight_bf16: torch.Tensor,
        *,
        group_size: int = _DEFAULT_GROUP_SIZE,
        top_k: int = 512,
        bias: torch.Tensor | None = None,
        mode: str = "target",
    ) -> None:
        if weight_bf16.ndim != 2 or not weight_bf16.is_cuda or not weight_bf16.is_contiguous():
            raise ValueError("weight_bf16 must be a contiguous 2D CUDA tensor")
        if weight_bf16.dtype != torch.bfloat16:
            raise ValueError(f"weight_bf16 must be bfloat16, got {weight_bf16.dtype}")
        V, H = weight_bf16.shape
        if V <= 0 or H <= 0:
            raise ValueError(f"weight_bf16 dimensions must be positive, got {(V, H)}")
        if group_size not in (64, 128) or H % group_size != 0:
            raise ValueError(f"group_size must be 64 or 128 dividing hidden_size={H}, got {group_size}")
        min_k = min(16, V)
        if int(top_k) < min_k or int(top_k) > V:
            raise ValueError(f"top_k must be in [{min_k}, {V}], got {top_k}")
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != V or bias.device != weight_bf16.device):
            raise ValueError(f"bias must be 1D ({V},) on {weight_bf16.device}")
        self.weight = weight_bf16
        self.bias = bias
        self.mode = mode
        self.vocab_size = V
        self.hidden_size = H
        self.group_size = group_size
        self.num_groups = H // group_size
        self.subs = group_size // 64
        self.top_k = int(top_k)
        self.block_v = _BLOCK_V
        self.v_blocks = (V + self.block_v - 1) // self.block_v
        self.v_padded = self.v_blocks * self.block_v

        dev = weight_bf16.device
        # Build quantized 2-bit tables chunk-by-chunk on GPU so peak build transient stays tiny (~32 MiB)
        q_buf = torch.zeros(
            (self.v_blocks, self.num_groups, self.subs, 4, self.block_v),
            dtype=torch.int32,
            device=dev,
        )
        s_buf = torch.zeros((self.v_blocks, self.num_groups, self.block_v), dtype=torch.float16, device=dev)
        z_buf = torch.zeros((self.v_blocks, self.num_groups, self.block_v), dtype=torch.float16, device=dev)

        shifts = (torch.arange(16, device=dev, dtype=torch.int32) * 2).view(1, 1, 1, 1, 1, 16)
        chunk_blocks = 64  # 4,096 vocab rows per chunk (~32 MiB fp32)
        for vb0 in range(0, self.v_blocks, chunk_blocks):
            vb1 = min(self.v_blocks, vb0 + chunk_blocks)
            r0 = vb0 * self.block_v
            r1 = min(V, vb1 * self.block_v)
            nb = vb1 - vb0
            w_chunk = weight_bf16[r0:r1].float()
            if r1 - r0 < nb * self.block_v:
                pad = torch.zeros((nb * self.block_v - (r1 - r0), H), dtype=torch.float32, device=dev)
                w_chunk = torch.cat([w_chunk, pad], dim=0)
            # [nb, block_v, ng, G]
            wg = w_chunk.view(nb, self.block_v, self.num_groups, self.group_size)
            wmin = wg.amin(dim=-1)
            wmax = wg.amax(dim=-1)
            scale = (wmax - wmin) / 3.0
            inv_scale = torch.where(scale > 0, 1.0 / scale.clamp_min(1e-12), torch.zeros_like(scale))
            q = torch.round((wg - wmin.unsqueeze(-1)) * inv_scale.unsqueeze(-1)).clamp_(0, 3).to(torch.int32)
            # Pack 16 consecutive 2-bit codes into int32: [nb, block_v, ng, subs, 4, 16] -> [nb, block_v, ng, subs, 4]
            q16 = q.view(nb, self.block_v, self.num_groups, self.subs, 4, 16)
            packed = (q16 << shifts).sum(dim=-1, dtype=torch.int32)
            # Permute so block_v is innermost (100% coalesced 32-bit warp loads!)
            q_buf[vb0:vb1].copy_(packed.permute(0, 2, 3, 4, 1))
            s_buf[vb0:vb1].copy_(scale.to(torch.float16).permute(0, 2, 1))
            z_buf[vb0:vb1].copy_(wmin.to(torch.float16).permute(0, 2, 1))

        self.q_packed = q_buf.contiguous()
        self.scales = s_buf.contiguous()
        self.zeros = z_buf.contiguous()

    @property
    def nbytes(self) -> int:
        return self.q_packed.nbytes + self.scales.nbytes + self.zeros.nbytes

    def _screen_and_rescore(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(rescore_fp32 [M, K], cand_ids [M, K] int64)`` for M in 1..16."""
        if x.ndim != 2:
            raise ValueError(f"x must be 2D [M, H], got shape={tuple(x.shape)}")
        if x.dtype != torch.bfloat16:
            raise ValueError(f"x must be bfloat16, got {x.dtype}")
        if x.device != self.weight.device:
            raise ValueError(f"x must be on {self.weight.device}, got {x.device}")
        M, H = x.shape
        if not (1 <= M <= 16):
            raise ValueError(f"batch rows M must be in [1, 16], got {M}")
        if H != self.hidden_size:
            raise ValueError(f"x hidden_size {H} does not match weight hidden_size {self.hidden_size}")
        x_c = x.contiguous()
        dev = x_c.device
        # Pad M to 16 columns and transpose to [H, 16] FP16 for coalesced Tensor-Core tile loads
        # When bias is None, normalize x per row so FP16 never overflows even on extreme activations;
        # argmax/topk is scale-invariant.
        x_f = x_c.float()
        if self.bias is None:
            x_scale = x_f.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            x_norm = x_f / x_scale
        else:
            x_norm = x_f
        x_pad = torch.zeros((16, H), dtype=torch.float16, device=dev)
        x_pad[:M].copy_(x_norm.to(torch.float16))
        x_t = x_pad.t().contiguous()
        x_gsum = x_pad.float().view(16, self.num_groups, self.group_size).sum(dim=-1).t().contiguous()

        approx = torch.empty((M, self.vocab_size), dtype=torch.float16, device=dev)
        _lm_head_2bit_tc_screen_kernel[(self.v_blocks,)](
            x_t,
            x_gsum,
            self.q_packed,
            self.scales,
            self.zeros,
            approx,
            self.vocab_size,
            M=M,
            H=H,
            NG=self.num_groups,
            SUBS=self.subs,
            BLOCK_V=self.block_v,
            num_warps=2,
            num_stages=1,
        )
        if self.bias is not None:
            approx = approx + self.bias.to(torch.float16).unsqueeze(0)
        _, cand_ids = torch.topk(approx, self.top_k, dim=-1, sorted=False)
        exact = torch.empty((M, self.top_k), dtype=torch.float32, device=dev)
        _bf16_rescore_exact_kernel[(self.top_k, M)](
            x_c,
            self.weight,
            cand_ids,
            exact,
            self.top_k,
            H=H,
            BLOCK_H=min(1024, triton.next_power_of_2(H)),
            num_warps=4,
        )
        if self.bias is not None:
            exact = exact + self.bias[cand_ids].float()
        return exact, cand_ids

    def screen_argmax(self, x: torch.Tensor) -> torch.Tensor:
        """Screened greedy argmax token IDs ``[M]`` int64 with BF16 tie-break and NaN safety."""
        exact, cand_ids = self._screen_and_rescore(x)
        # ParallelLMHead.logits() outputs BF16 before any fp32 cast; matching BF16 rounding
        # with lowest-token-id tie-break aligns closely with full BF16 lm_head.
        # Guard NaNs: if max_val is NaN, is_match is all-False, so fall back to cand_ids[:, 0]
        # (guaranteed in [0, vocab_size - 1]) instead of returning an out-of-vocab sentinel.
        scores_bf16 = exact.to(torch.bfloat16)
        max_val = scores_bf16.amax(dim=-1, keepdim=True)
        is_match = scores_bf16 == max_val
        has_match = is_match.any(dim=-1)
        tied_ids = torch.where(is_match, cand_ids, self.vocab_size)
        best_id = tied_ids.amin(dim=-1)
        return torch.where(has_match, best_id, cand_ids[:, 0])

    def screen_topk(self, x: torch.Tensor, k: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 rescoring of shortlisted BF16 rows: ``(vals [M, k] fp32, token_ids [M, k] int64)`` (M in 1..16)."""
        if k < 1 or k > self.top_k:
            raise ValueError(f"k must be in [1, {self.top_k}], got {k}")
        exact, cand_ids = self._screen_and_rescore(x)
        top_vals, pos = torch.topk(exact, k, dim=-1)
        return top_vals, cand_ids.gather(1, pos)
