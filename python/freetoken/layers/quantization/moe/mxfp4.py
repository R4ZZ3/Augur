"""MXFP4 experts: the standard OCP form (DeepSeek-V4) and the gpt-oss variant with biases."""

from __future__ import annotations

import os

import torch

from ..registry import LayerKind, register_method
from ..scheme import MX_GROUP as GROUP, QuantKind
from .base import BankSpec, ExpertView, fused_piece, is_resident, limit_or_inf, MoEConfig, MoEKernel, MoEMethod

E8M0 = torch.float8_e8m0fnu


class TritonMxfp4MoEKernel(MoEKernel):
    """Standard OCP MXFP4 experts (DeepSeek-V4 / V4.1 ds_fp4): e2m1 pairs + e8m0 scales, no bias;
    W4A8 with the fp8 activation round-trips at the checkpoint's block."""

    name = "triton"
    cpu_format = "ds_fp4"
    supports_inactive_slots = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if cfg.interleaved:
            return "standard MXFP4 kernel reads the concatenated gate|up row order"
        if (cfg.alpha, cfg.beta) != (1.0, 0.0):
            return "standard MXFP4 kernel has no alpha / beta in its swiglu"
        if cfg.act_block is None:
            return "W4A8 ds_fp4 experts need the fp8 activation quant block"
        return self._common_reject(cfg, tp_ok=False, cpu_ok=True, plain_silu_only=False)

    def cpu_options(self, cfg: MoEConfig) -> dict[str, int]:
        assert cfg.act_block is not None  # unusable_reason rejects None before this
        return {"act_block": cfg.act_block}

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.intermediate, cfg.hidden
        return {
            "gate_up": BankSpec((2 * i, h // 2), torch.uint8),
            "gate_up_scale": BankSpec((2 * i, h // GROUP), E8M0),
            "down": BankSpec((h, i // 2), torch.uint8),
            "down_scale": BankSpec((h, i // GROUP), E8M0),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        out["gate_up"].copy_(fused_piece(pieces, "gate_up").view(torch.uint8))
        out["gate_up_scale"].copy_(fused_piece(pieces, "gate_up_scale").view(E8M0))
        out["down"].copy_(pieces["down"].view(torch.uint8))
        out["down_scale"].copy_(pieces["down_scale"].view(E8M0))
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool):
        t = view.tensors
        banks = (t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"])
        limit = limit_or_inf(layer)
        act_block = layer.quant_method.cfg.act_block
        if is_prefill and view.n is not None:
            from freetoken.moe.fused_ds_fp4 import routed_experts_fp4_prefill

            return routed_experts_fp4_prefill(x, topk_ids, topk_weights, *banks, limit, view.n, act_block=act_block)
        from freetoken.moe.fused_ds_fp4 import routed_experts_fp4

        return routed_experts_fp4(x, topk_ids, topk_weights, *banks, limit, act_block=act_block)


class TritonGptossMxfp4MoEKernel(MoEKernel):
    """gpt-oss MXFP4: bias, alpha / limit swiglu, interleaved gate|up rows, transposed split-K banks."""

    name = "triton_gptoss"
    cpu_format = "mxfp4_triton"

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if not cfg.has_bias:
            return "gpt-oss kernel needs the expert biases"
        return None

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        return {
            "gate_up": BankSpec((h // 2, 2 * i), torch.uint8),
            "gate_up_scale": BankSpec((h // GROUP, 2 * i), torch.uint8),
            "gate_up_bias": BankSpec((2 * i,), torch.bfloat16),
            "down": BankSpec((i // 2, h), torch.uint8),
            "down_scale": BankSpec((i // GROUP, h), torch.uint8),
            "down_bias": BankSpec((h,), torch.bfloat16),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        # HF [e, N, K//32, 16] blocks / [e, N, K//32] scales -> split-K layout with N innermost
        def blocks_t(t):
            e, n = t.shape[0], t.shape[1]
            return t.reshape(e, n, -1).permute(0, 2, 1)

        out["gate_up"].copy_(blocks_t(fused_piece(pieces, "gate_up")))
        out["gate_up_scale"].copy_(fused_piece(pieces, "gate_up_scale").permute(0, 2, 1))
        out["gate_up_bias"].copy_(fused_piece(pieces, "gate_up_bias"))
        out["down"].copy_(blocks_t(pieces["down"]))
        out["down_scale"].copy_(pieces["down_scale"].permute(0, 2, 1))
        out["down_bias"].copy_(pieces["down_bias"])
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool):
        from freetoken.moe.fused_mxfp4 import (
            MXFP4_DECODE_MAX_TOKENS,
            run_mxfp4_prefill_experts_t,
            run_mxfp4_splitk_decode_experts,
        )

        t = view.tensors
        # the resident layer picks the split-K decode kernel by token count, not by phase
        decode = x.shape[0] <= MXFP4_DECODE_MAX_TOKENS if is_resident(layer) else not is_prefill
        run = run_mxfp4_splitk_decode_experts if decode else run_mxfp4_prefill_experts_t
        return run(
            x, topk_weights, topk_ids,
            t["gate_up"], t["gate_up_scale"], t["gate_up_bias"], t["down"], t["down_scale"], t["down_bias"],
            top_k=layer.top_k, hidden_act_alpha=float(layer.alpha), swiglu_limit=layer.limit,
        )


def _repack_down_col_torch(src_down: torch.Tensor, h: int, i: int) -> torch.Tensor:
    """Repack MXFP4 down weights [..., H, I//2] -> [..., I, H//2] with 16-split H tiles."""
    orig_ndim = src_down.ndim
    if orig_ndim == 2:
        src = src_down.unsqueeze(0)
    else:
        src = src_down
    e = src.shape[0]
    lo = (src & 0x0F)
    hi = (src >> 4) & 0x0F
    # Unpack [E, H, I] nibbles -> transpose to [E, I, H] -> split H into [H//32, 2, 16]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(e, h, i).transpose(1, 2).contiguous()
    tiles = unpacked.view(e, i, h // 32, 2, 16)
    packed = (tiles[:, :, :, 0, :] | (tiles[:, :, :, 1, :] << 4)).reshape(e, i, h // 2).contiguous()
    return packed.squeeze(0) if orig_ndim == 2 else packed


class ClampedRelu2Mxfp4MoEKernel(MoEKernel):
    """Mistral Large 5 latent experts: the ds_fp4 banks (e2m1 pairs + e8m0 scales, no bias)
    under the clamped relu^2 activation, so neither gated kernel can run them."""
    name = "crelu2"
    cpu_format = "mxfp4_crelu2"
    supports_inactive_slots = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if cfg.activation != "clamped_relu2_no_mul":
            return f"crelu2 kernel only runs the clamped relu^2 experts (got {cfg.activation!r})"
        if cfg.interleaved or (cfg.alpha, cfg.beta) != (1.0, 0.0):
            return "crelu2 kernel has no gate, alpha or beta"
        return self._common_reject(cfg, tp_ok=False, cpu_ok=True, plain_silu_only=False)

    @staticmethod
    def _sparse_wdown_enabled() -> bool:
        return os.environ.get("FREETOKEN_CPU_MOE_SPARSE_WDOWN", "0") == "1"

    @staticmethod
    def _validate_sparse_wdown_dims(h: int, i: int) -> None:
        if h <= 0 or i <= 0 or (h % GROUP) != 0 or (i % GROUP) != 0:
            raise ValueError(
                f"FREETOKEN_CPU_MOE_SPARSE_WDOWN=1 requires positive H and I multiples of {GROUP}, got H={h}, I={i}"
            )
        if i > 65536:
            raise ValueError(
                f"FREETOKEN_CPU_MOE_SPARSE_WDOWN=1 requires I <= 65536 for uint16 channel indices, got I={i}"
            )
        if i == h:
            raise ValueError(
                f"FREETOKEN_CPU_MOE_SPARSE_WDOWN=1 does not support square H == I == {h}"
            )

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.intermediate, cfg.hidden
        if self._sparse_wdown_enabled():
            self._validate_sparse_wdown_dims(h, i)
            return {
                "gate_up": BankSpec((i, h // 2), torch.uint8),
                "gate_up_scale": BankSpec((i, h // GROUP), E8M0),
                "down": BankSpec((i, h // 2), torch.uint8),
                "down_scale": BankSpec((i // GROUP, h), E8M0),
            }
        return {
            "gate_up": BankSpec((i, h // 2), torch.uint8),
            "gate_up_scale": BankSpec((i, h // GROUP), E8M0),
            "down": BankSpec((h, i // 2), torch.uint8),
            "down_scale": BankSpec((h, i // GROUP), E8M0),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        out["gate_up"].copy_(fused_piece(pieces, "gate_up").view(torch.uint8))
        out["gate_up_scale"].copy_(fused_piece(pieces, "gate_up_scale").view(E8M0))
        h, i = int(cfg.hidden), int(cfg.intermediate)
        dst_down = out["down"]
        dst_scale = out["down_scale"]
        col_down = (h > 0 and i > 0 and i != h and tuple(dst_down.shape[-2:]) == (i, h // 2))
        col_scale = (h > 0 and i > 0 and i != h and tuple(dst_scale.shape[-2:]) == (i // GROUP, h))
        if col_down != col_scale:
            raise ValueError(
                f"Inconsistent column-major destination shapes: down={tuple(dst_down.shape)}, "
                f"down_scale={tuple(dst_scale.shape)} for H={h}, I={i}"
            )
        if col_down:
            self._validate_sparse_wdown_dims(h, i)
            src_down = pieces["down"].view(torch.uint8)
            src_scale = pieces["down_scale"].view(torch.uint8)
            if src_down.ndim not in (2, 3):
                raise ValueError(f"Expected 2D or 3D down piece, got shape {tuple(src_down.shape)}")
            if dst_down.ndim != src_down.ndim or src_scale.ndim != src_down.ndim or dst_scale.ndim != src_down.ndim:
                raise ValueError(
                    f"Rank mismatch in column-major pack: src_down={tuple(src_down.shape)}, "
                    f"dst_down={tuple(dst_down.shape)}, src_scale={tuple(src_scale.shape)}, "
                    f"dst_scale={tuple(dst_scale.shape)}"
                )
            prefix = (int(src_down.shape[0]),) if src_down.ndim == 3 else ()
            e_cnt = int(src_down.shape[0]) if src_down.ndim == 3 else 1
            if e_cnt <= 0:
                raise ValueError(f"Expected positive expert count, got {e_cnt}")
            if tuple(src_down.shape) != prefix + (h, i // 2):
                raise ValueError(
                    f"Malformed src down shape {tuple(src_down.shape)} (expected {prefix + (h, i // 2)})"
                )
            if tuple(dst_down.shape) != prefix + (i, h // 2):
                raise ValueError(
                    f"Malformed dst down shape {tuple(dst_down.shape)} (expected {prefix + (i, h // 2)})"
                )
            if tuple(src_scale.shape) != prefix + (h, i // GROUP):
                raise ValueError(
                    f"Malformed src down_scale shape {tuple(src_scale.shape)} (expected {prefix + (h, i // GROUP)})"
                )
            if tuple(dst_scale.shape) != prefix + (i // GROUP, h):
                raise ValueError(
                    f"Malformed dst down_scale shape {tuple(dst_scale.shape)} (expected {prefix + (i // GROUP, h)})"
                )
            src_down_c = src_down.contiguous()
            if src_down_c.device.type == "cpu" and dst_down.device.type == "cpu" and dst_down.is_contiguous():
                try:
                    from freetoken.kernel import _cpu_moe
                except ImportError:
                    _cpu_moe = None
                if _cpu_moe is not None and getattr(_cpu_moe, "supports_mxfp4_down_col", lambda: False)():
                    _cpu_moe.repack_mxfp4_down_col(
                        src_down_c.numpy(), dst_down.view(torch.uint8).numpy(), e_cnt, h, i
                    )
                else:
                    dst_down.copy_(_repack_down_col_torch(src_down_c, h, i))
            else:
                dst_down.copy_(_repack_down_col_torch(src_down_c, h, i).to(dst_down.device))
            dst_scale.copy_(src_scale.transpose(-1, -2).contiguous().view(E8M0))
        else:
            dst_down.copy_(pieces["down"].view(torch.uint8))
            dst_scale.copy_(pieces["down_scale"].view(E8M0))
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool):
        t = view.tensors
        # Whole-layer prefill passes direct torch.topk router indices in [0, num_experts) with
        # view.slots is None and view.n == layer.num_experts; skipping host .item() bounds syncs
        # preserves async double-buffered prefill overlap across layers once bank capacities are
        # verified in Python to cover view.n.
        trusted_prefill = (
            is_prefill
            and view.slots is None
            and view.n is not None
            and getattr(layer, "num_experts", None) is not None
            and int(view.n) == int(layer.num_experts)
        )
        if trusted_prefill:
            bank_caps = (
                int(t["gate_up"].shape[0]),
                int(t["gate_up_scale"].shape[0]),
                int(t["down"].shape[0]),
                int(t["down_scale"].shape[0]),
            )
            if int(view.n) <= 0 or int(view.n) > min(bank_caps) or len(set(bank_caps)) != 1:
                raise ValueError(
                    f"invalid bank capacities {bank_caps} for whole-layer prefill view.n={view.n}"
                )
        if (
            is_prefill
            and view.n is not None
            and os.environ.get("FREETOKEN_CRELU2_GROUPED_PREFILL", "0") == "1"
        ):
            from freetoken.moe.fused_crelu2 import routed_experts_crelu2_prefill

            return routed_experts_crelu2_prefill(
                x, topk_ids, topk_weights,
                t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"],
                limit_or_inf(layer), view.n,
                _validated_nonneg=trusted_prefill,
            )
        from freetoken.moe.fused_crelu2 import routed_experts_crelu2

        return routed_experts_crelu2(
            x, topk_ids, topk_weights,
            t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"],
            limit_or_inf(layer), is_prefill=is_prefill,
            _validated_allow_inactive=(False if trusted_prefill else None),
            _validated_num_experts=(int(view.n) if trusted_prefill else None),
        )

    def apply_split(self, layer, x, topk_weights, topk_ids, view: ExpertView, resident: torch.Tensor, join):
        from freetoken.moe.fused_crelu2 import routed_experts_crelu2_split
        t = view.tensors
        return routed_experts_crelu2_split(
            x, topk_ids, topk_weights,
            t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"],
            limit_or_inf(layer), resident, join,
        )


@register_method(QuantKind.MXFP4, LayerKind.MOE)
class Mxfp4MoEMethod(MoEMethod):
    candidates = (ClampedRelu2Mxfp4MoEKernel, TritonMxfp4MoEKernel, TritonGptossMxfp4MoEKernel)
