"""Mistral Large 5 MTP draft: the checkpoint's own ``mtp_layers.0`` block.

The reference drafter runs that block single-stream (no wide residual, no
lightning indexer): ``mtp_norm(mtp_layers.0(mtp_linear(cat(norm_e(emb(next)),
norm_h(h)))))`` under the target's lm head. The block is built with the
target's own ``DecoderLayer`` under single-block args, and the wide-residual
members -- which have no MTP tensors -- are dropped before the state dict.
"""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING

import torch

from freetoken.layers import LinearReplicated, OPList, iter_ops
from freetoken.layers.base import BaseOP
from freetoken.layers.norm import RMSNorm
from freetoken.layers.quantization import finalize_quant
from freetoken.models.config import FullAttentionGroupConfig
from freetoken.utils import torch_dtype

from .model import DecoderLayer
from .weight import iter_mtp_expert_pieces, iter_mtp_weights

if TYPE_CHECKING:
    from typing import Any

    from freetoken.layers.embedding import VocabParallelEmbedding
    from freetoken.models.config import ModelConfig


def draft_config(config: ModelConfig) -> ModelConfig:
    """One full-attention layer with the target's geometry."""
    groups = [g for g in config.attention_groups if isinstance(g, FullAttentionGroupConfig)]
    group = groups[0] if groups else config.default_full_attention_group()
    return dataclasses.replace(
        config,
        num_layers=1,
        attention_groups=(dataclasses.replace(group, layer_ids=(0,)),),
    )


_MTP_CPU_AUTO_VRAM_BYTES = 22 * (1 << 30)  # < 22 GiB (16 GB tier) auto-places MTP on CPU in hybrid/cpu mode


def _resolve_mtp_placement(
    config: Any,
    target_model: Any = None,
    device: torch.device | None = None,
) -> tuple[bool, int]:
    """Resolve ``(mtp_experts_cpu, mtp_offload_slots)`` with VRAM-aware defaults.

    Explicit env settings always take precedence (``0`` or ``1``). When unset or ``auto``,
    ``< 22 GiB`` CUDA GPUs automatically place MTP's 512 routed experts (1.64 GiB) in
    pageable host RAM under ``hybrid``/``cpu`` strategies (freeing VRAM for target cache slots
    and prefill overlap), while ``>= 22 GiB`` GPUs (RTX 4090 / 5090) and pure ``offload`` keep
    fast resident GPU MTP experts.

    Reads the target model's original ``moe_strategy`` first because ``MTPProposer`` wraps the
    draft config with ``with_resident_moe(...)`` (``moe_strategy="fused"``) before calling
    ``load()``.
    """
    raw_cpu = os.environ.get("FREETOKEN_MTP_EXPERTS_CPU", "").strip().lower()
    mtp_offload_slots = int(os.environ.get("FREETOKEN_MTP_OFFLOAD_SLOTS", "0") or "0")
    if mtp_offload_slots < 0:
        raise ValueError(f"FREETOKEN_MTP_OFFLOAD_SLOTS must be >= 0 (got {mtp_offload_slots})")
    if raw_cpu in ("1", "true", "yes", "on"):
        mtp_experts_cpu = True
    elif raw_cpu in ("0", "false", "no", "off"):
        mtp_experts_cpu = False
    elif raw_cpu in ("", "auto"):
        mtp_experts_cpu = False
        target_cfg = getattr(target_model, "config", None)
        strategy = getattr(target_cfg, "moe_strategy", None) or getattr(config, "moe_strategy", None)
        if mtp_offload_slots == 0 and strategy in ("hybrid", "cpu") and torch.cuda.is_available():
            try:
                dev = device if (device is not None and device.type == "cuda") else torch.cuda.current_device()
                total_bytes = int(torch.cuda.get_device_properties(dev).total_memory)
                if 0 < total_bytes < _MTP_CPU_AUTO_VRAM_BYTES:
                    mtp_experts_cpu = True
            except Exception:
                mtp_experts_cpu = False
    else:
        raise ValueError(f"FREETOKEN_MTP_EXPERTS_CPU must be 0, 1, or auto (got {raw_cpu!r})")
    if mtp_experts_cpu and mtp_offload_slots > 0:
        raise ValueError("FREETOKEN_MTP_EXPERTS_CPU=1 and FREETOKEN_MTP_OFFLOAD_SLOTS>0 are mutually exclusive")
    return mtp_experts_cpu, mtp_offload_slots


class MistralLarge5MTPDraft(BaseOP):
    """The next token's hidden from the next token's embedding and the target's hidden."""

    # the draft MTPProposer picks from the target's backends
    attention_backend = None
    supports_output_rows = True
    draft_config = staticmethod(draft_config)

    @staticmethod
    def relay_width(config: ModelConfig) -> int:
        return config.hidden_size

    @staticmethod
    def check_source(path: str, target_path: str) -> None:
        from freetoken.models.gguf.reader import is_gguf_path
        from freetoken.models.loader import safetensors_weight_map

        if is_gguf_path(path):
            raise ValueError(f"the mistral_large5 MTP draft is the trunk's own mtp_layers.0 block, not {path}")
        if os.path.isdir(path) and not any(name.startswith("mtp_layers.") for name in safetensors_weight_map(path)):
            raise ValueError(f"{path} has no mtp_layers.* tensors")

    def __init__(
        self,
        config: Any,
        target_model,
        device: torch.device | None = None,
        placement: tuple[bool, int] | None = None,
    ) -> None:
        args = config.ml5_args
        draft_args = dataclasses.replace(
            args,
            block_mixers=("full_attention",),
            block_ffns=("moe",),
            num_layers=1,
        )
        self.config = draft_config(config)
        mtp_experts_cpu, mtp_offload_slots = (
            placement if placement is not None else _resolve_mtp_placement(config, target_model=target_model, device=device)
        )
        self._mtp_placement = (mtp_experts_cpu, mtp_offload_slots)
        if mtp_experts_cpu:
            layer_cfg = dataclasses.replace(self.config, moe_strategy="cpu", decode_target="cpu")
        elif mtp_offload_slots > 0:
            layer_cfg = dataclasses.replace(self.config, moe_strategy="offload")
        else:
            layer_cfg = self.config
        hidden = args.hidden_size
        self.mtp_linear = LinearReplicated(2 * hidden, hidden, has_bias=False)
        self.mtp_norm_e = RMSNorm(hidden, eps=args.norm_eps)
        self.mtp_norm_h = RMSNorm(hidden, eps=args.norm_eps)
        self.layers = OPList([DecoderLayer(draft_args, 0, layer_cfg, 0, None)])
        layer = self.layers.op_list[0]
        # the block's wide-residual members have no MTP tensors and the single-stream
        # draft path never reads them: drop them so the state dict stays strict
        del layer.attention_connection, layer.ffn_connection, layer.shortcut_moe_reader
        self.mtp_norm = RMSNorm(hidden, eps=args.norm_eps)
        # the target's own module; an underscore name keeps it out of this module's state dict
        self._embed_tokens = target_model.model.embed_tokens

    @classmethod
    def load(cls, config: ModelConfig, target_model, model_path: str, device: torch.device, dtype: torch.dtype) -> MistralLarge5MTPDraft:
        placement = _resolve_mtp_placement(config, target_model=target_model, device=device)
        with torch.device("meta"), torch_dtype(dtype):
            draft = cls(config, target_model, device=device, placement=placement)
        expected = draft.state_dict()
        loaded = {}
        for name, tensor in iter_mtp_weights(model_path, device):
            if name not in expected:
                raise ValueError(f"{model_path}: unexpected MTP tensor {name!r}")
            loaded[name] = tensor.to(device=device, dtype=expected[name].dtype)
        if missing := sorted(set(expected) - set(loaded)):
            raise ValueError(f"{model_path}: MTP tensors missing: {missing}")
        draft.load_state_dict(loaded)
        for module in iter_ops(draft):
            finalize = getattr(module, "_finalize", None)
            if finalize is not None:
                finalize()
        from freetoken.moe.expert_banks import attach_resident_banks, build_expert_banks

        # packed by the layer's own expert method; opt-in FREETOKEN_MTP_EXPERTS_CPU=1 keeps
        # MTP's 512 routed experts (1.64 GiB) in pageable host RAM (0 MiB pinned RAM, 0 GPU slots)
        # executed by the CPU MoE pool, while FREETOKEN_MTP_OFFLOAD_SLOTS>0 uses pinned RAM + GPU cache.
        moe = layer_moe = draft.layers.op_list[0].experts
        mtp_experts_cpu, mtp_offload_slots = draft._mtp_placement
        if mtp_experts_cpu:
            from freetoken.moe.host_banks import HostResidency
            from freetoken.moe.offload_cache import OffloadMoeCache
            from freetoken.utils import init_logger

            banks = build_expert_banks(
                moe.quant_method, 1, iter_mtp_expert_pieces(model_path), device=device, resident=False, pin=False
            )
            mtp_cache = OffloadMoeCache(
                num_layers=1,
                num_experts=moe.num_experts,
                cache_size=1,
                device=device,
                quant_format=banks.quant_format,
                layout=banks.layout,
                decode_target="cpu",
                prefill_overlap=False,
                allow_sublayer=True,
            )
            mtp_cache.cpu_layer_ids = frozenset({0})
            mtp_cache.set_bank_sources(banks.sources, layer_residency=[HostResidency.PAGEABLE.value])
            layer_moe.offload_cache = mtp_cache
            draft._mtp_offload_cache = mtp_cache
            draft._mtp_cpu_layer = layer_moe
            init_logger(__name__).info(
                "mistral_large5 MTP draft experts placed in pageable host RAM for CPU MoE execution "
                "(0 MiB pinned RAM, ~1.64 GiB GPU VRAM freed)"
            )
        elif mtp_offload_slots > 0:
            min_mtp_slots = int(moe.top_k) * 4
            if mtp_offload_slots < min_mtp_slots:
                raise ValueError(
                    f"FREETOKEN_MTP_OFFLOAD_SLOTS={mtp_offload_slots} is smaller than minimum "
                    f"{min_mtp_slots} (top_k={moe.top_k} x 4 simultaneous routes)"
                )
            from freetoken.moe.offload_cache import OffloadMoeCache
            from freetoken.utils import init_logger

            banks = build_expert_banks(
                moe.quant_method, 1, iter_mtp_expert_pieces(model_path), device=device, resident=False
            )
            mtp_cache = OffloadMoeCache(
                num_layers=1,
                num_experts=moe.num_experts,
                cache_size=mtp_offload_slots,
                device=device,
                quant_format=banks.quant_format,
                layout=banks.layout,
                prefill_overlap=False,
                allow_sublayer=True,
            )
            mtp_cache.set_bank_sources(banks.sources)
            layer_moe.offload_cache = mtp_cache
            draft._mtp_offload_cache = mtp_cache
            init_logger(__name__).info(
                "mistral_large5 MTP draft experts offloaded to pinned host RAM (dedicated GPU cache=%d slots)",
                mtp_offload_slots,
            )
        else:
            banks = build_expert_banks(
                moe.quant_method, 1, iter_mtp_expert_pieces(model_path), device=device, resident=True
            )
            attach_resident_banks([layer_moe], banks)
        # not the root: it reaches the target's embedding, which the target finalized already
        finalize_quant(draft.mtp_linear)
        finalize_quant(draft.layers)
        return draft

    @property
    def embed_tokens(self) -> VocabParallelEmbedding:
        return self._embed_tokens

    def forward_hidden(
        self,
        embeds: torch.Tensor,
        prev_hidden: torch.Tensor,
        output_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Draft hidden of each row from the embedding of its token and the hidden of the position before it.

        When ``output_rows`` (1-D int64 device indices into ``0..T-1``) is provided, all ``T`` rows
        still write shifted KV entries; under ``FREETOKEN_MTP_STATE_ONLY_PREFILL=1`` on unquantized
        prefill KV, only ``output_rows`` run Q/attention (returning empty on empty ``output_rows``),
        and the strictly tokenwise FFN/MoE and final norm execute only on ``output_rows``.
        """
        x = self.mtp_linear.forward(
            torch.cat([self.mtp_norm_e.forward(embeds), self.mtp_norm_h.forward(prev_hidden)], dim=-1)
        )
        layer = self.layers.op_list[0]
        assert layer.ffn_norm is not None and layer.shortcut_moe_pre_norm is not None
        # Single-stream pre-norm path: shared FFN reads post-attention residual `s`,
        # while the shortcut routed MoE reads pre-attention `x` (shortcut_moe_pos1).
        from freetoken.core import get_global_ctx
        from .model import _crelu2

        use_state_only = (
            output_rows is not None
            and os.environ.get("FREETOKEN_MTP_STATE_ONLY_PREFILL", "0").strip().lower() in ("1", "true", "yes", "on")
            and hasattr(layer.attention, "forward_prefill_selected")
            and not getattr(layer.attention, "sparse", False)
            and getattr(layer.attention, "indexer", None) is None
        )
        if use_state_only and get_global_ctx().batch.is_prefill:
            attn_out = layer.attention.forward_prefill_selected(layer.attention_norm.forward(x), output_rows)
            if output_rows.numel() == 0:
                return attn_out
            x = x.index_select(0, output_rows)
            s = x + attn_out
            ffn_in = layer.ffn_norm.forward(s)
            shortcut_in = layer.shortcut_moe_pre_norm.forward(x)
            routed, shared = layer._moe_forward(ffn_in, shortcut_in)
            return self.mtp_norm.forward(s + routed + shared)

        if getattr(layer, "_premixer_overlap", False) and not get_global_ctx().batch.is_prefill:
            if output_rows is None:
                shortcut_in = layer.shortcut_moe_pre_norm.forward(x)
                pending_routed = layer._begin_moe_routed(shortcut_in)
                s = x + layer.attention.forward(layer.attention_norm.forward(x))  # type: ignore[call-arg]
            else:
                if output_rows.numel() == 0:
                    s = x + layer.attention.forward(layer.attention_norm.forward(x))  # type: ignore[call-arg]
                    return s.new_empty((0, s.shape[-1]))
                x_sel = x.index_select(0, output_rows)
                shortcut_in = layer.shortcut_moe_pre_norm.forward(x_sel)
                pending_routed = layer._begin_moe_routed(shortcut_in)
                s = x + layer.attention.forward(layer.attention_norm.forward(x))  # type: ignore[call-arg]
                s = s.index_select(0, output_rows)
            ffn_in = layer.ffn_norm.forward(s)
            assert layer.shared_experts is not None
            shared = _crelu2(
                ffn_in, layer.shared_experts, layer.args.activation_tanh_clamp_scale
            )
            routed = layer._finish_moe_routed(pending_routed)
            return self.mtp_norm.forward(s + routed + shared)
        s = x + layer.attention.forward(layer.attention_norm.forward(x))  # type: ignore[call-arg]
        if output_rows is not None:
            if output_rows.numel() == 0:
                return s.new_empty((0, s.shape[-1]))
            s = s.index_select(0, output_rows)
            x = x.index_select(0, output_rows)
        ffn_in = layer.ffn_norm.forward(s)
        shortcut_in = layer.shortcut_moe_pre_norm.forward(x)
        routed, shared = layer._moe_forward(ffn_in, shortcut_in)
        return self.mtp_norm.forward(s + routed + shared)

    def head_input(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden
