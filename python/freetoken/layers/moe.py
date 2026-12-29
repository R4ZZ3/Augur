import os
from typing import TYPE_CHECKING, Iterator, Tuple

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.moe import is_offload_moe_strategy
from freetoken.moe.fused import fused_topk
from freetoken.moe.offload_cache import OffloadMoeCache


from .base import BaseOP
from .quantization import ExpertView, LayerKind, QuantConfig, quant_method_for

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

# Router decision (topk_weights[float32], topk_ids[int32]) for models whose router
# is computed outside the MoE layer. Such models call ``routed_forward`` with a
# precomputed routing instead of going through the generic softmax+top-k path.
TopK = Tuple[torch.Tensor, torch.Tensor]

# Hybrid decode overlaps the CPU overflow GEMV behind the GPU PCIe fetch + GEMM by
# default. Set FREETOKEN_HYBRID_OVERLAP=0 to force the serial path (CPU sync before the
# GPU work) -- a measurement-only escape hatch to A/B the overlap benefit.
_HYBRID_OVERLAP = os.getenv("FREETOKEN_HYBRID_OVERLAP", "1") != "0"

# EXP538 (research, off by default): compute the resident routes while the demand copy runs, then
# the missing routes after it. FP8 block experts on the Triton kernel, with decode hooks that can
# split their copy (DecodeHooks.begin_copy: the striped demand copy, with or without the expert
# predictor). The output is bit-identical to the one-pass GEMM.
_OVERLAP_RESIDENT = os.getenv("FREETOKEN_OVERLAP_RESIDENT", "0") == "1"


class MoELayer(BaseOP):
    """Resident routed experts.

    The expert format comes from ``quant_method`` (declared by ``create_weights``, run by
    ``apply``); without a ``quant_config`` the experts are plain bf16. The gated activation is
    ``act(clamp(g, limit) * alpha) * (clamp(u) + beta)`` with ``interleaved`` gate|up rows
    for gpt-oss."""

    quant_layer_kind = LayerKind.MOE

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        allocate_experts: bool = True,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        layer_id: int | None = None,
        strategy: str = "resident",
        decode_target: str = "gpu",
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self._comm = DistributedCommunicator()

        tp_info = get_tp_info()
        self.tp_rank = tp_info.rank
        self.tp_size = tp_size = tp_info.size
        self.renormalize = renormalize
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.alpha = alpha
        self.beta = beta
        self.limit = limit
        self.interleaved = interleaved
        self.has_bias = has_bias
        self.layer_id = layer_id
        self.strategy = strategy
        self.decode_target = decode_target
        self.prefix = prefix
        self.quant_method = quant_method_for(quant_config, self, prefix)
        if allocate_experts:
            self.quant_method.create_weights(self)

    def finalize(self) -> None:
        self.quant_method.finalize(self)

    def _maybe_all_reduce(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            return self._comm.all_reduce(hidden_states)
        return hidden_states

    def _resident_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, self.quant_method.resident_view(self),
            layer=self, is_prefill=get_global_ctx().batch.is_prefill,
        )

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        observe_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        Same name and shape as ``OffloadMoELayer.routed_forward`` so a model with
        its own router calls ``experts.routed_forward(...)`` without knowing whether
        the experts are resident or offloaded. The shared contract is the offload
        one: ``topk_ids`` must be safe to mutate in place (the offload decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.
        The resident path does not mutate it today, but callers must not rely on
        that.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        """
        out = self._resident_gemm(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out)

    def begin_decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        observe_hidden: torch.Tensor | None = None,
    ):
        """Split-phase decode hook (resident fallback): defers GEMM to ``finish_decode_routed``."""
        return ("resident", hidden_states, topk_weights, topk_ids)

    def finish_decode_routed(self, handle) -> torch.Tensor:
        kind, hidden_states, topk_weights, topk_ids = handle
        assert kind == "resident"
        return self._maybe_all_reduce(self._resident_gemm(hidden_states, topk_weights, topk_ids))

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self._maybe_all_reduce(self._resident_gemm(hidden_states, topk_weights, topk_ids))


class OffloadMoELayer(MoELayer):
    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        strategy: str = "offload",
        decode_target: str = "gpu",
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            renormalize=renormalize,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            allocate_experts=False,
            alpha=alpha,
            beta=beta,
            limit=limit,
            interleaved=interleaved,
            has_bias=has_bias,
            layer_id=layer_id,
            strategy=strategy,
            decode_target=decode_target,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.offload_cache: OffloadMoeCache | None = None

    @property
    def skips_inactive_slots(self) -> bool:
        return self.quant_method.kernel.supports_inactive_slots

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            final_hidden_states = self.prefill_forward(hidden_states, router_logits)
        else:
            final_hidden_states = self.decode_forward(hidden_states, router_logits)
        return self._maybe_all_reduce(final_hidden_states)

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        observe_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        The entry point for models whose router does not fit ``fused_topk`` (sigmoid
        scores, selection bias, group-limited top-k, ...); identical to ``forward``
        past the router. ``topk_ids`` must be safe to mutate in place (decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        """
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            out = self._prefill_routed(hidden_states, topk_weights, topk_ids)
        else:
            out = self._decode_routed(hidden_states, topk_weights, topk_ids, router_logits, observe_hidden)
        return self._maybe_all_reduce(out)

    def decode_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self._decode_routed(hidden_states, topk_weights, topk_ids, router_logits)

    def prefill_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self._prefill_routed(hidden_states, topk_weights, topk_ids)

    # ------------------------------------------------------------------
    # Data movement -- one decision tree for every quant format (the banks
    # registry makes the cache machinery bank-count agnostic). Decode loads
    # on demand; prefill streams whole layers, double-buffered when overlap
    # is enabled. The kernels only ever see bank views plus row indices;
    # which kernel runs is decided afterwards, in ``_expert_gemm``.
    # ------------------------------------------------------------------

    def _decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        observe_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """On-demand load: ``ensure_experts`` rewrites ``topk_ids`` into cache slot
        ids in place (loading missing experts), then the GEMM reads the full slot
        cache. All device-side with fixed shapes, so the decode call is CUDA-graph
        capturable.

        For ``decode_target == "cpu"`` the experts are instead computed on the CPU
        (high RAM bandwidth) straight from the host banks: ship hidden/routing to
        pinned host memory, run the GEMV on the worker pool via host nodes, ship the
        result back. The GPU slot cache is untouched (topk_ids keep their raw expert
        ids), so no ``ensure_experts``/``copy_missing`` here."""
        cache = self.offload_cache
        assert cache is not None
        if cache.is_cpu_layer(self.layer_id):
            executor = cache.cpu_executor
            assert executor is not None, "CPU MoE executor was not initialized"
            exec_layer_id = self.layer_id + getattr(cache, "cpu_exec_layer_offset", 0)
            return executor.decode(exec_layer_id, hidden_states, topk_weights, topk_ids)
        hooks = cache.decode_hooks
        if hooks is not None:
            hooks.observe(self.layer_id, observe_hidden if observe_hidden is not None else hidden_states, router_logits, topk_ids)
        if cache.decode_target == "hybrid":
            return self._decode_hybrid(cache, hidden_states, topk_weights, topk_ids)
        if _OVERLAP_RESIDENT:
            return self._decode_overlap(cache, hooks, hidden_states, topk_weights, topk_ids)
        cache.ensure_experts(self.layer_id, topk_ids)
        if hooks is None or not hooks.copy_missing(cache, self.layer_id):
            cache.copy_missing()
        return self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )

    def _decode_hybrid(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Hybrid decode: GPU computes cache hits + <=K freshly-fetched experts, the CPU
        computes the overflow misses, overlapped, then the partials merge.

        The CPU pool is kicked off (``decode_submit``) before the GPU PCIe fetch + GEMM so
        the CPU overflow GEMV runs concurrently with the GPU work. Capture-safe: the
        routing split runs inside the hybrid ensure kernel and the CPU submit/sync are host nodes.
        Each route is computed exactly once -- CPU-assigned routes reach the GPU as slot -1 with
        weight 0 (a kernel with ``supports_inactive_slots`` skips them without a read; any other reads
        slot 0, whose storage is a payload or the bank's zero fill) and the CPU ids are -1 for
        GPU-assigned routes (the C++ kernel skips id<0).
        """
        executor = cache.cpu_executor
        assert executor is not None, "CPU MoE executor was not initialized"
        # the kernel reads every route's slot: give the inactive ones slot 0, which holds a
        # complete payload or the bank's zero fill (never uninitialized storage), times weight 0
        # with several quants this holds only because the cache zeroes its staging area after prefill
        clamp = not self.skips_inactive_slots
        hooks = cache.decode_hooks
        kernel = self.quant_method.kernel
        _has_split = hasattr(kernel, "apply_split") or (
            type(self.quant_method).__name__ == "Fp8BlockMoEMethod"
            and type(kernel).__name__ == "TritonFp8BlockMoEKernel"
            and not self.apply_router_weight_on_input
        )
        if hooks is not None and _OVERLAP_RESIDENT and _HYBRID_OVERLAP and _has_split:
            resident = (cache.slot_for_id[self.layer_id].index_select(0, topk_ids.reshape(-1)) >= 0).to(torch.int32)
            pending_pf = hooks.prefetch_pending(self.layer_id, topk_ids) if hasattr(hooks, "prefetch_pending") else None
            if pending_pf is not None:
                resident = resident * pending_pf
            gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, clamp=clamp)
            if getattr(hooks, "conf_stop", 0.0) > 0.0 and cpu_ids.shape[0] == hooks.rows:
                cpu_ids = torch.where(hooks._row_idx < hooks.active_rows, cpu_ids, -1)
            # 3-way overlap: CPU cold misses + PCIe hot fetches + GPU Pass-1 resident GEMM all run concurrently.
            pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)
            finish = hooks.begin_copy(cache, self.layer_id)
            if finish is not None:
                kernel = self.quant_method.kernel
                if hasattr(kernel, "apply_split"):
                    from freetoken.moe.legacy_format import canonical_role

                    t = {canonical_role(name): v for name, v in zip(cache.bank_schema, cache.pool_bank_views(self.layer_id))}
                    view = ExpertView(t, None, cache.alphas_for_slots(self.layer_id))
                    gpu_out = kernel.apply_split(self, hidden_states, gpu_w, gpu_slots, view, resident, finish)
                    return executor.decode_sync(pending, add_to=gpu_out)
                from freetoken.kernel.triton.fp8_blockscale_moe import fused_experts_decode_fp8_blockscale_split
                from freetoken.layers.quantization.moe.base import limit_or_inf
                from freetoken.moe.legacy_format import canonical_role

                t = {canonical_role(name): v for name, v in zip(cache.bank_schema, cache.pool_bank_views(self.layer_id))}
                gpu_out = fused_experts_decode_fp8_blockscale_split(
                    hidden_states, t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"],
                    gpu_w, gpu_slots, resident, finish, self.activation, float(self.alpha), limit_or_inf(self),
                )
                return executor.decode_sync(pending, add_to=gpu_out)
            # Fallback if hook returned None (e.g. multi-pool)
            if not hooks.copy_missing(cache, self.layer_id):
                cache.copy_missing()
            gpu_routed = self._expert_gemm(
                cache, hidden_states, gpu_w, gpu_slots,
                views=cache.pool_bank_views(self.layer_id), n=None,
                alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
            )
            return executor.decode_sync(pending, add_to=gpu_routed)
        gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, clamp=clamp)
        if hooks is not None and getattr(hooks, "conf_stop", 0.0) > 0.0 and cpu_ids.shape[0] == hooks.rows:
            cpu_ids = torch.where(hooks._row_idx < hooks.active_rows, cpu_ids, -1)
        pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)

        # Measurement knob: FREETOKEN_HYBRID_OVERLAP=0 syncs the CPU pool *before* the
        # PCIe fetch + GPU GEMM, serializing the two so an A/B isolates the overlap win.
        cpu_routed_early = (
            executor.decode_sync(pending) if not _HYBRID_OVERLAP else None
        )

        if hooks is None or not hooks.copy_missing(cache, self.layer_id):
            cache.copy_missing()
        gpu_routed = self._expert_gemm(
            cache,
            hidden_states,
            gpu_w,
            gpu_slots,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )
        if not _HYBRID_OVERLAP:
            return gpu_routed + cpu_routed_early
        return executor.decode_sync(pending, add_to=gpu_routed)

    @staticmethod
    def _hooks_can_split(hooks) -> bool:
        return hooks is not None and bool(getattr(hooks, "supports_split_copy", False))

    def begin_decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        observe_hidden: torch.Tensor | None = None,
    ):
        """Kick off asynchronous CPU MoE and/or PCIe demand-copy work early so callers
        (e.g. Mistral Large 5 pre-mixer shortcut MoE) can overlap independent GPU mixer
        and shared-expert compute before calling ``finish_decode_routed``.

        Bit-exact with ``_decode_routed``: executes identical ensure/observe/submit/copy
        and GEMM kernels in identical order, only hoisting async CPU + PCIe launches.
        """
        cache = self.offload_cache
        assert cache is not None
        if cache.is_cpu_layer(self.layer_id):
            executor = cache.cpu_executor
            assert executor is not None, "CPU MoE executor was not initialized"
            exec_layer_id = self.layer_id + getattr(cache, "cpu_exec_layer_offset", 0)
            pending = executor.decode_submit(exec_layer_id, hidden_states, topk_weights, topk_ids)
            return ("cpu", executor, pending, hidden_states, topk_weights, topk_ids)

        hooks = cache.decode_hooks
        can_split = self._hooks_can_split(hooks)
        if hooks is not None:
            hooks.observe(self.layer_id, observe_hidden if observe_hidden is not None else hidden_states, router_logits, topk_ids)

        if cache.decode_target == "hybrid":
            executor = cache.cpu_executor
            assert executor is not None, "CPU MoE executor was not initialized"
            clamp = not self.skips_inactive_slots
            kernel = self.quant_method.kernel
            _has_split = hasattr(kernel, "apply_split") or (
                type(self.quant_method).__name__ == "Fp8BlockMoEMethod"
                and type(kernel).__name__ == "TritonFp8BlockMoEKernel"
                and not self.apply_router_weight_on_input
            )
            if can_split and _OVERLAP_RESIDENT and _HYBRID_OVERLAP and _has_split:
                resident = (cache.slot_for_id[self.layer_id].index_select(0, topk_ids.reshape(-1)) >= 0).to(torch.int32)
                pending_pf = hooks.prefetch_pending(self.layer_id, topk_ids) if hasattr(hooks, "prefetch_pending") else None
                if pending_pf is not None:
                    resident = resident * pending_pf
                gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, clamp=clamp)
                if getattr(hooks, "conf_stop", 0.0) > 0.0 and cpu_ids.shape[0] == hooks.rows:
                    cpu_ids = torch.where(hooks._row_idx < hooks.active_rows, cpu_ids, -1)
                pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)
                finish = hooks.begin_copy(cache, self.layer_id)
                return ("hybrid_3way", cache, executor, hooks, hidden_states, gpu_w, gpu_slots, resident, pending, finish)
            gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, clamp=clamp)
            if hooks is not None and getattr(hooks, "conf_stop", 0.0) > 0.0 and cpu_ids.shape[0] == hooks.rows:
                cpu_ids = torch.where(hooks._row_idx < hooks.active_rows, cpu_ids, -1)
            pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)
            finish = hooks.begin_copy(cache, self.layer_id) if (can_split and _HYBRID_OVERLAP) else None
            return ("hybrid_2way", cache, executor, hooks, hidden_states, gpu_w, gpu_slots, pending, finish)

        # Pure GPU offload (decode_target == "gpu"): start async PCIe copy early only when hooks support split copy.
        if _OVERLAP_RESIDENT and can_split:
            resident = (cache.slot_for_id[self.layer_id].index_select(0, topk_ids.reshape(-1)) >= 0).to(torch.int32)
            pending_pf = hooks.prefetch_pending(self.layer_id, topk_ids) if hasattr(hooks, "prefetch_pending") else None
            if pending_pf is not None:
                resident = resident * pending_pf
            cache.ensure_experts(self.layer_id, topk_ids)
            finish = hooks.begin_copy(cache, self.layer_id)
            return ("gpu_overlap", cache, hooks, hidden_states, topk_weights, topk_ids, resident, finish)

        cache.ensure_experts(self.layer_id, topk_ids)
        finish = hooks.begin_copy(cache, self.layer_id) if can_split else None
        return ("gpu_sync", cache, hooks, hidden_states, topk_weights, topk_ids, finish)

    def finish_decode_routed(self, handle) -> torch.Tensor:
        kind = handle[0]
        if kind == "cpu":
            _, executor, pending, _h, _w, _ids = handle
            return self._maybe_all_reduce(executor.decode_sync(pending))

        if kind == "hybrid_3way":
            _, cache, executor, hooks, hidden_states, gpu_w, gpu_slots, resident, pending, finish = handle
            if finish is not None:
                kernel = self.quant_method.kernel
                if hasattr(kernel, "apply_split"):
                    from freetoken.moe.legacy_format import canonical_role

                    t = {canonical_role(name): v for name, v in zip(cache.bank_schema, cache.pool_bank_views(self.layer_id))}
                    view = ExpertView(t, None, cache.alphas_for_slots(self.layer_id))
                    gpu_out = kernel.apply_split(self, hidden_states, gpu_w, gpu_slots, view, resident, finish)
                    return self._maybe_all_reduce(executor.decode_sync(pending, add_to=gpu_out))
                from freetoken.kernel.triton.fp8_blockscale_moe import fused_experts_decode_fp8_blockscale_split
                from freetoken.layers.quantization.moe.base import limit_or_inf
                from freetoken.moe.legacy_format import canonical_role

                t = {canonical_role(name): v for name, v in zip(cache.bank_schema, cache.pool_bank_views(self.layer_id))}
                gpu_out = fused_experts_decode_fp8_blockscale_split(
                    hidden_states, t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"],
                    gpu_w, gpu_slots, resident, finish, self.activation, float(self.alpha), limit_or_inf(self),
                )
                return self._maybe_all_reduce(executor.decode_sync(pending, add_to=gpu_out))
            if not hooks.copy_missing(cache, self.layer_id):
                cache.copy_missing()
            gpu_routed = self._expert_gemm(
                cache, hidden_states, gpu_w, gpu_slots,
                views=cache.pool_bank_views(self.layer_id), n=None,
                alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
            )
            return self._maybe_all_reduce(executor.decode_sync(pending, add_to=gpu_routed))

        if kind == "hybrid_2way":
            _, cache, executor, hooks, hidden_states, gpu_w, gpu_slots, pending, finish = handle
            cpu_routed_early = executor.decode_sync(pending) if not _HYBRID_OVERLAP else None
            if finish is not None:
                finish()
            elif hooks is None or not hooks.copy_missing(cache, self.layer_id):
                cache.copy_missing()
            gpu_routed = self._expert_gemm(
                cache, hidden_states, gpu_w, gpu_slots,
                views=cache.pool_bank_views(self.layer_id), n=None,
                alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
            )
            if not _HYBRID_OVERLAP:
                return self._maybe_all_reduce(gpu_routed + cpu_routed_early)
            return self._maybe_all_reduce(executor.decode_sync(pending, add_to=gpu_routed))

        if kind == "gpu_overlap":
            _, cache, hooks, hidden_states, topk_weights, topk_ids, resident, finish = handle
            if finish is not None:
                kernel = self.quant_method.kernel
                if hasattr(kernel, "apply_split"):
                    from freetoken.moe.legacy_format import canonical_role

                    t = {canonical_role(name): v for name, v in zip(cache.bank_schema, cache.pool_bank_views(self.layer_id))}
                    view = ExpertView(t, None, cache.alphas_for_slots(self.layer_id))
                    return self._maybe_all_reduce(
                        kernel.apply_split(self, hidden_states, topk_weights, topk_ids, view, resident, finish)
                    )
                finish()
            elif hooks is None or not hooks.copy_missing(cache, self.layer_id):
                cache.copy_missing()
            return self._maybe_all_reduce(
                self._expert_gemm(
                    cache, hidden_states, topk_weights, topk_ids,
                    views=cache.pool_bank_views(self.layer_id), n=None,
                    alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
                )
            )

        if kind == "gpu_sync":
            _, cache, hooks, hidden_states, topk_weights, topk_ids, finish = handle
            if finish is not None:
                finish()
            elif hooks is None or not hooks.copy_missing(cache, self.layer_id):
                cache.copy_missing()
            return self._maybe_all_reduce(
                self._expert_gemm(
                    cache, hidden_states, topk_weights, topk_ids,
                    views=cache.pool_bank_views(self.layer_id), n=None,
                    alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
                )
            )

        raise ValueError(f"Unknown decode_routed handle kind: {kind!r}")

    def _prefill_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill movement: stream whole layers -- double-buffered behind the
        previous layer's GEMMs when ``prefill_overlap`` is on, else a synchronous
        ``materialize_layer``. In both, position == expert id, so the routing ids
        pass through unmapped."""
        cache = self.offload_cache
        assert cache is not None
        sparse_env = os.environ.get("FREETOKEN_SPARSE_PREFILL", "1") != "0"
        sparse_max_t = int(os.environ.get("FREETOKEN_SPARSE_PREFILL_MAX_T", "128"))
        if (
            cache.prefill_overlap
            and sparse_env
            and self.quant_method.kernel.name == "crelu2"
            and self.layer_id not in cache._unpinned_layers
            and len(getattr(cache, "pool_sizes", [cache.cache_size])) == 1
            and cache.cache_size >= self.num_experts
            and hidden_states.shape[0] <= sparse_max_t
        ):
            # Single-pool only: all layers share the same batch token count T and pool capacity
            # (>= num_experts), so T <= 128 routes cleanly through sparse prefill without touching
            # overlap buffers; multi-pool caches stay on normal double-buffered staging.
            return self._prefill_sparse(cache, hidden_states, topk_weights, topk_ids)
        step = cache.prefill_step(self.layer_id)
        if cache.prefill_overlap:
            views = self._wait_prefill_overlap(cache, step)
            out = self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=views,
                n=self.num_experts,
                alphas=cache.alphas_for_layer(self.layer_id),
                is_prefill=True,
            )
            cache.release_prefill_layer(self.layer_id, step)
            return out
        # Token-sparse demand-copy prefill: when prefill_overlap is off, avoid copying all
        # num_experts on short/medium prompts (or sub-layer offloaded caches like MTP).
        if cache.cache_size < self.num_experts:
            if callable(getattr(cache, "is_cpu_layer", None)) and cache.is_cpu_layer(self.layer_id):
                T = hidden_states.shape[0]
                donor = getattr(cache, "_prefill_donor_cache", None)
                if T > 16 and donor is not None and donor._stage_fits(1):
                    stage_views = donor.stage_views(0, 0)
                    cache_schema = getattr(cache, "bank_schema", None)
                    donor_schema = getattr(donor, "bank_schema", None)
                    donor_ok = (
                        (cache_schema is None or donor_schema is None or tuple(cache_schema) == tuple(donor_schema))
                        and len(cache.banks) == len(stage_views)
                        and all(
                            per_layer[self.layer_id].shape == view.shape
                            and per_layer[self.layer_id].dtype == view.dtype
                            for (per_layer, _), view in zip(cache.banks, stage_views)
                        )
                    )
                    if donor_ok:
                        if donor.prefill_copy_stream is not None:
                            torch.cuda.current_stream(donor.device).wait_stream(donor.prefill_copy_stream)
                        donor._invalidate_prefill_buffer(0, 0)
                        donor._prefill_buffer_layer[0] = None
                        donor._prefill_buffer_released[0] = True
                        for (per_layer, _), view in zip(cache.banks, stage_views):
                            if view.numel() == 0:
                                continue
                            view.copy_(per_layer[self.layer_id])
                        return self._expert_gemm(
                            cache,
                            hidden_states,
                            topk_weights,
                            topk_ids,
                            views=stage_views,
                            n=self.num_experts,
                            alphas=None,
                            is_prefill=True,
                        )
                executor = cache.cpu_executor
                assert executor is not None, "CPU MoE executor was not initialized"
                exec_layer_id = self.layer_id + getattr(cache, "cpu_exec_layer_offset", 0)
                step_t = max(1, executor.max_tokens)
                if T <= step_t:
                    return executor.decode(exec_layer_id, hidden_states, topk_weights, topk_ids)
                outs = [
                    executor.decode(
                        exec_layer_id,
                        hidden_states[s : s + step_t],
                        topk_weights[s : s + step_t],
                        topk_ids[s : s + step_t],
                    )
                    for s in range(0, T, step_t)
                ]
                return torch.cat(outs, dim=0)
            return self._prefill_sparse(cache, hidden_states, topk_weights, topk_ids)
        pool_cap = cache.pool_slots(self.layer_id) if callable(getattr(cache, "pool_slots", None)) else cache.cache_size
        if (
            sparse_env
            and self.quant_method.kernel.name == "crelu2"
            and self.layer_id not in cache._unpinned_layers
            and pool_cap >= self.top_k
            and hidden_states.shape[0] <= 256
        ):
            uniq_n = int(torch.unique(topk_ids).numel())
            if uniq_n <= int(self.num_experts * 0.85):
                return self._prefill_sparse(cache, hidden_states, topk_weights, topk_ids)
        try:
            cache.materialize_layer(self.layer_id)
            cache.copy_missing()
            out = self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=cache.stage_views(self.layer_id, 0),
                n=self.num_experts,
                alphas=cache.alphas_for_layer(self.layer_id),
                is_prefill=True,
            )
            cache.release_prefill_layer(self.layer_id, step)
            return out
        finally:
            self._invalidate_decode_scratch_slots(cache, cache.learned_evict)

    def _invalidate_decode_scratch_slots(self, cache: OffloadMoeCache, learned) -> None:
        """Clear any experts registered in non-evicting decode scratch slots [usable:]
        so decode Pass 1 never reads a scratch slot while begin_copy overwrites it."""
        if learned is None:
            return
        id_of_slot, usage = cache.pool_state(self.layer_id)
        total_slots = int(id_of_slot.numel())
        if learned._usable_slots is not None and learned._pool_of_layer is not None:
            usable = int(learned._usable_slots[learned._pool_of_layer[self.layer_id]])
        else:
            sc = min(max(0, int(getattr(learned, "scratch_slots", 0))), max(0, total_slots - 16))
            usable = total_slots - sc
        if usable < total_slots:
            scratch_owners = id_of_slot[usable:]
            valid_m = scratch_owners >= 0
            if bool(valid_m.any()):
                cache.slot_for_id.view(-1).index_fill_(0, scratch_owners[valid_m].long(), -1)
            scratch_owners.fill_(-1)
            usage[usable:].zero_()

    def _prefill_sparse(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Demand-copy only active unique experts during prefill (lossless for crelu2; also
        supports sub-layer caches where cache_size < num_experts by chunking tokens safely).
        Deduplicating via torch.unique keeps ensure_experts query length <= 512 (well under
        Triton's 1M numel limit for the BLOCK_K x BLOCK_K dedup matrix)."""
        T = hidden_states.shape[0]
        pool_cap = cache.pool_slots(self.layer_id) if callable(getattr(cache, "pool_slots", None)) else cache.cache_size
        max_q = min(pool_cap, 512)
        assert max_q >= self.top_k, f"_prefill_sparse pool capacity {pool_cap} < top_k {self.top_k}"
        prev_learned = cache.learned_evict
        cache.learned_evict = None
        try:
            uniq, inv = torch.unique(topk_ids, return_inverse=True)
            if int(uniq.numel()) <= max_q:
                uniq_slots = uniq.to(torch.int32).unsqueeze(0).contiguous()
                cache.ensure_experts(self.layer_id, uniq_slots)
                cache.copy_missing()
                ids_slot = uniq_slots[0][inv].contiguous()
                return self._expert_gemm(
                    cache,
                    hidden_states,
                    topk_weights,
                    ids_slot,
                    views=cache.pool_bank_views(self.layer_id),
                    n=None,
                    alphas=cache.alphas_for_slots(self.layer_id),
                    is_prefill=False,
                )
            chunk_t = max(1, max_q // self.top_k)
            outs = []
            for s in range(0, T, chunk_t):
                e = min(T, s + chunk_t)
                u_c, inv_c = torch.unique(topk_ids[s:e], return_inverse=True)
                u_slots = u_c.to(torch.int32).unsqueeze(0).contiguous()
                cache.ensure_experts(self.layer_id, u_slots)
                cache.copy_missing()
                ids_slot = u_slots[0][inv_c].contiguous()
                outs.append(
                    self._expert_gemm(
                        cache,
                        hidden_states[s:e],
                        topk_weights[s:e],
                        ids_slot,
                        views=cache.pool_bank_views(self.layer_id),
                        n=None,
                        alphas=cache.alphas_for_slots(self.layer_id),
                        is_prefill=False,
                    )
                )
            return torch.cat(outs, dim=0)
        finally:
            try:
                self._invalidate_decode_scratch_slots(cache, prev_learned)
            finally:
                cache.learned_evict = prev_learned

    def _wait_prefill_overlap(self, cache: OffloadMoeCache, step: int) -> tuple[torch.Tensor, ...]:
        """Double-buffer choreography for this layer's overlap prefill: kick off the
        next layer's full-layer H2D copy, then return this layer's bank views (in
        bank registration order; buffer position == expert id, so routing ids pass
        through unmapped). The caller runs ``release_prefill_layer`` after its GEMMs.
        """
        cache.prefetch_prefill_layer(self.layer_id, step)
        cache.prefetch_prefill_layer(cache.next_prefill_layer(step), step + 1)
        return cache.wait_prefill_layer(self.layer_id, step)

    # ------------------------------------------------------------------
    # Kernel dispatch: ``views`` are the bank tensors the movement step produced (in bank registration order) and ``topk_ids`` already index their rows.
    # ------------------------------------------------------------------

    def _decode_overlap(self, cache: OffloadMoeCache, hooks, hidden_states: torch.Tensor,
                        topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        """The decode GPU path with FREETOKEN_OVERLAP_RESIDENT=1 (EXP538).

        The residency mask is read from the slot map before this layer's ensure_experts: a route
        is resident when its expert holds a cache slot before the copy is planned. A route served
        from a predictor stage slot is not resident (the stage-to-slot copy is part of the demand
        copy), so it runs in pass 2. ensure_experts stamps every hit of this layer with the new
        clock and never evicts a stamped slot (lru_ensure and learned_ensure alike), so the copy
        never writes a slot that pass 1 reads.
        """
        method = self.quant_method
        has_split = hasattr(method.kernel, "apply_split")
        if hooks is None or (
            not has_split
            and (
                type(method).__name__ != "Fp8BlockMoEMethod"
                or type(method.kernel).__name__ != "TritonFp8BlockMoEKernel"
                or self.apply_router_weight_on_input
            )
        ):
            # the one-pass FP8 decode (fused_experts_decode_fp8_block) also rejects router weights on the input
            raise RuntimeError("FREETOKEN_OVERLAP_RESIDENT needs a split-capable MoE kernel (apply_split or FP8 block Triton) "
                               "and --moe-demand-copy-stripes")
        resident = (cache.slot_for_id[self.layer_id].index_select(0, topk_ids.reshape(-1)) >= 0).to(torch.int32)
        # A hook may hold slots whose copy is still running (spec_routes, deferred prefetch): pass 2 serves those routes.
        pending = getattr(hooks, "prefetch_pending", None)
        ready = None if pending is None else pending(self.layer_id, topk_ids)
        if ready is not None:
            resident = resident * ready
        cache.ensure_experts(self.layer_id, topk_ids)
        finish = hooks.begin_copy(cache, self.layer_id)
        if finish is None:
            if not hooks.copy_missing(cache, self.layer_id):
                cache.copy_missing()
            return self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=cache.pool_bank_views(self.layer_id),
                n=None,
                alphas=cache.alphas_for_slots(self.layer_id),
                is_prefill=False,
            )
        from freetoken.moe.legacy_format import canonical_role

        t = {canonical_role(name): v for name, v in zip(cache.bank_schema, cache.pool_bank_views(self.layer_id))}
        if has_split:
            view = ExpertView(t, None, cache.alphas_for_slots(self.layer_id))
            return method.kernel.apply_split(self, hidden_states, topk_weights, topk_ids, view, resident, finish)
        from freetoken.kernel.triton.fp8_blockscale_moe import fused_experts_decode_fp8_blockscale_split
        from freetoken.layers.quantization.moe.base import limit_or_inf

        return fused_experts_decode_fp8_blockscale_split(
            hidden_states, t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"],
            topk_weights, topk_ids, resident, finish, self.activation, float(self.alpha), limit_or_inf(self),
        )

    def _expert_gemm(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        views: tuple[torch.Tensor, ...],
        n: int | None,
        alphas: tuple[torch.Tensor, torch.Tensor] | None,
        is_prefill: bool,
    ) -> torch.Tensor:
        from freetoken.moe.legacy_format import canonical_role  # legacy_format imports this package

        view = ExpertView(
            {canonical_role(name): t for name, t in zip(cache.bank_schema, views)},
            slots=None if n is not None else topk_ids, n=n, alphas=alphas,
        )
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, view, layer=self, is_prefill=is_prefill
        )


def iter_moe_layers(model) -> Iterator[MoELayer]:
    if isinstance(model, MoELayer):
        yield model
    if not isinstance(model, BaseOP):
        return
    for value in model.__dict__.values():
        if isinstance(value, BaseOP):
            yield from iter_moe_layers(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from iter_moe_layers(item)


def make_moe_layer(
    config: "ModelConfig",
    *,
    layer_id: int | None = None,
    activation: str = "silu",
    renormalize: bool | None = None,
    apply_router_weight_on_input: bool = False,
    num_experts: int | None = None,
    top_k: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    resident_cls: type[MoELayer] | None = None,
    offload_cls: "type[OffloadMoELayer] | None" = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    limit: float | None = None,
    interleaved: bool = False,
    has_bias: bool = False,
    quant_config: QuantConfig | None = None,
    prefix: str = "",
) -> MoELayer:
    """Build the experts layer for ``config.moe_strategy`` -- the one construction
    seam between a model and the MoE strategy.

    Picks ``OffloadMoELayer`` for the offload family (offload/cpu/hybrid) and
    ``MoELayer`` otherwise. Geometry defaults come from ``config``; pass overrides
    for models whose fields deviate. ``resident_cls``/``offload_cls`` keep model-specific
    subclasses constructible through the same seam.
    """
    offload = is_offload_moe_strategy(config.moe_strategy)
    layer_cls = (offload_cls or OffloadMoELayer) if offload else (resident_cls or MoELayer)
    kwargs = dict(
        num_experts=num_experts if num_experts is not None else config.num_experts,
        top_k=top_k if top_k is not None else config.num_experts_per_tok,
        hidden_size=hidden_size if hidden_size is not None else config.hidden_size,
        intermediate_size=(
            intermediate_size if intermediate_size is not None else config.moe_intermediate_size
        ),
        renormalize=renormalize if renormalize is not None else config.norm_topk_prob,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        alpha=alpha,
        beta=beta,
        limit=limit,
        interleaved=interleaved,
        has_bias=has_bias,
        quant_config=quant_config,
        prefix=prefix,
        layer_id=layer_id,
    )
    if offload:
        assert layer_id is not None, "offload MoE backends need the layer_id"
        kwargs["strategy"] = config.moe_strategy
        kwargs["decode_target"] = config.decode_target
    return layer_cls(**kwargs)
