"""Extension point for decode-time expert prefetch on the offload MoE cache.

A ``DecodeHooks`` object sees each decode token and each MoE layer of it, and may replace the
demand copy of a layer. The engine owns the call order; a hook never patches engine code.
Callbacks that run inside the decode forward (``observe``, ``copy_missing``) are captured
into the decode CUDA graph, so they must enqueue device work only: no host syncs, no
host-side branches on device values, and fixed tensor shapes.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from freetoken.moe.offload_cache import OffloadMoeCache


class DecodeHooks:
    """Default implementation: every callback is a no-op and the engine's own copy runs."""

    # True: the hooks keep per-request state, so the engine refuses batches of more than one request
    single_request = True
    # True on hooks that implement begin_copy() -> finish callable (or None for multi-pool fallback)
    supports_split_copy = False

    def reserve(self, engine) -> None:
        """Allocate device memory before the cache is sized; the engine charges the bytes."""

    def extra_reserved_bytes(self, per_slot_bytes: int) -> int:
        """Extra device bytes allocated later (e.g. fetch_scratch or predictor CUDA graphs)."""
        return 0

    def bind(self, engine, cache: OffloadMoeCache) -> None:
        """Called after the offload cache exists and again before every CUDA graph recapture
        (after any cache rebuild), each time before the capture. Graph warmup and capture call ``observe`` and ``copy_missing``
        without any request or step callback, so bind must leave all device state valid."""

    def begin_request(
        self,
        uid: int,
        session_id: str | None = None,
        *,
        ephemeral: bool = False,
        phase: str | None = None,
    ) -> None:
        """Called before every prefill forward (one per chunk) and when the decoding request changes."""

    def release_session(self, session_id: str) -> bool:
        """Evict any per-session cached state for ``session_id``; returns True if state was present."""
        return False

    def before_decode(self, step: int) -> None:
        """Called before decode step ``step`` (0 = the first decoded token) runs its forward."""

    def after_decode(self, step: int, consumed: torch.Tensor, sampled: torch.Tensor) -> None:
        """Called after decode step ``step``: ``consumed`` is its input token, ``sampled`` the next."""

    def before_verify(self, batch, proposer) -> None:
        """Called before the forward of a speculative verify step; ``proposer`` holds the draft state of the step."""

    def after_verify(self, batch, out: torch.Tensor, emitted: torch.Tensor) -> None:
        """Called after a verify step: ``out`` are the target's tokens per row, ``emitted`` the accepted draft count."""

    def observe(self, layer_id: int, hidden: torch.Tensor, router_logits: torch.Tensor | None,
                topk_ids: torch.Tensor) -> None:
        """Called per decode MoE layer before ``topk_ids`` is rewritten into slot ids."""

    def copy_missing(self, cache: OffloadMoeCache, layer_id: int) -> bool:
        """Return True after enqueueing this layer's whole copy schedule; False runs the engine's copy.

        Called on every decode MoE layer, also when nothing is missing. True means the hook
        also made the current stream wait for its copy before the expert GEMM.
        """
        return False

    def begin_copy(self, cache: OffloadMoeCache, layer_id: int):
        """Like ``copy_missing``, but return a ``finish`` callable instead of joining (EXP538).

        The caller may enqueue work that reads no missing expert (the resident routes) on the
        current stream, then must call ``finish()`` before any work that reads a missing expert.
        ``finish`` joins the copy and enqueues the rest of the hook's per-layer schedule, with the
        same dependencies as ``copy_missing``. Hooks without this split raise, so the overlap path
        fails closed instead of running an unsupported schedule.
        """
        raise RuntimeError(f"{type(self).__name__} cannot split its copy (FREETOKEN_OVERLAP_RESIDENT)")


def charge_reservation(engine, hooks: DecodeHooks) -> int:
    """Run ``hooks.reserve`` and add the device bytes it took to the engine's weight bytes.

    The cache budget is computed from free memory after the weights, so memory a hook holds
    must be counted as weights; otherwise the auto-sized cache would overcommit. Measures
    both ``cudaMemGetInfo`` delta and ``torch.cuda.memory_allocated`` delta so allocations
    satisfied out of PyTorch's caching allocator are still fully charged.
    """
    before = engine._sync_get_memory()[0]
    alloc_before = torch.cuda.memory_allocated(engine.device)
    hooks.reserve(engine)
    after = engine._sync_get_memory()[0]
    alloc_after = torch.cuda.memory_allocated(engine.device)
    charged = max(before - after, alloc_after - alloc_before, 0)
    engine._weights_bytes += charged
    return charged
