"""SpecRunner: the target side of speculative decoding and the order of one step; the Proposer it holds is the draft side."""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch

from freetoken.engine.sample import make_device_tensor
from freetoken.engine.spec_protocol import SpecForwardOutput

from .proposer import DraftContext, Proposer, SpecProposal
from .rejection import reject, reject_with_draft_probs
from .step_timing import StepTiming

if TYPE_CHECKING:
    from freetoken.core import Batch, Req
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.models.blocks import FeatureSink
    from freetoken.models.config import SlotStateSpec


def proposer_class(config) -> type[Proposer]:
    from freetoken.models.register import _load_attr
    from freetoken.spec import DRAFT_PROPOSERS, PROPOSERS

    algorithm = config.speculative_algorithm
    if algorithm == "mtp":
        # a family's draft method picks the proposer behind the mtp CLI name; one with no draft of the
        # right method falls through to MTPProposer, whose adjust_config refuses draft-less families
        drafts = dict(config.model_spec.spec_drafts)
        for method, ref in DRAFT_PROPOSERS.items():
            if method in drafts:
                return _load_attr(*ref.split(":"))
    module, attr = PROPOSERS[algorithm].split(":")
    return _load_attr(module, attr)


class SpecRunner:
    """Implements engine.spec_protocol.SpecRuntime; the engine loads it by name and never imports freetoken.spec."""

    def __init__(self, config, engine) -> None:
        self.config = config
        self.device = engine.device
        self.k = config.speculative_num_steps
        self.proposer = proposer_class(config)(config, engine.model)
        self.timing = StepTiming.from_env()
        self.radix_lookahead = self.proposer.radix_lookahead
        self.engine = None
        # the step's drafts, from propose_into to the verify_step of the same batch
        self._proposal: SpecProposal | None = None

    @classmethod
    def adjust_config(cls, config, override) -> None:
        proposer_cls = proposer_class(config)
        proposer_cls.adjust_config(config, override)
        default_k, max_k = proposer_cls.num_steps(config)
        if config.speculative_num_steps == 0:
            override("speculative_num_steps", default_k)
        if not 1 <= config.speculative_num_steps <= max_k:
            raise ValueError(
                f"--speculative-num-steps must be in [1, {max_k}] for "
                f"{config.speculative_algorithm}, got {config.speculative_num_steps}"
            )

    @classmethod
    def prepare_target(cls, config, model) -> None:
        proposer_class(config).prepare_target(config, model)

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        return proposer_class(config).budget(config)

    @classmethod
    def slot_states(cls, config) -> tuple[SlotStateSpec, ...]:
        return proposer_class(config).slot_states(config)

    @classmethod
    def target_may_be_windowed(cls, config) -> bool:
        return proposer_class(config).target_may_be_windowed(config)

    def attach(self, engine) -> None:
        """Second construction phase, after the pools and before graph capture."""
        self.engine = engine
        self._host = torch.zeros(self.config.max_running_req + 1, self.k + 2, dtype=torch.int64, pin_memory=True)
        self._entropy_host = (
            torch.zeros(self.config.max_running_req + 1, self.k + 1, dtype=torch.float32, pin_memory=True)
            if getattr(engine, "_report_entropy", False)
            else None
        )
        pool = engine.linear_state_pool
        states = {s.name: pool.slot_state(s.name) for s in self.config.spec_slot_states} if pool is not None else {}
        self.proposer.attach(DraftContext(
            page_table=engine.page_table, num_pages=engine.num_pages, device=engine.device,
            stream=engine.stream, dummy_req=engine.dummy_req, slot_states=states, kv_cache=engine.kv_cache,
        ))

    def detach(self, *, keep_kv: bool) -> None:
        self.proposer.detach(keep_kv=keep_kv)

    def capture_graphs(self, bs_list: List[int], pool) -> None:
        self.proposer.capture_graphs(bs_list, pool)

    def feature_sink(self, batch: Batch) -> FeatureSink | None:
        return self.proposer.feature_sink(batch)

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        timing = self.timing
        if timing is not None:
            # The target's prefill forward of this chunk is done here; the marks are written with the next verify step.
            timing.mark("drafter_prefill_start")
        self.proposer.on_prefill(batch, next_tokens_gpu)
        if timing is not None:
            timing.mark("drafter_prefill_end")

    def propose_into(self, reqs: List[Req], token_pool: torch.Tensor) -> None:
        """Draft k tokens per request into token_pool after its pending token at cached_len."""
        timing = self.timing
        if timing is not None:
            timing.mark("draft_start")
        rows = make_device_tensor([r.table_idx for r in reqs], torch.int64, self.device)
        cols = make_device_tensor([r.cached_len for r in reqs], torch.int64, self.device)
        self._proposal = self.proposer.propose(reqs, rows, token_pool[rows, cols])
        cols = cols.unsqueeze(1) + 1 + torch.arange(self.k, device=self.device)
        token_pool[rows.unsqueeze(1), cols] = self._proposal.draft_token_ids.to(token_pool.dtype)
        if timing is not None:
            timing.mark("draft_end")

    def verify_step(self, batch: Batch, sample_args: BatchSamplingArgs) -> SpecForwardOutput:
        engine = self.engine
        bs, width = batch.size, self.k + 1
        # each request's rows read its pending token then its drafts
        drafts = batch.input_ids[: bs * width].view(bs, width)[:, 1:].to(torch.int64)
        batch.features = self.feature_sink(batch)
        hooks = engine.decode_hooks
        timing = self.timing
        if timing is not None:
            timing.mark("verify_start")
        if hooks is not None:
            hooks.before_verify(batch, self.proposer)
        if timing is not None:
            timing.mark("forward_start")
        proposal, self._proposal = self._proposal, None
        max_drafts = (hooks.active_rows - 1) if (hooks is not None and getattr(hooks, "conf_stop", 0.0) > 0.0) else None
        screener = getattr(engine, "_lm_head_screener", None)
        use_screen = (
            screener is not None
            and proposal.draft_support_probs is None
            and sample_args.temperatures is None
            and not sample_args.penalties
            and not getattr(engine, "_report_entropy", False)
            and 1 <= bs * width <= 4
        )
        logits: torch.Tensor | None = None
        if use_screen:
            hidden = engine.forward_hidden(batch)[: bs * width]
            out = screener.screen_argmax(hidden).view(bs, width).to(torch.int64)
            if timing is not None:
                timing.mark("forward_end")
            match = drafts == out[:, : self.k]
            if max_drafts is not None:
                match = match & (torch.arange(self.k, device=drafts.device).unsqueeze(0) < max_drafts.view(-1, 1))
            emitted = match.to(torch.int64).cumprod(dim=1).sum(dim=1)
        else:
            logits = engine.forward_logits(batch)[: bs * width]
            if timing is not None:
                timing.mark("forward_end")
            if proposal.draft_support_probs is not None:
                out, emitted = reject_with_draft_probs(
                    logits, drafts, proposal.draft_support_ids, proposal.draft_support_probs, sample_args, engine.sampler,
                    max_drafts=max_drafts,
                )
            else:
                out, emitted = reject(logits, drafts, sample_args, engine.sampler, max_drafts=max_drafts)
        if hooks is not None:
            hooks.after_verify(batch, out, emitted)
        host = self._host[:bs]
        host.copy_(torch.cat([out, emitted.unsqueeze(1)], dim=1), non_blocking=True)
        entropies_cpu: torch.Tensor | None = None
        if getattr(engine, "_report_entropy", False):
            from freetoken.engine.sample import token_entropy

            ent_gpu = token_entropy(logits).view(bs, width)
            ent_host = getattr(self, "_entropy_host", None)
            if ent_host is not None and ent_host.shape[0] >= bs and ent_host.shape[1] == width:
                entropies_cpu = ent_host[:bs]
                entropies_cpu.copy_(ent_gpu, non_blocking=True)
            else:
                entropies_cpu = ent_gpu.to("cpu", non_blocking=True)
        copy_done = torch.cuda.Event()
        copy_done.record(engine.stream)
        # after the D2H is queued: the drain waits for the copy only, while the draft's work overlaps it
        self.proposer.post_verify(batch, out, emitted)
        if timing is not None:
            timing.mark("verify_end")
            counts = hooks.timing_counts() if hasattr(hooks, "timing_counts") else {}
            timing.write(emitted=emitted[:1].tolist(), **counts)
        return SpecForwardOutput(out, host[:, :width], copy_done, host[:, width], entropies_cpu)

    def release(self, req: Req) -> None:
        self.proposer.release(req)
