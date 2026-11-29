"""DSparkProposer: drafts one block of k=7 tokens per step with Inkling 2 Mini's bundled DSpark draft."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Dict, List

import torch

from freetoken.engine.sample import make_device_tensor
from freetoken.spec.dflash.proposer import DFlashPrefillSink, DFlashVerifySink
from freetoken.spec.proposer import DraftContext, Proposer, SpecProposal
from freetoken.utils import cached_load_hf_config, init_logger

if TYPE_CHECKING:
    from freetoken.core import Batch, Req
    from freetoken.models.inkling2.dspark import Inkling2DSparkConfig

logger = init_logger(__name__)


def _draft_entry(config) -> tuple[str, str]:
    drafts = dict(config.model_spec.spec_drafts)
    if "dspark" not in drafts:
        raise ValueError(f"DSpark is not supported for {config.hf_config.architectures[0]} yet")
    module, name = drafts["dspark"].split(":")
    return module, name


class DSparkProposer(Proposer):
    @classmethod
    def num_steps(cls, config) -> tuple[int, int]:
        k = cls._draft_config(config).block_size - 1
        return k, k

    @classmethod
    def _draft_config(cls, config) -> Inkling2DSparkConfig:
        from freetoken.models.register import _load_attr

        module, _ = _draft_entry(config)
        path = config.speculative_draft_model_path or config.model_path
        return _load_attr(module, "parse_config")(cached_load_hf_config(path))

    @classmethod
    def target_may_be_windowed(cls, config) -> bool:
        return True

    @classmethod
    def adjust_config(cls, config, override) -> None:
        super().adjust_config(config, override)
        _draft_entry(config)
        if config.cache_type != "naive":
            # SWA radix prefix cache does not store DSpark's per-request context KV yet
            logger.warning_rank0("DSpark proposer currently requires --cache-type naive; switching cache_type to naive")
            override("cache_type", "naive")

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        c = cls._draft_config(config)
        block = config.speculative_num_steps + 1
        item = config.dtype.itemsize
        # ~606 MiB draft weights + ~100 MiB folded markov head + per-request KV cache
        aux = config.max_running_req * block * len(c.target_layer_ids) * c.hidden_size * item
        kv_est = 2 * c.num_layers * config.max_running_req * min(config.max_seq_len, 16384) * c.num_kv_heads * c.head_dim * item
        return aux + kv_est + 128 * (1 << 20), 0

    def __init__(self, config, target_model) -> None:
        from freetoken.models.register import _load_attr

        super().__init__(config, target_model)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = config.dtype
        module, name = _draft_entry(config)
        path = config.speculative_draft_model_path or config.model_path
        self.draft_config = c = self._draft_config(config)
        self.draft = _load_attr(module, name).load(c, target_model, path, self.device, self.dtype)
        self.taps = c.target_layer_ids
        self.hidden = c.hidden_size
        self.block = self.k + 1
        self.aux_buf: torch.Tensor | None = None
        self._prefill_sink: DFlashPrefillSink | None = None
        # Per-table-row context KV: row -> list[(k [C, Hkv, D], v [C, Hkv, D])]
        self._ctx_kv: Dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self._last_feat: Dict[int, torch.Tensor] = {}
        # Persistent buffers for SpecRouteHooks compatibility
        self.state_hidden: torch.Tensor | None = None
        self.state_q: torch.Tensor | None = None
        logger.info_rank0(
            f"speculative decoding: Inkling2 DSpark draft resident ({self.draft._bytes / 2**20:.0f} MiB, "
            f"{c.num_layers} layers, block {self.block}, markov_rank {c.markov_rank}, taps {list(self.taps)})"
        )

    def attach(self, ctx: DraftContext) -> None:
        super().attach(ctx)
        mr = self.config.max_running_req
        self.aux_buf = torch.zeros(mr * self.block, len(self.taps) * self.hidden, dtype=self.dtype, device=ctx.device)
        self.state_hidden = torch.zeros(mr, self.block, self.hidden, dtype=self.dtype, device=ctx.device)
        self.state_q = torch.zeros(mr, self.k, 1, dtype=torch.float32, device=ctx.device)

    def detach(self, *, keep_kv: bool) -> None:
        self.aux_buf = None
        self.state_hidden = None
        self.state_q = None
        self._ctx_kv.clear()
        self._last_feat.clear()
        if hasattr(self.draft, "_graph_cache"):
            self.draft._graph_cache.clear()
        super().detach(keep_kv=keep_kv)

    def release(self, req: Req) -> None:
        self._ctx_kv.pop(req.table_idx, None)
        self._last_feat.pop(req.table_idx, None)

    def _append_ctx(self, row: int, features: torch.Tensor, positions: torch.Tensor, keep_len: int | None = None) -> None:
        n = features.shape[0]
        if n == 0:
            return
        proj = self.draft.project_context(features, positions)
        prev = self._ctx_kv.get(row)
        start = 0 if prev is None else (keep_len if keep_len is not None else prev[1])
        end = start + n
        if prev is None or end > prev[0][0][0].shape[0]:
            cap = max(4096, ((end + 1023) // 1024) * 1024)
            new_bufs = []
            for li, (nk, nv) in enumerate(proj):
                bk = nk.new_empty((cap, nk.shape[1], nk.shape[2]))
                bv = nv.new_empty((cap, nv.shape[1], nv.shape[2]))
                if prev is not None and start > 0:
                    ok, ov = prev[0][li]
                    bk[:start].copy_(ok[:start])
                    bv[:start].copy_(ov[:start])
                bk[start:end].copy_(nk)
                bv[start:end].copy_(nv)
                new_bufs.append((bk, bv))
            self._ctx_kv[row] = (new_bufs, end)
        else:
            bufs, _ = prev
            for (bk, bv), (nk, nv) in zip(bufs, proj):
                bk[start:end].copy_(nk)
                bv[start:end].copy_(nv)
            self._ctx_kv[row] = (bufs, end)
        self._last_feat[row] = features[-1].clone()

    def feature_sink(self, batch: Batch) -> DFlashPrefillSink | DFlashVerifySink:
        if batch.phase == "verify":
            assert self.aux_buf is not None
            return DFlashVerifySink(self.taps, self.aux_buf, self.hidden)
        idx, spans, off = [], [], 0
        for req in batch.reqs:
            s, e = req.cached_len, req.device_len
            m = e - s
            idx.extend(range(off, off + m))
            spans.append((s, e, m))
            off += m
        aux = torch.empty(len(idx), len(self.taps) * self.hidden, dtype=self.dtype, device=self.device)
        self._prefill_sink = DFlashPrefillSink(self.taps, make_device_tensor(idx, torch.int64, self.device), aux, self.hidden, spans)
        return self._prefill_sink

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        sink, self._prefill_sink = self._prefill_sink, None
        assert sink is not None
        if sink.got != sink.wanted_layers:
            raise RuntimeError(f"DSpark target exported layers {sorted(sink.got)}, expected {sorted(sink.wanted_layers)}")
        off = 0
        for req, (s, e, m) in zip(batch.reqs, sink.spans):
            feats = sink.aux[off : off + m]
            pos = torch.arange(s, e, dtype=torch.int32, device=self.device)
            self._append_ctx(req.table_idx, feats, pos, keep_len=s)
            off += m

    def propose(self, reqs: List[Req], rows: torch.Tensor, pending: torch.Tensor) -> SpecProposal:
        bs = len(reqs)
        tokens_list = []
        for i, req in enumerate(reqs):
            row = req.table_idx
            ctx_entry = self._ctx_kv.get(row)
            last_f = self._last_feat.get(row)
            if ctx_entry is None or last_f is None:
                tokens_list.append(torch.zeros((self.k,), dtype=torch.int64, device=self.device))
                continue
            bufs, clen = ctx_entry
            greedy = req.sampling_params.is_greedy
            temp = max(req.sampling_params.temperature, 1e-5)
            toks, hid, probs = self.draft.draft_one_slab(pending[i], req.cached_len, bufs, clen, last_f, temp, greedy)
            if os.environ.get("FREETOKEN_DSPARK_DEBUG") == "1" and req.cached_len < 60:
                logger.info(
                    "DSPARK_DBG pos=%d ctx_len=%d feat_norm=%.2f anchor=%d toks=%s probs=%s",
                    req.cached_len, clen, float(last_f.float().norm()),
                    int(pending[i].item()), toks.tolist(), [round(float(x), 2) for x in probs.tolist()],
                )
            tokens_list.append(toks.clone() if bs > 1 else toks)
            if self.state_hidden is not None and i < self.state_hidden.shape[0]:
                self.state_hidden[i].copy_(hid)
                self.state_q[i, :, 0].copy_(probs)
        return SpecProposal(torch.stack(tokens_list, dim=0))

    def post_verify(self, batch: Batch, out: torch.Tensor, emitted: torch.Tensor) -> None:
        assert self.aux_buf is not None
        block = self.block
        emitted_cpu = emitted.tolist()
        for i, req in enumerate(batch.reqs):
            # emitted is the count of accepted draft tokens (0..k); the anchor row (index 0) is always verified & kept too.
            n_keep = int(emitted_cpu[i]) + 1
            lo = i * block
            hi = lo + n_keep
            feats = self.aux_buf[lo:hi]
            pos = batch.positions[lo:hi]
            start_pos = int(pos[0].item())
            self._append_ctx(req.table_idx, feats, pos, keep_len=start_pos)
