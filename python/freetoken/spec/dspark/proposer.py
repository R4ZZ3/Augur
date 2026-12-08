"""DSparkProposer: drafts one block of k=7 tokens per step with Inkling 2 Mini's bundled DSpark draft.

Supports both ``--cache-type naive`` and ``--cache-type swa_radix`` (prefix caching):
under ``swa_radix``, projected DSpark context K/V rows are mirrored into a paged pinned-RAM
store indexed by the target's full-pool ``page_table`` slot IDs (0 MB GPU VRAM cost).
On a radix prefix-cache hit of length ``s > 0``, ``on_prefill`` restores ``[0..s)`` in a
single pinned H2D gather (~5 ms for 8k tokens vs ~3.2 s re-prefill) with 100% exact KV parity.
"""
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
        # Supports both swa_radix (via paged pinned-RAM mirror of page_table slots) and naive.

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
        # Per-table-row context KV: row -> (list[(k [cap, Hkv, D], v [cap, Hkv, D])], clen)
        self._ctx_kv: Dict[int, tuple[list[tuple[torch.Tensor, torch.Tensor]], int]] = {}
        self._last_feat: Dict[int, torch.Tensor] = {}
        self._req_uid: Dict[int, int] = {}
        self._vocab_synced_len: Dict[int, int] = {}
        # Paged host-RAM DSpark KV store for swa_radix prefix reuse (0 MB GPU VRAM)
        self.page_table: torch.Tensor | None = None
        self._paged_kv_host: torch.Tensor | None = None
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
        self.page_table = ctx.page_table
        self.aux_buf = torch.zeros(mr * self.block, len(self.taps) * self.hidden, dtype=self.dtype, device=ctx.device)
        self.state_hidden = torch.zeros(mr, self.block, self.hidden, dtype=self.dtype, device=ctx.device)
        self.state_q = torch.zeros(mr, self.k, 1, dtype=torch.float32, device=ctx.device)
        if self.config.cache_type != "naive":
            c = self.draft_config
            # Indexed by full-pool slot id [0 .. num_pages + 1]
            self._paged_kv_host = torch.empty(
                (ctx.num_pages + 2, c.num_layers, 2, c.num_kv_heads, c.head_dim),
                dtype=self.dtype,
                pin_memory=True,
            )
            mb = self._paged_kv_host.nbytes / (1 << 20)
            logger.info_rank0(f"DSpark radix prefix cache: {ctx.num_pages} slots in pinned host RAM ({mb:.0f} MiB, 0 MiB VRAM)")
        else:
            self._paged_kv_host = None

    def detach(self, *, keep_kv: bool) -> None:
        self.aux_buf = None
        self.state_hidden = None
        self.state_q = None
        self.page_table = None
        if not keep_kv:
            self._paged_kv_host = None
        self._ctx_kv.clear()
        self._last_feat.clear()
        self._req_uid.clear()
        self._vocab_synced_len.clear()
        if hasattr(self.draft, "_graph_cache"):
            self.draft._graph_cache.clear()
        super().detach(keep_kv=keep_kv)

    def release(self, req: Req) -> None:
        self._ctx_kv.pop(req.table_idx, None)
        self._last_feat.pop(req.table_idx, None)
        self._req_uid.pop(req.table_idx, None)
        self._vocab_synced_len.pop(req.table_idx, None)

    def _ensure_slab(self, row: int, needed: int, keep_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        prev = self._ctx_kv.get(row)
        c = self.draft_config
        if prev is None or needed > prev[0][0][0].shape[0]:
            cap = max(4096, ((needed + 1023) // 1024) * 1024)
            new_bufs = []
            for li in range(c.num_layers):
                bk = torch.empty((cap, c.num_kv_heads, c.head_dim), dtype=self.dtype, device=self.device)
                bv = torch.empty((cap, c.num_kv_heads, c.head_dim), dtype=self.dtype, device=self.device)
                if prev is not None and keep_len > 0:
                    ok, ov = prev[0][li]
                    bk[:keep_len].copy_(ok[:keep_len])
                    bv[:keep_len].copy_(ov[:keep_len])
                new_bufs.append((bk, bv))
            self._ctx_kv[row] = (new_bufs, keep_len)
            return new_bufs
        return prev[0]

    def _store_paged(self, row: int, start: int, end: int, proj: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        if self._paged_kv_host is None or self.page_table is None or end <= start:
            return
        slots_cpu = self.page_table[row, start:end].to("cpu", dtype=torch.int64)
        # proj: list[(k [n, Hkv, D], v [n, Hkv, D])] -> [n, L, 2, Hkv, D]
        packed = torch.stack([torch.stack([k, v], dim=1) for k, v in proj], dim=1)
        self._paged_kv_host[slots_cpu] = packed.to("cpu")

    def _restore_paged(self, row: int, prefix_len: int) -> None:
        if self._paged_kv_host is None or self.page_table is None or prefix_len <= 0:
            return
        slots_cpu = self.page_table[row, :prefix_len].to("cpu", dtype=torch.int64)
        packed_gpu = self._paged_kv_host[slots_cpu].to(self.device, non_blocking=True)  # [s, L, 2, Hkv, D]
        bufs = self._ensure_slab(row, prefix_len, keep_len=0)
        for li, (bk, bv) in enumerate(bufs):
            bk[:prefix_len].copy_(packed_gpu[:, li, 0], non_blocking=True)
            bv[:prefix_len].copy_(packed_gpu[:, li, 1], non_blocking=True)
        self._ctx_kv[row] = (bufs, prefix_len)

    def _append_ctx(self, row: int, features: torch.Tensor, positions: torch.Tensor, keep_len: int | None = None) -> None:
        n = features.shape[0]
        if n == 0:
            return
        proj = self.draft.project_context(features, positions)
        prev = self._ctx_kv.get(row)
        start = 0 if prev is None else (keep_len if keep_len is not None else prev[1])
        end = start + n
        bufs = self._ensure_slab(row, end, keep_len=start)
        for (bk, bv), (nk, nv) in zip(bufs, proj):
            bk[start:end].copy_(nk)
            bv[start:end].copy_(nv)
        self._ctx_kv[row] = (bufs, end)
        self._last_feat[row] = features[-1].clone()
        self._store_paged(row, start, end, proj)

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
            row = req.table_idx
            uid = req.uid
            if self._req_uid.get(row) != uid:
                self._req_uid[row] = uid
                self._vocab_synced_len[row] = 0
                if s > 0:
                    # Radix prefix-cache hit: restore DSpark's [0..s) context KV from paged host store
                    self._restore_paged(row, s)
            if hasattr(self.draft, "update_draft_context_tokens") and getattr(self.draft, "_draft_vocab_ids", None) is not None:
                prev_n = self._vocab_synced_len.get(row, 0)
                if len(req.input_ids) > prev_n:
                    self.draft.update_draft_context_tokens(req.input_ids[prev_n:])
                    self._vocab_synced_len[row] = len(req.input_ids)
            feats = sink.aux[off : off + m]
            pos = torch.arange(s, e, dtype=torch.int32, device=self.device)
            self._append_ctx(row, feats, pos, keep_len=s)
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
            if hasattr(self.draft, "update_draft_context_tokens") and getattr(self.draft, "_draft_vocab_ids", None) is not None:
                prev_n = self._vocab_synced_len.get(row, 0)
                if len(req.input_ids) > prev_n:
                    self.draft.update_draft_context_tokens(req.input_ids[prev_n:])
                    self._vocab_synced_len[row] = len(req.input_ids)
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
