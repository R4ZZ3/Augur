"""Decode hooks for speculative verify steps: a route recorder and a route predictor (research).

A verify step runs the pending token and the k draft tokens of one request as k + 1 rows. Every row
routes to top-k experts in every MoE layer, so a verify step needs several times more experts than a
plain decode step, and each missing expert is copied from the host while the GPU waits.

Recorder (FREETOKEN_SPEC_RECORD_DIR): per verify step, the draft model's output state, the routes of
every row and layer, which of them were resident, and the accepted length. Also the state before
the step: the age of every resident expert, and the target's hidden state of the last committed
row at a few layers. One file per request.

Predictor (FREETOKEN_SPEC_PREDICTOR, a file from train_engine_predictor.py): before each verify
step a small network reads the draft state and gives two values per layer and expert:
- prefetch: "a row of this verify step routes to the expert". The chosen experts enter the slot
  cache at the start of the step, and their copies run on a side stream in layer order. A layer
  waits only for the copies of its own layer. The copies of layer i + lead start when the demand
  copies of layer i are done (FREETOKEN_SPEC_PREFETCH_LEAD), so they run while layer i computes
  and the host link is idle.
- keep: "the expert is used in the next verify steps". The learned victim rule (learned_evict.py)
  reads it.

Early prefetch (FREETOKEN_SPEC_EARLY, a second file from train_engine_predictor.py): right after a
verify step, a head without the draft state picks the experts for the next step, and their copies
run while the draft model works. The host link is idle then. The pass is its own CUDA graph on the
prefetch stream; the next verify step, and the prefill of the next request, wait for it.

Oracle (FREETOKEN_SPEC_ORACLE_DIR, a record directory of the same requests in the same order;
FREETOKEN_SPEC_ORACLE_MODE step or early): a measurement aid. The prefetch takes the experts that
the recorded verify step used, instead of the predictor's choice. It gives the speed that a perfect
predictor would reach with this copy mechanism. Greedy output repeats, so the routes repeat.

Stage prefetch (FREETOKEN_SPEC_STAGE=1; the schedule and the kernels of commitmoe_prefetch, with
the scores of this predictor): the layers form sections. At the first layer of section s, the
most probable experts of the next section that are not resident are selected. A pump copies them
from the host into a private stage buffer on the device, after the demand copy of each layer, and
it stops while a demand copy runs. A demand copy takes a staged expert from the stage instead of
the host. So a wrong choice evicts nothing, and no layer waits for a prefetch copy. It replaces
the prefetch into cache slots. The first section gets no prefetch.

The hooks keep per-request state and serve one request at a time.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch

from freetoken.moe.learned_evict import HYBRID_COUNTERS, LearnedEvict
from freetoken.moe.striped_demand import StripedDemand, StripedDemandHooks
from freetoken.utils import init_logger

logger = init_logger(__name__)

SCHEMA = 2
# Per-expert inputs that are the same for all rows of a verify step, in the order of round_features.
PER_STEP_INPUTS = ("history", "last", "router")
# MoE layers whose input state of the last committed row is kept as a predictor input.
HIDDEN_TAPS = (7, 15, 23, 31, 39)
# Columns of SpecRouteHooks.stats (cumulative per request).
STATS = ("prefetch_copies", "prefetch_copies_used", "routed_keys", "verify_steps", "early_copies", "early_copies_used")


def round_features(ema: torch.Tensor, last: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """The per-expert inputs of the predictor, (3, L, E). The training script calls this same function."""
    return torch.stack([ema, last, anchor.clamp(min=-12.0) / 4.0 + 1.5])


def update_history(ema: torch.Tensor, last: torch.Tensor, ids: torch.Tensor, committed_rows: torch.Tensor,
                   top_k: int, decay: float) -> None:
    """History after one verify step. ``ids`` is (L, rows * top_k); a row is committed when it is <= the accepted length.

    ``last``: 1 for an expert that any row of the step used. ``ema``: decayed count of the steps in
    which a committed row used the expert.
    """
    last.zero_().scatter_(1, ids, 1.0)
    row = torch.arange(ids.shape[1], device=ids.device) // top_k
    weight = (row <= committed_rows).to(ema.dtype).expand(ids.shape[0], -1)
    used = torch.zeros_like(ema).scatter_add_(1, ids, weight).clamp_(max=1.0)
    ema.mul_(decay).add_(used)


class SpecRouteHooks(StripedDemandHooks):
    """The striped demand copy, plus the recorder and the predictor described in the module text."""

    single_request = False  # verify steps get their own callbacks; before_verify refuses larger batches
    supports_hybrid = True  # _decode_hybrid calls observe(), copy_missing(), and reads keep-guided expert_recency
    supports_multi_pool = True  # learned_ensure/learned_ensure_hybrid slice per-pool via cache.pool_state(layer_id)

    def __init__(self, num_layers: int, num_experts: int, stripes: int, top_k: int, rows: int,
                 record_dir: str | None, predictor_path: str | None, capacity: int = 640):
        super().__init__(num_layers, num_experts, stripes)
        self.num_layers, self.num_experts, self.top_k, self.rows = num_layers, num_experts, top_k, rows
        self.record_dir = Path(record_dir) if record_dir else None
        self.predictor_path = predictor_path
        self.capacity = capacity
        self.cache = None
        self.rounds = 0
        self.tokens = 0
        self.sequence = 0
        self.rec: dict[str, torch.Tensor] | None = None
        self.model: dict[str, torch.Tensor] | None = None
        self.prefetch = self.evict = False
        self.events: list[torch.cuda.Event] | None = None
        self.learned: LearnedEvict | None = None
        self.early: dict[str, torch.Tensor] | None = None
        self.early_graph: torch.cuda.CUDAGraph | None = None
        self.predict_graph: torch.cuda.CUDAGraph | None = None
        self.predict_inputs: tuple[torch.Tensor, ...] | None = None
        self.graph_predictor = self.graph_after = False
        self.after_graph: torch.cuda.CUDAGraph | None = None
        self.after_input: torch.Tensor | None = None
        self.early_issued = False
        self.oracle: list[torch.Tensor] | None = None
        self.oracle_mode = ""
        self.finished = 0
        self.stage = self.staging = False
        self.conf_stop = 0.0
        self.hybrid_3way = False
        self.hybrid_cpu_cap = 1
        self.hybrid_cpu_thresh = 0.30
        self.auto_split = False
        # Bounded per-session EMA/last/anchor cache so alternating multi-agent
        # sessions (e.g. 2-4 Gnomon workspaces) keep warm routing state.
        self._session_ema: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._session_ema_max = max(1, int(os.environ.get("FREETOKEN_SPEC_SESSION_CACHE", "16") or "16"))
        self._active_session_id: str | None = None
        self._active_ephemeral: bool = False
        self._active_phase: str | None = None

    # -- setup -----------------------------------------------------------------------

    def extra_reserved_bytes(self, per_slot_bytes: int) -> int:
        """Reserve VRAM for Track 1 fetch_scratch slots and predictor CUDA graphs before auto-sizing."""
        extra = 0
        scratch_slots = max(0, int(os.environ.get("FREETOKEN_SPEC_FETCH_SCRATCH", "0") or "0"))
        if scratch_slots > 0 and per_slot_bytes > 0:
            extra += scratch_slots * per_slot_bytes
        if self.model is not None:
            # Predictor + after-verify CUDA graph pools and intermediate score buffers
            extra += 32 * (1 << 20)
        return extra

    def reserve(self, engine) -> None:
        super().reserve(engine)
        dev, L, E = engine.device, self.num_layers, self.num_experts
        z = lambda *shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=dev)  # noqa: E731
        self.cur_ids = z(L, self.rows * self.top_k, dtype=torch.int64)
        self.cur_logits = z(L, self.rows, E)
        self.ema, self.last, self.anchor = z(L, E), z(L, E), z(L, E)
        self.stats = z(len(STATS), dtype=torch.int64)
        self.taps = tuple(layer for layer in HIDDEN_TAPS if layer < L)
        self.tap_index = {layer: index for index, layer in enumerate(self.taps)}
        width = engine.config.model_config.hidden_size
        self.cur_hidden = z(len(self.taps), self.rows, width)
        self.target_hidden = z(len(self.taps), width)
        self.miss_base = z(dtype=torch.int64)
        self._model_hint = (
            getattr(engine.config, "model_path", None)
            or getattr(engine.config.model_config, "model_type", None)
            or ""
        )
        self._spec_algo = getattr(engine.config, "speculative_algorithm", None)
        self._expert_quant = getattr(engine.config.model_config, "expert_quant", None)
        self._model_type = getattr(engine.config.model_config, "model_type", None)
        self._profile = getattr(engine.config, "profile", None)
        if self.predictor_path:
            from freetoken.moe.model_registry import resolve_checkpoint_path

            resolved = resolve_checkpoint_path(
                self.predictor_path,
                model_hint=self._model_hint,
                kind="predictor",
                spec_algo=self._spec_algo,
                expert_quant=self._expert_quant,
                model_type=self._model_type,
                profile=self._profile,
            )
            if resolved != self.predictor_path:
                logger.info("spec routes: resolved predictor %s -> %s", self.predictor_path, resolved)
                self.predictor_path = resolved
            self._load_predictor(dev)
        elif os.environ.get("FREETOKEN_SPEC_EMA_ONLY", "0") == "1":
            self.evict = True
            self.prefetch = False
            decay = float(os.environ.get("FREETOKEN_SPEC_EMA_DECAY", "0.96"))
            if not (math.isfinite(decay) and 0.0 <= decay < 1.0):
                raise ValueError(f"FREETOKEN_SPEC_EMA_DECAY must be finite in [0, 1), got {decay}")
            self.decay = decay
            self.graph_after = os.environ.get("FREETOKEN_SPEC_AFTER_GRAPH", "1") == "1"
            self.hybrid_3way = os.environ.get("FREETOKEN_SPEC_HYBRID_3WAY", "0") == "1"
            self.hybrid_cpu_cap = int(os.environ.get("FREETOKEN_SPEC_HYBRID_CPU_CAP", "1"))
            self.hybrid_cpu_thresh = float(os.environ.get("FREETOKEN_SPEC_HYBRID_CPU_THRESH", "0.30"))
            self.auto_split = os.environ.get("FREETOKEN_SPEC_AUTO_SPLIT", "0") == "1"
            self.learned = LearnedEvict(
                keep=z(L, E, dtype=torch.float32),
                valid=z(1, dtype=torch.int32),
                target_of_layer=torch.arange(L, dtype=torch.int32, device=dev),
                start_layer=0,
                counters=z(3, dtype=torch.int64),
                global_rule=os.environ.get("FREETOKEN_SPEC_EVICT_GLOBAL", "1") == "1",
                admit_gate=os.environ.get("FREETOKEN_SPEC_ADMIT_GATE", "1") == "1",
                admit_margin=float(os.environ.get("FREETOKEN_SPEC_ADMIT_MARGIN", "0.0")),
                use_victim_queue=os.environ.get("FREETOKEN_SPEC_VICTIM_QUEUE", "1") == "1",
                scan_all_misses=os.environ.get("FREETOKEN_SPEC_SCAN_ALL_MISSES", "0") == "1",
                hybrid_counters=(
                    z(len(HYBRID_COUNTERS), dtype=torch.int64)
                    if os.environ.get("FREETOKEN_SPEC_LOG_STATS", "0") == "1"
                    else None
                ),
            )
            logger.info(
                "spec routes: pure committed EMA eviction enabled (decay=%.3f, global_rule=%s, graph_after=%s)",
                self.decay,
                self.learned.global_rule,
                self.graph_after,
            )

    def _load_predictor(self, dev: torch.device) -> None:
        saved = torch.load(self.predictor_path, map_location="cpu", weights_only=True)
        config = saved["config"]
        self.model_arch = str(config.get("arch", "legacy"))
        expected = dict(layers=self.num_layers, experts=self.num_experts, top_k=self.top_k)
        if self.model_arch != "sep_v10":
            expected["rows"] = self.rows
        got = {name: config[name] for name in expected}
        if got != expected:
            raise ValueError(f"{self.predictor_path}: trained for {got}, the engine runs {expected}")
        self._train_rows = int(config.get("rows", self.rows))
        if self._train_rows != self.rows:
            logger.info(
                "spec routes: %s predictor trained with rows=%d; adapting cleanly to verify rows=%d",
                self.model_arch, self._train_rows, self.rows,
            )
        skip_now = (
            self.model_arch == "sep_v10"
            and os.environ.get("FREETOKEN_SPEC_PREFETCH", "1") == "0"
            and os.environ.get("FREETOKEN_SPEC_STAGE", "0") != "1"
        )
        self.model = {
            name: value.to(dev)
            for name, value in saved["state"].items()
            if not (skip_now and name.startswith("now."))
        }
        self.model_num_heads = int(config.get("num_heads", 4))
        inputs = tuple(config.get("inputs", PER_STEP_INPUTS))
        if inputs[:3] != PER_STEP_INPUTS or inputs[3:] not in ((), ("token",)):
            raise ValueError(f"{self.predictor_path}: the engine does not have the inputs {inputs}")
        self.token_share = None
        if "token" in inputs:
            # Per input token of the training prompts: the share of its rows that used each expert,
            # as 1/255 steps. The last line is the base rate, for a token that training did not see.
            prior, base = float(config["token_prior"]), self.top_k / self.num_experts
            share = (saved["token_uses"].float() + prior * base) / (saved["token_rows"].float().view(-1, 1) + prior)
            share = torch.cat([share, share.new_full((1, share.shape[1]), base)])
            share = (share * 255).round().clamp(0, 255).to(torch.uint8)
            # FREETOKEN_SPEC_TOKEN_GPU_TOPK=2048 keeps only the top-K most frequent tokens in GPU
            # memory (~20 MiB = ~6 slots) so the lookup runs inside the predictor CUDA graph with
            # zero tokens.cpu() host sync. Otherwise FREETOKEN_SPEC_TOKEN_TABLE=host (default) keeps
            # the full table in pinned host memory.
            gpu_topk = int(os.environ.get("FREETOKEN_SPEC_TOKEN_GPU_TOPK", "2048"))
            ids = saved["token_ids"].long()
            if 0 < gpu_topk < ids.numel():
                top = torch.topk(saved["token_rows"].float(), gpu_topk).indices.sort().values
                share = torch.cat([share[top], share[-1:]], dim=0)
                ids = ids[top]
                self.token_on_host = False
            else:
                self.token_on_host = os.environ.get("FREETOKEN_SPEC_TOKEN_TABLE", "host") == "host"
            line = torch.full((int(saved["token_ids"].max()) + 2,), ids.numel(), dtype=torch.int64)
            line[ids] = torch.arange(ids.numel())
            if self.token_on_host:
                self.token_share, self.token_line = share.pin_memory(), line
                self.token_lines = torch.zeros((self.rows, share.shape[1]), dtype=torch.uint8).pin_memory()
            else:
                self.token_share, self.token_line = share.to(dev), line.to(dev)
            logger.info("spec routes: token table of %d tokens, %.1f MiB on the %s", ids.numel(), share.numel() / 2**20,
                        "host" if self.token_on_host else "device")
        self.decay = float(config["ema_decay"])
        self.threshold = float(os.environ.get("FREETOKEN_SPEC_PREFETCH_THRESHOLD", config["threshold"]))
        self.max_per_layer = int(os.environ.get("FREETOKEN_SPEC_PREFETCH_PER_LAYER", config["max_per_layer"]))
        has_now_head = (self.model_arch != "sep_v10") or ("now.inp.weight" in self.model)
        want_prefetch = os.environ.get("FREETOKEN_SPEC_PREFETCH", "1") == "1"
        want_stage = os.environ.get("FREETOKEN_SPEC_STAGE", "0") == "1"
        if not has_now_head and (want_prefetch or want_stage):
            logger.info(
                "spec routes: eviction-only sep_v10 checkpoint %s has no now.* head; forcing prefetch=False and stage=False",
                self.predictor_path,
            )
        self.prefetch = want_prefetch and has_now_head
        self.evict = os.environ.get("FREETOKEN_SPEC_EVICT", "1") == "1"
        # Diagnosis switches. PROTECT=0: the victim rule may take a slot whose prefetch copy is in
        # flight (the defect of the first version). WAIT_ALL=1: a layer waits for all prefetch copies.
        self.protect = os.environ.get("FREETOKEN_SPEC_PROTECT", "1") == "1"
        self.wait_all = os.environ.get("FREETOKEN_SPEC_WAIT_ALL", "0") == "1"
        L, E, M = self.num_layers, self.num_experts, self.max_per_layer
        # The prefetch copies of layer i + lead start when layer i computes. A lead of the layer
        # count starts all copies at the start of the step.
        self.lead = L if self.wait_all else int(os.environ.get("FREETOKEN_SPEC_PREFETCH_LEAD", "1"))
        if self.lead < 1:
            raise ValueError("FREETOKEN_SPEC_PREFETCH_LEAD must be at least 1")
        # DEFER=1: a layer starts its demand copies, and its compute on resident experts, without
        # waiting for its own prefetch copies. It waits for them before it reads their slots.
        self.defer = os.environ.get("FREETOKEN_SPEC_PREFETCH_DEFER", "0") == "1" and not self.wait_all
        self.in_flight = torch.zeros((L, E), dtype=torch.int32, device=dev)
        z = lambda *shape, dtype: torch.zeros(shape, dtype=dtype, device=dev)  # noqa: E731
        self.pred_ids = z(L, 1, M, dtype=torch.int32)
        self.scratch = z(L, 1, M, dtype=torch.int32)
        self.plan_src, self.plan_evict = z(L, M, dtype=torch.int32), z(L, M, dtype=torch.int32)
        self.plan_num = z(L, 1, dtype=torch.int64)
        self.row_is_first = torch.tensor([1.0] + [0.0] * (self.rows - 1), device=dev)
        pos_denom = max(getattr(self, "_train_rows", self.rows), self.rows)
        self.row_position = torch.arange(self.rows, device=dev) / pos_denom
        # Dynamic draft confidence stop (opt-in; 0.0 default disables draft row truncation).
        self.conf_stop = float(os.environ.get("FREETOKEN_SPEC_CONF_STOP", "0.0"))
        self.conf_min_rows = max(1, min(self.rows, int(os.environ.get("FREETOKEN_SPEC_CONF_MIN_ROWS", "1"))))
        self.active_rows = torch.full((1,), self.rows, dtype=torch.int64, device=dev)
        self._row_idx = torch.arange(self.rows, dtype=torch.int64, device=dev).view(-1, 1)
        self.accept_head: dict[str, torch.Tensor] | None = None
        accept_head_path = os.environ.get("FREETOKEN_SPEC_ACCEPT_HEAD")
        if accept_head_path:
            from freetoken.moe.model_registry import resolve_checkpoint_path

            accept_head_path = resolve_checkpoint_path(
                accept_head_path,
                model_hint=getattr(self, "_model_hint", None),
                kind="accept_head",
                spec_algo=getattr(self, "_spec_algo", None),
                expert_quant=getattr(self, "_expert_quant", None),
                model_type=getattr(self, "_model_type", None),
            )
        if accept_head_path:
            ah_ckpt = torch.load(accept_head_path, map_location="cpu", weights_only=True)
            self.accept_head = {k: v.float().to(dev) for k, v in ah_ckpt["state"].items()}
            self._ah_pos = torch.linspace(0.0, 1.0, self.rows - 1, device=dev, dtype=torch.float32)
            logger.info("spec routes: SpecDec++ acceptance head loaded from %s (%.1f KB)",
                        accept_head_path, Path(accept_head_path).stat().st_size / 1024.0)
        # 3-way learned-hybrid (global keep eviction + rule.protect prefetch + resident overlap + CPU cold overflow).
        self.hybrid_3way = os.environ.get("FREETOKEN_SPEC_HYBRID_3WAY", "0") == "1"
        self.hybrid_cpu_cap = int(os.environ.get("FREETOKEN_SPEC_HYBRID_CPU_CAP", "1"))
        self.hybrid_cpu_thresh = float(os.environ.get("FREETOKEN_SPEC_HYBRID_CPU_THRESH", "0.30"))
        self.auto_split = os.environ.get("FREETOKEN_SPEC_AUTO_SPLIT", "0") == "1"
        if self.conf_stop > 0.0:
            logger.info("spec routes: dynamic draft confidence stop at p < %.2f (min rows %d)", self.conf_stop, self.conf_min_rows)
        # A second copy state with its own stream: prefetch copies must not queue behind demand copies.
        self.pdemand = StripedDemand(L, E, self.stripes_count(), stage_slots=1, device=dev)
        oracle = os.environ.get("FREETOKEN_SPEC_ORACLE_DIR")
        if oracle:
            self.oracle_mode = os.environ.get("FREETOKEN_SPEC_ORACLE_MODE", "step")
            if self.oracle_mode not in ("step", "early"):
                raise ValueError(f"FREETOKEN_SPEC_ORACLE_MODE {self.oracle_mode}: step or early")
            self.oracle = []
            for path in sorted(Path(oracle).glob("request_*.pt")):
                ids = torch.load(path, map_location="cpu", weights_only=True)["ids"].long().to(dev)
                self.oracle.append(torch.zeros(ids.shape[0], L, E, dtype=torch.bool, device=dev).scatter_(2, ids, True))
            logger.info("spec routes: oracle %s, mode %s, %d requests", oracle, self.oracle_mode, len(self.oracle))
        early = os.environ.get("FREETOKEN_SPEC_EARLY")
        if early or self.oracle_mode == "early":
            if early:
                from freetoken.moe.model_registry import resolve_checkpoint_path

                early = resolve_checkpoint_path(
                    early,
                    model_hint=getattr(self, "_model_hint", None),
                    kind="predictor",
                    spec_algo=getattr(self, "_spec_algo", None),
                    expert_quant=getattr(self, "_expert_quant", None),
                    model_type=getattr(self, "_model_type", None),
                    profile=getattr(self, "_profile", None),
                )
                if self.token_share is None:
                    raise ValueError("FREETOKEN_SPEC_EARLY needs a predictor with the token input")
                self.early = {name: value.float().to(dev) for name, value in torch.load(early, map_location="cpu", weights_only=True)["state"].items()}
            else:
                self.early = {}
            self.early_threshold = float(os.environ.get("FREETOKEN_SPEC_EARLY_THRESHOLD", "0.3"))
            self.early_budget = int(os.environ.get("FREETOKEN_SPEC_EARLY_BUDGET", "60"))
            P = int(os.environ.get("FREETOKEN_SPEC_EARLY_PER_LAYER", "16"))
            self.early_ids, self.early_scratch = z(L, 1, P, dtype=torch.int32), z(L, 1, P, dtype=torch.int32)
            self.early_src, self.early_evict = z(L, P, dtype=torch.int32), z(L, P, dtype=torch.int32)
            self.early_num = z(L, 1, dtype=torch.int64)
            logger.info("spec routes: early prefetch %s (p >= %.2f, at most %d per step and %d per layer)",
                        early, self.early_threshold, self.early_budget, P)
        if want_stage and has_now_head:
            self._reserve_stage(dev)
        # PREDICT_GRAPH=1 (default when not using oracle): the predictor of a verify step is one CUDA graph.
        # The token lines are read before the launch. The oracle reads host state per step.
        self.graph_predictor = os.environ.get("FREETOKEN_SPEC_PREDICT_GRAPH", "0" if self.oracle_mode else "1") == "1"
        if self.graph_predictor and self.oracle_mode:
            raise ValueError("FREETOKEN_SPEC_PREDICT_GRAPH does not work with the oracle")
        # AFTER_GRAPH=1 (default when not using early prefetch): counters and history update as one CUDA graph.
        self.graph_after = os.environ.get("FREETOKEN_SPEC_AFTER_GRAPH", "0" if self.early is not None else "1") == "1"
        if self.graph_after and self.early is not None:
            raise ValueError("FREETOKEN_SPEC_AFTER_GRAPH does not work with the early prefetch")
        if self.evict:
            self.learned = LearnedEvict(
                keep=z(L, E, dtype=torch.float32), valid=z(1, dtype=torch.int32),
                target_of_layer=torch.arange(L, dtype=torch.int32, device=dev), start_layer=0,
                counters=z(3, dtype=torch.int64),
                global_rule=os.environ.get("FREETOKEN_SPEC_EVICT_GLOBAL", "1") == "1",
                admit_gate=os.environ.get("FREETOKEN_SPEC_ADMIT_GATE", "1") == "1",
                admit_margin=float(os.environ.get("FREETOKEN_SPEC_ADMIT_MARGIN", "0.0")),
                use_victim_queue=os.environ.get("FREETOKEN_SPEC_VICTIM_QUEUE", "1") == "1",
                row_weight=float(os.environ.get("FREETOKEN_SPEC_ROW_WEIGHT", "0.0")),
                scratch_slots=int(os.environ.get("FREETOKEN_SPEC_FETCH_SCRATCH", "0")),
                scratch_min_rows=int(os.environ.get("FREETOKEN_SPEC_SCRATCH_MIN_ROWS", "2")),
                fetch_frac=float(os.environ.get("FREETOKEN_SPEC_FETCH_FRAC", "0.0")),
                max_fetch_override=int(os.environ.get("FREETOKEN_SPEC_MAX_FETCH", "0")),
                scan_all_misses=os.environ.get("FREETOKEN_SPEC_SCAN_ALL_MISSES", "0") == "1",
                hybrid_counters=(
                    z(len(HYBRID_COUNTERS), dtype=torch.int64)
                    if os.environ.get("FREETOKEN_SPEC_LOG_STATS", "0") == "1"
                    else None
                ),
            )
        logger.info("spec routes: predictor %s, prefetch %s (p >= %.2f, at most %d per layer), learned eviction %s",
                    self.predictor_path, self.prefetch, self.threshold, M, self.evict)

    def _reserve_stage(self, dev: torch.device) -> None:
        from commitmoe_prefetch import kernels

        L, E = self.num_layers, self.num_experts
        self.kernels = kernels
        self.stage, self.prefetch = True, False
        self.section_layers = int(os.environ.get("FREETOKEN_SPEC_STAGE_SECTION", "5"))
        self.stage_slots = int(os.environ.get("FREETOKEN_SPEC_STAGE_SLOTS", "16"))
        megabytes = int(os.environ.get("FREETOKEN_SPEC_STAGE_MB", "128"))
        # Pump settings for measurements. The defaults are those of commitmoe_prefetch.
        self.pump_chunk = int(os.environ.get("FREETOKEN_SPEC_STAGE_CHUNK", str(kernels.CHUNK_BYTES)))
        self.pump_stripes = int(os.environ.get("FREETOKEN_SPEC_STAGE_STRIPES", str(kernels.PUMP_STRIPES)))
        if L % self.section_layers or self.stage_slots < 1 or self.stage_slots & (self.stage_slots - 1):
            raise ValueError(f"spec routes: {L} layers do not split into sections of {self.section_layers}, "
                             f"or {self.stage_slots} stage slots is not a power of 2 (the kernels need one)")
        self.sections = L // self.section_layers - 1
        # Two groups of stage slots: section s fills one while the demand copies of section s - 1's targets read the other.
        self.demand = StripedDemand(L, E, self.stripes_count(), stage_slots=kernels.GROUPS * self.stage_slots, device=dev)
        self.records = torch.full((self.sections, self.stage_slots), -1, dtype=torch.int64, device=dev)
        self.cursors = torch.zeros((self.sections, self.pump_stripes), dtype=torch.int32, device=dev)
        self.payload = torch.zeros((self.sections, self.stage_slots), dtype=torch.int32, device=dev)
        self.pump_stats = torch.zeros(len(kernels.STATS_FIELDS), dtype=torch.int64, device=dev)
        self.busy = torch.zeros(1, dtype=torch.int32, device=dev)
        self.demand_layer = torch.full((1,), -1, dtype=torch.int32, device=dev)
        self.step_index = torch.zeros(1, dtype=torch.int32, device=dev)
        self.probs = torch.zeros(L, E, dtype=torch.float32, device=dev)
        # Reserved before the cache is sized, so the stage takes its memory from the cache slots.
        self.storage = torch.empty(megabytes * 1024**2, dtype=torch.uint8, device=dev)
        self.probe_stream = torch.cuda.Stream(device=dev, priority=-1)
        self.copy_events = [torch.cuda.Event() for _ in range(L)]
        logger.info("spec routes: stage prefetch, sections of %d layers, %d slots per section, %d MiB, p >= %.2f",
                    self.section_layers, self.stage_slots, megabytes, self.threshold)

    def _bind_stage(self, cache) -> None:
        import triton

        kernels = self.kernels
        if len(cache.layouts) != 1:
            raise ValueError(f"spec routes: the stage needs one bank layout, the cache has {len(cache.layouts)}")
        self.feat_bytes = cache._copy_feat_bytes[cache.layer_layout[0]]
        slots = kernels.GROUPS * self.stage_slots
        offset, views = 0, []
        for row_bytes in self.feat_bytes.tolist():
            size = slots * int(row_bytes)
            if offset + size > self.storage.numel():
                raise ValueError(f"spec routes: {slots} stage slots need more than {self.storage.numel() // 2**20} MiB "
                                 f"(FREETOKEN_SPEC_STAGE_MB); one expert is {sum(self.feat_bytes.tolist()) / 2**20:.2f} MiB")
            views.append(self.storage[offset:offset + size])
            offset += size
        self.stage_ptrs = torch.tensor([v.data_ptr() for v in views], dtype=torch.int64, device=self.storage.device)
        self.hosts = torch.stack(cache._copy_src_ptrs).contiguous()
        self.num_banks = len(views)
        words = sum(int(b) // 8 for b in self.feat_bytes.tolist())
        self.quota = self.stage_slots * triton.cdiv(words, self.pump_chunk // 8)
        self.demand.check_cache(cache)
        self._reset_stage()

    def _reset_stage(self) -> None:
        self.records.fill_(-1)
        self.cursors.zero_()
        self.payload.zero_()
        self.pump_stats.zero_()
        self.busy.zero_()
        self.demand_layer.fill_(-1)
        self.demand.gen.fill_(1)
        # The demand copy keeps its source choice of an expert for one generation, and the generations
        # start again with each request. A choice "from the stage" of an earlier request would read a
        # stage slot that now holds another expert, or no slot at all.
        self.demand.choices.zero_()
        self.demand.ids.fill_(-1)
        self.demand.ready.zero_()

    def stripes_count(self) -> int:
        return self.shape[2]

    def bind(self, engine, cache) -> None:
        super().bind(engine, cache)
        if engine.config.max_running_req != 1:
            raise ValueError("spec routes: needs --max-running-requests 1")
        if (cache.num_layers, cache.num_experts) != (self.num_layers, self.num_experts):
            raise ValueError("spec routes: the cache geometry differs from the model config")
        self.cache = cache
        lo_seq = getattr(cache, "layer_order", None) or getattr(engine.config.model_config, "moe_layer_order", None)
        self.layer_order = tuple(lo_seq) if lo_seq else tuple(range(self.num_layers))
        self.num_visits = len(self.layer_order)
        self._visit = 0
        # Per-layer offset into cache.usage for multi-pool slot_for_id lookup
        offs = []
        pool_starts = []
        acc = 0
        for sz in cache.pool_sizes:
            pool_starts.append(acc)
            acc += sz
        for l_idx in range(self.num_layers):
            p_idx = cache.pool_of_layer[l_idx] if hasattr(cache, "pool_of_layer") else 0
            offs.append(pool_starts[p_idx])
        self._pool_usage_offset = torch.tensor(offs, dtype=torch.int64, device=cache.device).view(self.num_layers, 1)
        if self.record_dir is not None and self.rec is not None and self.rec["ids"].shape[1] != self.num_visits:
            C, R, K = self.capacity, self.rows, self.top_k
            dev = cache.device
            self.rec["ids"] = torch.zeros((C + 1, self.num_visits, R * K), dtype=torch.int16, device=dev)
            self.rec["hits"] = torch.zeros((C + 1, self.num_visits, R * K), dtype=torch.bool, device=dev)
        self.early_graph, self.early_issued = None, False  # the graph holds the tensors of the old cache
        if self.model is not None:
            if self.prefetch:
                self.pdemand.check_cache(cache)
            else:
                # Free unused NowNet weights when prefetch is disabled
                if self.model_arch == "sep_v10" and not self.stage:
                    for k in [k for k in self.model if k.startswith("now.")]:
                        del self.model[k]
            self.prefetch_start_layer = int(os.environ.get("FREETOKEN_SPEC_PREFETCH_START_LAYER", "0"))
            self.prefetch_pool0_only = os.environ.get("FREETOKEN_SPEC_PREFETCH_POOL0_ONLY", "0") == "1"
            self.conf_mode = os.environ.get("FREETOKEN_SPEC_CONF_MODE", "per_token")
            self.loop_protect = os.environ.get("FREETOKEN_SPEC_LOOP_PROTECT", "0") == "1"
            self.ema_blend = float(os.environ.get("FREETOKEN_SPEC_EMA_BLEND", "0.0"))
            pool_of = list(getattr(cache, "pool_of_layer", [0] * self.num_layers))
            lmask = [
                (i >= self.prefetch_start_layer) and ((not self.prefetch_pool0_only) or (pool_of[i] == 0))
                for i in range(self.num_layers)
            ]
            self._prefetch_layer_mask = torch.tensor(lmask, device=cache.device, dtype=torch.bool).view(self.num_layers, 1)
        if self.learned is not None:
            cache.learned_evict = self.learned
            self.learned.hybrid_3way = self.hybrid_3way
            self.learned.hybrid_cpu_cap = self.hybrid_cpu_cap
            self.learned.hybrid_cpu_thresh = self.hybrid_cpu_thresh
            self.learned.active_rows = self.active_rows if self.conf_stop > 0.0 else None
            self.learned.verify_rows = self.rows
            self.learned.hybrid_cli_auto = getattr(engine.config, "moe_hybrid_max_fetch", 0) < 0
            self.learned.bind_cache(cache)
            if self.auto_split and self.hybrid_3way:
                from freetoken.moe.auto_split import calibrate_auto_split

                self.learned.auto_split_tables = calibrate_auto_split(engine, cache, self)
            else:
                self.learned.auto_split_tables = None
        if self.stage:
            self._bind_stage(cache)
        if self.record_dir is not None and self.rec is None:
            self._allocate_record(cache.slot_for_id.device)
        if self.rec is not None:
            self.rec["row"].fill_(self.capacity)

    def _allocate_record(self, dev: torch.device) -> None:
        """Buffers after the cache is sized, so that recording does not change the cache size."""
        self.record_dir.mkdir(parents=True, exist_ok=True)
        C, L, E, R, K = self.capacity, self.num_layers, self.num_experts, self.rows, self.top_k
        z = lambda *shape, dtype: torch.zeros(shape, dtype=dtype, device=dev)  # noqa: E731
        self.rec = dict(
            row=torch.full((1,), C, dtype=torch.int64, device=dev),
            # one extra row: graph warmup, capture and overflow write there
            ids=z(C + 1, getattr(self, "num_visits", L), R * K, dtype=torch.int16),
            hits=z(C + 1, getattr(self, "num_visits", L), R * K, dtype=torch.bool),
            anchor=z(C, L, E, dtype=torch.float16), input_ids=z(C, R, dtype=torch.int32),
            out=z(C, R, dtype=torch.int32), accepted=z(C, dtype=torch.int16),
            # -1: not resident. Else the count of ensure calls since the last use (one per layer and step).
            resident_age=z(C, L, E, dtype=torch.int16),
            target_hidden=z(C, *self.target_hidden.shape, dtype=torch.float16),
        )

    # -- request and step callbacks (main stream, outside the graph) --------------------

    def _join_early(self) -> None:
        """The early pass changes the slot maps on the prefetch stream; nothing may read them before it ends."""
        if self.early is not None:
            torch.cuda.current_stream().wait_stream(self.pdemand.stream)

    def _save_session_ema(self) -> None:
        sid = self._active_session_id
        if not sid or self.rounds <= 0:
            return
        if sid in self._session_ema:
            del self._session_ema[sid]
        self._session_ema[sid] = (
            self.ema.detach().clone(),
            self.last.detach().clone(),
            self.anchor.detach().clone(),
        )
        while len(self._session_ema) > self._session_ema_max:
            oldest = next(iter(self._session_ema))
            del self._session_ema[oldest]

    def release_session(self, session_id: str) -> bool:
        """Evict a finished or handed-off session's cached EMA state."""
        removed = self._session_ema.pop(session_id, None) is not None
        was_active = self._active_session_id == session_id
        if was_active:
            self._active_session_id = None
        return removed or was_active

    def begin_request(
        self,
        uid: int,
        session_id: str | None = None,
        *,
        ephemeral: bool = False,
        phase: str | None = None,
    ) -> None:
        self._join_early()
        if uid != self.uid:
            if self.rounds:
                if not self._active_ephemeral:
                    self._save_session_ema()
                self._finish_request()
            self.rounds = self.tokens = 0
            effective_sid = None if ephemeral else session_id
            cached = self._session_ema.get(effective_sid) if effective_sid else None
            if cached is not None:
                c_ema, c_last, c_anchor = cached
                self.ema.copy_(c_ema)
                self.last.copy_(c_last)
                self.anchor.copy_(c_anchor)
                # Touch LRU order
                del self._session_ema[effective_sid]
                self._session_ema[effective_sid] = cached
            else:
                self.ema.zero_()
                self.last.zero_()
                self.anchor.zero_()
            self._active_session_id = effective_sid
            self._active_ephemeral = bool(ephemeral)
            self._active_phase = phase
            self.target_hidden.zero_()
            self.stats.zero_()
            self.early_issued = False
            if self.stage:
                # The last graph joined the probe and demand streams into main.
                self._reset_stage()
            if self.model is not None:
                self.pdemand.reset()
            if self.learned is not None:
                self.learned.valid.zero_()
                self.learned.counters.zero_()
                if self.learned.hybrid_counters is not None:
                    self.learned.hybrid_counters.zero_()
        super().begin_request(uid)

    def before_verify(self, batch, proposer) -> None:
        if batch.size != 1:
            raise RuntimeError(f"spec routes: one request at a time, got a batch of {batch.size}")
        self._join_early()
        r = self.rounds
        if r == 0:
            self.miss_base.copy_(self.demand.counters[:, 1].sum())
        if self.stage:
            # A stage slot published in another step is never read.
            self.step_index.fill_(r)
            self.demand.gen.fill_(r + 1)
        hidden, q = proposer.state_hidden[0], proposer.state_q[0]
        if self.conf_stop > 0.0:
            p_row = q.float().amax(-1).clamp(1e-6, 1.0)
            if self.accept_head is not None and hidden.shape[0] == self.rows:
                ah = self.accept_head
                hd = hidden[1:self.rows].float()
                hn = torch.nn.functional.layer_norm(hd, hd.shape[-1:], ah["norm.weight"], ah["norm.bias"])
                cum_q = torch.cumprod(p_row, dim=0)
                prev_q = torch.cat([p_row.new_ones(1), p_row[:-1]], dim=0)
                sc = torch.stack([p_row, p_row.log() / 10.0, cum_q, self._ah_pos, prev_q], dim=-1)
                x = torch.nn.functional.gelu(
                    torch.nn.functional.linear(hn, ah["proj.weight"], ah["proj.bias"])
                    + torch.nn.functional.linear(sc, ah["scalar.weight"], ah["scalar.bias"])
                )
                x = x + torch.nn.functional.gelu(torch.nn.functional.linear(x, ah["mid.weight"], ah["mid.bias"]))
                cond_p = torch.sigmoid(torch.nn.functional.linear(x, ah["out.weight"], ah["out.bias"]).squeeze(-1))
                keep_draft = (torch.cumprod(cond_p, dim=0) >= self.conf_stop).to(torch.int64).cumprod(0).sum()
            elif getattr(self, "conf_mode", "per_token") == "cumprod":
                keep_draft = (torch.cumprod(p_row, dim=0) >= self.conf_stop).to(torch.int64).cumprod(0).sum()
            else:
                keep_draft = (p_row >= self.conf_stop).to(torch.int64).cumprod(0).sum()
            self.active_rows.copy_((keep_draft + 1).clamp(min=self.conf_min_rows, max=self.rows).view(1))
        rec = self.rec
        if rec is not None:
            if r < self.capacity:
                if "hidden" not in rec:
                    C = self.capacity
                    rec["hidden"] = torch.zeros((C,) + tuple(hidden.shape), dtype=torch.float16, device=hidden.device)
                    rec["q"] = torch.zeros((C,) + tuple(q.shape), dtype=torch.float16, device=q.device)
                rec["hidden"][r].copy_(hidden)
                rec["q"][r].copy_(q)
                rec["anchor"][r].copy_(self.anchor)
                rec["input_ids"][r].copy_(batch.input_ids[: self.rows])
                rec["target_hidden"][r].copy_(self.target_hidden)
                slot = self.cache.slot_for_id.long()
                global_slot = (slot + self._pool_usage_offset).clamp(min=0, max=self.cache.usage.numel() - 1)
                age = (self.cache.step - self.cache.usage[global_slot]).clamp(0, 32767)
                rec["resident_age"][r].copy_(torch.where(slot >= 0, age, -1))
            rec["row"].fill_(min(r, self.capacity))
        if self.model is not None:
            if self.graph_predictor:
                self._predict_in_graph(hidden, q, batch.input_ids[: self.rows])
            else:
                self._predict(hidden, q, batch.input_ids[: self.rows])
        elif self.learned is not None:
            # Pure committed EMA eviction mode (zero model weights, monotonic [0, 1) keep score).
            keep = self.ema / (1.0 + self.ema)
            self.learned.keep.copy_(keep)
            self.learned.valid.fill_(1)
            if self.cache is not None and getattr(self.cache, "decode_target", None) == "hybrid":
                self.learned.refresh_victims(self.cache)
                self.cache.expert_recency.copy_((keep * 1_000_000.0).to(torch.int64))

    def _predict_in_graph(self, hidden: torch.Tensor, q: torch.Tensor, tokens: torch.Tensor) -> None:
        """``_predict`` as one graph launch. The graph reads fixed buffers, so the inputs are copied into them first."""
        # When token table is on GPU (token_on_host=False), _token_share runs inside the graph with zero host sync.
        values = (hidden, q, tokens, self._token_share(tokens)) if (self.token_share is not None and self.token_on_host) else (hidden, q, tokens)
        inputs = self.predict_inputs
        if inputs is None or any(a.shape != b.shape or a.dtype != b.dtype for a, b in zip(inputs, values)):
            inputs = self.predict_inputs = tuple(torch.empty_like(value) for value in values)
            for buffer, value in zip(inputs, values):
                buffer.copy_(value)
            # Once outside a graph: the libraries create their handles on first use, which a capture must not see.
            self._predict(*inputs)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._predict(*inputs)
            self.predict_graph = graph
            logger.info("spec routes: predictor captured as a CUDA graph")
        for buffer, value in zip(inputs, values):
            buffer.copy_(value)
        self.predict_graph.replay()

    def after_verify(self, batch, out: torch.Tensor, emitted: torch.Tensor) -> None:
        r = self.rounds
        accepted = emitted[:1].to(torch.int64).clamp(0, self.rows - 1)
        if not self.graph_after:
            self._after_step(accepted)
        elif self.after_graph is None:
            # This step runs outside a graph (the libraries create their handles on first use); a capture records and does not run.
            self.after_input = accepted.clone()
            self._after_step(self.after_input)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._after_step(self.after_input)
            self.after_graph = graph
            logger.info("spec routes: history update captured as a CUDA graph")
        else:
            self.after_input.copy_(accepted)
            self.after_graph.replay()
        rec = self.rec
        if rec is not None:
            if r < self.capacity:
                rec["out"][r].copy_(out[0, : self.rows])
                rec["accepted"][r].copy_(accepted[0])
            rec["row"].fill_(self.capacity)
        self.rounds = r + 1
        if self.early is not None:
            # out[accepted] is the token after the last accepted one: the first row of the next step.
            self._early_prefetch(out[0].index_select(0, accepted).squeeze(0))

    def _after_step(self, accepted: torch.Tensor) -> None:
        """Counters of the step and the history for the next one. Device work only, on fixed buffers."""
        if self.model is not None and self.prefetch:
            M = self.max_per_layer
            issued = torch.arange(M, device=accepted.device).view(1, M) < self.plan_num
            fetched = torch.zeros_like(self.last).scatter_add_(1, self.plan_src.clamp(min=0).long(), issued.float())
            used = torch.zeros_like(self.last).scatter_(1, self.cur_ids, 1.0)
            self.stats[0] += issued.sum()
            self.stats[1] += ((fetched > 0) & (used > 0)).sum()
            self.stats[2] += (used > 0).sum()
        self.stats[3] += 1
        if self.early_issued:
            P = self.early_src.shape[1]
            issued = torch.arange(P, device=accepted.device).view(1, P) < self.early_num
            fetched = torch.zeros_like(self.last).scatter_add_(1, self.early_src.clamp(min=0).long(), issued.float())
            used = torch.zeros_like(self.last).scatter_(1, self.cur_ids, 1.0)
            self.stats[4] += issued.sum()
            self.stats[5] += ((fetched > 0) & (used > 0)).sum()
        update_history(self.ema, self.last, self.cur_ids, accepted, self.top_k, getattr(self, "decay", 0.8))
        self.anchor.copy_(torch.log_softmax(self.cur_logits.index_select(1, accepted).squeeze(1), dim=-1))
        self.target_hidden.copy_(self.cur_hidden.index_select(1, accepted).squeeze(1))

    def timing_counts(self) -> dict:
        """Cumulative counters for spec/step_timing.py. Reads the device."""
        return dict(uid=self.uid, step=self.rounds, demand_copies=int(self.demand.counters[:, 1].sum()),
                    prefetch_copies=int(self.stats[0] + self.stats[4]), routed=int(self.stats[2]))

    def _finish_request(self) -> None:
        """Log the counters of the finished request and write its record. Reads the device."""
        self.finished += 1
        misses = int(self.demand.counters[:, 1].sum() - self.miss_base)
        stats = dict(zip(STATS, self.stats.tolist()))
        if self.stage:
            stats.update(zip(("pump_" + name for name in self.kernels.STATS_FIELDS), self.pump_stats.tolist()))
            stats["demand_from_stage"] = int(self.demand.counters[:, 0].sum())
        learned = None if self.learned is None else self.learned.counters.tolist()
        hstats = (
            dict(zip(HYBRID_COUNTERS, self.learned.hybrid_counters.tolist()))
            if (self.learned is not None and self.learned.hybrid_counters is not None)
            else None
        )
        if hstats is not None:
            logger.info(
                "spec routes: request %s, %d verify steps, demand copies %d, stats %s, learned eviction %s, hybrid_stats %s",
                self.uid, self.rounds, misses, stats, learned, hstats,
            )
        else:
            logger.info(
                "spec routes: request %s, %d verify steps, demand copies %d, stats %s, learned eviction %s",
                self.uid, self.rounds, misses, stats, learned,
            )
        rec = self.rec
        if rec is None:
            return
        n = min(self.rounds, self.capacity)
        record = {
            "schema": SCHEMA, "uid": self.uid, "sequence": self.sequence, "verify_steps": self.rounds,
            "overflow": self.rounds > self.capacity, "demand_copies": misses,
            "geometry": dict(layers=self.num_layers, visits=self.num_visits, layer_order=list(self.layer_order),
                             pool_sizes=list(self.cache.pool_sizes), experts=self.num_experts, top_k=self.top_k,
                             rows=self.rows, slots=self.cache.cache_size, hidden_taps=list(self.taps)),
            **{name: rec[name][:n].cpu() for name in ("ids", "hits", "anchor", "input_ids", "out", "accepted",
                                                         "hidden", "q", "resident_age", "target_hidden") if name in rec},
        }
        path = self.record_dir / f"request_{self.sequence:04d}_uid{self.uid}.pt"
        torch.save(record, path)
        self.sequence += 1

    # -- the predictor (main stream, outside the graph) ---------------------------------

    def _predict(self, hidden: torch.Tensor, q: torch.Tensor, tokens: torch.Tensor, lines: torch.Tensor | None = None) -> None:
        """Scores of this verify step from the draft state; writes the prefetch ids and the keep scores.

        The score of an expert is its highest score over the rows, plus the inputs that all rows share.
        ``lines``: the token lines of ``tokens`` when the caller has read them already.
        """
        m, L, E = self.model, self.num_layers, self.num_experts
        qf = q.float()
        top1 = torch.cat([qf.new_ones(1), qf.amax(-1)])
        if q.shape[-1] > 1:
            entropy = torch.cat([qf.new_zeros(1), -(qf * qf.clamp_min(1e-9).log()).sum(-1) / math.log(q.shape[-1])])
        else:
            # DSpark stores top-1 prob in [k, 1]; avoid log(1)==0 NaN and match training cum_p scalar
            entropy = torch.cumprod(top1, dim=0)
        scalars = torch.stack([self.row_is_first, top1, entropy, self.row_position], dim=1)
        features = round_features(self.ema, self.last, self.anchor)
        share = None
        if self.token_share is not None:
            share = (self._token_share(tokens) if lines is None else lines).view(-1, L, E)
        if self.model_arch == "sep_v10":
            dtype = m["fut.inp.weight"].dtype if "fut.inp.weight" in m else m["now.inp.weight"].dtype
            R = hidden.shape[0]
            now = None
            if (self.prefetch or self.stage) and "now.inp.weight" in m:
                nx = torch.nn.functional.layer_norm(hidden.float(), hidden.shape[-1:], m["now.norm.weight"].float(), m["now.norm.bias"].float())
                nx = torch.cat([nx, scalars], dim=1).to(dtype)
                nh = torch.nn.functional.gelu(torch.nn.functional.linear(nx, m["now.inp.weight"], m["now.inp.bias"]))
                nh = nh + torch.nn.functional.gelu(torch.nn.functional.linear(nh, m["now.mid.weight"], m["now.mid.bias"]))
                H = self.model_num_heads
                W = nh.shape[1]
                D = W // H
                an = torch.nn.functional.layer_norm(nh.float(), (W,), m["now.attn_norm.weight"].float(), m["now.attn_norm.bias"].float()).to(dtype)
                qkv = torch.nn.functional.linear(an, m["now.attn_qkv.weight"], m["now.attn_qkv.bias"]).view(R, 3, H, D)
                aq, ak, av = qkv[:, 0].transpose(0, 1), qkv[:, 1].transpose(0, 1), qkv[:, 2].transpose(0, 1)
                att = torch.softmax(torch.matmul(aq, ak.transpose(-2, -1)) * (D ** -0.5), dim=-1)
                aout = torch.matmul(att, av).transpose(0, 1).contiguous().view(R, W)
                nh = nh + m["now.attn_scale"].to(dtype) * torch.nn.functional.linear(aout, m["now.attn_out.weight"], m["now.attn_out.bias"])
                n_sc = m["now.scale"].float().unsqueeze(0) + torch.nn.functional.linear(nh, m["now.gate.weight"], m["now.gate.bias"]).float().view(R, 4, L, 1)
                now = torch.nn.functional.linear(nh, m["now.head.weight"], m["now.head.bias"]).float().view(R, L, E)
                now = now + (n_sc[:, :3] * features.unsqueeze(0)).sum(1)
                if share is not None:
                    now = now + n_sc[:, 3] * share
                if self.conf_stop > 0.0:
                    rmask = (self._row_idx < self.active_rows).unsqueeze(-1)
                    now = torch.where(rmask, now, now.new_full((), float("-inf")))
                now = now.amax(0)
            if self.learned is not None:
                fx = torch.nn.functional.layer_norm(hidden.float(), hidden.shape[-1:], m["fut.norm.weight"].float(), m["fut.norm.bias"].float())
                fx = torch.cat([fx, scalars], dim=1).to(dtype)
                fh = torch.nn.functional.gelu(torch.nn.functional.linear(fx, m["fut.inp.weight"], m["fut.inp.bias"]))
                fh = fh + torch.nn.functional.gelu(torch.nn.functional.linear(fh, m["fut.mid.weight"], m["fut.mid.bias"]))
                plog = torch.nn.functional.linear(torch.cat([fh, scalars.to(dtype)], dim=1), m["fut.pool.weight"], m["fut.pool.bias"]).float()
                if self.conf_stop > 0.0:
                    plog = torch.where(self._row_idx < self.active_rows, plog, plog.new_full((), float("-inf")))
                w = torch.softmax(plog, dim=0)
                h_step = (w.to(dtype) * fh).sum(0)
                f_sc = m["fut.scale"].float() + torch.nn.functional.linear(h_step, m["fut.gate.weight"], m["fut.gate.bias"]).float().view(4, L, 1)
                future = torch.nn.functional.linear(h_step, m["fut.head.weight"], m["fut.head.bias"]).float().view(L, E)
                future = future + (f_sc[:3] * features).sum(0)
                if share is not None:
                    future = future + f_sc[3] * (w.view(R, 1, 1) * share).sum(0)
                keep = torch.sigmoid(future)
                if getattr(self, "ema_blend", 0.0) > 0.0:
                    b = self.ema_blend
                    keep = (1.0 - b) * keep + b * self.ema.clamp(0.0, 1.0)
                self.learned.keep.copy_(keep)
                self.learned.valid.copy_(torch.isfinite(keep).all().to(torch.int32).view(1))
                if self.cache is not None:
                    self.learned.refresh_victims(self.cache)
                    if getattr(self.cache, "decode_target", None) == "hybrid":
                        self.cache.expert_recency.copy_((keep * 1_000_000.0).to(torch.int64))
        else:
            dtype = m["inp.weight"].dtype
            x = torch.nn.functional.layer_norm(hidden.float(), hidden.shape[-1:], m["norm.weight"].float(), m["norm.bias"].float())
            x = torch.cat([x, scalars], dim=1).to(dtype)
            h = torch.nn.functional.gelu(torch.nn.functional.linear(x, m["inp.weight"], m["inp.bias"]))
            h = h + torch.nn.functional.gelu(torch.nn.functional.linear(h, m["mid.weight"], m["mid.bias"]))
            now = torch.nn.functional.linear(h, m["now.weight"], m["now.bias"]).float().view(-1, L, E)
            if share is not None:
                now = now + m["now_scale"][3].float() * share
            if self.conf_stop > 0.0:
                rmask = (self._row_idx < self.active_rows).unsqueeze(-1)
                now = torch.where(rmask, now, now.new_full((), float("-inf")))
            now = now.amax(0) + (m["now_scale"][:3].float() * features).sum(0)
            if self.learned is not None:
                future = torch.nn.functional.linear(h, m["future.weight"], m["future.bias"]).float().view(-1, L, E)
                if share is not None:
                    future = future + m["future_scale"][3].float() * share
                future = future.amax(0) + (m["future_scale"][:3].float() * features).sum(0)
                keep = torch.sigmoid(future)
                if getattr(self, "ema_blend", 0.0) > 0.0:
                    b = self.ema_blend
                    keep = (1.0 - b) * keep + b * self.ema.clamp(0.0, 1.0)
                self.learned.keep.copy_(keep)
                # the victim kernel needs finite scores
                self.learned.valid.copy_(torch.isfinite(keep).all().to(torch.int32).view(1))
        if self.stage and now is not None:
            if self.oracle_mode == "step":
                known = self.finished < len(self.oracle) and self.rounds < self.oracle[self.finished].shape[0]
                self.probs.copy_(self.oracle[self.finished][self.rounds].float() if known else torch.zeros_like(now))
            else:
                self.probs.copy_(torch.sigmoid(now))
        if not self.prefetch or now is None:
            return
        resident = self.cache.slot_for_id >= 0
        floor = math.log(self.threshold / (1 - self.threshold))
        elig = (now >= floor) & ~resident & self._prefetch_layer_mask
        wanted = torch.where(elig, now, now.new_full((), float("-inf")))
        values, ids = wanted.topk(self.max_per_layer, dim=1)
        # An unused place repeats the resident expert with the highest score: a hit, so nothing is copied.
        filler = torch.where(resident, now, now.new_full((), float("-inf"))).argmax(1, keepdim=True)
        ids = torch.where(torch.isfinite(values), ids, filler)
        if self.oracle_mode == "step":
            wanted = self._oracle_scores(self.rounds, resident)
            values, ids = wanted.topk(self.max_per_layer, dim=1)
            ids = torch.where(torch.isfinite(values), ids, resident.float().argmax(1, keepdim=True))
        self.pred_ids.copy_(ids.view(L, 1, -1))

    def _token_share(self, tokens: torch.Tensor) -> torch.Tensor:
        """(tokens, layers * experts) on the device: the share of each token's training rows that used each expert."""
        if not self.token_on_host:
            line = self.token_line[tokens.long().clamp(0, self.token_line.numel() - 1)]
            return self.token_share[line].float() / 255
        # Reading the tokens waits for the draft. The next step overwrites the pinned lines only
        # after that wait, so the copy below has finished by then.
        line = self.token_line[tokens.cpu().long().clamp(0, self.token_line.numel() - 1)]
        lines = self.token_lines[: line.numel()]
        torch.index_select(self.token_share, 0, line, out=lines)
        return lines.to(self.in_flight.device, non_blocking=True).float() / 255

    def _oracle_scores(self, step: int, resident: torch.Tensor) -> torch.Tensor:
        """(layers, experts): a distinct finite score for each expert that the recorded step used and
        that is not resident, higher for earlier layers; -inf for all others."""
        L, E = self.num_layers, self.num_experts
        none = torch.full((L, E), float("-inf"), device=resident.device)
        if self.finished >= len(self.oracle) or step >= self.oracle[self.finished].shape[0]:
            return none
        order = torch.arange(L * E, device=resident.device, dtype=torch.float32).view(L, E)
        return torch.where(self.oracle[self.finished][step] & ~resident, L * E - order, none)

    # -- early prefetch (after a verify step, outside the verify graph) -------------------

    def _early_prefetch(self, token: torch.Tensor) -> None:
        """Pick the experts of the next verify step without the draft state and start their copies."""
        m, L, E = self.early, self.num_layers, self.num_experts
        resident = self.cache.slot_for_id >= 0
        if self.oracle_mode == "early":
            wanted = self._oracle_scores(self.rounds, resident)
            score = resident.float()
            none = wanted.new_full((), float("-inf"))
        else:
            features = round_features(self.ema, self.last, self.anchor)
            share = self._token_share(token.view(1)).view(L, E)
            score = m["bias"] + (m["scale"][:3] * features).sum(0) + m["scale"][3] * share
            none = score.new_full((), float("-inf"))
            floor = math.log(self.early_threshold / (1 - self.early_threshold))
            wanted = torch.where((score >= floor) & ~resident, score, none)
        cut = wanted.flatten().topk(self.early_budget + 1).values[-1]
        wanted = torch.where(wanted > cut, wanted, none)
        values, ids = wanted.topk(self.early_ids.shape[2], dim=1)
        # An unused place repeats the resident expert with the highest score: a hit, so nothing is copied.
        filler = torch.where(resident, score, none).argmax(1, keepdim=True)
        self.early_ids.copy_(torch.where(torch.isfinite(values), ids, filler).view(L, 1, -1))
        if self.early_graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.pdemand.stream):
                self._early_pass()
            self.early_graph = graph
        # A graph replays on the current stream, not on the stream of its capture.
        self.pdemand.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.pdemand.stream):
            self.early_graph.replay()
        self.early_issued = True

    def _early_pass(self) -> None:
        """Captured once: make the chosen experts of every layer resident and copy them, in layer order."""
        cache, copy = self.cache, self.pdemand
        saved = (cache.src_indices, cache.evict_slots, cache.num_indices)
        try:
            for layer in range(self.num_layers):
                cache.src_indices, cache.evict_slots, cache.num_indices = self.early_src[layer], self.early_evict[layer], self.early_num[layer]
                self.early_scratch[layer].copy_(self.early_ids[layer])
                cache.ensure_experts(layer, self.early_scratch[layer])
                copy.launch(cache, layer)
        finally:
            cache.src_indices, cache.evict_slots, cache.num_indices = saved

    # -- inside the verify graph --------------------------------------------------------

    def observe(self, layer_id: int, hidden: torch.Tensor, router_logits: torch.Tensor | None,
                topk_ids: torch.Tensor) -> None:
        if layer_id == 0:
            self.events = None
            self.staging = False
            self._visit = 0
        if topk_ids.shape != (self.rows, self.top_k) or router_logits is None:
            return  # not a verify step of one request
        visit = self._visit
        self._visit = (visit + 1) % getattr(self, "num_visits", self.num_layers)
        if getattr(self, "loop_protect", False) and self.learned is not None and getattr(self, "num_visits", self.num_layers) > self.num_layers:
            if visit == 0 or visit == 42:
                self.learned.protect.zero_()
            elif visit == 6:
                self.learned.protect[0].copy_(self.cache.step)
                self.learned.protect[1].fill_(torch.iinfo(torch.int64).max)
        if self.conf_stop > 0.0:
            keep = self._row_idx < self.active_rows
            topk_ids.copy_(torch.where(keep, topk_ids, topk_ids[:1].expand_as(topk_ids)))
        if layer_id == 0:
            self.staging = self.stage
        if layer_id == 0 and self.model is not None and self.prefetch and (getattr(self.cache, "decode_target", None) != "hybrid" or self.hybrid_3way):
            self._prefetch_all()
        ids = topk_ids.reshape(-1).to(torch.int64)
        self.cur_ids[layer_id].copy_(ids)
        self.cur_logits[layer_id].copy_(router_logits)
        tap = self.tap_index.get(layer_id)
        if tap is not None:
            self.cur_hidden[tap].copy_(hidden)
        rec = self.rec
        if rec is not None:
            resident = self.cache.slot_for_id[layer_id].index_select(0, ids) >= 0
            rec["ids"][:, visit].index_copy_(0, rec["row"], ids.to(torch.int16).view(1, -1))
            rec["hits"][:, visit].index_copy_(0, rec["row"], resident.view(1, -1))

    def _prefetch_all(self) -> None:
        """Make the predicted experts of every layer resident and start their copies on the prefetch stream.

        The slot maps change on the main stream, in order with the ensure calls of the layers. The
        plan of each layer goes to its own buffers, because the copies run later than the next
        ensure call. ``events[layer]`` fires when the copies of that layer and of all earlier layers are done.
        """
        cache = self.cache
        guard = self.learned.protect if self.learned is not None and self.protect else None
        if guard is not None:
            # Installs from here on are protected, until the layer that owns them stamps them again.
            guard[0].copy_(cache.step)
            guard[1].fill_(torch.iinfo(torch.int64).max)
        saved = (cache.src_indices, cache.evict_slots, cache.num_indices)
        try:
            for layer in range(self.num_layers):
                cache.src_indices, cache.evict_slots, cache.num_indices = self.plan_src[layer], self.plan_evict[layer], self.plan_num[layer]
                self.scratch[layer].copy_(self.pred_ids[layer])
                cache.ensure_experts(layer, self.scratch[layer])
        finally:
            cache.src_indices, cache.evict_slots, cache.num_indices = saved
        if guard is not None:
            guard[1].copy_(cache.step)
        issued = torch.arange(self.max_per_layer, device=self.plan_num.device).view(1, -1) < self.plan_num
        self.in_flight.zero_().scatter_add_(1, self.plan_src.clamp(min=0).long(), issued.to(torch.int32))
        self.events = [None] * self.num_layers
        for layer in range(min(self.lead, self.num_layers)):
            self._launch_prefetch(layer)
        if self.wait_all:
            self.events = [self.events[-1]] * self.num_layers

    def _launch_prefetch(self, layer: int) -> None:
        """Start the prefetch copies of ``layer`` on the prefetch stream, after the work that the main stream holds now.

        Layer i calls this for layer i + lead when its demand copies are done, so the copies run
        while layer i computes. Copies that start earlier share the host link with demand copies
        and leave the link idle during the compute of the later layers.
        """
        if self.events is None or layer >= self.num_layers:
            return
        cache, copy = self.cache, self.pdemand
        saved = (cache.src_indices, cache.evict_slots, cache.num_indices)
        try:
            cache.src_indices, cache.evict_slots, cache.num_indices = self.plan_src[layer], self.plan_evict[layer], self.plan_num[layer]
            copy.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(copy.stream):
                copy.launch(cache, layer)
        finally:
            cache.src_indices, cache.evict_slots, cache.num_indices = saved
        event = torch.cuda.Event()
        event.record(copy.stream)
        self.events[layer] = event

    # -- stage prefetch (inside the graph) ------------------------------------------------

    def _launch_staged_demand(self, cache, layer_id: int) -> None:
        """The demand copy of the layer, which reads a ready stage slot instead of the host. The pump stops while it runs."""
        demand, phase = self.demand, self.kernels.phase
        demand.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(demand.stream):
            phase[(1,)](self.busy, self.demand_layer, cache.num_indices, L=layer_id)
        if layer_id and layer_id % self.section_layers == 0:
            # The first target layer of a section. The pump of the section before stops now (phase set
            # the layer), but the chunk it copies may publish an expert of this layer. Each CTA of the
            # demand copy reads the stage ids once, so a publish during the launch gives some CTAs the
            # choice "from the stage" without the slot. Wait until the pump is out.
            demand.stream.wait_stream(self.probe_stream)
        with torch.cuda.stream(demand.stream):
            demand.launch(cache, layer_id, stages=self.stage_ptrs)
            phase[(1,)](self.busy, self.demand_layer, cache.num_indices, L=layer_id, CLEAR=True)

    def _pump(self, cache, layer_id: int, wait_inputs) -> None:
        """After the demand copy of the layer: select the next section at a section start, then copy into the stage.

        Outside a verify step only the last layer's join runs, so that the stage state is quiet between graphs.
        """
        import triton

        kernels, probe, demand = self.kernels, self.probe_stream, self.demand
        sl, slots, E = self.section_layers, self.stage_slots, self.num_experts
        if self.staging and layer_id < self.sections * sl:
            section = layer_id // sl
            wait_inputs()
            with torch.cuda.stream(probe):
                if layer_id % sl == 0:
                    kernels.retire[(1,)](demand.ids, demand.ready, SECTION=section, SLOTS=slots)
                    kernels.select_scored[(1,)](cache.slot_for_id, self.probs, self.step_index, self.records, self.cursors,
                                                self.payload, SECTION=section, FIRST=0, FIRST_STEP=0, MIN_SCORE=self.threshold,
                                                E=E, SPAN_POW2=triton.next_power_of_2(sl * E), SLOTS=slots,
                                                SECTION_LAYERS=sl, STRIPES=self.pump_stripes, num_warps=8)
                kernels.publishing_pump[(self.pump_stripes,)](
                    self.hosts, self.stage_ptrs, self.feat_bytes, self.busy, self.demand_layer, self.step_index,
                    self.records, self.cursors, self.payload, self.pump_stats, demand.ids, demand.ready, demand.gen,
                    self.pump_stats, SECTION=section, CAP=slots, FIRST_STEP=0, NUM_BANKS=self.num_banks, E=E,
                    QUOTA=self.quota, SLOTS=slots, SECTION_LAYERS=sl, STRIPES=self.pump_stripes,
                    CHUNK_BYTES=self.pump_chunk, num_warps=8)
        if layer_id == self.num_layers - 1:
            torch.cuda.current_stream().wait_stream(probe)

    def copy_missing(self, cache, layer_id: int) -> bool:
        if self.stage:
            main = torch.cuda.current_stream()
            self._launch_staged_demand(cache, layer_id)
            main.wait_stream(self.demand.stream)
            self._pump(cache, layer_id, lambda: self.probe_stream.wait_stream(main))
            return True
        if self.events is None:
            return super().copy_missing(cache, layer_id)
        main = torch.cuda.current_stream()
        if not self.defer:
            main.wait_event(self.events[layer_id])
        done = super().copy_missing(cache, layer_id)
        if self.defer:
            main.wait_event(self.events[layer_id])
        self._launch_prefetch(layer_id + self.lead)
        return done

    def prefetch_pending(self, layer_id: int, topk_ids: torch.Tensor) -> torch.Tensor | None:
        """Per route: 0 when a prefetch copy of this step fills the expert's slot, else 1. None when
        the layer waited for those copies already. The overlap path must not read such a slot
        before the join that begin_copy returns."""
        if self.events is None or not self.defer:
            return None
        return (self.in_flight[layer_id].index_select(0, topk_ids.reshape(-1)) == 0).to(torch.int32)

    def begin_copy(self, cache, layer_id: int):
        if self.stage:
            # As PrefetchHooks.begin_copy: the pump depends on main up to the launch and on the demand
            # copy, not on the compute on resident experts that main runs before the join.
            main = torch.cuda.current_stream()
            self._launch_staged_demand(cache, layer_id)
            before = self.copy_events[layer_id]
            before.record(main)

            def wait_inputs() -> None:
                self.probe_stream.wait_event(before)
                self.probe_stream.wait_stream(self.demand.stream)

            def finish() -> None:
                main.wait_stream(self.demand.stream)
                self._pump(cache, layer_id, wait_inputs)
            return finish
        if self.events is None:
            return super().begin_copy(cache, layer_id)
        if len(cache.pool_sizes) > 1:
            return None
        main = torch.cuda.current_stream()
        if not self.defer:
            main.wait_event(self.events[layer_id])
        finish = super().begin_copy(cache, layer_id)
        if finish is None:
            return None

        def joined() -> None:
            finish()
            if self.defer:
                main.wait_event(self.events[layer_id])
            self._launch_prefetch(layer_id + self.lead)
        return joined
