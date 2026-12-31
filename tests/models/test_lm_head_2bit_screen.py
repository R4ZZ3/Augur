"""Unit tests for opt-in 2-bit screener + FP32 rescoring of shortlisted BF16 LM-head rows."""
from __future__ import annotations

import pytest
import torch

from freetoken.kernel.triton.lm_head_2bit_screen import LMHead2BitScreener


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_realistic_lm_head(V: int, H: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Build heavy-tailed BF16 LM-head weights and realistic hidden states with tight top-2 margins."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Realistic LLM unembedding scale (~0.02 std) plus sparse salient directions
    w = (torch.randn((V, H), generator=g, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16)
    x = (torch.randn((4, H), generator=g, device="cuda", dtype=torch.float32) * 1.5).to(torch.bfloat16)
    return w, x


@pytest.mark.parametrize("M", [1, 2, 3, 4])
@pytest.mark.parametrize("group_size", [64, 128])
@torch.inference_mode()
def test_2bit_screener_exact_argmax_and_topk(M: int, group_size: int) -> None:
    V, H = 32768, 4096
    w, x_all = _make_realistic_lm_head(V, H, seed=10 + M + group_size)
    screener = LMHead2BitScreener(w, group_size=group_size, top_k=512)

    # Plant both clear winners and deliberately tight top-2 margins (< 0.01) across 20 trials
    for t in range(20):
        g = torch.Generator(device="cuda").manual_seed(1000 + t * 7 + M)
        x = (torch.randn((M, H), generator=g, device="cuda", dtype=torch.float32) * 1.2).to(torch.bfloat16)
        # Plant realistic LLM peaked top-k distribution including tight top-2 margin (< 0.01)
        for m in range(M):
            base = (t * 97 + m * 31) % (V - 32)
            sig = 0.2 * x[m].float() + 2.0 * w[base].float() + 1.995 * w[base + 1].float()
            for r in range(2, 16):
                sig = sig + (1.6 - 0.05 * r) * w[base + r].float()
            x[m] = sig.to(torch.bfloat16)

        ref_logits_bf16 = torch.nn.functional.linear(x, w)
        ref_logits = torch.matmul(x.float(), w.float().t())
        ref_argmax = ref_logits_bf16.argmax(dim=-1)
        got_argmax = screener.screen_argmax(x)
        assert torch.equal(got_argmax, ref_argmax), f"trial {t} M={M}: {got_argmax} != {ref_argmax}"

        ref_vals, ref_ids = torch.topk(ref_logits, 16, dim=-1)
        got_vals, got_ids = screener.screen_topk(x, 16)
        assert torch.equal(got_ids, ref_ids), f"trial {t} top-16 ids mismatch"
        torch.testing.assert_close(got_vals, ref_vals, rtol=1e-4, atol=1e-3)


@torch.inference_mode()
def test_2bit_screener_with_bias_and_non_multiple_vocab() -> None:
    V, H = 4111, 512  # Non-multiple of BLOCK_V=64
    g = torch.Generator(device="cuda").manual_seed(42)
    w = (torch.randn((V, H), generator=g, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)
    bias = torch.randn((V,), generator=g, device="cuda", dtype=torch.bfloat16) * 0.2
    x = torch.randn((4, H), generator=g, device="cuda", dtype=torch.bfloat16)
    screener = LMHead2BitScreener(w, group_size=64, top_k=256, bias=bias)

    ref_logits_bf16 = torch.nn.functional.linear(x, w, bias)
    ref_logits = torch.matmul(x.float(), w.float().t()) + bias.float().unsqueeze(0)
    assert torch.equal(screener.screen_argmax(x), ref_logits_bf16.argmax(dim=-1))
    ref_vals, ref_ids = torch.topk(ref_logits, 16, dim=-1)
    got_vals, got_ids = screener.screen_topk(x, 16)
    assert torch.equal(got_ids, ref_ids)
    torch.testing.assert_close(got_vals, ref_vals, rtol=1e-4, atol=1e-3)


@torch.inference_mode()
def test_2bit_screener_cuda_graph_capture_and_replay() -> None:
    V, H = 16384, 1024
    g = torch.Generator(device="cuda").manual_seed(77)
    w = (torch.randn((V, H), generator=g, device="cuda", dtype=torch.float32) * 0.04).to(torch.bfloat16)
    screener = LMHead2BitScreener(w, group_size=64, top_k=256)

    x_buf = torch.randn((4, H), generator=g, device="cuda", dtype=torch.bfloat16)
    # Warmup outside graph
    _ = screener.screen_argmax(x_buf)
    _ = screener.screen_topk(x_buf[:1], 16)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_argmax = screener.screen_argmax(x_buf)
        out_vals, out_ids = screener.screen_topk(x_buf[:1], 16)

    for seed in (101, 202, 303):
        gg = torch.Generator(device="cuda").manual_seed(seed)
        x_new = torch.randn((4, H), generator=gg, device="cuda", dtype=torch.bfloat16)
        for m in range(4):
            b = (seed + m * 23) % (V - 20)
            s = 0.2 * x_new[m].float()
            for r in range(16):
                s = s + (2.0 - 0.06 * r) * w[b + r].float()
            x_new[m] = s.to(torch.bfloat16)
        x_buf.copy_(x_new)
        graph.replay()
        ref_bf16 = torch.nn.functional.linear(x_new, w)
        ref = torch.matmul(x_new.float(), w.float().t())
        assert torch.equal(out_argmax, ref_bf16.argmax(dim=-1))
        rv, ri = torch.topk(ref[:1], 16, dim=-1)
        assert torch.equal(out_ids, ri)
        torch.testing.assert_close(out_vals, rv, rtol=1e-4, atol=1e-3)


@torch.inference_mode()
def test_parallel_lm_head_maybe_build_2bit_screener_opt_in_and_guards(monkeypatch) -> None:
    from freetoken.layers.embedding import ParallelLMHead

    head = object.__new__(ParallelLMHead)
    head.tp_size = 1
    head.tied_embedding = None
    head.has_bias = False
    head.bias = None
    head.screener = None
    head.weight = torch.randn((65536, 256), device="cuda", dtype=torch.bfloat16)

    # Default disabled
    head.num_embeddings = 65536
    head.kept_rows = None
    monkeypatch.delenv("FREETOKEN_LM_HEAD_2BIT_SCREEN", raising=False)
    head.maybe_build_2bit_screener(has_spec=True)
    assert head.screener is None

    # Opt-in enabled (target mode)
    monkeypatch.setenv("FREETOKEN_LM_HEAD_2BIT_SCREEN", "1")
    head.maybe_build_2bit_screener(has_spec=True)
    assert head.screener is not None
    assert head.screener.vocab_size == 65536
    assert head.screener.mode == "target"

    # Opt-in draft-only mode (full vocab + spec enabled)
    head.screener = None
    monkeypatch.setenv("FREETOKEN_LM_HEAD_2BIT_SCREEN", "draft")
    head.maybe_build_2bit_screener(has_spec=True)
    assert head.screener is not None
    assert head.screener.mode == "draft"

    # Invalid top_k (< 16) rejected cleanly
    head.screener = None
    monkeypatch.setenv("FREETOKEN_LM_HEAD_2BIT_SCREEN", "1")
    monkeypatch.setenv("FREETOKEN_LM_HEAD_2BIT_TOPK", "8")
    head.maybe_build_2bit_screener(has_spec=True)
    assert head.screener is None
    monkeypatch.delenv("FREETOKEN_LM_HEAD_2BIT_TOPK", raising=False)

    # Biased head is bypassed cleanly
    head.has_bias = True
    head.bias = torch.zeros((65536,), device="cuda", dtype=torch.bfloat16)
    head.maybe_build_2bit_screener(has_spec=True)
    assert head.screener is None
    head.has_bias = False
    head.bias = None

    # Small head (e.g. 24K draft kept_rows) is skipped even when env is on
    small = object.__new__(ParallelLMHead)
    small.tp_size = 1
    small.tied_embedding = None
    small.has_bias = False
    small.bias = None
    small.screener = None
    small.kept_rows = None
    small.num_embeddings = 24576
    small.weight = torch.randn((24576, 256), device="cuda", dtype=torch.bfloat16)
    small.maybe_build_2bit_screener(has_spec=True)
    assert small.screener is None


@torch.inference_mode()
def test_parallel_lm_head_draft_mode_skips_unused_allocation_with_spy(monkeypatch) -> None:
    import freetoken.kernel.triton.lm_head_2bit_screen as screen_mod
    from freetoken.layers.embedding import ParallelLMHead

    built_modes: list[str] = []

    class _SpyScreener:
        def __init__(self, weight, *, group_size, top_k, bias, mode):
            built_modes.append(mode)
            self.vocab_size = weight.shape[0]
            self.hidden_size = weight.shape[1]
            self.group_size = group_size
            self.top_k = top_k
            self.mode = mode
            self.nbytes = 0

    monkeypatch.setattr(screen_mod, "LMHead2BitScreener", _SpyScreener)

    def _make_head(kept_rows):
        h = object.__new__(ParallelLMHead)
        h.tp_size = 1
        h.tied_embedding = None
        h.has_bias = False
        h.bias = None
        h.screener = None
        h.kept_rows = kept_rows
        h.num_embeddings = 65536
        h.weight = torch.empty((65536, 256), device="cuda", dtype=torch.bfloat16)
        return h

    # 1. draft + no MTP -> skipped before allocation
    monkeypatch.setenv("FREETOKEN_LM_HEAD_2BIT_SCREEN", "draft")
    h1 = _make_head(None)
    h1.maybe_build_2bit_screener(has_spec=False)
    assert h1.screener is None and built_modes == []

    # 2. draft + kept_rows (e.g. 24K map) -> skipped before allocation
    h2 = _make_head(("stub_head", torch.arange(24576)))
    h2.maybe_build_2bit_screener(has_spec=True)
    assert h2.screener is None and built_modes == []

    # 3. draft + full vocab MTP -> built with mode='draft'
    h3 = _make_head(None)
    h3.maybe_build_2bit_screener(has_spec=True)
    assert h3.screener is not None and built_modes == ["draft"]

    # 4. target + kept_rows -> still built for target verify with mode='target'
    monkeypatch.setenv("FREETOKEN_LM_HEAD_2BIT_SCREEN", "1")
    h4 = _make_head(("stub_head", torch.arange(24576)))
    h4.maybe_build_2bit_screener(has_spec=True)
    assert h4.screener is not None and built_modes == ["draft", "target"]


@torch.inference_mode()
def test_2bit_screener_nan_guard_and_invalid_top_k() -> None:
    V, H = 4096, 256
    w = torch.randn((V, H), device="cuda", dtype=torch.bfloat16) * 0.02
    with pytest.raises(ValueError):
        LMHead2BitScreener(w, group_size=128, top_k=8)
    with pytest.raises(ValueError):
        LMHead2BitScreener(w, group_size=32, top_k=64)

    sc = LMHead2BitScreener(w, group_size=128, top_k=64)
    x_nan = torch.full((2, H), float("nan"), device="cuda", dtype=torch.bfloat16)
    ids = sc.screen_argmax(x_nan)
    assert ids.shape == (2,)
    assert int(ids.min().item()) >= 0 and int(ids.max().item()) < V

    # Explicit ValueError guards on bad shape, dtype, device, row count, and k (safe under python -O)
    with pytest.raises(ValueError):
        sc.screen_argmax(torch.zeros((H,), device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sc.screen_argmax(torch.zeros((2, H + 16), device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sc.screen_argmax(torch.zeros((2, H), device="cuda", dtype=torch.float16))
    with pytest.raises(ValueError):
        sc.screen_argmax(torch.zeros((2, H), device="cpu", dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sc.screen_argmax(torch.zeros((0, H), device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sc.screen_argmax(torch.zeros((17, H), device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sc.screen_topk(torch.zeros((1, H), device="cuda", dtype=torch.bfloat16), k=0)
    with pytest.raises(ValueError):
        sc.screen_topk(torch.zeros((1, H), device="cuda", dtype=torch.bfloat16), k=65)


@torch.inference_mode()
def test_engine_alternating_greedy_sampled_penalty_entropy_same_hidden_graph() -> None:
    from types import SimpleNamespace
    from freetoken.engine.engine import Engine
    from freetoken.engine.sample import BatchSamplingArgs

    V, H = 4096, 256
    w = (torch.randn((V, H), device="cuda", dtype=torch.float32) * 0.03).to(torch.bfloat16)
    sc = LMHead2BitScreener(w, group_size=128, top_k=128, mode="target")

    x_buf = torch.randn((1, H), device="cuda", dtype=torch.bfloat16)
    x_buf[0] = (0.2 * x_buf[0].float() + 3.0 * w[42].float()).to(torch.bfloat16)

    # Capture a tiny hidden-state CUDA graph once and alternate greedy / sampled / penalized / entropy calls
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        h_out = x_buf * 1.0

    eng = object.__new__(Engine)
    eng.stream = torch.cuda.current_stream()
    eng.decode_hooks = None
    eng.spec = None
    eng._report_entropy = False
    eng.ctx = SimpleNamespace(forward_batch=lambda batch: _NullCtx())
    eng.graph_runner = SimpleNamespace(can_use_cuda_graph=lambda b: True, replay=lambda b: (graph.replay(), h_out)[1])
    eng.model = SimpleNamespace(
        forward_hidden=lambda: h_out,
        forward_host_ctx=lambda b, ug: _NullCtx(),
        lm_head=SimpleNamespace(screener=sc, logits=lambda h: torch.nn.functional.linear(h, w)),
        args=SimpleNamespace(unemb_logits_in_fp32=False),
    )
    eng._check_cpu_moe_executors_healthy = lambda: None

    sampled_calls = {"n": 0}

    def _fake_sample(logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        sampled_calls["n"] += 1
        assert logits.dtype == torch.float32  # Preserves FP32 fallback contract even when unemb_logits_in_fp32=False
        return logits.argmax(dim=-1)

    eng.sampler = SimpleNamespace(sample=_fake_sample)

    def _make_batch():
        req = SimpleNamespace(can_decode=True, complete_one=lambda: None)
        return SimpleNamespace(reqs=[req], size=1, is_prefill=False, mm_gather_plan=None)

    # 1. Pure greedy -> uses 2-bit screener (does NOT invoke sampler.sample)
    out1 = eng.forward_batch(_make_batch(), BatchSamplingArgs(temperatures=None, penalties=[]))
    assert sampled_calls["n"] == 0 and int(out1.next_tokens_gpu.item()) == 42

    # 2. Sampled T > 0 on the SAME captured graph -> falls back to full FP32 logits
    out2 = eng.forward_batch(_make_batch(), BatchSamplingArgs(temperatures=torch.tensor([1.0], device="cuda"), penalties=[]))
    assert sampled_calls["n"] == 1 and int(out2.next_tokens_gpu.item()) == 42

    # 3. Penalized greedy on the SAME captured graph -> falls back to full FP32 logits
    out3 = eng.forward_batch(_make_batch(), BatchSamplingArgs(temperatures=None, penalties=[(0, torch.zeros(V, device="cuda"), 0.5, 0.0)]))
    assert sampled_calls["n"] == 2

    # 4. Entropy reporting on the SAME captured graph -> falls back to full FP32 logits + computes entropy
    eng._report_entropy = True
    out4 = eng.forward_batch(_make_batch(), BatchSamplingArgs(temperatures=None, penalties=[]))
    assert sampled_calls["n"] == 3 and out4.entropies_cpu is not None


@torch.inference_mode()
def test_spec_runner_verify_step_screening_routing() -> None:
    from types import SimpleNamespace
    from freetoken.engine.engine import Engine
    from freetoken.engine.sample import BatchSamplingArgs, Sampler
    from freetoken.spec.proposer import SpecProposal
    from freetoken.spec.runner import SpecRunner

    V, H, K = 4096, 256, 3
    w = (torch.randn((V, H), device="cuda", dtype=torch.float32) * 0.03).to(torch.bfloat16)
    sc_target = LMHead2BitScreener(w, group_size=128, top_k=128, mode="target")
    sc_draft = LMHead2BitScreener(w, group_size=128, top_k=128, mode="draft")

    h_verify = torch.randn((K + 1, H), device="cuda", dtype=torch.bfloat16)
    for r, tok in enumerate((11, 22, 33, 44)):
        h_verify[r] = (0.15 * h_verify[r].float() + 3.0 * w[tok].float()).to(torch.bfloat16)

    calls = {"hidden": 0, "logits": 0}

    eng = object.__new__(Engine)
    eng.stream = torch.cuda.current_stream()
    eng.decode_hooks = None
    eng._report_entropy = False
    eng.sampler = Sampler(torch.device("cuda"), V)
    eng.model = SimpleNamespace(
        forward_hidden=lambda: h_verify,
        lm_head=SimpleNamespace(screener=sc_target, logits=lambda h: torch.nn.functional.linear(h, w)),
    )

    def _fwd_hidden(batch):
        calls["hidden"] += 1
        return h_verify

    def _fwd_logits(batch):
        calls["logits"] += 1
        return torch.nn.functional.linear(h_verify, w).float()

    eng.forward_hidden = _fwd_hidden
    eng.forward_logits = _fwd_logits

    runner = object.__new__(SpecRunner)
    runner.engine = eng
    runner.k = K
    runner.timing = None
    runner._host = torch.zeros((2, K + 2), dtype=torch.int64, pin_memory=True)
    runner._entropy_host = torch.zeros((2, K + 1), dtype=torch.float32, pin_memory=True)
    runner.feature_sink = lambda batch: None
    runner.proposer = SimpleNamespace(post_verify=lambda batch, out, emitted: None)

    def _run(sample_args, *, draft_support_probs=None, report_entropy=False, screener=sc_target):
        eng._report_entropy = report_entropy
        eng.model.lm_head.screener = screener
        calls["hidden"] = calls["logits"] = 0
        drafts = torch.tensor([[11, 22, 99]], dtype=torch.int64, device="cuda")
        runner._proposal = SpecProposal(
            drafts,
            draft_support_ids=torch.zeros((1, K, 1), dtype=torch.int64, device="cuda") if draft_support_probs is not None else None,
            draft_support_probs=draft_support_probs,
        )
        batch = SimpleNamespace(
            size=1,
            input_ids=torch.tensor([0, 11, 22, 99], dtype=torch.int32, device="cuda"),
            features=None,
        )
        out = runner.verify_step(batch, sample_args)
        torch.cuda.synchronize()
        return out, dict(calls)

    # 1. Target mode + pure greedy -> screens target via forward_hidden
    res1, c1 = _run(BatchSamplingArgs(temperatures=None, penalties=[]), screener=sc_target)
    assert c1 == {"hidden": 1, "logits": 0}
    assert res1.next_tokens_gpu[0].tolist() == [11, 22, 33, 44]
    assert int(res1.emitted_cpu[0].item()) == 2

    # 2. Draft-only mode -> NEVER screens target (always runs full forward_logits)
    res2, c2 = _run(BatchSamplingArgs(temperatures=None, penalties=[]), screener=sc_draft)
    assert c2 == {"hidden": 0, "logits": 1}
    assert res2.next_tokens_gpu[0].tolist() == [11, 22, 33, 44]

    # 3. Sampled / mixed temperatures -> bypasses target screening
    _, c3 = _run(BatchSamplingArgs(temperatures=torch.tensor([0.7], device="cuda"), penalties=[]), screener=sc_target)
    assert c3 == {"hidden": 0, "logits": 1}

    # 4. Penalties -> bypasses target screening
    _, c4 = _run(BatchSamplingArgs(temperatures=None, penalties=[(0, torch.zeros(V, device="cuda", dtype=torch.int32), 0.5, 0.0)]), screener=sc_target)
    assert c4 == {"hidden": 0, "logits": 1}

    # 5. Entropy reporting -> bypasses target screening and populates entropies_cpu
    res5, c5 = _run(BatchSamplingArgs(temperatures=None, penalties=[]), report_entropy=True, screener=sc_target)
    assert c5 == {"hidden": 0, "logits": 1} and res5.entropies_cpu is not None

    # 6. draft_support_probs present -> bypasses target screening
    _, c6 = _run(
        BatchSamplingArgs(temperatures=None, penalties=[]),
        draft_support_probs=torch.ones((1, K, 1), dtype=torch.float32, device="cuda"),
        screener=sc_target,
    )
    assert c6 == {"hidden": 0, "logits": 1}


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
