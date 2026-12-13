"""Regression tests for Track 1 (100% lossless Basalt + Augur systems stack)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import pytest
import torch

_bin = str(Path(sys.executable).parent)
if _bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _bin + os.pathsep + os.environ.get("PATH", "")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_nvfp4_marlin_skip_and_split_bit_exact():
    from freetoken.moe.fused_nvfp4 import (
        fused_experts_decode_nvfp4_marlin,
        fused_experts_decode_nvfp4_marlin_split,
    )

    torch.manual_seed(0)
    dev = torch.device("cuda")
    M, top_k, H, inter, S = 8, 8, 2048, 512, 64
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    gu_p = torch.randint(0, 256, (S, 2 * inter, H // 2), device=dev, dtype=torch.uint8)
    gu_s = torch.randn(S, 2 * inter, H // 16, device=dev).abs().clamp(0.01, 4.0).to(torch.float8_e4m3fn)
    gu_g = torch.randn(S, 2 * inter, device=dev, dtype=torch.float32).abs().clamp(0.01, 1.0)
    dn_p = torch.randint(0, 256, (S, H, inter // 2), device=dev, dtype=torch.uint8)
    dn_s = torch.randn(S, H, inter // 16, device=dev).abs().clamp(0.01, 4.0).to(torch.float8_e4m3fn)
    dn_g = torch.randn(S, H, device=dev, dtype=torch.float32).abs().clamp(0.01, 1.0)

    slots = torch.randint(0, S, (M, top_k), device=dev, dtype=torch.int32)
    weights = torch.softmax(torch.randn(M, top_k, device=dev, dtype=torch.float32), dim=-1)
    is_cpu = torch.rand(M, top_k, device=dev) < 0.42
    is_fetched = (~is_cpu) & (torch.rand(M, top_k, device=dev) < 0.15)
    resident = ((~is_cpu) & (~is_fetched)).reshape(-1).to(torch.int32)

    slots_clamped = torch.where(is_cpu, torch.zeros_like(slots), slots)
    slots_neg = torch.where(is_cpu, torch.full_like(slots, -1), slots)
    weights_gpu = torch.where(is_cpu, torch.zeros_like(weights), weights)

    ref = fused_experts_decode_nvfp4_marlin(x, gu_p, gu_s, gu_g, dn_p, dn_s, dn_g, weights_gpu, slots_clamped)
    out_skip = fused_experts_decode_nvfp4_marlin(x, gu_p, gu_s, gu_g, dn_p, dn_s, dn_g, weights_gpu, slots_neg)
    joined = [0]
    out_split = fused_experts_decode_nvfp4_marlin_split(
        x, gu_p, gu_s, gu_g, dn_p, dn_s, dn_g, weights_gpu, slots_neg, resident, lambda: joined.__setitem__(0, joined[0] + 1),
    )
    assert torch.equal(ref, out_skip)
    assert torch.equal(ref, out_split)
    assert joined[0] == 1


def test_row_aware_non_evicting_fetch_scratch():
    from freetoken.moe.learned_evict import LearnedEvict, learned_ensure_hybrid

    dev = torch.device("cuda")
    L, E, POOL = 2, 16, 20

    class DummyCache:
        def __init__(self):
            self.num_layers = L
            self.num_experts = E
            self.pool_sizes = [POOL]
            self.pool_of_layer = [0] * L
            self.slot_for_id = torch.full((L, E), -1, dtype=torch.int32, device=dev)
            self.id_of_slot = torch.full((POOL,), -1, dtype=torch.int32, device=dev)
            self.usage = torch.zeros((POOL,), dtype=torch.int64, device=dev)
            self.step = torch.zeros((), dtype=torch.int64, device=dev)
            self.src_indices = torch.zeros((E,), dtype=torch.int32, device=dev)
            self.evict_slots = torch.zeros((E,), dtype=torch.int32, device=dev)
            self.num_indices = torch.zeros((1,), dtype=torch.int64, device=dev)
            self.collect_stats = False

        def pool_state(self, layer_id):
            return self.id_of_slot, self.usage

    cache = DummyCache()
    for s in range(8):
        cache.id_of_slot[s] = s
        cache.slot_for_id[0, s] = s
        cache.usage[s] = 10 + s
        cache.id_of_slot[8 + s] = E + s
        cache.slot_for_id[1, s] = 8 + s
        cache.usage[8 + s] = 10 + s

    keep = torch.full((L, E), 0.80, dtype=torch.float32, device=dev)
    keep[0, 10] = 0.10
    keep[0, 11] = 0.95
    keep[0, 12] = 0.15
    keep[0, 0] = 0.50

    rule = LearnedEvict(
        keep=keep, valid=torch.ones((1,), dtype=torch.int32, device=dev),
        target_of_layer=torch.arange(L, dtype=torch.int32, device=dev),
        start_layer=0, counters=torch.zeros((3,), dtype=torch.int64, device=dev),
        global_rule=True, admit_gate=True, admit_margin=0.0, use_victim_queue=True,
        row_weight=1.0, scratch_slots=4, scratch_min_rows=2, fetch_frac=0.0, max_fetch_override=3,
    )
    rule.bind_cache(cache, queue_size=16)
    rule.refresh_victims(cache)

    q = torch.tensor([[10, 1], [10, 11], [10, 12], [10, 1]], dtype=torch.int32, device=dev)
    w = torch.full((4, 2), 0.5, dtype=torch.float32, device=dev)
    gpu_slots, gpu_w, cpu_ids = learned_ensure_hybrid(cache, 0, q.clone(), w, rule, max_fetch=2, clamp=False)

    assert gpu_slots[:, 0].tolist() == [16, 16, 16, 16]
    assert gpu_slots[1, 1].item() == 0
    assert gpu_slots[2, 1].item() == -1 and cpu_ids[2, 1].item() == 12
    assert cache.slot_for_id[0, 10].item() == -1
    assert cache.id_of_slot[16].item() == -1
    assert cache.slot_for_id[0, 11].item() == 0 and cache.slot_for_id[0, 0].item() == -1

    # Verify learned_ensure (used by early=keep prefetch) masks -1 lanes as no-ops and preserves scratch tail.
    from freetoken.moe.learned_evict import learned_ensure

    snap_slot = cache.slot_for_id.clone()
    snap_id = cache.id_of_slot.clone()
    q_noop = torch.tensor([[-1, -1, -1, -1]], dtype=torch.int32, device=dev)
    learned_ensure(cache, 0, q_noop, rule)
    assert cache.num_indices.item() == 0
    assert torch.equal(cache.slot_for_id, snap_slot)
    assert torch.equal(cache.id_of_slot, snap_id)

    # Even with a real missing expert mixed with -1 lanes, only the real expert copies and never into scratch tail [16..19].
    q_mix = torch.tensor([[-1, 13, -1, -1]], dtype=torch.int32, device=dev)
    learned_ensure(cache, 0, q_mix, rule)
    assert cache.num_indices.item() == 1
    assert 0 <= cache.slot_for_id[0, 13].item() < 16
    assert (cache.id_of_slot[16:] == -1).all()


def test_dflash_int8_codebooks_and_fp8_pruned_head():
    from freetoken.kernel.triton.dflash import selector_walk
    from freetoken.kernel.triton.fp8_pertensor_linear import fp8_pertensor_linear
    from freetoken.models.dflash.model import _quantize_fp8_rows, _quantize_int8_rows

    torch.manual_seed(0)
    dev = torch.device("cuda")
    bs, slots, top_k, rank, V = 1, 7, 16, 256, 1024
    ids = torch.randint(0, V, (bs, slots, top_k), device=dev, dtype=torch.int64)
    unary = torch.randn(bs, slots, top_k, device=dev, dtype=torch.float32) * 5.0
    state = torch.randn(bs, slots, rank, device=dev, dtype=torch.bfloat16)
    anchor = torch.randint(0, V, (bs,), device=dev, dtype=torch.int64)
    pre = torch.randn(V, rank, device=dev, dtype=torch.bfloat16) * 0.1
    suc = torch.randn(V, rank, device=dev, dtype=torch.bfloat16) * 0.1
    temp = torch.ones(bs, device=dev, dtype=torch.float32)
    greedy = torch.ones(bs, device=dev, dtype=torch.bool)
    uni = torch.rand(bs, slots, device=dev, dtype=torch.float32)

    tok_ref, _ = selector_walk(ids, unary, state, anchor, pre, suc, temp, greedy, uni)
    pre_q, pre_s = _quantize_int8_rows(pre)
    suc_q, suc_s = _quantize_int8_rows(suc)
    tok_q, _ = selector_walk(ids, unary, state, anchor, pre_q, suc_q, temp, greedy, uni, pre_scale=pre_s, suc_scale=suc_s)
    assert (tok_ref == tok_q).float().mean().item() >= 0.85

    w_head = torch.randn(4096, 2048, device=dev, dtype=torch.bfloat16) * 0.05
    x = torch.randn(7, 2048, device=dev, dtype=torch.bfloat16)
    logits_ref = torch.nn.functional.linear(x, w_head)
    wf, sf = _quantize_fp8_rows(w_head)
    logits_fp8 = fp8_pertensor_linear(x, wf, sf, None)
    assert (logits_ref.argmax(-1) == logits_fp8.argmax(-1)).float().mean().item() >= 0.99
    idx_test = torch.tensor([3, 7], device=dev, dtype=torch.int64)
    wf.view(torch.uint8).index_copy_(0, idx_test, wf[:2].clone().view(torch.uint8))
    assert torch.equal(wf[3].view(torch.uint8), wf[0].view(torch.uint8))


def test_mxfp8_split_bit_exact():
    from freetoken.kernel.triton.mxfp8_moe import (
        fused_experts_decode_mxfp8,
        fused_experts_decode_mxfp8_split,
    )

    torch.manual_seed(2)
    dev = torch.device("cuda")
    M, top_k, H, inter, S = 8, 8, 2048, 512, 32
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    gu_w = torch.randn(S, 2 * inter, H, device=dev).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    gu_s = torch.randint(120, 132, (S, 2 * inter, H // 32), device=dev, dtype=torch.uint8)
    dn_w = torch.randn(S, H, inter, device=dev).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    dn_s = torch.randint(120, 132, (S, H, inter // 32), device=dev, dtype=torch.uint8)

    slots = torch.randint(0, S, (M, top_k), device=dev, dtype=torch.int32)
    weights = torch.softmax(torch.randn(M, top_k, device=dev, dtype=torch.float32), dim=-1)
    is_cpu = torch.rand(M, top_k, device=dev) < 0.40
    is_fetched = (~is_cpu) & (torch.rand(M, top_k, device=dev) < 0.20)
    resident = ((~is_cpu) & (~is_fetched)).reshape(-1).to(torch.int32)
    slots_neg = torch.where(is_cpu, torch.full_like(slots, -1), slots)
    weights_gpu = torch.where(is_cpu, torch.zeros_like(weights), weights)

    ref = fused_experts_decode_mxfp8(x, gu_w, gu_s, dn_w, dn_s, weights_gpu, slots_neg)
    called = [0]

    def _copy():
        called[0] += 1

    out_split = fused_experts_decode_mxfp8_split(
        x, gu_w, gu_s, dn_w, dn_s, weights_gpu, slots_neg, resident, _copy,
    )
    assert called[0] == 1
    assert torch.equal(ref, out_split)


def test_nvcc_preflight_and_kernel_cache_fallback(monkeypatch):
    from freetoken.kernel import _toolchain, utils as kutils

    # 1. Missing nvcc raises actionable >= 13.0 message
    _toolchain.check_nvcc_matches_torch.cache_clear()
    monkeypatch.delenv(_toolchain.ALLOW_MISMATCH_ENV, raising=False)
    monkeypatch.setattr(_toolchain, "_is_rocm", lambda: False)
    monkeypatch.setattr(_toolchain, "torch_cuda_major", lambda: 13)
    monkeypatch.setattr(_toolchain, "_nvcc_path", lambda: None)
    with pytest.raises(RuntimeError, match=r"nvcc >= 13\.0"):
        _toolchain.check_nvcc_matches_torch()

    # 2. CUDA 12 nvcc raises actionable >= 13.0 message
    _toolchain.check_nvcc_matches_torch.cache_clear()
    monkeypatch.setattr(_toolchain, "_nvcc_path", lambda: "/usr/bin/nvcc")
    monkeypatch.setattr(_toolchain, "nvcc_release", lambda _: (12, 4))
    with pytest.raises(RuntimeError, match=r"nvcc >= 13\.0"):
        _toolchain.check_nvcc_matches_torch()
    _toolchain.check_nvcc_matches_torch.cache_clear()

    # 3. Prebuilt kernel cache mismatch falls back to None (JIT) unless DISABLE_JIT=1
    monkeypatch.delenv(kutils.DISABLE_JIT_ENV, raising=False)
    monkeypatch.setattr(kutils, "_kernel_cache_dir", lambda: (_ for _ in ()).throw(RuntimeError("version mismatch")))
    assert kutils._load_prebuilt("dummy_kernel") is None

    monkeypatch.setenv(kutils.DISABLE_JIT_ENV, "1")
    with pytest.raises(RuntimeError, match="version mismatch"):
        kutils._load_prebuilt("dummy_kernel")


def test_spec_hooks_extra_reserved_bytes(monkeypatch):
    from freetoken.moe.spec_routes import SpecRouteHooks

    hooks = SpecRouteHooks(
        num_layers=4, num_experts=16, stripes=1, top_k=2, rows=8,
        record_dir=None, predictor_path=None,
    )
    monkeypatch.setenv("FREETOKEN_SPEC_FETCH_SCRATCH", "4")
    assert hooks.extra_reserved_bytes(2 * (1 << 20)) == 8 * (1 << 20)
    hooks.model = {"dummy": torch.zeros(1)}
    assert hooks.extra_reserved_bytes(2 * (1 << 20)) == 40 * (1 << 20)


def test_sep_v10_row_agnostic_mtp(tmp_path, monkeypatch):
    """A sep_v10 predictor trained with rows=8 (DFlash2 k=7) must load cleanly for MTP k=3 (rows=4)."""
    from freetoken.moe.spec_routes import PER_STEP_INPUTS, SpecRouteHooks

    monkeypatch.setenv("FREETOKEN_SPEC_PREFETCH", "0")
    monkeypatch.setenv("FREETOKEN_SPEC_CONF_STOP", "0.0")
    L, E, H, W = 2, 8, 16, 32
    state = {
        "fut.norm.weight": torch.ones(H),
        "fut.norm.bias": torch.zeros(H),
        "fut.inp.weight": torch.randn(W, H + 4) * 0.02,
        "fut.inp.bias": torch.zeros(W),
        "fut.mid.weight": torch.randn(W, W) * 0.02,
        "fut.mid.bias": torch.zeros(W),
        "fut.pool.weight": torch.randn(1, W + 4) * 0.02,
        "fut.pool.bias": torch.zeros(1),
        "fut.gate.weight": torch.randn(4 * L, W) * 0.02,
        "fut.gate.bias": torch.zeros(4 * L),
        "fut.scale": torch.zeros(4, L, 1),
        "fut.head.weight": torch.randn(L * E, W) * 0.02,
        "fut.head.bias": torch.zeros(L * E),
    }
    ckpt = tmp_path / "sep_v10_rows8.pt"
    torch.save(
        {
            "config": {
                "arch": "sep_v10",
                "layers": L,
                "experts": E,
                "rows": 8,
                "top_k": 2,
                "inputs": PER_STEP_INPUTS,
                "ema_decay": 0.9,
                "threshold": 0.5,
                "max_per_layer": 2,
                "num_heads": 4,
            },
            "state": state,
        },
        ckpt,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hooks = SpecRouteHooks(
        num_layers=L, num_experts=E, stripes=1, top_k=2, rows=4,
        record_dir=None, predictor_path=str(ckpt),
    )
    hooks.ema = torch.zeros(L, E, device=dev)
    hooks.last = torch.zeros(L, E, device=dev)
    hooks.anchor = torch.zeros(L, E, device=dev)
    hooks._load_predictor(dev)
    assert hooks._train_rows == 8
    assert hooks.row_position.shape == (4,)
    assert torch.allclose(hooks.row_position.cpu(), torch.tensor([0.0, 0.125, 0.25, 0.375]))
    # Run forward pass with R=4 (MTP k=3)
    hidden = torch.randn(4, H, device=dev)
    q = torch.full((3, 1), 0.9, device=dev)
    tokens = torch.zeros(4, dtype=torch.int64, device=dev)
    hooks._predict(hidden, q, tokens)
    assert hooks.learned is not None
    assert hooks.learned.keep.shape == (L, E)
    assert torch.isfinite(hooks.learned.keep).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mtp_bf16_to_fp8_block128_quant():
    """On-the-fly BF16 -> block-128 FP8 MTP expert quantization halves bytes and matches BF16 decode."""
    from freetoken.kernel.triton.fp8_blockscale_moe import fused_experts_decode_fp8_blockscale
    from freetoken.models.qwen4_exp.mtp import quantize_block128_fp8

    torch.manual_seed(7)
    dev = torch.device("cuda")
    E, H, I = 8, 512, 256
    w_gu = torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16) * 0.05
    w_dn = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16) * 0.05
    q_gu, s_gu = quantize_block128_fp8(w_gu)
    q_dn, s_dn = quantize_block128_fp8(w_dn)

    assert q_gu.dtype == torch.float8_e4m3fn and s_gu.dtype == torch.bfloat16
    assert q_gu.nbytes == w_gu.nbytes // 2
    assert q_dn.nbytes == w_dn.nbytes // 2

    # Verify dequantized weight accuracy and end-to-end fp8_blockscale decode kernel execution
    x = torch.randn(2, H, device=dev, dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 3], [2, 5]], device=dev, dtype=torch.int32)
    topk_w = torch.tensor([[0.6, 0.4], [0.7, 0.3]], device=dev, dtype=torch.float32)

    out_fp8 = fused_experts_decode_fp8_blockscale(x, q_gu, s_gu, q_dn, s_dn, topk_w, topk_ids)
    # Reference BF16 computation
    ref = torch.zeros_like(x, dtype=torch.float32)
    for m in range(2):
        for k in range(2):
            e = int(topk_ids[m, k])
            gu = torch.nn.functional.linear(x[m : m + 1].float(), w_gu[e].float())
            gate, up = gu.chunk(2, dim=-1)
            mid = torch.nn.functional.silu(gate) * up
            dn = torch.nn.functional.linear(mid, w_dn[e].float())
            ref[m : m + 1] += topk_w[m, k] * dn
    rel_err = (out_fp8.float() - ref).norm() / ref.norm().clamp_min(1e-6)
    assert rel_err < 0.06, f"FP8 block-128 MTP decode error too high: {rel_err:.4f}"



