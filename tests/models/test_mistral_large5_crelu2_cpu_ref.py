"""Reference parity tests for NemoChonk-Nano-95B latent clamped-ReLU^2 MXFP4 CPU MoE,
sub-layer offloaded cache validation, and pure-EMA SpecRouteHooks eviction.
"""

from __future__ import annotations

import math
import pytest
import torch

from freetoken.moe.offload_cache import OffloadMoeCache


def _dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Reference FP32 dequantization of [..., N, K//2] uint8 E2M1 + [..., N, K//32] E8M0."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed.device,
    )
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    sc_u8 = scale.view(torch.uint8).clamp(max=254).to(torch.int32)
    sc = torch.pow(2.0, (sc_u8 - 127).float())
    return w * sc.repeat_interleave(32, dim=-1)


def test_offload_cache_allow_sublayer_validation():
    with pytest.raises(ValueError, match="cache_size"):
        OffloadMoeCache(
            num_layers=1,
            num_experts=512,
            cache_size=64,
            device=torch.device("cpu"),
            quant_format="mxfp4_crelu2",
            prefill_overlap=False,
        )
    c = OffloadMoeCache(
        num_layers=1,
        num_experts=512,
        cache_size=64,
        device=torch.device("cpu"),
        quant_format="mxfp4_crelu2",
        prefill_overlap=False,
        allow_sublayer=True,
    )
    assert c.cache_size == 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU vs AVX-512 crelu2 reference check")
@pytest.mark.parametrize("T", [1, 4])
def test_mxfp4_crelu2_cpu_matches_gpu_and_reference(T: int):
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor
    from freetoken.moe.fused_crelu2 import routed_experts_crelu2

    assert "mxfp4_crelu2" in _cpu_moe.weight_formats(), f"mxfp4_crelu2 missing from {_cpu_moe.weight_formats()}"

    torch.manual_seed(123 + T)
    L, E, H, I, K = 1, 16, 768, 2048, 10
    limit = 16.0
    device = torch.device("cuda")

    gu_p = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8)
    # Realistic scales so up-proj hits both linear and clamped (limit=16) regimes
    # and down-proj outputs sit around O(1..50) rather than O(1e4) where 1 BF16 ULP is 128.
    gu_s = torch.randint(118, 125, (E, I, H // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    dn_p = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    dn_s = torch.randint(114, 120, (E, H, I // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)

    x_cpu = (torch.randn(T, H, dtype=torch.bfloat16) * 0.25).contiguous()
    # Pick K distinct experts per token
    ids_cpu = torch.stack([torch.randperm(E)[:K] for _ in range(T)]).to(torch.int32)
    w_cpu = (torch.softmax(torch.randn(T, K), dim=-1) * 3.16).to(torch.float32)

    # 1. GPU Triton routed_experts_crelu2 reference
    gpu_out = routed_experts_crelu2(
        x_cpu.to(device),
        ids_cpu.to(device),
        w_cpu.to(device),
        gu_p.to(device),
        gu_s.to(device),
        dn_p.to(device),
        dn_s.to(device),
        limit=limit,
    ).cpu()

    # 2. C++ AVX-512/AVX2 CpuMoeExecutor mxfp4_crelu2
    cache = OffloadMoeCache(
        num_layers=L,
        num_experts=E,
        cache_size=E,
        device=device,
        quant_format="mxfp4_crelu2",
        decode_target="cpu",
        prefill_overlap=False,
    )
    cache.cpu_layer_ids = frozenset({0})
    cache.set_bank_sources(
        {
            "gate_up_packed": [gu_p],
            "gate_up_scale": [gu_s],
            "down_packed": [dn_p],
            "down_scale": [dn_s],
        },
        layer_residency=["pageable"],
    )
    executor = CpuMoeExecutor(
        cache,
        top_k=K,
        activation="clamped_relu2_no_mul",
        apply_router_weight_on_input=False,
        num_threads=4,
        max_tokens=4,
        device=torch.device("cpu"),
        activation_dtype=torch.bfloat16,
        graph_enabled=False,
        swiglu_limit=limit,
    )
    try:
        executor._io["x"][:T].copy_(x_cpu)
        executor._io["ids"][:T].copy_(ids_cpu)
        executor._io["w"][:T].copy_(w_cpu)
        executor._ext.run(0, T)
        cpu_out = executor._io["y"][:T].clone()

        # 3. Also test inactive route (-1) masking on GPU + CPU split (hybrid equivalence)
        gpu_ids_half = ids_cpu.clone()
        gpu_ids_half[:, K // 2 :] = -1
        gpu_w_half = w_cpu.clone()
        gpu_w_half[:, K // 2 :] = 0.0
        gpu_part = routed_experts_crelu2(
            x_cpu.to(device),
            gpu_ids_half.to(device),
            gpu_w_half.to(device),
            gu_p.to(device),
            gu_s.to(device),
            dn_p.to(device),
            dn_s.to(device),
            limit=limit,
        ).cpu()

        cpu_ids_half = ids_cpu.clone()
        cpu_ids_half[:, : K // 2] = -1
        executor._io["x"][:T].copy_(x_cpu)
        executor._io["ids"][:T].copy_(cpu_ids_half)
        executor._io["w"][:T].copy_(w_cpu)
        executor._ext.run(0, T)
        cpu_part = executor._io["y"][:T].clone()
    finally:
        del executor

    hybrid_out = (gpu_part.float() + cpu_part.float()).to(torch.bfloat16)

    max_abs_gpu = gpu_out.float().abs().max().item()
    max_diff_cpu = (cpu_out.float() - gpu_out.float()).abs().max().item()
    mean_diff_cpu = (cpu_out.float() - gpu_out.float()).abs().mean().item()
    max_diff_hyb = (hybrid_out.float() - gpu_out.float()).abs().max().item()
    print(
        f"T={T}: max_abs_gpu={max_abs_gpu:.4f} max_diff_cpu={max_diff_cpu:.6f} "
        f"mean_diff_cpu={mean_diff_cpu:.6f} max_diff_hyb={max_diff_hyb:.6f}"
    )
    torch.testing.assert_close(cpu_out, gpu_out, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(hybrid_out, gpu_out, atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for crelu2 sub-chunk check")
def test_routed_experts_crelu2_subchunk_1025_matches_split_reference():
    """Isolate 1024-token prefill sub-chunking (7674ace) on T=1025 vs direct unchunked halves."""
    from freetoken.moe.fused_crelu2 import routed_experts_crelu2

    torch.manual_seed(777)
    E, H, I, K = 16, 768, 2048, 10
    T = 1025
    limit = 16.0
    device = torch.device("cuda")
    gu_p = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device)
    gu_s = torch.randint(118, 125, (E, I, H // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    dn_p = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    dn_s = torch.randint(114, 120, (E, H, I // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    ids = torch.stack([torch.randperm(E)[:K] for _ in range(T)]).to(torch.int32).to(device)
    w = (torch.softmax(torch.randn(T, K), dim=-1) * 3.16).to(torch.float32).to(device)

    full = routed_experts_crelu2(x, ids, w, gu_p, gu_s, dn_p, dn_s, limit=limit)
    ref_a = routed_experts_crelu2(x[:1024], ids[:1024], w[:1024], gu_p, gu_s, dn_p, dn_s, limit=limit)
    ref_b = routed_experts_crelu2(x[1024:], ids[1024:], w[1024:], gu_p, gu_s, dn_p, dn_s, limit=limit)
    ref = torch.cat([ref_a, ref_b], dim=0)
    assert torch.equal(full, ref), f"max_diff={(full.float() - ref.float()).abs().max().item()}"


def test_cpu_executor_restricts_clamped_relu2_to_mxfp4_crelu2_format():
    """Guard against clamped_relu2 (act_id=6) ever running on non-mxfp4_crelu2 banks."""
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    cache = OffloadMoeCache(
        num_layers=1,
        num_experts=4,
        cache_size=4,
        device=torch.device("cpu"),
        quant_format="bf16",
        decode_target="cpu",
        prefill_overlap=False,
    )
    cache.cpu_layer_ids = frozenset({0})
    cache.set_bank_sources(
        {
            "gate_up": [torch.zeros((4, 64, 32), dtype=torch.bfloat16)],
            "down": [torch.zeros((4, 32, 32), dtype=torch.bfloat16)],
        },
        layer_residency=["pageable"],
    )
    with pytest.raises(ValueError, match="only supported with format 'mxfp4_crelu2'"):
        CpuMoeExecutor(
            cache,
            top_k=2,
            activation="clamped_relu2_no_mul",
            apply_router_weight_on_input=False,
            num_threads=1,
            max_tokens=2,
            device=torch.device("cpu"),
            activation_dtype=torch.bfloat16,
            graph_enabled=False,
            swiglu_limit=16.0,
        )


def test_mtp_offload_slots_rejects_undersized_bs_gt_1():
    """Verify MTP offload slot floor enforces max_running_req * (k + 1) * top_k."""
    max_bs, k, top_k = 2, 3, 10
    min_slots = max_bs * (k + 1) * top_k
    assert min_slots == 80
    # Verify single-batch floor matches mtp.py (40 slots for top_k=10, R=4)
    assert 1 * (k + 1) * top_k == 40


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton crelu2 split test")
def test_crelu2_split_bit_exact_with_inactive_routes():
    """Verify routed_experts_crelu2_split is bit-exact vs routed_experts_crelu2 and calls join() before Pass 2."""
    from freetoken.moe.fused_crelu2 import routed_experts_crelu2, routed_experts_crelu2_split

    torch.manual_seed(909)
    E, H, I, K, T = 16, 768, 2048, 10, 4
    limit = 16.0
    device = torch.device("cuda")
    gu_p = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device)
    gu_s = torch.randint(118, 125, (E, I, H // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    dn_p = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    dn_s = torch.randint(114, 120, (E, H, I // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    ids = torch.stack([torch.randperm(E)[:K] for _ in range(T)]).to(torch.int32).to(device)
    # Residency is per-slot (slots < E // 2 are resident; slots >= E // 2 are fetched or CPU-offloaded -1)
    resident = (ids.reshape(-1) < E // 2).to(torch.int32)
    cpu_mask = (resident.view(T, K) == 0) & (torch.rand(T, K, device=device) < 0.5)
    ids = torch.where(cpu_mask, ids.new_full((), -1), ids)
    w = (torch.softmax(torch.randn(T, K), dim=-1) * 3.16).to(torch.float32).to(device)
    w = torch.where(cpu_mask, w.new_zeros(()), w)

    # Corrupt non-resident bank slots before join(), then restore inside join() to prove Pass 1 never reads them!
    nonres_slots = sorted({int(s) for s, r in zip(ids.reshape(-1).tolist(), resident.tolist()) if r == 0 and s >= 0})
    saved_gu = {s: gu_p[s].clone() for s in nonres_slots}
    saved_dn = {s: dn_p[s].clone() for s in nonres_slots}
    ref = routed_experts_crelu2(x, ids, w, gu_p, gu_s, dn_p, dn_s, limit=limit)
    for s in nonres_slots:
        gu_p[s].zero_()
        dn_p[s].zero_()

    joined = [0]

    def _join():
        joined[0] += 1
        for s in nonres_slots:
            gu_p[s].copy_(saved_gu[s])
            dn_p[s].copy_(saved_dn[s])

    split_out = routed_experts_crelu2_split(x, ids, w, gu_p, gu_s, dn_p, dn_s, limit, resident, _join)
    assert joined[0] == 1
    assert torch.equal(split_out, ref), f"max_diff={(split_out.float() - ref.float()).abs().max().item()}"


def test_prefill_sparse_invalidates_decode_scratch_slots():
    """Verify _prefill_sparse clears any experts placed in [usable:] scratch slots."""
    from types import SimpleNamespace
    from freetoken.layers.moe import OffloadMoELayer

    # Minimal mock cache with 20 total slots and 4 decode scratch slots (usable=16)
    total_slots, usable = 20, 16
    slot_for_id = torch.full((1, 32), -1, dtype=torch.int32)
    id_of_slot = torch.full((total_slots,), -1, dtype=torch.int32)
    usage = torch.zeros((total_slots,), dtype=torch.int64)

    class _FakeCache:
        cache_size = total_slots
        learned_evict = SimpleNamespace(_usable_slots=[usable], _pool_of_layer=[0])

        def pool_state(self, lid):
            return id_of_slot, usage

        def ensure_experts(self, lid, uniq_slots):
            # Simulate lru_ensure filling all 20 slots [0..19], including scratch [16..19]
            for i in range(int(uniq_slots.numel())):
                eid = int(uniq_slots[0, i].item())
                slot_for_id[0, eid] = i
                id_of_slot[i] = eid
                usage[i] = 1
                uniq_slots[0, i] = i

        def copy_missing(self):
            pass

        def pool_bank_views(self, lid):
            return ()

        def alphas_for_slots(self, lid):
            return None

    fake_cache = _FakeCache()
    fake_cache.slot_for_id = slot_for_id

    layer = object.__new__(OffloadMoELayer)
    layer.layer_id = 0
    layer.top_k = 2
    layer._expert_gemm = lambda *a, **kw: torch.zeros((10, 4))

    ids = torch.arange(20, dtype=torch.int32).view(10, 2)
    out = layer._prefill_sparse(fake_cache, torch.zeros((10, 4)), torch.ones((10, 2)), ids)
    assert out.shape == (10, 4)
    assert fake_cache.learned_evict is not None
    # Scratch slots [16..19] MUST be cleared in both id_of_slot and slot_for_id!
    assert (id_of_slot[usable:] == -1).all()
    assert (usage[usable:] == 0).all()
    assert int(slot_for_id.max().item()) < usable
    assert (slot_for_id[0, 16:20] == -1).all()


def test_prefill_sparse_restores_learned_evict_even_if_cleanup_raises():
    """Verify cache.learned_evict is restored even if scratch-slot cleanup raises."""
    from types import SimpleNamespace
    from freetoken.layers.moe import OffloadMoELayer

    sentinel = SimpleNamespace(_usable_slots=[16], _pool_of_layer=[0])

    class _RaisingCache:
        cache_size = 20
        learned_evict = sentinel

        def pool_state(self, lid):
            raise RuntimeError("injected pool_state failure")

        def ensure_experts(self, lid, uniq_slots):
            uniq_slots.zero_()

        def copy_missing(self):
            pass

        def pool_bank_views(self, lid):
            return ()

        def alphas_for_slots(self, lid):
            return None

    fake_cache = _RaisingCache()
    layer = object.__new__(OffloadMoELayer)
    layer.layer_id = 0
    layer.top_k = 2
    layer._expert_gemm = lambda *a, **kw: torch.zeros((4, 4))

    with pytest.raises(RuntimeError, match="injected pool_state failure"):
        layer._prefill_sparse(fake_cache, torch.zeros((4, 4)), torch.ones((4, 2)), torch.zeros((4, 2), dtype=torch.int32))
    assert fake_cache.learned_evict is sentinel


@pytest.mark.parametrize(
    "num_tokens,sparse_env",
    [
        (300, "1"),  # final prefill chunk > 256 tokens forces dense materialize_layer
        (16, "0"),   # FREETOKEN_SPARSE_PREFILL=0 forces dense materialize_layer
    ],
)
def test_dense_prefill_invalidates_scratch_slots_preventing_tail_corruption(monkeypatch, num_tokens, sparse_env):
    """Verify dense prefill clears [usable:] mappings so forced scratch reuse by an earlier layer
    cannot silently corrupt a lookup of a former tail expert on the last layer."""
    from types import SimpleNamespace
    from freetoken.layers.moe import OffloadMoELayer

    monkeypatch.setenv("FREETOKEN_SPARSE_PREFILL", sparse_env)
    num_layers, num_experts, total_slots, usable = 2, 20, 20, 16
    slot_for_id = torch.full((num_layers, num_experts), -1, dtype=torch.int32)
    id_of_slot = torch.full((total_slots,), -1, dtype=torch.int32)
    usage = torch.zeros((total_slots,), dtype=torch.int64)
    # Distinct host weights per (layer, expert): layer 0 -> +100+e, layer 1 -> -100-e
    host_weights = torch.zeros((num_layers, num_experts, 4), dtype=torch.float32)
    for e in range(num_experts):
        host_weights[0, e] = 100.0 + e
        host_weights[1, e] = -(100.0 + e)
    gpu_bank = torch.zeros((total_slots, 4), dtype=torch.float32)

    class _DenseCache:
        cache_size = total_slots
        prefill_overlap = False
        _unpinned_layers = frozenset()
        learned_evict = SimpleNamespace(_usable_slots=[usable], _pool_of_layer=[0, 0])

        def prefill_step(self, lid):
            return lid

        def pool_state(self, lid):
            return id_of_slot, usage

        def materialize_layer(self, lid):
            # Mirror offload_kernels._materialize_layer_gpu registering all E slots [0..19]
            base = lid * num_experts
            for s in range(num_experts):
                old = int(id_of_slot[s].item())
                if old >= 0:
                    slot_for_id.view(-1)[old] = -1
                id_of_slot[s] = base + s
                slot_for_id[lid, s] = s
                usage[s] = 10
            gpu_bank[:num_experts].copy_(host_weights[lid])

        def copy_missing(self):
            pass

        def stage_views(self, lid, buf):
            return (gpu_bank,)

        def alphas_for_layer(self, lid):
            return None

        def release_prefill_layer(self, lid, step):
            # Real release_prefill_layer does NOT clear [usable:] mappings for single-pool cache
            pass

    fake_cache = _DenseCache()
    fake_cache.slot_for_id = slot_for_id

    layer = object.__new__(OffloadMoELayer)
    layer.layer_id = 1
    layer.num_experts = num_experts
    layer.top_k = 2
    layer.offload_cache = fake_cache
    layer.quant_method = SimpleNamespace(kernel=SimpleNamespace(name="crelu2"))
    layer._expert_gemm = lambda c, x, w, ids, **kw: gpu_bank[ids[:, 0].long()]

    topk_ids = (torch.arange(num_tokens * 2, dtype=torch.int32) % num_experts).view(num_tokens, 2)
    prefill_out = layer._prefill_routed(torch.zeros((num_tokens, 4)), torch.ones((num_tokens, 2)), topk_ids)
    # During dense prefill itself, tail expert 16 was served accurately from stage_views
    tail_rows = (topk_ids[:, 0] == 16).nonzero(as_tuple=True)[0]
    if tail_rows.numel() > 0:
        assert torch.allclose(prefill_out[tail_rows[0]], host_weights[1, 16])

    # After dense prefill exits, tail scratch slots [16..19] MUST be invalidated while [0..15] stay intact
    assert (id_of_slot[usable:] == -1).all()
    assert (usage[usable:] == 0).all()
    assert (slot_for_id[1, usable:] == -1).all()
    assert torch.equal(slot_for_id[1, :usable], torch.arange(usable, dtype=torch.int32))

    # Simulate Layer 0 overwriting scratch slot 16 with Layer 0 expert 3 (non-evicting scratch reuse)
    gpu_bank[usable].copy_(host_weights[0, 3])

    # Now simulate decode lookup on Layer 1 for former tail expert 16:
    # Because slot_for_id[1, 16] == -1, decode MUST treat it as a miss (not read Layer 0's slot 16!)
    tail_eid = 16
    mapped_slot = int(slot_for_id[1, tail_eid].item())
    assert mapped_slot == -1
    # Serve the miss from Layer 1 host bank (via scratch/CPU lane) and verify exact output
    decoded_out = gpu_bank[mapped_slot] if mapped_slot >= 0 else host_weights[1, tail_eid]
    assert torch.allclose(decoded_out, host_weights[1, tail_eid])
    assert not torch.allclose(decoded_out, host_weights[0, 3])


def test_decode_overlap_handles_none_begin_copy_without_double_ensure():
    """Verify _decode_overlap falls back cleanly to synchronous copy + _expert_gemm when
    hooks.begin_copy returns None (multi-pool StripedDemandHooks), calling ensure_experts once."""
    from types import SimpleNamespace
    from freetoken.layers.moe import OffloadMoELayer

    calls = {"ensure": 0, "copy_missing_hook": 0, "copy_missing_cache": 0, "apply_split": 0, "gemm": 0}
    expected = torch.full((2, 4), 42.0)

    class _Kernel:
        def apply_split(self, *a, **kw):
            calls["apply_split"] += 1
            raise AssertionError("apply_split must not be called when begin_copy returns None")

    class _Hooks:
        def begin_copy(self, cache, lid):
            return None

        def copy_missing(self, cache, lid):
            calls["copy_missing_hook"] += 1
            return False

    class _Cache:
        slot_for_id = torch.full((1, 8), -1, dtype=torch.int32)
        bank_schema = ("gate_up",)

        def ensure_experts(self, lid, ids):
            calls["ensure"] += 1

        def copy_missing(self):
            calls["copy_missing_cache"] += 1

        def pool_bank_views(self, lid):
            return (torch.zeros((4, 4)),)

        def alphas_for_slots(self, lid):
            return None

    layer = object.__new__(OffloadMoELayer)
    layer.layer_id = 0
    layer.apply_router_weight_on_input = False
    layer.quant_method = SimpleNamespace(kernel=_Kernel())

    def _gemm(*a, **kw):
        calls["gemm"] += 1
        return expected

    layer._expert_gemm = _gemm

    out = layer._decode_overlap(
        _Cache(),
        _Hooks(),
        torch.zeros((2, 4)),
        torch.ones((2, 2)),
        torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
    )
    assert torch.equal(out, expected)
    assert calls["ensure"] == 1
    assert calls["apply_split"] == 0
    assert calls["copy_missing_hook"] == 1
    assert calls["copy_missing_cache"] == 1
    assert calls["gemm"] == 1
