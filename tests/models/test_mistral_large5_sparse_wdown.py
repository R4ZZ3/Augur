"""Unit tests for NemoChonk (Mistral Large 5) column-major sparse W_down (AVX-512 CPU + GPU Triton)."""
from __future__ import annotations

import pytest
import torch


def _make_synthetic_mxfp4_crelu2(
    *, num_layers: int = 1, num_experts: int = 16, h: int = 512, inter: int = 3072, seed: int = 7
):
    g = torch.Generator().manual_seed(seed)
    gate_up = torch.randint(0, 256, (num_experts, inter, h // 2), dtype=torch.uint8, generator=g)
    gate_up_scale = torch.randint(120, 130, (num_experts, inter, h // 32), dtype=torch.uint8, generator=g)
    down = torch.randint(0, 256, (num_experts, h, inter // 2), dtype=torch.uint8, generator=g)
    down_scale = torch.randint(120, 130, (num_experts, h, inter // 32), dtype=torch.uint8, generator=g)
    # Include edge E8M0 scale codes (0, 1, 127) on expert 0
    down_scale[0, 0, 0] = 0
    down_scale[0, 1, 0] = 1
    down_scale[0, 2, 0] = 127
    return gate_up, gate_up_scale, down, down_scale


def test_repack_mxfp4_down_col_matches_torch_bit_exact():
    from freetoken.kernel import _cpu_moe
    from freetoken.layers.quantization.moe.mxfp4 import _repack_down_col_torch

    assert getattr(_cpu_moe, "supports_mxfp4_down_col", lambda: False)()
    _, _, down, _ = _make_synthetic_mxfp4_crelu2(num_experts=4, h=512, inter=3072, seed=11)
    ref = _repack_down_col_torch(down, 512, 3072)
    got = torch.empty_like(ref)
    _cpu_moe.repack_mxfp4_down_col(down.numpy(), got.numpy(), 4, 512, 3072)
    assert torch.equal(got, ref)


def test_repack_mxfp4_down_col_rejects_malformed_shapes_before_native_call(monkeypatch):
    from freetoken.kernel import _cpu_moe
    from freetoken.layers.quantization.moe.base import MoEConfig
    from freetoken.layers.quantization.moe.mxfp4 import ClampedRelu2Mxfp4MoEKernel

    calls = {"n": 0}

    def _spy_repack(*args, **kwargs):
        calls["n"] += 1
        raise AssertionError("native repack_mxfp4_down_col must not be reached on malformed shapes")

    monkeypatch.setattr(_cpu_moe, "repack_mxfp4_down_col", _spy_repack)
    monkeypatch.setenv("FREETOKEN_CPU_MOE_SPARSE_WDOWN", "1")
    kernel = ClampedRelu2Mxfp4MoEKernel()

    def _mk_cfg(h: int, inter: int):
        return MoEConfig(
            hidden=h, intermediate=inter, num_experts=2, top_k=2,
            activation="clamped_relu2_no_mul", interleaved=False,
            alpha=1.0, beta=0.0, tp_size=1,
        )

    # Unsupported layout dims rejected fail-closed in layout()
    for bad_h, bad_i in [(512, 512), (512, 65568), (500, 3072), (512, 3070), (0, 3072)]:
        with pytest.raises(ValueError):
            kernel.layout(_mk_cfg(bad_h, bad_i))

    # Malformed piece / destination shapes rejected in pack() before any native call
    h, inter, e = 64, 128, 2
    cfg = _mk_cfg(h, inter)
    gu = torch.zeros((e, inter, h // 2), dtype=torch.uint8)
    gus = torch.zeros((e, inter, h // 32), dtype=torch.uint8)
    dn_ok = torch.zeros((e, h, inter // 2), dtype=torch.uint8)
    dns_ok = torch.zeros((e, h, inter // 32), dtype=torch.uint8)

    def _fresh_out(e_out=e):
        return {
            "gate_up": torch.empty((e, inter, h // 2), dtype=torch.uint8),
            "gate_up_scale": torch.empty((e, inter, h // 32), dtype=torch.uint8),
            "down": torch.empty((e_out, inter, h // 2), dtype=torch.uint8),
            "down_scale": torch.empty((e_out, inter // 32, h), dtype=torch.uint8),
        }

    # (a) Half-height down piece
    with pytest.raises(ValueError, match="Malformed src down"):
        kernel.pack(
            {"gate_up": gu, "gate_up_scale": gus, "down": torch.zeros((e, h // 2, inter // 2), dtype=torch.uint8), "down_scale": dns_ok},
            cfg, _fresh_out(),
        )
    # (b) Mismatched destination E
    with pytest.raises(ValueError, match="Malformed dst down"):
        kernel.pack(
            {"gate_up": gu, "gate_up_scale": gus, "down": dn_ok, "down_scale": dns_ok},
            cfg, _fresh_out(e_out=e + 1),
        )
    # (c) Mismatched src down_scale shape
    with pytest.raises(ValueError, match="Malformed src down_scale"):
        kernel.pack(
            {"gate_up": gu, "gate_up_scale": gus, "down": dn_ok, "down_scale": torch.zeros((e, h // 2, inter // 32), dtype=torch.uint8)},
            cfg, _fresh_out(),
        )
    # (d) Inconsistent col down vs row down_scale destination
    bad_out = _fresh_out()
    bad_out["down_scale"] = torch.empty((e, h, inter // 32), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Inconsistent column-major"):
        kernel.pack({"gate_up": gu, "gate_up_scale": gus, "down": dn_ok, "down_scale": dns_ok}, cfg, bad_out)
    assert calls["n"] == 0


def test_repack_mxfp4_down_col_native_buffer_bounds():
    from freetoken.kernel import _cpu_moe
    from freetoken.layers.quantization.moe.mxfp4 import _repack_down_col_torch

    src = torch.zeros((2, 64, 64), dtype=torch.uint8)
    dst = torch.zeros((2, 128, 32), dtype=torch.uint8)
    short_src = torch.zeros((2, 32, 64), dtype=torch.uint8)
    with pytest.raises(ValueError):
        _cpu_moe.repack_mxfp4_down_col(short_src.numpy(), dst.numpy(), 2, 64, 128)
    with pytest.raises(ValueError):
        _cpu_moe.repack_mxfp4_down_col(src.numpy(), src.numpy(), 2, 64, 128)
    with pytest.raises(ValueError):
        _cpu_moe.repack_mxfp4_down_col(src.numpy(), dst.numpy(), 2, 64, 64)
    with pytest.raises(ValueError):
        _cpu_moe.repack_mxfp4_down_col(src.numpy(), dst.numpy(), 2, 64, 65568)

    # Overlapping offset byte ranges in both directions must fail closed; adjacent disjoint must succeed.
    nbytes = 1 * 64 * (128 // 2)  # 4096 bytes
    shared = torch.arange(nbytes + 1, dtype=torch.int64).remainder(256).to(torch.uint8)
    with pytest.raises(ValueError, match="overlap"):
        _cpu_moe.repack_mxfp4_down_col(shared[:nbytes].numpy(), shared[1:].numpy(), 1, 64, 128)
    with pytest.raises(ValueError, match="overlap"):
        _cpu_moe.repack_mxfp4_down_col(shared[1:].numpy(), shared[:nbytes].numpy(), 1, 64, 128)

    adj = torch.empty(2 * nbytes, dtype=torch.uint8)
    g = torch.Generator().manual_seed(71)
    adj[:nbytes].copy_(torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=g))
    _cpu_moe.repack_mxfp4_down_col(adj[:nbytes].numpy(), adj[nbytes:].numpy(), 1, 64, 128)
    ref_adj = _repack_down_col_torch(adj[:nbytes].view(1, 64, 64), 64, 128)
    assert torch.equal(adj[nbytes:].view(1, 128, 32), ref_adj)


def test_cpu_moe_sparse_wdown_matches_row_major():
    from types import SimpleNamespace
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    h, inter, num_experts, top_k, bs = 512, 3072, 16, 10, 4
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=23)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    def _run(down_t, down_s_t):
        cache = SimpleNamespace(
            num_layers=1,
            num_experts=num_experts,
            quant_format="mxfp4_crelu2",
            bank_sources={
                "gate_up": [gu],
                "gate_up_scale": [gus],
                "down": [down_t],
                "down_scale": [down_s_t],
            },
        )
        ex = CpuMoeExecutor(
            cache,
            top_k=top_k,
            activation="clamped_relu2_no_mul",
            apply_router_weight_on_input=False,
            num_threads=4,
            max_tokens=bs,
            device=torch.device("cpu"),
            swiglu_limit=7.0,
        )
        torch.manual_seed(99)
        x = (torch.randn(bs, h, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(bs)]).to(torch.int32)
        w = torch.full((bs, top_k), 0.1, dtype=torch.float32)
        ex._io["x"][:bs].copy_(x)
        ex._io["ids"][:bs].copy_(ids)
        ex._io["w"][:bs].copy_(w)
        ex._ext.run(0, bs)
        return ex._io["y"][:bs].clone()

    y_row = _run(dn, dns)
    y_col = _run(dn_col, dns_col)
    max_diff = (y_row.float() - y_col.float()).abs().max().item()
    # Both paths accumulate in fp32 per 32-element block and round to bf16 -> exact or <= 1 ULP
    assert max_diff <= 1e-1 * max(1.0, y_row.float().abs().max().item()) * 0.02, f"max_diff={max_diff}"
    rel_err = (y_row.float() - y_col.float()).abs().mean().item() / max(1e-6, y_row.float().abs().mean().item())
    assert rel_err < 1e-3, f"rel_err={rel_err} max_diff={max_diff}"


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
def test_cpu_moe_sparse_wdown_isa_tiers_match_scalar_reference(isa: str, monkeypatch):
    """Verify down_col_sparse_avx2, down_col_sparse_avx512, and down_col_sparse_scalar match tightly."""
    from types import SimpleNamespace
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    h, inter, num_experts, top_k, bs = 768, 4096, 8, 4, 2
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=53)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    torch.manual_seed(141)
    x = (torch.randn(bs, h, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(bs)]).to(torch.int32)
    w = torch.full((bs, top_k), 0.25, dtype=torch.float32)

    def _run_with_isa(tier: str):
        monkeypatch.setenv("FREETOKEN_CPU_MOE_ISA", tier)
        cache = SimpleNamespace(
            num_layers=1,
            num_experts=num_experts,
            quant_format="mxfp4_crelu2",
            bank_sources={
                "gate_up": [gu],
                "gate_up_scale": [gus],
                "down": [dn_col],
                "down_scale": [dns_col],
            },
        )
        ex = CpuMoeExecutor(
            cache,
            top_k=top_k,
            activation="clamped_relu2_no_mul",
            apply_router_weight_on_input=False,
            num_threads=4,
            max_tokens=bs,
            device=torch.device("cpu"),
            swiglu_limit=7.0,
        )
        ex._io["x"][:bs].copy_(x)
        ex._io["ids"][:bs].copy_(ids)
        ex._io["w"][:bs].copy_(w)
        ex._ext.run(0, bs)
        return ex.isa, ex._io["y"][:bs].clone()

    _, y_ref = _run_with_isa("scalar")
    got_isa, y_got = _run_with_isa(isa)
    expected_prefix = {"scalar": "scalar", "avx2": "avx2", "avx512": "avx512f"}[isa]
    if not got_isa.startswith(expected_prefix):
        pytest.skip(f"host selected {got_isa} for requested {isa}")
    rel_err = (y_got.float() - y_ref.float()).abs().mean().item() / max(1e-6, y_ref.float().abs().mean().item())
    assert rel_err < 1e-3, f"isa={got_isa} rel_err={rel_err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_triton_sparse_wdown_matches_row_major():
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.fused_crelu2 import routed_experts_crelu2, routed_experts_crelu2_split

    h, inter, num_experts, top_k, bs = 512, 3072, 16, 10, 4
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=31)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    dev = torch.device("cuda")
    gu_g, gus_g = gu.to(dev), gus.to(dev)
    dn_g, dns_g = dn.to(dev), dns.to(dev)
    dnc_g, dnsc_g = dn_col.to(dev), dns_col.to(dev)

    torch.manual_seed(77)
    x = (torch.randn(bs, h, dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(num_experts, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    ids[0, 0] = -1  # test inactive slot skip too
    w = torch.full((bs, top_k), 0.1, dtype=torch.float32, device=dev)

    y_row = routed_experts_crelu2(x, ids, w, gu_g, gus_g, dn_g, dns_g, 7.0)
    y_col = routed_experts_crelu2(x, ids, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0)
    rel_err = (y_row.float() - y_col.float()).abs().mean().item() / max(1e-6, y_row.float().abs().mean().item())
    assert rel_err < 1e-3, f"GPU col-major rel_err={rel_err}"

    resident = (torch.arange(bs * top_k, device=dev) % 2).to(torch.int32)
    y_col_split = routed_experts_crelu2_split(x, ids, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, resident, lambda: None)
    assert torch.equal(y_col_split, y_col)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_triton_sparse_wdown_grouped_prefill_matches_row_major():
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.fused_crelu2 import routed_experts_crelu2, routed_experts_crelu2_prefill

    h, inter, num_experts, top_k, t_len = 512, 3072, 16, 10, 160
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=41)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    dev = torch.device("cuda")
    gu_g, gus_g = gu.to(dev), gus.to(dev)
    dn_g, dns_g = dn.to(dev), dns.to(dev)
    dnc_g, dnsc_g = dn_col.to(dev), dns_col.to(dev)

    torch.manual_seed(123)
    x = (torch.randn(t_len, h, dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(num_experts, device=dev)[:top_k] for _ in range(t_len)]).to(torch.int32)
    w = torch.full((t_len, top_k), 0.1, dtype=torch.float32, device=dev)

    # Exact FP32-exp2 reference handles edge E8M0 codes (0, 1); col-major grouped prefill must stay finite & accurate
    y_ref = routed_experts_crelu2(x, ids, w, gu_g, gus_g, dn_g, dns_g, 7.0)
    y_col = routed_experts_crelu2_prefill(x, ids, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, num_experts)
    assert torch.isfinite(y_col).all()
    rel_err = (y_ref.float() - y_col.float()).abs().mean().item() / max(1e-6, y_ref.float().abs().mean().item())
    assert rel_err < 1e-3, f"GPU grouped prefill col-major vs ref rel_err={rel_err}"

    # Normal E8M0 range [2..254]: also matches row-major grouped prefill directly
    dns_norm = dns.clamp(min=2)
    y_row = routed_experts_crelu2_prefill(x, ids, w, gu_g, gus_g, dn_g, dns_norm.to(dev), 7.0, num_experts)
    y_col_norm = routed_experts_crelu2_prefill(
        x, ids, w, gu_g, gus_g, dnc_g, dns_norm.transpose(-1, -2).contiguous().to(dev), 7.0, num_experts
    )
    rel_err_row = (y_row.float() - y_col_norm.float()).abs().mean().item() / max(1e-6, y_row.float().abs().mean().item())
    assert rel_err_row < 1e-3, f"GPU grouped prefill col-major vs row-major rel_err={rel_err_row}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("t_len", [32, 513])
def test_gpu_triton_sparse_wdown_prefill_inactive_slots_and_bounds(t_len):
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.fused_crelu2 import routed_experts_crelu2, routed_experts_crelu2_prefill

    h, inter, num_experts, top_k = 256, 512, 8, 4
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=53 + t_len)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    dev = torch.device("cuda")
    gu_g, gus_g = gu.to(dev), gus.to(dev)
    dn_g, dns_g = dn.to(dev), dns.to(dev)
    dnc_g, dnsc_g = dn_col.to(dev), dns_col.to(dev)

    torch.manual_seed(200 + t_len)
    x = (torch.randn(t_len, h, dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    w = torch.full((t_len, top_k), 0.25, dtype=torch.float32, device=dev)

    # 1. All -1 inactive slots -> exact zeros for both GROUPED=0 (is_prefill=True) and GROUPED=1
    ids_all_neg = torch.full((t_len, top_k), -1, dtype=torch.int32, device=dev)
    y0_all = routed_experts_crelu2(x, ids_all_neg, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, is_prefill=True)
    y1_all = routed_experts_crelu2_prefill(x, ids_all_neg, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, num_experts)
    assert torch.all(y0_all == 0)
    assert torch.all(y1_all == 0)

    # 2. Mixed -1 and active slots -> matches row-major reference with zero uninitialized garbage
    ids_mix = torch.randint(0, num_experts, (t_len, top_k), dtype=torch.int32, device=dev)
    ids_mix[::2, 0] = -1
    ids_mix[-1, :] = -1  # last token (including across 512 sub-chunk boundary at 513) fully inactive
    y_ref = routed_experts_crelu2(x, ids_mix, w, gu_g, gus_g, dn_g, dns_g, 7.0, is_prefill=True)
    y0_mix = routed_experts_crelu2(x, ids_mix, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, is_prefill=True)
    y1_mix = routed_experts_crelu2_prefill(x, ids_mix, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, num_experts)
    assert torch.all(y0_mix[-1] == 0)
    assert torch.all(y1_mix[-1] == 0)
    rel0 = (y_ref.float() - y0_mix.float()).abs().mean().item() / max(1e-6, y_ref.float().abs().mean().item())
    rel1 = (y_ref.float() - y1_mix.float()).abs().mean().item() / max(1e-6, y_ref.float().abs().mean().item())
    assert rel0 < 1e-3 and rel1 < 1e-3, f"t_len={t_len} rel0={rel0} rel1={rel1}"

    # 3. Out-of-range positive expert id fails closed before kernel launch
    ids_oob = torch.zeros((t_len, top_k), dtype=torch.int32, device=dev)
    ids_oob[-1, -1] = num_experts
    with pytest.raises(ValueError, match="out of range"):
        routed_experts_crelu2(x, ids_oob, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, is_prefill=True)
    with pytest.raises(ValueError, match="out of range"):
        routed_experts_crelu2_prefill(x, ids_oob, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, num_experts)


def test_routed_experts_crelu2_no_host_item_on_row_major_prefill_and_decode(monkeypatch):
    """Ensure ordinary row-major GROUPED=0 prefill and decode (row & col) perform zero Tensor.item() host syncs."""
    import freetoken.moe.fused_crelu2 as fc_mod

    item_calls = {"n": 0}
    orig_item = torch.Tensor.item

    def _spy_item(self):
        item_calls["n"] += 1
        return orig_item(self)

    def _fake_routes(x, topk_ids, topk_weights, gate_up, gate_up_scale, down, down_scale, limit, *, allow_inactive=True):
        return torch.zeros((x.shape[0], topk_ids.shape[1], x.shape[1]), dtype=x.dtype, device=x.device)

    monkeypatch.setattr(fc_mod, "_crelu2_routes", _fake_routes)
    monkeypatch.setattr(torch.Tensor, "item", _spy_item)

    h, inter, s, top_k = 256, 512, 8, 4
    gu = torch.zeros((s, inter, h // 2), dtype=torch.uint8)
    gus = torch.zeros((s, inter, h // 32), dtype=torch.uint8)
    dn_row = torch.zeros((s, h, inter // 2), dtype=torch.uint8)
    dns_row = torch.zeros((s, h, inter // 32), dtype=torch.uint8)
    dn_col = torch.zeros((s, inter, h // 2), dtype=torch.uint8)
    dns_col = torch.zeros((s, inter // 32, h), dtype=torch.uint8)

    for t_len in (4, 32, 513):
        x = torch.zeros((t_len, h), dtype=torch.bfloat16)
        ids = torch.zeros((t_len, top_k), dtype=torch.int32)
        w = torch.ones((t_len, top_k), dtype=torch.float32)
        # 1. Ordinary row-major prefill (GROUPED=0): zero host .item() calls
        fc_mod.routed_experts_crelu2(x, ids, w, gu, gus, dn_row, dns_row, 7.0, is_prefill=True)
        # 2. Row-major decode: zero host .item() calls
        fc_mod.routed_experts_crelu2(x, ids, w, gu, gus, dn_row, dns_row, 7.0, is_prefill=False)
        # 3. Col-major decode: zero host .item() calls (CUDA-graph safe)
        fc_mod.routed_experts_crelu2(x, ids, w, gu, gus, dn_col, dns_col, 7.0, is_prefill=False)
    assert item_calls["n"] == 0


def test_cpu_moe_colliding_r4_gate_up_multi_and_fused_prep_exact():
    """Verify colliding R=4 routes (2, 3, and 4 tokens sharing experts) match single-token serial execution bit-exactly."""
    from types import SimpleNamespace
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    h, inter, num_experts, top_k, bs = 512, 3072, 16, 10, 4
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=89)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    def _make_exec(down_t, down_s_t):
        cache = SimpleNamespace(
            num_layers=1,
            num_experts=num_experts,
            quant_format="mxfp4_crelu2",
            bank_sources={"gate_up": [gu], "gate_up_scale": [gus], "down": [down_t], "down_scale": [down_s_t]},
        )
        return CpuMoeExecutor(
            cache, top_k=top_k, activation="clamped_relu2_no_mul", apply_router_weight_on_input=False,
            num_threads=4, max_tokens=bs, device=torch.device("cpu"), swiglu_limit=7.0,
        )

    torch.manual_seed(314)
    x = (torch.randn(bs, h, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    # Construct heavy R=4 collisions: expert 0 hit by all 4 tokens, expert 1 by 3 tokens, expert 2 by 2 tokens,
    # plus unique experts and an inactive (-1) slot on token 3.
    ids = torch.tensor([
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [0, 1, 2, 10, 11, 12, 3, 4, 5, 6],
        [0, 1, 13, 14, 15, 7, 8, 9, 10, 11],
        [0, -1, 12, 13, 14, 15, 3, 4, 5, 6],
    ], dtype=torch.int32)
    w = torch.full((bs, top_k), 0.1, dtype=torch.float32)

    for down_t, down_s_t, label in [(dn, dns, "row_major"), (dn_col, dns_col, "col_major")]:
        ex = _make_exec(down_t, down_s_t)
        # Batched R=4 run (exercises gate_up_multi for M=4, M=3, M=2 + fused block-nonzero Pass 1)
        ex._io["x"][:bs].copy_(x)
        ex._io["ids"][:bs].copy_(ids)
        ex._io["w"][:bs].copy_(w)
        ex._ext.run(0, bs)
        y_batch = ex._io["y"][:bs].clone()

        # Token-by-token bs=1 reference (never grouped -> always gate_up_route single-token path)
        ys_single = []
        for t in range(bs):
            ex._io["x"][:1].copy_(x[t : t + 1])
            ex._io["ids"][:1].copy_(ids[t : t + 1])
            ex._io["w"][:1].copy_(w[t : t + 1])
            ex._ext.run(0, 1)
            ys_single.append(ex._io["y"][:1].clone())
        y_single = torch.cat(ys_single, dim=0)
        assert torch.equal(y_batch, y_single), (
            f"{label} colliding R=4 mismatch: max_diff={(y_batch.float() - y_single.float()).abs().max().item()}"
        )


def test_cpu_moe_wakeup_spin_and_idle_park_resume():
    """Exercise repeated spin_wait on/off transitions and >50ms idle park/resume under a hard subprocess timeout."""
    import subprocess
    import sys

    script = r"""
import time
from types import SimpleNamespace
import torch
from freetoken.moe.cpu_executor import CpuMoeExecutor

torch.manual_seed(7)
h, inter, num_experts, top_k, bs = 128, 256, 8, 4, 2
gu = torch.randint(0, 256, (num_experts, inter, h // 2), dtype=torch.uint8)
gus = torch.full((num_experts, inter, h // 32), 127, dtype=torch.uint8)
dn = torch.randint(0, 256, (num_experts, h, inter // 2), dtype=torch.uint8)
dns = torch.full((num_experts, h, inter // 32), 127, dtype=torch.uint8)
cache = SimpleNamespace(
    num_layers=1,
    num_experts=num_experts,
    quant_format="mxfp4_crelu2",
    bank_sources={"gate_up": [gu], "gate_up_scale": [gus], "down": [dn], "down_scale": [dns]},
)
ex = CpuMoeExecutor(
    cache, top_k=top_k, activation="clamped_relu2_no_mul", apply_router_weight_on_input=False,
    num_threads=4, max_tokens=bs, device=torch.device("cpu"), swiglu_limit=7.0,
)
x = (torch.randn(bs, h, dtype=torch.float32) * 0.25).to(torch.bfloat16)
ids = torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=torch.int32)
w = torch.full((bs, top_k), 0.25, dtype=torch.float32)
ex._io["x"][:bs].copy_(x)
ex._io["ids"][:bs].copy_(ids)
ex._io["w"][:bs].copy_(w)

# Baseline output with spin off
ex._ext.set_spin_wait(False)
ex._ext.run(0, bs)
ref = ex._io["y"][:bs].clone()

# Repeated spin on/off bursts (catches lost wakeups on CV/fast-path transitions)
for i in range(60):
    ex._ext.set_spin_wait((i & 1) == 0)
    ex._ext.run(0, bs)
    assert torch.equal(ex._io["y"][:bs], ref), f"mismatch at burst iter {i}"

# Idle >50ms park/resume cycles with spin enabled (kSpinWindow = 50ms) and disabled
for spin in (True, False, True):
    ex._ext.set_spin_wait(spin)
    ex._ext.run(0, bs)
    assert torch.equal(ex._io["y"][:bs], ref)
    time.sleep(0.08)
    ex._ext.run(0, bs)
    assert torch.equal(ex._io["y"][:bs], ref)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"wakeup stress failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton E2M1/E8M0 register decode check")
def test_triton_mxfp4_register_dequant_exhaustive_bit_exact():
    """Verify _e2m1_to_f32_reg (all 16 codes) and _e8m0_to_f32_reg (all 256 codes) match LUT/exp2 bit-exactly."""
    import triton
    import triton.language as tl
    from freetoken.kernel.triton.dsv4.fused_moe import _E2M1_VALUES, _e2m1_to_f32_reg, _e8m0_to_f32_reg

    @triton.jit
    def _check_kernel(nib_ptr, code_ptr, out_e2m1_ptr, out_e8m0_ptr):
        n_offs = tl.arange(0, 16)
        nibs = tl.load(nib_ptr + n_offs).to(tl.int32)
        tl.store(out_e2m1_ptr + n_offs, _e2m1_to_f32_reg(nibs))
        c_offs = tl.arange(0, 256)
        codes = tl.load(code_ptr + c_offs).to(tl.int32)
        tl.store(out_e8m0_ptr + c_offs, _e8m0_to_f32_reg(codes))

    dev = torch.device("cuda")
    nibs = torch.arange(16, dtype=torch.int32, device=dev)
    codes = torch.arange(256, dtype=torch.int32, device=dev)
    out_e2m1 = torch.empty(16, dtype=torch.float32, device=dev)
    out_e8m0 = torch.empty(256, dtype=torch.float32, device=dev)
    _check_kernel[(1,)](nibs, codes, out_e2m1, out_e8m0)

    ref_e2m1 = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=dev)
    ref_e8m0 = torch.ldexp(torch.ones(256, dtype=torch.float32, device=dev), codes - 127)
    assert torch.equal(out_e2m1.view(torch.int32), ref_e2m1.view(torch.int32))
    assert torch.equal(out_e8m0.view(torch.int32), ref_e8m0.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton down_col tile check")
@pytest.mark.parametrize("h", [32, 64, 128])
def test_gpu_triton_down_col_decode_all_tile_widths(h):
    """Cover TILES_PER_CTA=1 (H=32), 2 (H=64), and 4 (H=128) paths against row-major decode."""
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.fused_crelu2 import _grouped_decode_down_col
    from freetoken.moe.fused_ds_fp4 import _grouped_decode

    inter, num_experts, top_k, bs = 256, 4, 2, 4
    _, _, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=71 + h)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    dev = torch.device("cuda")
    torch.manual_seed(77 + h)
    a = (torch.randn(bs * top_k, inter, dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    ids = torch.randint(0, num_experts, (bs, top_k), dtype=torch.int32, device=dev)
    w = torch.full((bs, top_k), 0.5, dtype=torch.float32, device=dev)

    y_row = _grouped_decode(a, dn.to(dev), dns.to(dev), ids, w, a_row_is_route=True, mul_routed_weight=True)
    y_col = _grouped_decode_down_col(a, dn_col.to(dev), dns_col.to(dev), ids, w)
    rel_err = (y_row.float() - y_col.float()).abs().mean().item() / max(1e-6, y_row.float().abs().mean().item())
    assert rel_err < 1e-3, f"h={h} rel_err={rel_err}"


def test_mxfp4_crelu2_trusted_prefill_rejects_short_banks_without_launch(monkeypatch):
    """Whole-layer prefill must fail closed BEFORE any kernel launch if all 4 banks are shorter than view.n."""
    from types import SimpleNamespace
    import freetoken.moe.fused_crelu2 as fc
    from freetoken.layers.quantization.moe.base import ExpertView
    from freetoken.layers.quantization.moe.mxfp4 import ClampedRelu2Mxfp4MoEKernel

    h, inter, num_experts, short_cap, top_k, t_len = 256, 512, 8, 7, 4, 32
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=short_cap, h=h, inter=inter, seed=97)
    # Column-major shapes with all four banks having capacity 7 < view.n = 8
    dn_col = torch.zeros((short_cap, inter, h // 2), dtype=torch.uint8)
    dns_col = torch.full((short_cap, inter // 32, h), 127, dtype=torch.uint8)
    x = torch.randn(t_len, h, dtype=torch.bfloat16)
    ids = torch.full((t_len, top_k), 7, dtype=torch.int32)  # legal router ID in [0, 8), OOB for cap 7
    w = torch.full((t_len, top_k), 0.25, dtype=torch.float32)
    view = ExpertView(
        tensors={"gate_up": gu, "gate_up_scale": gus, "down": dn_col, "down_scale": dns_col},
        n=num_experts,
    )
    layer = SimpleNamespace(num_experts=num_experts, limit=7.0)
    kern = ClampedRelu2Mxfp4MoEKernel()

    launched = []
    monkeypatch.setattr(fc, "_crelu2_routes", lambda *a, **kw: launched.append("routes"))
    monkeypatch.setattr(fc, "_routed_experts_crelu2_prefill_chunk", lambda *a, **kw: launched.append("prefill_chunk"))

    for gp in ("0", "1"):
        monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_PREFILL", gp)
        with pytest.raises(ValueError, match="invalid bank capacities"):
            kern.apply(layer, x, w, ids, view, is_prefill=True)
    assert launched == []

    # Direct routed_experts_crelu2 trusted call with short banks also fails before launching
    with pytest.raises(ValueError, match="invalid bank capacities"):
        fc.routed_experts_crelu2(
            x, ids, w, gu, gus, dn_col, dns_col, 7.0,
            is_prefill=True, _validated_allow_inactive=False, _validated_num_experts=num_experts,
        )
    assert launched == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for async prefill sync check")
def test_mxfp4_crelu2_trusted_prefill_skips_host_item_sync(monkeypatch):
    """Whole-layer prefill (view.slots is None, view.n == layer.num_experts) must not trigger host .item()
    syncs on either GP=0 or real GP=1 grouped dispatch (T*top_k >= 1280), and must match the checked path."""
    from types import SimpleNamespace
    from freetoken.kernel import _cpu_moe
    from freetoken.layers.quantization.moe.base import ExpertView
    from freetoken.layers.quantization.moe.mxfp4 import ClampedRelu2Mxfp4MoEKernel
    from freetoken.moe.fused_crelu2 import routed_experts_crelu2, routed_experts_crelu2_prefill

    h, inter, num_experts, top_k, t_len = 256, 512, 8, 4, 320  # 320 * 4 = 1280 routes -> real grouped GP=1
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=91)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    dev = torch.device("cuda")
    gu_g, gus_g = gu.to(dev), gus.to(dev)
    dnc_g, dnsc_g = dn_col.to(dev), dns_col.to(dev)
    torch.manual_seed(91)
    x = (torch.randn(t_len, h, dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    ids = torch.randint(0, num_experts, (t_len, top_k), dtype=torch.int32, device=dev)
    w = torch.full((t_len, top_k), 0.25, dtype=torch.float32, device=dev)
    view = ExpertView(
        tensors={"gate_up": gu_g, "gate_up_scale": gus_g, "down": dnc_g, "down_scale": dnsc_g},
        n=num_experts,
    )
    layer = SimpleNamespace(num_experts=num_experts, limit=7.0)
    kern = ClampedRelu2Mxfp4MoEKernel()

    # Reference outputs from full checked paths (before poisoning Tensor.item)
    ref_gp0 = routed_experts_crelu2(x, ids, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, is_prefill=True)
    ref_gp1 = routed_experts_crelu2_prefill(x, ids, w, gu_g, gus_g, dnc_g, dnsc_g, 7.0, num_experts)

    # Poison Tensor.item on CUDA int tensors to assert zero GPU->CPU syncs during trusted whole-layer prefill.
    orig_item = torch.Tensor.item

    def _no_cuda_int_sync(self):
        if self.is_cuda and self.dtype in (torch.int32, torch.int64):
            raise AssertionError("Unexpected GPU->CPU .item() sync during trusted whole-layer prefill")
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _no_cuda_int_sync)
    for gp, ref in (("0", ref_gp0), ("1", ref_gp1)):
        monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_PREFILL", gp)
        out = kern.apply(layer, x, w, ids, view, is_prefill=True)
        assert out.shape == (t_len, h)
        assert torch.equal(out, ref)

    # Non-None view.slots MUST stay on the untrusted checked path (triggers .item() sync / validation)
    view_with_slots = ExpertView(
        tensors=view.tensors, n=num_experts, slots=torch.arange(num_experts, dtype=torch.int32, device=dev)
    )
    monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_PREFILL", "0")
    with pytest.raises(AssertionError, match="Unexpected GPU->CPU .item"):
        kern.apply(layer, x, w, ids, view_with_slots, is_prefill=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("h,inter", [(32, 544), (64, 288), (128, 768), (512, 3072)])
def test_gpu_triton_down_col_splitk_odd_nb_and_inactive_slots(h, inter):
    """Verify split-K down_col decode across non-multiple-of-split_k block counts, all tile widths, and -1 inactive slots."""
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.fused_crelu2 import (
        _compute_type,
        _decode_crelu2_down_col_kernel,
        _grouped_decode_down_col,
    )
    from freetoken.moe.fused_ds_fp4 import _grouped_decode

    num_experts, top_k, bs = 8, 4, 3
    _, _, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=101 + h)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    dev = torch.device("cuda")
    torch.manual_seed(107 + h)
    a = (torch.randn(bs * top_k, inter, device=dev) * 0.25).clamp(0.0, 7.0).square().to(torch.bfloat16)
    slots = torch.randint(0, num_experts, (bs, top_k), dtype=torch.int32, device=dev)
    slots[0, 0] = -1
    slots[-1, :] = -1
    tw = torch.full((bs, top_k), 0.2, dtype=torch.float32, device=dev)

    dnc_g, dnsc_g = dn_col.to(dev), dns_col.to(dev)
    y_col = _grouped_decode_down_col(a, dnc_g, dnsc_g, slots, tw)
    assert torch.all(y_col[0, 0] == 0)
    assert torch.all(y_col[-1] == 0)

    # Compare against single-pass down_col kernel for all shapes (including odd nb=9, 17),
    # and also against row-major _grouped_decode whenever inter % 256 == 0.
    tiles_per_cta = 4 if (h % 128 == 0) else (2 if (h % 64 == 0) else 1)
    y_single = torch.empty((bs, top_k, h), dtype=a.dtype, device=dev)
    _decode_crelu2_down_col_kernel[(bs * top_k, h // (tiles_per_cta * 32))](
        a, dnc_g, dnsc_g, y_single, tw, slots,
        bs * top_k, h, inter,
        a.stride(0), a.stride(1),
        dnc_g.stride(0), dnc_g.stride(1), dnc_g.stride(2),
        dnsc_g.stride(0), dnsc_g.stride(1), dnsc_g.stride(2),
        y_single.stride(0), y_single.stride(1), y_single.stride(2),
        tw.stride(0), tw.stride(1),
        slots.stride(0), slots.stride(1),
        TOP_K=top_k, TILES_PER_CTA=tiles_per_cta, compute_type=_compute_type(a.dtype),
        num_warps=2 if tiles_per_cta == 4 else 4,
    )
    rel_single = (y_single.float() - y_col.float()).abs().mean().item() / max(1e-6, y_single.float().abs().mean().item())
    assert rel_single < 1e-3, f"h={h} inter={inter} rel_single={rel_single}"
    if inter % 256 == 0:
        y_ref = _grouped_decode(a, dn.to(dev), dns.to(dev), slots, tw, a_row_is_route=True, mul_routed_weight=True)
        rel_err = (y_ref.float() - y_col.float()).abs().mean().item() / max(1e-6, y_ref.float().abs().mean().item())
        assert rel_err < 1e-3, f"h={h} inter={inter} rel_err={rel_err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bs", [1, 4])
def test_gpu_triton_down_col_splitk_production_768x4096_graph_replay(bs):
    """Verify exact NemoChonk production shape (H=768, I=4096, k=10) under CUDA-graph capture/replay with 50% inactive slots."""
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.fused_crelu2 import _grouped_decode_down_col
    from freetoken.moe.fused_ds_fp4 import _grouped_decode

    h, inter, num_experts, top_k = 768, 4096, 16, 10
    _, _, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=211 + bs)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    dev = torch.device("cuda")
    dnc_g, dnsc_g = dn_col.to(dev), dns_col.to(dev)
    torch.manual_seed(223 + bs)
    a = (torch.randn(bs * top_k, inter, device=dev) * 0.25).clamp(0.0, 7.0).square().to(torch.bfloat16)
    slots = torch.stack([torch.randperm(num_experts, device=dev)[:top_k] for _ in range(bs)]).to(torch.int32)
    drop = torch.rand_like(slots.float()) < 0.5
    drop[0, 0] = True
    drop[0, 1] = False
    slots = torch.where(drop, torch.full_like(slots, -1), slots)
    tw = torch.full((bs, top_k), 0.1, dtype=torch.float32, device=dev)

    y_ref = _grouped_decode(a, dn.to(dev), dns.to(dev), slots, tw, a_row_is_route=True, mul_routed_weight=True)
    y_eager = _grouped_decode_down_col(a, dnc_g, dnsc_g, slots, tw)
    assert torch.all(y_eager[slots < 0] == 0)
    rel_err = (y_ref.float() - y_eager.float()).abs().mean().item() / max(1e-6, y_ref.float().abs().mean().item())
    assert rel_err < 1e-3, f"bs={bs} rel_err={rel_err}"

    # Capture + replay inside a CUDA graph (replay output must equal eager bit-for-bit)
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        _ = _grouped_decode_down_col(a, dnc_g, dnsc_g, slots, tw)
    torch.cuda.current_stream().wait_stream(s_cap)
    g_cap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cap, stream=s_cap):
        y_graph = _grouped_decode_down_col(a, dnc_g, dnsc_g, slots, tw)
    g_cap.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_graph, y_eager)


@pytest.mark.parametrize("h,bs,num_threads", [(768, 4, 1), (768, 4, 6), (768, 1, 6), (192, 4, 4)])
def test_cpu_moe_sparse_wdown_64b_route_tile128_parity_and_determinism(h: int, bs: int, num_threads: int, monkeypatch):
    """Verify 64-byte 128-ch route-parallel Pass 2 (H=768) and 32-ch fallback (H=192) match row-major
    and are bit-exact deterministic across thread counts with colliding experts and inactive (-1) routes.
    """
    from types import SimpleNamespace
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    monkeypatch.delenv("FREETOKEN_CPU_MOE_ISA", raising=False)
    inter, num_experts, top_k = 1024, 12, 10
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=313 + h + bs)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    torch.manual_seed(401 + h + bs)
    x = (torch.randn(bs, h, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    # Build routes with deliberate expert collisions across tokens AND inactive (-1) entries
    ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(bs)]).to(torch.int32)
    if bs > 1:
        ids[1, :4] = ids[0, :4]
    ids[0, 0] = -1
    if bs > 1:
        ids[-1, :] = -1
    w = torch.linspace(0.05, 0.20, bs * top_k, dtype=torch.float32).view(bs, top_k)

    def _run(down_t, down_s_t, threads: int):
        cache = SimpleNamespace(
            num_layers=1,
            num_experts=num_experts,
            quant_format="mxfp4_crelu2",
            bank_sources={
                "gate_up": [gu],
                "gate_up_scale": [gus],
                "down": [down_t],
                "down_scale": [down_s_t],
            },
        )
        ex = CpuMoeExecutor(
            cache,
            top_k=top_k,
            activation="clamped_relu2_no_mul",
            apply_router_weight_on_input=False,
            num_threads=threads,
            max_tokens=bs,
            device=torch.device("cpu"),
            swiglu_limit=7.0,
        )
        ex._io["x"][:bs].copy_(x)
        ex._io["ids"][:bs].copy_(ids)
        ex._io["w"][:bs].copy_(w)
        ex._ext.run(0, bs)
        return ex._io["y"][:bs].clone()

    y_row = _run(dn, dns, 1)
    y_col_1t = _run(dn_col, dns_col, 1)
    y_col_mt = _run(dn_col, dns_col, num_threads)
    # Exact bit-for-bit determinism across thread counts (strict k-order reduction)
    assert torch.equal(y_col_1t, y_col_mt)
    if bs > 1:
        assert torch.all(y_col_mt[-1] == 0)
    rel_err = (y_row.float() - y_col_mt.float()).abs().mean().item() / max(1e-6, y_row.float().abs().mean().item())
    assert rel_err < 1e-3, f"h={h} bs={bs} t={num_threads} rel_err={rel_err}"


@pytest.mark.parametrize("layout", ["row", "col"])
@pytest.mark.parametrize("bs", [2, 3, 4])
@pytest.mark.parametrize("isa_override", [None, "avx512"])
def test_cpu_moe_dot2_multi_cancellation_batch_invariance(layout: str, bs: int, isa_override: str | None, monkeypatch):
    """Exact cancellation regression test: bs=1 vs bs=2/3/4 colliding on expert 0 must be bit-exact.

    Verifies separate even/odd block accumulators and post-pair scale FMA preserve
    (2^25 - 2^25) + 1 = 1 on AVX-512 paths (including forcing avx512 so Zen 5 does not bypass via BF16)
    and bit-exact batch invariance across all ISAs (AVX-512, AVX2, scalar) on both row and col layouts.
    """
    from types import SimpleNamespace
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    if isa_override is None:
        monkeypatch.delenv("FREETOKEN_CPU_MOE_ISA", raising=False)
    else:
        monkeypatch.setenv("FREETOKEN_CPU_MOE_ISA", isa_override)
    h, inter, num_experts, top_k = 768, 4096, 2, 1
    gu = torch.zeros((num_experts, inter, h // 2), dtype=torch.uint8)
    gus = torch.full((num_experts, inter, h // 32), 127, dtype=torch.uint8)
    dn = torch.zeros((num_experts, h, inter // 2), dtype=torch.uint8)
    dns = torch.full((num_experts, h, inter // 32), 127, dtype=torch.uint8)
    gu[0, 0, [0, 16, 32]] = 2  # E2M1 code 2 == 1.0 on even lanes of blocks 0, 1, 2
    gus[0, 0, [0, 2]] = 152    # 2^(152-127) = 2^25 on even blocks 0 and 2; block 1 stays 2^0 = 1
    dn[0, :, 0] = 2            # E2M1 code 2 == 1.0 at i=0 across all H outputs
    if layout == "col":
        dn_use = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
        _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_use.numpy(), num_experts, h, inter)
        dns_use = dns.transpose(-1, -2).contiguous()
    else:
        dn_use, dns_use = dn, dns

    cache = SimpleNamespace(
        num_layers=1,
        num_experts=num_experts,
        quant_format="mxfp4_crelu2",
        bank_sources={"gate_up": [gu], "gate_up_scale": [gus], "down": [dn_use], "down_scale": [dns_use]},
    )
    ex = CpuMoeExecutor(
        cache, top_k=top_k, activation="clamped_relu2_no_mul",
        apply_router_weight_on_input=False, num_threads=2, max_tokens=4,
        device=torch.device("cpu"), swiglu_limit=7.0,
    )
    x_one = torch.zeros((1, h), dtype=torch.bfloat16)
    x_one[0, 0] = 1.0
    x_one[0, 32] = 1.0
    x_one[0, 64] = -1.0

    def _eval(n_tok: int) -> torch.Tensor:
        ex._io["x"][:n_tok].copy_(x_one.expand(n_tok, h))
        ex._io["ids"][:n_tok].fill_(0)
        ex._io["w"][:n_tok].fill_(1.0)
        ex._ext.run(0, n_tok)
        return ex._io["y"][:n_tok].clone()

    y1 = _eval(1)
    ym = _eval(bs)
    y1_again = _eval(1)
    if "avx512" in ex._ext.isa_name():
        assert torch.all(y1 == 1.0), f"isa={ex._ext.isa_name()} expected 1.0 under even/odd cancellation, got {y1[0, :4]}"
    assert torch.equal(y1, y1_again)
    for t in range(bs):
        assert torch.equal(ym[t : t + 1], y1), f"isa={ex._ext.isa_name()} layout={layout} bs={bs} tok={t} mismatch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("h,inter,bs", [(768, 4096, 4), (768, 4096, 2), (768, 4096, 1), (256, 96, 4), (256, 288, 3)])
def test_gpu_fused_crelu2_shared_gateup_ffs_parity_and_edges(h: int, inter: int, bs: int, monkeypatch):
    """Verify Block 3B 3-kernel fused crelu2 decode (shared colliding gate_up + ffs down_col + fused sum):
    - matches GPU_SPARSE_DOWN=0 within BF16 tolerance across split-K, unsplit, and odd nb (I=96, 288)
    - handles colliding slots, duplicate-within-same-token slots, all-inactive (-1) batches
    - keeps routed_experts_crelu2_split intact and CUDA-graph capture/replay bit-exact.
    """
    from freetoken.kernel import _cpu_moe
    from freetoken.moe.fused_crelu2 import routed_experts_crelu2, routed_experts_crelu2_split

    num_experts, top_k = 16, 10
    gu, gus, dn, dns = _make_synthetic_mxfp4_crelu2(num_experts=num_experts, h=h, inter=inter, seed=503 + h + inter + bs)
    dn_col = torch.empty((num_experts, inter, h // 2), dtype=torch.uint8)
    _cpu_moe.repack_mxfp4_down_col(dn.numpy(), dn_col.numpy(), num_experts, h, inter)
    dns_col = dns.transpose(-1, -2).contiguous()

    dev = torch.device("cuda")
    gu_g, gus_g = gu.to(dev), gus.to(dev)
    dnc_g, dnsc_g = dn_col.to(dev), dns_col.to(dev)
    torch.manual_seed(601 + bs)
    x = (torch.randn(bs, h, dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
    tw = torch.linspace(0.05, 0.15, bs * top_k, dtype=torch.float32, device=dev).view(bs, top_k)

    # 1. Colliding slots + inactive (-1) slots
    ids = torch.stack([torch.randperm(num_experts)[:top_k] for _ in range(bs)]).to(torch.int32).to(dev)
    if bs >= 2:
        ids[1, :4] = ids[0, :4]
    if bs >= 3:
        ids[2, :2] = ids[0, :2]
    ids[0, -1] = -1

    monkeypatch.setenv("FREETOKEN_CRELU2_GPU_SPARSE_DOWN", "0")
    y_dense = routed_experts_crelu2(x, ids, tw, gu_g, gus_g, dnc_g, dnsc_g, 7.0)
    monkeypatch.setenv("FREETOKEN_CRELU2_GPU_SPARSE_DOWN", "1")
    y_fused = routed_experts_crelu2(x, ids, tw, gu_g, gus_g, dnc_g, dnsc_g, 7.0)
    rel = (y_dense.float() - y_fused.float()).abs().mean().item() / max(1e-6, y_dense.float().abs().mean().item())
    assert rel < 1e-3, f"h={h} inter={inter} bs={bs} rel={rel}"

    # 2. Adversarial duplicate slot within the SAME token
    ids_dup = ids.clone()
    ids_dup[0, 1] = ids_dup[0, 0]
    monkeypatch.setenv("FREETOKEN_CRELU2_GPU_SPARSE_DOWN", "0")
    y_dup_ref = routed_experts_crelu2(x, ids_dup, tw, gu_g, gus_g, dnc_g, dnsc_g, 7.0)
    monkeypatch.setenv("FREETOKEN_CRELU2_GPU_SPARSE_DOWN", "1")
    y_dup_got = routed_experts_crelu2(x, ids_dup, tw, gu_g, gus_g, dnc_g, dnsc_g, 7.0)
    rel_dup = (y_dup_ref.float() - y_dup_got.float()).abs().mean().item() / max(1e-6, y_dup_ref.float().abs().mean().item())
    assert rel_dup < 1e-3, f"dup-in-token rel={rel_dup}"

    # 3. All-inactive (-1) batch -> exact zeros
    ids_neg = torch.full((bs, top_k), -1, dtype=torch.int32, device=dev)
    y_neg = routed_experts_crelu2(x, ids_neg, tw, gu_g, gus_g, dnc_g, dnsc_g, 7.0)
    assert torch.all(y_neg == 0)

    # 4. Split-pass caller keeps complementary per-route merge intact
    res_mask = torch.zeros(bs * top_k, dtype=torch.int32, device=dev)
    res_mask[::2] = 1
    y_split = routed_experts_crelu2_split(x, ids, tw, gu_g, gus_g, dnc_g, dnsc_g, 7.0, res_mask, lambda: None)
    rel_sp = (y_fused.float() - y_split.float()).abs().mean().item() / max(1e-6, y_fused.float().abs().mean().item())
    assert rel_sp < 1e-3, f"split rel={rel_sp}"

    # 5. CUDA-graph capture + replay bit-exactness
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        _ = routed_experts_crelu2(x, ids, tw, gu_g, gus_g, dnc_g, dnsc_g, 7.0)
    torch.cuda.current_stream().wait_stream(s_cap)
    g_cap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cap, stream=s_cap):
        y_graph = routed_experts_crelu2(x, ids, tw, gu_g, gus_g, dnc_g, dnsc_g, 7.0)
    g_cap.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_graph, y_fused)
