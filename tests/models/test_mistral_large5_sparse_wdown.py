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
