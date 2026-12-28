"""Unit tests for opt-in grouped Tensor-Core MXFP4 clamped-ReLU^2 prefill (Mistral Large 5)."""
from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA required for Triton MXFP4 grouped prefill tests", allow_module_level=True)

from freetoken.moe import fused_crelu2 as fc
from freetoken.moe.fused_crelu2 import (
    _CRELU2_GROUPED_MIN_ROUTES,
    _crelu2_routes,
    routed_experts_crelu2,
    routed_experts_crelu2_prefill,
)

_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Independent pure-PyTorch OCP MXFP4 (E2M1 + E8M0 per-32) reference dequantizer."""
    lut = _E2M1_TABLE.to(packed.device)
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    exp = scale.view(torch.uint8).to(torch.int32) - 127
    sc = torch.pow(2.0, exp.float()).repeat_interleave(32, dim=-1)
    return w * sc


def _ref_crelu2_dequant(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gu: torch.Tensor,
    gus: torch.Tensor,
    dn: torch.Tensor,
    dns: torch.Tensor,
    limit: float,
) -> torch.Tensor:
    """Independent FP32 reference using pure-PyTorch dequantization."""
    T, top_k = topk_ids.shape
    H = x.shape[1]
    out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
    xf = x.float()
    uniq = torch.unique(topk_ids[topk_ids >= 0]).tolist()
    gu_dq = {e: _dequant_mxfp4(gu[e], gus[e]) for e in uniq}
    dn_dq = {e: _dequant_mxfp4(dn[e], dns[e]) for e in uniq}
    for t in range(T):
        for r in range(top_k):
            e = int(topk_ids[t, r].item())
            if e < 0:
                continue
            h = torch.clamp(xf[t] @ gu_dq[e].t(), 0.0, limit).square()
            out[t] += (h @ dn_dq[e].t()) * float(topk_weights[t, r].item())
    return out


def _make_banks(E: int, H: int, I: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    gu = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device="cuda", generator=g)
    gus = torch.randint(120, 127, (E, I, H // 32), dtype=torch.uint8, device="cuda", generator=g).view(torch.float8_e8m0fnu)
    dn = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda", generator=g)
    dns = torch.randint(120, 127, (E, H, I // 32), dtype=torch.uint8, device="cuda", generator=g).view(torch.float8_e8m0fnu)
    return gu, gus, dn, dns


@pytest.mark.parametrize("T", [127, 128, 129, 256])
def test_crelu2_prefill_threshold_and_accuracy(T: int, monkeypatch):
    """Verify threshold +/-1, 128/129, real scales, nonuniform weights, and independent dequant ref."""
    monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_MIN_ROUTES", str(_CRELU2_GROUPED_MIN_ROUTES))
    E, H, I, top_k = 64, 256, 512, 10
    gu, gus, dn, dns = _make_banks(E, H, I, seed=T)
    g = torch.Generator(device="cuda").manual_seed(100 + T)
    x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda", generator=g) * 0.2
    ids = torch.randint(0, E, (T, top_k), dtype=torch.int32, device="cuda", generator=g)
    # Force boundary IDs 0 and E-1
    ids[0, 0] = 0
    ids[-1, -1] = E - 1
    w = (torch.rand((T, top_k), dtype=torch.float32, device="cuda", generator=g) * 0.8 + 0.05) * 3.16

    cand = routed_experts_crelu2_prefill(x, ids, w, gu, gus, dn, dns, 16.0, E)
    gemv = routed_experts_crelu2(x, ids, w, gu, gus, dn, dns, 16.0)
    assert cand.dtype == torch.bfloat16
    assert torch.isfinite(cand).all()

    rel_gemv = (cand.float() - gemv.float()).abs().max().item() / max(gemv.float().abs().max().item(), 1e-6)
    assert rel_gemv < 0.02, f"T={T} rel_gemv={rel_gemv}"

    if T <= 129:
        ref = _ref_crelu2_dequant(x, ids, w, gu, gus, dn, dns, 16.0)
        rel_ref = (cand.float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-6)
        assert rel_ref < 0.03, f"T={T} rel_ref={rel_ref}"


def test_crelu2_prefill_skewed_and_boundary_512(monkeypatch):
    """Verify skewed routes (all tokens -> expert 0 & 511) at exact NemoChonk E=512, H=768, I=4096."""
    monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_MIN_ROUTES", "1280")
    E, H, I, top_k, T = 512, 768, 4096, 10, 160
    gu, gus, dn, dns = _make_banks(E, H, I, seed=7)
    x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.15
    ids = torch.zeros((T, top_k), dtype=torch.int32, device="cuda")
    ids[:, 1::2] = E - 1  # heavily skewed across only 0 and 511!
    w = torch.linspace(0.05, 0.5, top_k, device="cuda").unsqueeze(0).expand(T, top_k).contiguous()

    cand = routed_experts_crelu2_prefill(x, ids, w, gu, gus, dn, dns, 16.0, E)
    gemv = routed_experts_crelu2(x, ids, w, gu, gus, dn, dns, 16.0)
    assert torch.isfinite(cand).all()
    rel = (cand.float() - gemv.float()).abs().max().item() / max(gemv.float().abs().max().item(), 1e-6)
    assert rel < 0.02, f"Skewed E=512 rel={rel}"


@pytest.mark.parametrize("T", [1024, 1025])
def test_crelu2_prefill_subchunk_1024_1025(T: int, monkeypatch):
    """Verify exact 1024/1025 sub-chunk boundary with one sort per <=1024 chunk."""
    monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_MIN_ROUTES", "1280")
    E, H, I, top_k = 32, 256, 256, 10
    gu, gus, dn, dns = _make_banks(E, H, I, seed=T)
    x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.15
    ids = torch.randint(0, E, (T, top_k), dtype=torch.int32, device="cuda")
    w = torch.rand((T, top_k), dtype=torch.float32, device="cuda") * 0.5

    cand = routed_experts_crelu2_prefill(x, ids, w, gu, gus, dn, dns, 16.0, E)
    gemv = routed_experts_crelu2(x, ids, w, gu, gus, dn, dns, 16.0)
    assert cand.shape == (T, H) and torch.isfinite(cand).all()
    rel = (cand.float() - gemv.float()).abs().max().item() / max(gemv.float().abs().max().item(), 1e-6)
    assert rel < 0.02, f"T={T} rel={rel}"


def test_crelu2_prefill_negative_slot_fallback(monkeypatch):
    """Verify negative/inactive slots (-1) cleanly fall back to GEMV without garbage writes."""
    monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_MIN_ROUTES", "100")
    E, H, I, top_k, T = 32, 256, 256, 10, 32
    gu, gus, dn, dns = _make_banks(E, H, I, seed=99)
    x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.15
    ids = torch.randint(0, E, (T, top_k), dtype=torch.int32, device="cuda")
    ids[:, -2:] = -1
    w = torch.rand((T, top_k), dtype=torch.float32, device="cuda") * 0.5

    cand = routed_experts_crelu2_prefill(x, ids, w, gu, gus, dn, dns, 16.0, E)
    gemv = routed_experts_crelu2(x, ids, w, gu, gus, dn, dns, 16.0)
    assert torch.equal(cand, gemv)


def test_crelu2_prefill_rejects_oob_ids_and_invalid_num_rows(monkeypatch):
    """Fail closed before launching either kernel on OOB IDs (including short inputs & mixed -1/E) or invalid num_rows."""
    E, H, I, top_k = 32, 256, 256, 10
    gu, gus, dn, dns = _make_banks(E, H, I, seed=101)
    calls = {"grouped": 0, "decode": 0}

    def _fail_grouped(*args, **kwargs):
        calls["grouped"] += 1
        raise AssertionError("_grouped_prefill must not be invoked on invalid inputs")

    def _fail_decode(*args, **kwargs):
        calls["decode"] += 1
        raise AssertionError("_grouped_decode must not be invoked on invalid inputs")

    monkeypatch.setattr(fc, "_grouped_prefill", _fail_grouped)
    monkeypatch.setattr(fc, "_grouped_decode", _fail_decode)

    # 1. ID == E above threshold
    x_long = torch.randn((140, H), dtype=torch.bfloat16, device="cuda")
    w_long = torch.ones((140, top_k), dtype=torch.float32, device="cuda")
    ids_oob = torch.zeros((140, top_k), dtype=torch.int64, device="cuda")
    ids_oob[5, 3] = E
    with pytest.raises(ValueError, match="out of range"):
        routed_experts_crelu2_prefill(x_long, ids_oob, w_long, gu, gus, dn, dns, 16.0, E)

    # 2. Mixed -1 and E (must still reject, never fall back to GEMV!)
    ids_mixed = ids_oob.clone()
    ids_mixed[0, 0] = -1
    with pytest.raises(ValueError, match="out of range"):
        routed_experts_crelu2_prefill(x_long, ids_mixed, w_long, gu, gus, dn, dns, 16.0, E)

    # 3. Short input below threshold with ID == E (must reject before fallback!)
    x_short = torch.randn((4, H), dtype=torch.bfloat16, device="cuda")
    w_short = torch.ones((4, top_k), dtype=torch.float32, device="cuda")
    ids_short_oob = torch.zeros((4, top_k), dtype=torch.int32, device="cuda")
    ids_short_oob[1, 2] = E
    with pytest.raises(ValueError, match="out of range"):
        routed_experts_crelu2_prefill(x_short, ids_short_oob, w_short, gu, gus, dn, dns, 16.0, E)

    # 4. Invalid num_rows (0, -1, E+1) and mismatched bank capacities
    ids_ok = torch.zeros((4, top_k), dtype=torch.int32, device="cuda")
    for bad_rows in (0, -1, E + 1):
        with pytest.raises(ValueError, match="invalid num_rows"):
            routed_experts_crelu2_prefill(x_short, ids_ok, w_short, gu, gus, dn, dns, 16.0, bad_rows)
    with pytest.raises(ValueError, match="invalid num_rows"):
        routed_experts_crelu2_prefill(x_short, ids_ok, w_short, gu[:16], gus, dn, dns, 16.0, 16)

    # 5. Invalid BM override
    monkeypatch.setenv("FREETOKEN_CRELU2_PREFILL_BM", "24")
    ids_long_ok = torch.zeros((140, top_k), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="FREETOKEN_CRELU2_PREFILL_BM"):
        routed_experts_crelu2_prefill(x_long, ids_long_ok, w_long, gu, gus, dn, dns, 16.0, E)

    assert calls == {"grouped": 0, "decode": 0}


def test_crelu2_gemv_subchunk_512_bit_exact():
    """Verify 512-token sub-chunking in routed_experts_crelu2 matches direct unchunked _crelu2_routes."""
    E, H, I, top_k, T = 32, 256, 256, 10, 520
    gu, gus, dn, dns = _make_banks(E, H, I, seed=512)
    x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.2
    ids = torch.randint(0, E, (T, top_k), dtype=torch.int32, device="cuda")
    w = torch.rand((T, top_k), dtype=torch.float32, device="cuda") * 0.5

    subchunked = routed_experts_crelu2(x, ids, w, gu, gus, dn, dns, 16.0)
    unchunked = _crelu2_routes(x, ids, w, gu, gus, dn, dns, 16.0).sum(dim=1).to(x.dtype)
    assert torch.equal(subchunked, unchunked)


def test_crelu2_mxfp4_apply_validates_short_non_bf16_and_mixed_oob(monkeypatch):
    """ClampedRelu2Mxfp4MoEKernel.apply() with GROUPED_PREFILL=1 must validate IDs and banks even on short/non-BF16 fallback."""
    from types import SimpleNamespace
    from freetoken.layers.quantization import ExpertView
    from freetoken.layers.quantization.moe.mxfp4 import ClampedRelu2Mxfp4MoEKernel

    monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_PREFILL", "1")
    monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_MIN_ROUTES", "1280")
    E, H, I, top_k = 32, 256, 256, 10
    gu, gus, dn, dns = _make_banks(E, H, I, seed=202)
    kernel = ClampedRelu2Mxfp4MoEKernel()
    layer = SimpleNamespace(limit=16.0)
    view = ExpertView(
        tensors={"gate_up": gu, "gate_up_scale": gus, "down": dn, "down_scale": dns},
        n=E,
    )

    calls = {"grouped": 0, "decode": 0}
    monkeypatch.setattr(fc, "_grouped_prefill", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no grouped")))
    monkeypatch.setattr(fc, "_grouped_decode", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no decode")))

    x_short = torch.randn((4, H), dtype=torch.bfloat16, device="cuda")
    w_short = torch.ones((4, top_k), dtype=torch.float32, device="cuda")

    # 1. Short input (<1280 routes) with OOB ID == E
    ids_short_oob = torch.zeros((4, top_k), dtype=torch.int32, device="cuda")
    ids_short_oob[2, 1] = E
    with pytest.raises(ValueError, match="out of range"):
        kernel.apply(layer, x_short, w_short, ids_short_oob, view, is_prefill=True)

    # 2. Short input with mixed -1 and OOB E
    ids_mixed = ids_short_oob.clone()
    ids_mixed[0, 0] = -1
    with pytest.raises(ValueError, match="out of range"):
        kernel.apply(layer, x_short, w_short, ids_mixed, view, is_prefill=True)

    # 3. Non-BF16 (fp16) short input with OOB ID == E
    x_fp16 = x_short.to(torch.float16)
    with pytest.raises(ValueError, match="out of range"):
        kernel.apply(layer, x_fp16, w_short, ids_short_oob, view, is_prefill=True)

    # 4. Short input with mismatched bank capacities
    bad_view = ExpertView(
        tensors={"gate_up": gu[:16], "gate_up_scale": gus, "down": dn, "down_scale": dns},
        n=16,
    )
    ids_ok = torch.zeros((4, top_k), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="invalid num_rows"):
        kernel.apply(layer, x_short, w_short, ids_ok, bad_view, is_prefill=True)

    assert calls == {"grouped": 0, "decode": 0}
