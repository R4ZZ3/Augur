"""Unit tests and microbenchmarks for Inkling 2 Mini optimizations:
1. verify_decode_attention vs extend_attention (bf16 & fp8_per_token_head, SWA & global)
2. DSpark Triton _markov_gate_kernel and _dspark_attn_stage1/stage2 vs PyTorch reference
3. _cpu_moe softcap_swiglu capability and numerical check
"""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from freetoken.kernel.triton.inkling2 import extend_attention, verify_decode_attention
from freetoken.kvcache.format import FP8_PER_TOKEN_HEAD, NONE
from freetoken.models.inkling2.dspark import _dspark_attn_stage1, _dspark_attn_stage2, _markov_gate_kernel, _LOG2E
from freetoken.moe.cpu_executor import compiled_extension_supports


def test_cpu_moe_softcap_swiglu():
    from freetoken.kernel import _cpu_moe

    assert _cpu_moe.max_generic_act_id() >= 5, f"got {_cpu_moe.max_generic_act_id()}"
    assert compiled_extension_supports("softcap_swiglu")
    print("[PASS] _cpu_moe supports softcap_swiglu (max_generic_act_id =", _cpu_moe.max_generic_act_id(), ")")


def test_markov_gate_kernel():
    device = torch.device("cuda")
    torch.manual_seed(0)
    r = 256
    raw = torch.randn((1, 3 * r), dtype=torch.float32, device=device)
    state = torch.randn((1, r), dtype=torch.bfloat16, device=device)
    # Reference
    raw_bf = raw.to(torch.bfloat16).float()
    gate = torch.sigmoid(raw_bf[:, :r]).to(torch.bfloat16).float()
    cand = torch.tanh(raw_bf[:, r : 2 * r]).to(torch.bfloat16).float()
    out_g = raw_bf[:, 2 * r :]
    ref_state = (gate * state.float() + (1.0 - gate) * cand).to(torch.bfloat16)
    ref_lat = torch.tanh(out_g).to(torch.bfloat16)
    # Kernel
    out_state = torch.empty_like(state)
    out_lat = torch.empty_like(state)
    _markov_gate_kernel[(1,)](raw, state, out_state, out_lat, R=r, num_warps=2)
    diff_s = (out_state.float() - ref_state.float()).abs().max().item()
    diff_l = (out_lat.float() - ref_lat.float()).abs().max().item()
    assert diff_s <= 1e-2 and diff_l <= 1e-2, f"markov gate diff: state={diff_s}, lat={diff_l}"
    print(f"[PASS] _markov_gate_kernel max_abs_diff: state={diff_s:.6f}, lat={diff_l:.6f}")


def test_dspark_block_attn():
    device = torch.device("cuda")
    torch.manual_seed(1)
    B, Hq, Hkv, D = 8, 24, 8, 128
    cap = 4096
    for window, splits, ctx_lens in [(1024, 4, [0, 17, 512, 1500]), (0, 8, [0, 17, 512, 3000])]:
        ck_slab = torch.randn((cap, Hkv, D), dtype=torch.bfloat16, device=device) * 0.2
        cv_slab = torch.randn((cap, Hkv, D), dtype=torch.bfloat16, device=device) * 0.2
        q = torch.randn((B, Hq, D), dtype=torch.bfloat16, device=device) * 0.2
        k = torch.randn((B, Hkv, D), dtype=torch.bfloat16, device=device) * 0.2
        v = torch.randn((B, Hkv, D), dtype=torch.bfloat16, device=device) * 0.2
        part_acc = torch.empty((B * Hq * splits, D), dtype=torch.float32, device=device)
        part_ml = torch.empty((B * Hq * splits, 2), dtype=torch.float32, device=device)
        out = torch.empty((B, Hq * D), dtype=torch.bfloat16, device=device)
        for clen in ctx_lens:
            clen_gpu = torch.tensor([clen], dtype=torch.int32, device=device)
            _dspark_attn_stage1[(Hkv, splits)](
                q, ck_slab, cv_slab, k, v, clen_gpu, part_acc, part_ml, (D**-0.5) * _LOG2E,
                q.stride(0), q.stride(1),
                ck_slab.stride(0), ck_slab.stride(1), cv_slab.stride(0), cv_slab.stride(1),
                k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                B=B, GROUP=Hq // Hkv, M_PAD=32, HQ=Hq, D=D, BLOCK_N=64, SPLITS=splits, WINDOW=window,
                num_warps=4, num_stages=2,
            )
            _dspark_attn_stage2[(B, Hq)](
                part_acc, part_ml, out, out.stride(0), HQ=Hq, D=D, SPLITS=splits, num_warps=2,
            )
            ck = ck_slab[:clen]
            cv = cv_slab[:clen]
            if window > 0 and clen > window:
                ck, cv = ck[-window:], cv[-window:]
            fk = torch.cat([ck, k], dim=0) if ck.shape[0] > 0 else k
            fv = torch.cat([cv, v], dim=0) if cv.shape[0] > 0 else v
            ref = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0), fk.transpose(0, 1).unsqueeze(0), fv.transpose(0, 1).unsqueeze(0),
                is_causal=False, enable_gqa=True,
            ).squeeze(0).transpose(0, 1).reshape(B, Hq * D)
            diff = (out.float() - ref.float()).abs().max().item()
            assert diff < 0.02, f"dspark attn diff={diff} (window={window}, clen={clen})"
    print("[PASS] _dspark_attn_stage1/stage2 matches SDPA across SWA & global, clen=0..3000")


def test_verify_decode_attention():
    device = torch.device("cuda")
    torch.manual_seed(2)
    Hq, Hkv, D, rel_extent = 24, 8, 128, 1024
    sm_scale = D**-0.5
    q_len = 8
    for kv_fmt in (NONE, FP8_PER_TOKEN_HEAD):
        for swa in (1024, None):
            for prefix_len in (0, 17, 512, 2048):
                T = q_len
                kv_len = prefix_len + q_len
                q = torch.randn((T, Hq, D), dtype=torch.bfloat16, device=device) * 0.3
                k_ext = torch.randn((T, Hkv, D), dtype=torch.bfloat16, device=device) * 0.3
                v_ext = torch.randn((T, Hkv, D), dtype=torch.bfloat16, device=device) * 0.3
                gate = torch.randn((T, Hq * D), dtype=torch.bfloat16, device=device)
                bias = torch.randn((T, Hq, rel_extent), dtype=torch.bfloat16, device=device) * 0.1
                sinks = torch.randn((T, Hq), dtype=torch.float32, device=device) * 0.1
                qo_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=device)
                kv_indptr = torch.tensor([0, kv_len], dtype=torch.int32, device=device)
                kv_indices = torch.arange(kv_len, dtype=torch.int32, device=device)
                prefix_lens = torch.tensor([prefix_len], dtype=torch.int32, device=device)

                if kv_fmt is NONE:
                    k_cache = torch.randn((kv_len, Hkv, D), dtype=torch.bfloat16, device=device) * 0.3
                    v_cache = torch.randn((kv_len, Hkv, D), dtype=torch.bfloat16, device=device) * 0.3
                    k_cache[prefix_len:] = k_ext
                    v_cache[prefix_len:] = v_ext
                    k_scale = v_scale = None
                else:
                    k_raw = torch.randn((kv_len, Hkv, D), dtype=torch.bfloat16, device=device) * 0.3
                    v_raw = torch.randn((kv_len, Hkv, D), dtype=torch.bfloat16, device=device) * 0.3
                    k_raw[prefix_len:] = k_ext
                    v_raw[prefix_len:] = v_ext
                    k_scale = (k_raw.float().abs().amax(dim=-1) / 448.0).clamp_min(1e-6).contiguous()
                    v_scale = (v_raw.float().abs().amax(dim=-1) / 448.0).clamp_min(1e-6).contiguous()
                    k_cache = (k_raw.float() / k_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
                    v_cache = (v_raw.float() / v_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)

                out_ext = torch.empty((T, Hq * D), dtype=torch.bfloat16, device=device)
                out_ver = torch.empty((T, Hq * D), dtype=torch.bfloat16, device=device)
                extend_attention(
                    q, k_cache, v_cache, gate, bias, sinks, qo_indptr, kv_indptr, kv_indices, prefix_lens,
                    q_len, sm_scale, swa, rel_extent, out_ext, k_extend=k_ext, v_extend=v_ext,
                    kv_format=kv_fmt, k_scale=k_scale, v_scale=v_scale,
                )
                verify_decode_attention(
                    q, k_cache, v_cache, gate, bias, sinks, qo_indptr, kv_indptr, kv_indices, prefix_lens,
                    q_len, sm_scale, swa, rel_extent, out_ver,
                    kv_format=kv_fmt, k_scale=k_scale, v_scale=v_scale,
                )
                diff = (out_ext.float() - out_ver.float()).abs().max().item()
                tol = 0.03 if kv_fmt is FP8_PER_TOKEN_HEAD else 0.015
                assert diff < tol, f"verify_decode diff={diff} (fmt={kv_fmt.name}, swa={swa}, prefix={prefix_len})"

    # Microbenchmark at prefix=4096 (global) and prefix=2048 (SWA), fp8_per_token_head
    for swa, prefix_len in [(1024, 2048), (None, 4096)]:
        kv_len = prefix_len + q_len
        q = torch.randn((q_len, Hq, D), dtype=torch.bfloat16, device=device) * 0.3
        k_ext = torch.randn((q_len, Hkv, D), dtype=torch.bfloat16, device=device) * 0.3
        v_ext = torch.randn((q_len, Hkv, D), dtype=torch.bfloat16, device=device) * 0.3
        gate = torch.randn((q_len, Hq * D), dtype=torch.bfloat16, device=device)
        bias = torch.randn((q_len, Hq, rel_extent), dtype=torch.bfloat16, device=device) * 0.1
        sinks = torch.randn((q_len, Hq), dtype=torch.float32, device=device) * 0.1
        qo_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=device)
        kv_indptr = torch.tensor([0, kv_len], dtype=torch.int32, device=device)
        kv_indices = torch.arange(kv_len, dtype=torch.int32, device=device)
        prefix_lens = torch.tensor([prefix_len], dtype=torch.int32, device=device)
        k_cache = torch.randint(0, 127, (kv_len, Hkv, D), dtype=torch.uint8, device=device)
        v_cache = torch.randint(0, 127, (kv_len, Hkv, D), dtype=torch.uint8, device=device)
        k_scale = torch.ones((kv_len, Hkv), dtype=torch.float32, device=device) * 0.01
        v_scale = torch.ones((kv_len, Hkv), dtype=torch.float32, device=device) * 0.01
        out = torch.empty((q_len, Hq * D), dtype=torch.bfloat16, device=device)
        for _ in range(10):
            extend_attention(q, k_cache, v_cache, gate, bias, sinks, qo_indptr, kv_indptr, kv_indices, prefix_lens, q_len, sm_scale, swa, rel_extent, out, k_extend=k_ext, v_extend=v_ext, kv_format=FP8_PER_TOKEN_HEAD, k_scale=k_scale, v_scale=v_scale)
            verify_decode_attention(q, k_cache, v_cache, gate, bias, sinks, qo_indptr, kv_indptr, kv_indices, prefix_lens, q_len, sm_scale, swa, rel_extent, out, kv_format=FP8_PER_TOKEN_HEAD, k_scale=k_scale, v_scale=v_scale)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            extend_attention(q, k_cache, v_cache, gate, bias, sinks, qo_indptr, kv_indptr, kv_indices, prefix_lens, q_len, sm_scale, swa, rel_extent, out, k_extend=k_ext, v_extend=v_ext, kv_format=FP8_PER_TOKEN_HEAD, k_scale=k_scale, v_scale=v_scale)
        torch.cuda.synchronize()
        t_ext = (time.perf_counter() - t0) * 10.0  # us
        t0 = time.perf_counter()
        for _ in range(100):
            verify_decode_attention(q, k_cache, v_cache, gate, bias, sinks, qo_indptr, kv_indptr, kv_indices, prefix_lens, q_len, sm_scale, swa, rel_extent, out, kv_format=FP8_PER_TOKEN_HEAD, k_scale=k_scale, v_scale=v_scale)
        torch.cuda.synchronize()
        t_ver = (time.perf_counter() - t0) * 10.0  # us
        print(f"[BENCH] swa={swa} prefix={prefix_len}: extend={t_ext:.1f} us vs verify_decode={t_ver:.1f} us ({t_ext/t_ver:.2f}x faster)")
    print("[PASS] verify_decode_attention matches extend_attention across all configs")


if __name__ == "__main__":
    test_cpu_moe_softcap_swiglu()
    test_markov_gate_kernel()
    test_dspark_block_attn()
    test_verify_decode_attention()
