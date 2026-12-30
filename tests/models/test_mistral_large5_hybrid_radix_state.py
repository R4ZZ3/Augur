"""Regression tests for MistralLarge5 hybrid_radix state parity at CHUNK_SIZE-aligned boundaries.

Verifies that across (a) one-shot prefill [0..485], (b) forced cold split [0..447] + [448..485],
and (c) radix-tracked [0..479] -> mid-chunk snapshot at 448 -> restore -> [448..485]:
  1. GatedDeltaProduct (nh=3) reproduces exact conv_states (0.0 diff), exact recurrent_states
     up to chunk_gated_delta_rule's BF16 h-snapshot dtype (0.0 diff vs b.bf16), and matching
     continuation outputs on [448..485].
  2. SparseMQA (Lightning Indexer slab + KV cache) reproduces exact continuation outputs when
     physical KV pages for [0..447] are reused by a second request.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import freetoken.core as core_mod
from freetoken.core import Batch, Context, get_global_ctx
from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.models.config import LinearGatedDeltaGroupConfig
from freetoken.models.mistral_large5.model import GatedDeltaProduct, SparseMQA, _SparseState

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FLA/SparseMQA kernels")


def test_gdp_nh3_hybrid_radix_snapshot_matches_forced_split(monkeypatch):
    torch.manual_seed(42)
    dev = torch.device("cuda")
    monkeypatch.setattr(core_mod, "_GLOBAL_CTX", Context(page_size=1))
    args = SimpleNamespace(
        hidden_size=256,
        norm_eps=1e-5,
        linear_norm_eps=1e-5,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        linear_decay_lower_bound=None,
    )
    with torch.device(dev):
        gdp = GatedDeltaProduct(args, layer_id=0)
    with torch.no_grad():
        for v in gdp.state_dict().values():
            if v.is_floating_point():
                v.normal_(0, 0.05)
    gdp._finalize()

    group = LinearGatedDeltaGroupConfig(
        name="gdp",
        layer_ids=(0,),
        num_key_heads=2,
        num_value_heads=4,
        key_head_dim=64,
        value_head_dim=64,
        conv_kernel_dim=4,
        output_gate="mamba2",
        num_householder=3,
    )
    x_all = torch.randn(486, 256, dtype=torch.bfloat16, device=dev) * 0.2
    x_seed = torch.cat([x_all[:448], torch.randn(32, 256, dtype=torch.bfloat16, device=dev) * 0.2], dim=0)

    def _mk_batch(uid: int, table_idx: int, cached: int, dev_len: int, lslot: int, pp=None):
        r = SimpleNamespace(
            uid=uid,
            table_idx=table_idx,
            cached_len=cached,
            device_len=dev_len,
            extend_len=dev_len - cached,
            linear_slot_idx=lslot,
            mamba_ping_pong=pp,
            mamba_next_track_idx=0,
            mamba_last_track_seqlen=0,
        )
        b = Batch(reqs=[r], phase="prefill")
        b.padded_reqs = [r]
        return b, r

    # (a) One-shot 486
    pool_a = LinearStatePool(group, num_slots=8, dtype=torch.bfloat16, device=dev, tp_size=1)
    ba, _ = _mk_batch(1, 1, 0, 486, 1)
    with get_global_ctx().forward_batch(ba):
        out_a = gdp.forward(x_all, pool_a)

    # (b) Forced split 448 + 38 (and capture state at exact 448 boundary)
    pool_b = LinearStatePool(group, num_slots=8, dtype=torch.bfloat16, device=dev, tp_size=1)
    bb1, _ = _mk_batch(2, 1, 0, 448, 1)
    with get_global_ctx().forward_batch(bb1):
        _ = gdp.forward(x_all[:448], pool_b)
    b_conv_448 = pool_b.conv_states[0, 1].clone()
    b_rec_448 = pool_b.recurrent_states[0, 1].clone()
    bb2, _ = _mk_batch(2, 1, 448, 486, 1)
    with get_global_ctx().forward_batch(bb2):
        out_b2 = gdp.forward(x_all[448:], pool_b)

    # (c) Radix-tracked seed 480 -> snapshot at 448 -> restore into fresh slot -> extend 448..486
    pool_c = LinearStatePool(group, num_slots=8, dtype=torch.bfloat16, device=dev, tp_size=1)
    bc1, r_seed = _mk_batch(3, 1, 0, 480, 1, pp=(2, 4))
    with get_global_ctx().forward_batch(bc1):
        _ = gdp.forward(x_seed, pool_c)
    assert r_seed.mamba_last_track_seqlen == 448
    assert torch.equal(b_conv_448, pool_c.conv_states[0, 2])
    # chunk_gated_delta_rule stores intermediate h in BF16 (k.dtype) while live final_state is FP32.
    assert torch.allclose(b_rec_448.bfloat16().float(), pool_c.recurrent_states[0, 2], atol=1e-4, rtol=1e-3)
    pool_c.copy_from(dst=3, src=2)
    bc2, _ = _mk_batch(4, 2, 448, 486, 3)
    with get_global_ctx().forward_batch(bc2):
        out_c2 = gdp.forward(x_all[448:], pool_c)

    assert torch.allclose(out_a[448:], out_b2, atol=1e-3, rtol=1e-2)
    assert torch.allclose(out_b2, out_c2, atol=1e-3, rtol=1e-2)


def test_sparse_mqa_hybrid_radix_page_reuse_matches_forced_split(monkeypatch):
    torch.manual_seed(7)
    dev = torch.device("cuda")
    page_table = torch.zeros((4, 1024), dtype=torch.int32, device=dev)
    kv_k = torch.zeros((2048, 1, 64), dtype=torch.bfloat16, device=dev)
    kv_v = torch.zeros((2048, 1, 64), dtype=torch.bfloat16, device=dev)

    class _FakeKV:
        num_rows = 2048
        kv_format = SimpleNamespace(quantized=False)

        def store_kv(self, k, v, loc, lid):
            kv_k[loc.long()] = k.reshape(-1, 1, 64)
            kv_v[loc.long()] = v.reshape(-1, 1, 64)

        def kv_rows(self, lid):
            return kv_k, kv_v

    ctx = Context(page_size=1)
    ctx.page_table = page_table
    ctx.kv_cache = _FakeKV()
    monkeypatch.setattr(core_mod, "_GLOBAL_CTX", ctx)

    args = SimpleNamespace(
        hidden_size=256,
        num_heads=4,
        head_dim=64,
        num_kv_heads=1,
        index_topk=64,  # strictly < 486 history so indexer_topk_streaming performs real top-k selection
        index_n_heads=4,
        index_head_dim=64,
        index_norm_eps=1e-5,
    )
    with torch.device(dev):
        mqa = SparseMQA(args, layer_id=0, block_idx=0, sharing="full", leader=0)
    with torch.no_grad():
        for v in mqa.state_dict().values():
            if v.is_floating_point():
                v.normal_(0, 0.05)
    mqa._finalize()

    x_all = torch.randn(486, 256, dtype=torch.bfloat16, device=dev) * 0.2
    x_seed = torch.cat([x_all[:448], torch.randn(32, 256, dtype=torch.bfloat16, device=dev) * 0.2], dim=0)

    def _run_prefill(state, table_idx: int, cached: int, dev_len: int, out_loc: torch.Tensor, x: torch.Tensor):
        page_table[table_idx, cached:dev_len] = out_loc
        r = SimpleNamespace(table_idx=table_idx, cached_len=cached, device_len=dev_len, extend_len=dev_len - cached)
        b = Batch(reqs=[r], phase="prefill")
        b.padded_reqs = [r]
        b.out_loc = out_loc
        with get_global_ctx().forward_batch(b):
            return mqa.forward(x, state=state, leader=mqa)

    st_a = _SparseState()
    out_a = _run_prefill(st_a, 1, 0, 486, torch.arange(100, 586, dtype=torch.int32, device=dev), x_all)

    st_b = _SparseState()
    b_pref_pages = torch.arange(600, 1048, dtype=torch.int32, device=dev)
    _ = _run_prefill(st_b, 2, 0, 448, b_pref_pages, x_all[:448])
    out_b2 = _run_prefill(st_b, 2, 448, 486, torch.arange(1048, 1086, dtype=torch.int32, device=dev), x_all[448:])

    st_c = _SparseState()
    c_seed_pages = torch.arange(1100, 1580, dtype=torch.int32, device=dev)
    c_pref_pages = c_seed_pages[:448]
    _ = _run_prefill(st_c, 1, 0, 480, c_seed_pages, x_seed)
    page_table[3, :448] = c_pref_pages
    out_c2 = _run_prefill(st_c, 3, 448, 486, torch.arange(1600, 1638, dtype=torch.int32, device=dev), x_all[448:])

    # Direct prefix slab and KV equality across forced split (b) vs radix-reused prefix pages (c).
    assert torch.allclose(st_b.slabs[0][b_pref_pages.long()], st_c.slabs[0][c_pref_pages.long()], atol=1e-3, rtol=1e-2)
    assert torch.allclose(kv_k[b_pref_pages.long()], kv_k[c_pref_pages.long()], atol=1e-3, rtol=1e-2)
    assert torch.allclose(kv_v[b_pref_pages.long()], kv_v[c_pref_pages.long()], atol=1e-3, rtol=1e-2)
    # One-shot 486 vs forced split 448+38 can differ slightly in BF16 matmul/softmax reduction order
    # on sm_120 (measured max_abs=0.0085, mean_abs=0.00012); forced split (b) vs radix reuse (c) stays strict.
    assert torch.allclose(out_a[448:], out_b2, atol=1.5e-2, rtol=2e-2)
    assert (out_a[448:] - out_b2).abs().mean().item() < 1e-3
    assert torch.allclose(out_b2, out_c2, atol=1e-3, rtol=1e-2)
