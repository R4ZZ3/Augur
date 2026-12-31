"""Unit tests for NemoChonk SDSA keys-only skip (Lever A) and fused Triton WideConnection kernels (Lever B)."""
from __future__ import annotations

import pytest
import torch

from freetoken.models.mistral_large5.model import Indexer, WideConnection


def test_indexer_forward_keys_only_bit_exact_and_skips_q_proj():
    torch.manual_seed(17)
    idx = Indexer(hidden=128, n_heads=4, head_dim=32, norm_eps=1e-5)
    idx.q_input_norm.weight = torch.randn(128, dtype=torch.bfloat16)
    idx.q_input_norm.bias = torch.randn(128, dtype=torch.bfloat16)
    idx.k_norm.weight = torch.randn(32, dtype=torch.bfloat16)
    idx.k_norm.bias = torch.randn(32, dtype=torch.bfloat16)
    idx.wq_b.weight = torch.randn(128, 128, dtype=torch.bfloat16) * 0.1
    idx.wk.weight = torch.randn(32, 128, dtype=torch.bfloat16) * 0.1
    idx.weights_proj.weight = torch.randn(4, 128, dtype=torch.bfloat16) * 0.1
    idx._finalize()

    x = torch.randn(8, 128, dtype=torch.bfloat16)
    _, k_full, _ = idx.forward(x)
    k_only = idx.forward_keys_only(x)
    assert torch.equal(k_full, k_only)

    # Prove q_input_norm is never touched in keys-only path
    def _boom(_x):
        raise AssertionError("q_input_norm must not run in forward_keys_only")

    idx.q_input_norm.forward = _boom  # type: ignore[method-assign]
    assert torch.equal(idx.forward_keys_only(x), k_full)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
@pytest.mark.parametrize("T", [1, 4, 128, 1536])
@pytest.mark.parametrize("n_streams", [3, 4])
@pytest.mark.parametrize("has_extra", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_fused_wide_connection_matches_eager_and_cudagraph(
    T: int, n_streams: int, has_extra: bool, inplace: bool
):
    from freetoken.kernel.triton.ml5_wide_conn import (
        wide_dual_read_rmsnorm,
        wide_read_rmsnorm,
        wide_write,
    )
    from freetoken.layers.norm import RMSNorm

    dev = torch.device("cuda")
    H = 4096 if T <= 128 else 512
    torch.manual_seed(42 + T + n_streams)

    conn = WideConnection(n=n_streams, max_forget=0.1)
    conn.reader.read_logit = torch.randn(n_streams, dtype=torch.float32, device=dev)
    conn.writer.write_logit = torch.randn(n_streams, dtype=torch.float32, device=dev)
    conn.writer.discount.retention_logit = torch.randn(n_streams, dtype=torch.float32, device=dev)

    norm_a = RMSNorm(H, eps=1e-5)
    norm_a.weight = torch.randn(H, dtype=torch.bfloat16, device=dev)
    norm_b = RMSNorm(H, eps=1e-5)
    norm_b.weight = torch.randn(H, dtype=torch.bfloat16, device=dev)
    rl_b = torch.randn(n_streams, dtype=torch.float32, device=dev)

    streams = torch.randn(T, n_streams * H, dtype=torch.bfloat16, device=dev)
    update = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
    extra = torch.randn(T, H, dtype=torch.bfloat16, device=dev) if has_extra else None

    # Eager reference read + RMSNorm
    x_a_ref, _ = conn.unpack(streams)
    out_a_ref = norm_a.forward(x_a_ref)
    conn_b = WideConnection(n=n_streams, max_forget=0.1)
    conn_b.reader.read_logit = rl_b
    x_b_ref, _ = conn_b.unpack(streams)
    out_b_ref = norm_b.forward(x_b_ref)

    out_a_got = wide_read_rmsnorm(streams, conn.reader.read_logit, norm_a.weight, norm_a.eps, n_streams)
    da_got, db_got = wide_dual_read_rmsnorm(
        streams, conn.reader.read_logit, norm_a.weight, norm_a.eps, rl_b, norm_b.weight, norm_b.eps, n_streams
    )
    assert (out_a_got.float() - out_a_ref.float()).abs().max().item() < 2e-2
    assert torch.equal(out_a_got, da_got)
    assert (db_got.float() - out_b_ref.float()).abs().max().item() < 2e-2

    # Eager reference write
    w_ref = conn.write(streams.clone(), update, extra, inplace=False)
    s_in = streams.clone()
    w_got = wide_write(
        s_in,
        update,
        conn.writer.write_logit,
        conn.writer.discount.retention_logit,
        conn.max_forget,
        n_streams,
        extra,
        inplace=inplace,
    )
    if inplace:
        assert w_got.data_ptr() == s_in.data_ptr()
    # 1 BF16 ULP (FMA vs mul+add in fp32 before bf16 cast)
    torch.testing.assert_close(w_got.float(), w_ref.float(), rtol=1e-2, atol=1e-2)

    # CUDA-graph capture/replay bit-exactness on decode shape (T=4, n=3)
    if T == 4 and n_streams == 3 and has_extra and not inplace:
        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap):
            _ = wide_dual_read_rmsnorm(
                streams, conn.reader.read_logit, norm_a.weight, norm_a.eps, rl_b, norm_b.weight, norm_b.eps, n_streams
            )
            _ = wide_write(
                streams, update, conn.writer.write_logit, conn.writer.discount.retention_logit,
                conn.max_forget, n_streams, extra, inplace=False
            )
        torch.cuda.current_stream().wait_stream(s_cap)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s_cap):
            ga, gb = wide_dual_read_rmsnorm(
                streams, conn.reader.read_logit, norm_a.weight, norm_a.eps, rl_b, norm_b.weight, norm_b.eps, n_streams
            )
            gw = wide_write(
                streams, update, conn.writer.write_logit, conn.writer.discount.retention_logit,
                conn.max_forget, n_streams, extra, inplace=False
            )
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(ga, da_got)
        assert torch.equal(gb, db_got)
        assert torch.equal(gw, w_got)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_wide_conn_input_validation() -> None:
    from freetoken.kernel.triton.ml5_wide_conn import wide_read_rmsnorm, wide_write

    T, N, H = 4, 3, 256
    streams = torch.randn((T, N * H), device="cuda", dtype=torch.bfloat16)
    read_logit = torch.randn((N,), device="cuda", dtype=torch.float32)
    norm_w = torch.randn((H,), device="cuda", dtype=torch.bfloat16)
    upd = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)
    w_logit = torch.randn((N,), device="cuda", dtype=torch.float32)
    r_logit = torch.randn((N,), device="cuda", dtype=torch.float32)

    with pytest.raises(ValueError):
        wide_write(streams, upd[:2], w_logit, r_logit, 0.5, N)
    with pytest.raises(ValueError):
        wide_write(streams, upd.cpu(), w_logit, r_logit, 0.5, N)
    with pytest.raises(ValueError):
        wide_read_rmsnorm(streams, read_logit[:2], norm_w, 1e-5, N)
    with pytest.raises(ValueError):
        wide_read_rmsnorm(streams, read_logit, norm_w[:128], 1e-5, N)


@torch.inference_mode()
def test_sdsa_select_all_causal_boundaries_cached_prefix_and_multireq() -> None:
    from types import SimpleNamespace
    import freetoken.models.mistral_large5.model as ml5_mod
    from freetoken.core import get_global_ctx

    topk = 8
    # Minimal SparseMQA stub exercising _select_all_causal and _select physical row sets
    mqa = object.__new__(ml5_mod.SparseMQA)
    mqa.topk = topk

    # Non-trivial relocated page table (physical slots != logical positions); runs on CPU or CUDA
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    page_table = torch.tensor(
        [
            [50, 12, 33, 7, 91, 4, 22, 18, 65, 3],
            [80, 81, 82, 83, 84, 85, 86, 87, 88, 89],
        ],
        dtype=torch.int32,
        device=dev,
    )
    fake_ctx = SimpleNamespace(page_table=page_table)
    orig_get = ml5_mod.get_global_ctx
    ml5_mod.get_global_ctx = lambda: fake_ctx
    try:
        # Case 1: topk-1 (dl=7, el=7), Case 2: exact topk with cached prefix (dl=8, cached=3 -> el=5), multi-req
        req0 = SimpleNamespace(table_idx=0, extend_len=7, device_len=7)
        req1 = SimpleNamespace(table_idx=1, extend_len=5, device_len=8)
        batch = SimpleNamespace(reqs=[req0, req1])
        sel = mqa._select_all_causal(batch, dev)
        assert sel.shape == (12, topk)

        # Verify req0: query i sees physical slots page_table[0, :i+1], rest -1
        for i in range(7):
            expected = page_table[0, : i + 1].tolist() + [-1] * (topk - (i + 1))
            assert sel[i].tolist() == expected

        # Verify req1 (cached_len=3, extend_len=5, device_len=8 == topk):
        # query j (at pos 3+j) sees physical slots page_table[1, :4+j], rest -1
        for j in range(5):
            live = 4 + j
            expected = page_table[1, :live].tolist() + [-1] * (topk - live)
            assert sel[7 + j].tolist() == expected
    finally:
        ml5_mod.get_global_ctx = orig_get


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_sdsa_tiled_threshold_crossing_and_leader_follower() -> None:
    from types import SimpleNamespace
    import freetoken.models.mistral_large5.model as ml5_mod

    # Verify tiled hist_len crossing topk uses keys_only for hist_len <= topk and full indexer for hist_len > topk,
    # and leader/follower state.sel sharing works identically with skip_q enabled.
    calls = {"full": 0, "keys": 0}

    class _CountingIndexer:
        def __init__(self, idx_dim: int = 32):
            self.idx_dim = idx_dim

        def forward(self, x: torch.Tensor):
            calls["full"] += 1
            T = x.shape[0]
            q = torch.ones((T, 2, self.idx_dim), device=x.device, dtype=torch.bfloat16)
            k = torch.arange(T, device=x.device, dtype=torch.bfloat16)[:, None].expand(T, self.idx_dim).contiguous()
            w = torch.ones((T, 2), device=x.device, dtype=torch.float32)
            return q, k, w

        def forward_keys_only(self, x: torch.Tensor):
            calls["keys"] += 1
            T = x.shape[0]
            return torch.arange(T, device=x.device, dtype=torch.bfloat16)[:, None].expand(T, self.idx_dim).contiguous()

    # Tiled check: topk=32 (ml5_sparse_mqa BLOCK_T=32), tile=16, el=dl=48 ->
    # tile 0 (hist=16 <= 32: keys_only), tile 1 (hist=32 <= 32: keys_only), tile 2 (hist=48 > 32: full indexer).
    H, D, NH, NKV, TOPK = 32, 16, 2, 1, 32
    mqa = object.__new__(ml5_mod.SparseMQA)
    mqa.sparse = True
    mqa.topk = TOPK
    mqa.n_heads = NH
    mqa.n_kv = NKV
    mqa.head_dim = D
    mqa.layer_id = 0
    mqa.block_idx = 0
    mqa.idx_dim = 32
    mqa.sel_followers = 0
    mqa.indexer = _CountingIndexer(32)
    mqa._wqkv = torch.zeros(((NH + 2 * NKV) * D, H), device="cuda", dtype=torch.bfloat16)
    mqa._wo = torch.zeros((H, NH * D), device="cuda", dtype=torch.bfloat16)

    num_rows = 64
    k_pool = torch.zeros((num_rows, D), device="cuda", dtype=torch.bfloat16)
    v_pool = torch.zeros((num_rows, D), device="cuda", dtype=torch.bfloat16)
    kv_cache = SimpleNamespace(
        kv_format=SimpleNamespace(quantized=False),
        num_rows=num_rows,
        store_kv=lambda k, v, loc, lid: None,
        kv_rows=lambda lid: (k_pool, v_pool),
    )
    page_table = torch.arange(num_rows, dtype=torch.int32, device="cuda").unsqueeze(0)
    req = SimpleNamespace(table_idx=0, extend_len=48, device_len=48)
    batch = SimpleNamespace(is_prefill=True, reqs=[req], out_loc=torch.arange(48, dtype=torch.int64, device="cuda"))
    state = ml5_mod._SparseState()
    fake_ctx = SimpleNamespace(batch=batch, kv_cache=kv_cache, page_table=page_table)

    orig_ctx = ml5_mod.get_global_ctx
    orig_skip = ml5_mod._ML5_SDSA_SKIP_Q
    orig_tile = ml5_mod._ml5_prefill_tile
    ml5_mod.get_global_ctx = lambda: fake_ctx
    ml5_mod._ML5_SDSA_SKIP_Q = True
    ml5_mod._ml5_prefill_tile = lambda: 16
    try:
        x = torch.randn((48, H), device="cuda", dtype=torch.bfloat16)
        out = mqa.forward(x, state=state, leader=mqa)
        assert out.shape == (48, H)
        assert calls["keys"] == 2 and calls["full"] == 1
        # Verify slab rows 0..47 were all populated (3 tiles of 16)
        slab = state.slabs[0]
        assert torch.equal(slab[0:16, 0], torch.arange(16, device="cuda", dtype=torch.bfloat16))
        assert torch.equal(slab[32:48, 0], torch.arange(16, device="cuda", dtype=torch.bfloat16))

        # Now verify leader/follower sharing on short prefill (dl=12 <= topk=32)
        calls["keys"] = calls["full"] = 0
        mqa.sel_followers = 1
        ml5_mod._ml5_prefill_tile = lambda: 0
        req_short = SimpleNamespace(table_idx=0, extend_len=12, device_len=12)
        batch_short = SimpleNamespace(is_prefill=True, reqs=[req_short], out_loc=torch.arange(12, dtype=torch.int64, device="cuda"))
        fake_ctx.batch = batch_short
        state2 = ml5_mod._SparseState()
        _ = mqa.forward(x[:12], state=state2, leader=mqa)
        assert calls["keys"] == 1 and calls["full"] == 0
        assert 0 in state2.sel and state2.sel_remaining[0] == 1

        # Follower consumes and clears state2.sel[0]
        follower = object.__new__(ml5_mod.SparseMQA)
        follower.sparse = True
        follower.topk = TOPK
        follower.n_heads = NH
        follower.n_kv = NKV
        follower.head_dim = D
        follower.layer_id = 0
        follower.block_idx = 0
        follower.sel_followers = 0
        follower.indexer = None
        follower._wqkv = mqa._wqkv
        follower._wo = mqa._wo
        _ = follower.forward(x[:12], state=state2, leader=mqa)
        assert 0 not in state2.sel
    finally:
        ml5_mod.get_global_ctx = orig_ctx
        ml5_mod._ML5_SDSA_SKIP_Q = orig_skip
        ml5_mod._ml5_prefill_tile = orig_tile
