"""Unit tests for Block 1: State-only MTP prefill, fused BF16 router logits, and fused GDP verify-prep."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import freetoken.models.mistral_large5.model as ml5_mod


def _make_dense_mqa(H: int = 64, n_heads: int = 4, n_kv: int = 1, head_dim: int = 16, dev: str = "cpu"):
    g = torch.Generator(device=dev).manual_seed(7)
    mqa = object.__new__(ml5_mod.SparseMQA)
    mqa.layer_id = 0
    mqa.hidden = H
    mqa.n_heads = n_heads
    mqa.head_dim = head_dim
    mqa.n_kv = n_kv
    mqa.sparse = False
    mqa.indexer = None
    mqa._wqkv = (torch.randn(((n_heads + 2 * n_kv) * head_dim, H), generator=g, device=dev) * 0.1).to(torch.bfloat16)
    mqa._wo = (torch.randn((H, n_heads * head_dim), generator=g, device=dev) * 0.1).to(torch.bfloat16)
    return mqa


def _ref_causal_mqa(mqa, x, k_pool, v_pool, page_table, reqs):
    q_dim = mqa.n_heads * mqa.head_dim
    kv_dim = mqa.n_kv * mqa.head_dim
    qkv = torch.matmul(x, mqa._wqkv.t())
    q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
    q = q.reshape(x.shape[0], mqa.n_heads, mqa.head_dim)
    scale = 1.0 / (mqa.head_dim ** 0.5)
    rep = mqa.n_heads // mqa.n_kv
    outs = []
    off = 0
    for req in reqs:
        el, dl = int(req.extend_len), int(req.device_len)
        start_pos = dl - el
        slots = page_table[req.table_idx, :dl].long()
        k_all = k_pool[slots].view(dl, mqa.n_kv, mqa.head_dim).permute(1, 0, 2).unsqueeze(0).repeat_interleave(rep, dim=1)
        v_all = v_pool[slots].view(dl, mqa.n_kv, mqa.head_dim).permute(1, 0, 2).unsqueeze(0).repeat_interleave(rep, dim=1)
        for j in range(el):
            pos = start_pos + j
            q_j = q[off + j : off + j + 1].permute(1, 0, 2).unsqueeze(0)
            o_j = F.scaled_dot_product_attention(q_j, k_all[:, :, : pos + 1], v_all[:, :, : pos + 1], is_causal=False, scale=scale)
            outs.append(o_j[0, :, 0, :].reshape(1, -1))
        off += el
    return torch.matmul(torch.cat(outs, dim=0), mqa._wo.t())


@torch.inference_mode()
def test_state_only_mtp_prefill_multichunk_cached_and_multireq() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H, n_heads, n_kv, head_dim = 64, 4, 1, 16
    mqa = _make_dense_mqa(H, n_heads, n_kv, head_dim, dev=dev)
    num_rows = 128
    k_pool = torch.zeros((num_rows, n_kv * head_dim), dtype=torch.bfloat16, device=dev)
    v_pool = torch.zeros((num_rows, n_kv * head_dim), dtype=torch.bfloat16, device=dev)
    k_pool_ref = k_pool.clone()
    v_pool_ref = v_pool.clone()

    def _make_kv(kp, vp):
        def _store(k, v, loc, lid):
            kp[loc.long()] = k
            vp[loc.long()] = v

        return SimpleNamespace(
            kv_format=SimpleNamespace(quantized=False),
            store_kv=_store,
            kv_rows=lambda lid: (kp, vp),
        )

    kv = _make_kv(k_pool, v_pool)
    # Non-contiguous relocated physical page slots for two requests
    page_table = torch.tensor(
        [
            list(range(10, 42)),   # req 0: 32 physical slots
            list(range(70, 102)),  # req 1: 32 physical slots
        ],
        dtype=torch.int32,
        device=dev,
    )
    g = torch.Generator(device=dev).manual_seed(99)
    x_r0 = torch.randn((20, H), generator=g, device=dev, dtype=torch.bfloat16)
    x_r1 = torch.randn((15, H), generator=g, device=dev, dtype=torch.bfloat16)

    orig_ctx = ml5_mod.get_global_ctx
    try:
        # Chunk 1 (req 0 first 12 tokens, non-final -> empty output_rows!)
        req0_c1 = SimpleNamespace(table_idx=0, extend_len=12, device_len=12)
        loc0_c1 = page_table[0, :12]
        batch1 = SimpleNamespace(is_prefill=True, reqs=[req0_c1], out_loc=loc0_c1)
        ml5_mod.get_global_ctx = lambda: SimpleNamespace(batch=batch1, kv_cache=kv, page_table=page_table)
        empty_rows = torch.empty((0,), dtype=torch.int64, device=dev)
        out1 = mqa.forward_prefill_selected(x_r0[:12], empty_rows)
        assert out1.shape == (0, H)

        # Populate reference KV for chunk 1
        q_dim = n_heads * head_dim
        kv1 = torch.matmul(x_r0[:12], mqa._wqkv[q_dim:].t())
        k1, v1 = torch.split(kv1, [n_kv * head_dim, n_kv * head_dim], dim=-1)
        k_pool_ref[loc0_c1.long()] = k1
        v_pool_ref[loc0_c1.long()] = v1
        assert torch.equal(k_pool, k_pool_ref) and torch.equal(v_pool, v_pool_ref)

        # Chunk 2: multi-request batch: req0 continuation (cached=12, extend=8 -> dl=20) + req1 cold (extend=15 -> dl=15)
        req0_c2 = SimpleNamespace(table_idx=0, extend_len=8, device_len=20)
        req1_c2 = SimpleNamespace(table_idx=1, extend_len=15, device_len=15)
        loc_c2 = torch.cat([page_table[0, 12:20], page_table[1, :15]])
        x_c2 = torch.cat([x_r0[12:20], x_r1[:15]], dim=0)
        batch2 = SimpleNamespace(is_prefill=True, reqs=[req0_c2, req1_c2], out_loc=loc_c2)
        ml5_mod.get_global_ctx = lambda: SimpleNamespace(batch=batch2, kv_cache=kv, page_table=page_table)

        # Select final row of req0 (idx 7) and final row of req1 (idx 22)
        sel_rows = torch.tensor([7, 22], dtype=torch.int64, device=dev)
        got = mqa.forward_prefill_selected(x_c2, sel_rows)

        # Reference full causal attention on chunk 2
        kv2 = torch.matmul(x_c2, mqa._wqkv[q_dim:].t())
        k2, v2 = torch.split(kv2, [n_kv * head_dim, n_kv * head_dim], dim=-1)
        k_pool_ref[loc_c2.long()] = k2
        v_pool_ref[loc_c2.long()] = v2
        ref_full = _ref_causal_mqa(mqa, x_c2, k_pool_ref, v_pool_ref, page_table, [req0_c2, req1_c2])
        ref_sel = ref_full.index_select(0, sel_rows)

        assert torch.equal(k_pool, k_pool_ref) and torch.equal(v_pool, v_pool_ref)
        torch.testing.assert_close(got, ref_sel, rtol=1e-3, atol=1e-3)

        # Out-of-bounds output_row raises IndexError
        with pytest.raises(IndexError):
            mqa.forward_prefill_selected(x_c2, torch.tensor([99], dtype=torch.int64, device=dev))
    finally:
        ml5_mod.get_global_ctx = orig_ctx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 2, 3, 4, 8])
@torch.inference_mode()
def test_ml5_router_logits_matches_fp32_and_cuda_graph(M: int) -> None:
    from freetoken.kernel.triton.ml5_router_gdp import ml5_router_logits

    H, E = 3072, 512
    g = torch.Generator(device="cuda").manual_seed(20 + M)
    x = torch.randn((M, H), generator=g, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn((E, H), generator=g, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16)
    ref = torch.matmul(x.float(), w.t().float())
    got = ml5_router_logits(x, w)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
    assert torch.equal(got.topk(10, dim=-1).indices, ref.topk(10, dim=-1).indices)

    if M <= 4:
        x_buf = x.clone()
        _ = ml5_router_logits(x_buf, w)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = ml5_router_logits(x_buf, w)
        x_new = torch.randn((M, H), generator=g, device="cuda", dtype=torch.bfloat16)
        x_buf.copy_(x_new)
        graph.replay()
        torch.testing.assert_close(out_g, torch.matmul(x_new.float(), w.t().float()), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bs", [1, 2])
@torch.inference_mode()
def test_ml5_gdp_prep_matches_eager_and_cuda_graph(bs: int) -> None:
    from freetoken.kernel.triton.ml5_router_gdp import ml5_gdp_prep

    width, nh, hk, hv, dk, dv = 4, 3, 16, 32, 128, 128
    total = bs * width
    r_steps = width * nh
    g = torch.Generator(device="cuda").manual_seed(50 + bs)
    mixed = torch.randn((total, hk * dk + hk * nh * dk + hv * nh * dv), generator=g, device="cuda", dtype=torch.bfloat16)
    db = torch.randn((total, hv + hv * nh), generator=g, device="cuda", dtype=torch.bfloat16)
    a_log = torch.randn((hv,), generator=g, device="cuda", dtype=torch.float32) * 0.5
    dt_bias = torch.randn((hv,), generator=g, device="cuda", dtype=torch.float32) * 0.5

    sk_r = torch.zeros((bs + 1, r_steps, hk, dk), device="cuda", dtype=torch.float32)
    sv_r = torch.zeros((bs + 1, r_steps, hv, dv), device="cuda", dtype=torch.float32)
    sg_r = torch.zeros((bs + 1, r_steps, hv), device="cuda", dtype=torch.float32)
    sb_r = torch.zeros((bs + 1, r_steps, hv), device="cuda", dtype=torch.float32)
    sk_g, sv_g, sg_g, sb_g = torch.zeros_like(sk_r), torch.zeros_like(sv_r), torch.zeros_like(sg_r), torch.zeros_like(sb_r)

    qf, kf, vf = torch.split(mixed, [hk * dk, hk * nh * dk, hv * nh * dv], dim=-1)
    q = qf.reshape(total, hk, dk)
    k = kf.reshape(total, hk, nh, dk)
    v = vf.reshape(total, hv, nh, dv)
    ar, br = torch.split(db, [hv, hv * nh], dim=-1)
    gv = -a_log.exp() * F.softplus(ar.float() + dt_bias)
    beta = br.float().sigmoid().reshape(total, hv, nh)
    qe_r = q.new_zeros(total, nh, hk, dk)
    qe_r[:, -1] = q
    ke_r = k.transpose(1, 2).contiguous()
    ve_r = v.transpose(1, 2).contiguous()
    ge_r = torch.zeros(total, nh, hv, dtype=torch.float32, device="cuda")
    ge_r[:, 0] = gv
    be_r = beta.transpose(1, 2).contiguous()
    kf32 = ke_r.float()
    kn = kf32 * torch.rsqrt((kf32 * kf32).sum(dim=-1, keepdim=True) + 1e-6)
    sk_r[:bs, :r_steps].copy_(kn.reshape(bs, r_steps, hk, dk))
    sv_r[:bs, :r_steps].copy_(ve_r.float().reshape(bs, r_steps, hv, dv))
    sg_r[:bs, :r_steps].copy_(ge_r.reshape(bs, r_steps, hv))
    sb_r[:bs, :r_steps].copy_(be_r.reshape(bs, r_steps, hv))

    qe_g, ke_g, ve_g, ge_g, be_g = ml5_gdp_prep(
        mixed, db, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv,
        stash_k=sk_g, stash_v=sv_g, stash_g=sg_g, stash_beta=sb_g, bs=bs,
    )
    assert torch.equal(qe_g, qe_r)
    assert torch.equal(ke_g, ke_r)
    assert torch.equal(ve_g, ve_r)
    assert torch.equal(sv_g, sv_r)
    torch.testing.assert_close(ge_g, ge_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(be_g, be_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sk_g, sk_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sg_g, sg_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(sb_g, sb_r, rtol=1e-5, atol=1e-5)

    # CUDA graph capture + replay
    m_buf = mixed.clone()
    db_buf = db.clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_t = ml5_gdp_prep(
            m_buf, db_buf, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv,
            stash_k=sk_g, stash_v=sv_g, stash_g=sg_g, stash_beta=sb_g, bs=bs,
        )
    graph.replay()
    assert torch.equal(out_t[0], qe_r) and torch.equal(sv_g, sv_r)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_ml5_gdp_prep_fail_closed_guards_and_padded_sentinels() -> None:
    """Verify fail-closed stash/param guards, padded bs>1 sentinel preservation, and verify->commit->decode."""
    from freetoken.kernel.fla import gdn_state_replay
    from freetoken.kernel.triton.ml5_router_gdp import ml5_gdp_prep

    nh, hk, hv, dk, dv = 3, 8, 16, 64, 64
    width = 4
    r_steps = width * nh
    dev = torch.device("cuda")
    mixed = torch.randn((width, hk * dk + hk * nh * dk + hv * nh * dv), device=dev, dtype=torch.bfloat16)
    db = torch.randn((width, hv + hv * nh), device=dev, dtype=torch.bfloat16)
    a_log = torch.randn((hv,), device=dev, dtype=torch.float32)
    dt_bias = torch.randn((hv,), device=dev, dtype=torch.float32) - 8.0

    # 1. Undersized bs=1 stash must fail closed before Triton launch
    sk_small = torch.zeros((1, r_steps - 1, hk, dk), device=dev, dtype=torch.float32)
    sv_ok = torch.zeros((1, r_steps, hv, dv), device=dev, dtype=torch.float32)
    sg_ok = torch.zeros((1, r_steps, hv), device=dev, dtype=torch.float32)
    sb_ok = torch.zeros((1, r_steps, hv), device=dev, dtype=torch.float32)
    with pytest.raises(ValueError, match="capacity"):
        ml5_gdp_prep(
            mixed, db, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv,
            stash_k=sk_small, stash_v=sv_ok, stash_g=sg_ok, stash_beta=sb_ok, bs=1,
        )

    # 2. Partial stash (only some stashes provided) or wrong dtype or bad bs must fail closed
    with pytest.raises(ValueError, match="all four"):
        ml5_gdp_prep(mixed, db, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv, stash_k=sv_ok[:, :, :hk, :dk], bs=1)
    with pytest.raises(ValueError, match="float32"):
        ml5_gdp_prep(
            mixed, db, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv,
            stash_k=torch.zeros((1, r_steps, hk, dk), device=dev, dtype=torch.bfloat16),
            stash_v=sv_ok, stash_g=sg_ok, stash_beta=sb_ok, bs=1,
        )
    with pytest.raises(ValueError, match="bs > 0"):
        ml5_gdp_prep(mixed, db, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv, bs=3)
    with pytest.raises(ValueError, match="a_log"):
        ml5_gdp_prep(mixed, db, a_log[:-1], dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv, bs=1)

    # 3. Padded bs=2 with extra step & batch sentinel tails -> sliced copy leaves sentinels untouched
    bs = 2
    total2 = bs * width
    mixed2 = torch.randn((total2, hk * dk + hk * nh * dk + hv * nh * dv), device=dev, dtype=torch.bfloat16)
    db2 = torch.randn((total2, hv + hv * nh), device=dev, dtype=torch.bfloat16)
    sentinel = 777.5
    sk2 = torch.full((bs + 1, r_steps + 3, hk, dk), sentinel, device=dev, dtype=torch.float32)
    sv2 = torch.full((bs + 1, r_steps + 3, hv, dv), sentinel, device=dev, dtype=torch.float32)
    sg2 = torch.full((bs + 1, r_steps + 3, hv), sentinel, device=dev, dtype=torch.float32)
    sb2 = torch.full((bs + 1, r_steps + 3, hv), sentinel, device=dev, dtype=torch.float32)
    qe2, ke2, ve2, ge2, be2 = ml5_gdp_prep(
        mixed2, db2, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv,
        stash_k=sk2, stash_v=sv2, stash_g=sg2, stash_beta=sb2, bs=bs,
    )
    for st in (sk2, sv2, sg2, sb2):
        assert torch.all(st[bs:] == sentinel)
        assert torch.all(st[:bs, r_steps:] == sentinel)

    # 4. Verify -> partial commit (accept 2 of 4 tokens) -> next decode state matches eager PyTorch
    rec_fused = torch.zeros((1, 2, hv, dv, dk), device=dev, dtype=torch.float32)
    rec_eager = torch.zeros_like(rec_fused)
    sk_f = torch.zeros((1, 1, r_steps, hk, dk), device=dev, dtype=torch.float32)
    sv_f = torch.zeros((1, 1, r_steps, hv, dv), device=dev, dtype=torch.float32)
    sg_f = torch.zeros((1, 1, r_steps, hv), device=dev, dtype=torch.float32)
    sb_f = torch.zeros((1, 1, r_steps, hv), device=dev, dtype=torch.float32)
    ml5_gdp_prep(
        mixed, db, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv,
        stash_k=sk_f[0], stash_v=sv_f[0], stash_g=sg_f[0], stash_beta=sb_f[0], bs=1,
    )
    qf, kf, vf = torch.split(mixed, [hk * dk, hk * nh * dk, hv * nh * dv], dim=-1)
    ke_r = kf.reshape(width, hk, nh, dk).transpose(1, 2).contiguous()
    ve_r = vf.reshape(width, hv, nh, dv).transpose(1, 2).contiguous()
    ar, br = torch.split(db, [hv, hv * nh], dim=-1)
    ge_r = torch.zeros((width, nh, hv), device=dev, dtype=torch.float32)
    ge_r[:, 0] = -a_log.exp() * F.softplus(ar.float() + dt_bias)
    be_r = br.float().sigmoid().reshape(width, hv, nh).transpose(1, 2).contiguous()
    kf32 = ke_r.float()
    kn_r = kf32 * torch.rsqrt((kf32 * kf32).sum(dim=-1, keepdim=True) + 1e-6)
    stash_e = (
        kn_r.reshape(1, 1, r_steps, hk, dk),
        ve_r.float().reshape(1, 1, r_steps, hv, dv),
        ge_r.reshape(1, 1, r_steps, hv),
        be_r.reshape(1, 1, r_steps, hv),
    )
    meta = torch.tensor([[0], [1], [2 * nh]], dtype=torch.int32, device=dev)  # accept 2 of 4 tokens
    gdn_state_replay(rec_fused, (sk_f, sv_f, sg_f, sb_f), meta)
    gdn_state_replay(rec_eager, stash_e, meta)
    torch.testing.assert_close(rec_fused, rec_eager, rtol=1e-5, atol=1e-5)

    # Next decode step (M=1) consuming the partially-committed recurrent state
    from freetoken.kernel.fla.fused_recurrent import fused_recurrent_gated_delta_rule

    m_next = torch.randn((1, hk * dk + hk * nh * dk + hv * nh * dv), device=dev, dtype=torch.bfloat16)
    db_next = torch.randn((1, hv + hv * nh), device=dev, dtype=torch.bfloat16)
    qn, kn, vn, gn, bn = ml5_gdp_prep(m_next, db_next, a_log, dt_bias, hk=hk, hv=hv, nh=nh, dk=dk, dv=dv)
    cu = torch.tensor([0, nh], dtype=torch.int64, device=dev)
    ssm_idx = torch.full((1, nh), 1, dtype=torch.int32, device=dev)
    o_fused = fused_recurrent_gated_delta_rule(
        q=qn.reshape(1, nh, hk, dk), k=kn.reshape(1, nh, hk, dk), v=vn.reshape(1, nh, hv, dv),
        g=gn.reshape(1, nh, hv), beta=bn.reshape(1, nh, hv), scale=dk**-0.5,
        initial_state=rec_fused[0], inplace_final_state=False, cu_seqlens=cu,
        ssm_state_indices=ssm_idx, use_qk_l2norm_in_kernel=True, store_final_state=False,
    )[0]
    o_eager = fused_recurrent_gated_delta_rule(
        q=qn.reshape(1, nh, hk, dk), k=kn.reshape(1, nh, hk, dk), v=vn.reshape(1, nh, hv, dv),
        g=gn.reshape(1, nh, hv), beta=bn.reshape(1, nh, hv), scale=dk**-0.5,
        initial_state=rec_eager[0], inplace_final_state=False, cu_seqlens=cu,
        ssm_state_indices=ssm_idx, use_qk_l2norm_in_kernel=True, store_final_state=False,
    )[0]
    torch.testing.assert_close(o_fused, o_eager, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_ml5_router_sigmoid_topk_and_crelu2_act_exact_and_graph() -> None:
    """Verify fused router sigmoid+topk+renorm (incl. NaN/underflow/rank-10 ties/replay) and bit-exact crelu2_act."""
    from freetoken.kernel.triton.ml5_router_gdp import ml5_crelu2_act, ml5_router_sigmoid_topk

    dev = torch.device("cuda")
    torch.manual_seed(77)
    logits = torch.randn((4, 512), device=dev, dtype=torch.float32)
    bias = torch.randn((512,), device=dev, dtype=torch.float32) * 0.2
    probs = torch.sigmoid(logits + bias)
    w_ref, id_ref = probs.topk(10, dim=-1)
    w_ref = (w_ref / w_ref.sum(-1, keepdim=True) * 1.5).float().contiguous()
    id_ref = id_ref.to(torch.int32).contiguous()

    w_got, id_got = ml5_router_sigmoid_topk(logits, bias, 10, 1.5)
    assert torch.equal(id_got, id_ref)
    torch.testing.assert_close(w_got, w_ref, rtol=1e-6, atol=1e-6)

    # Edge cases: NaN logits, all-underflow (-1e4 -> zero weight sum), and 12-way tie straddling rank 10
    edge_logits = torch.full((3, 512), -10.0, device=dev, dtype=torch.float32)
    edge_bias = torch.zeros((512,), device=dev, dtype=torch.float32)
    edge_logits[0].fill_(float("nan"))   # all NaN -> valid distinct IDs in [0, 512), finite 0 weights
    edge_logits[1].fill_(-1e4)           # all underflow -> valid distinct IDs in [0, 512), finite 0 weights
    tie_ids = [5, 11, 20, 33, 44, 55, 66, 77, 88, 99, 111, 222]
    edge_logits[2, tie_ids] = 4.0        # 12-way exact tie straddling rank 10 -> lowest 10 win deterministically
    we, ide = ml5_router_sigmoid_topk(edge_logits, edge_bias, 10, 1.5)
    assert torch.isfinite(we).all()
    assert (ide >= 0).all() and (ide < 512).all()
    for row in range(3):
        assert len(set(ide[row].tolist())) == 10
    assert torch.all(we[0] == 0.0) and torch.all(we[1] == 0.0)
    assert ide[2].tolist() == tie_ids[:10]
    torch.testing.assert_close(we[2].sum(), torch.tensor(1.5, device=dev), rtol=1e-5, atol=1e-5)

    # Bit-exact crelu2_act across shared & dense shapes
    for shape in ((4, 4096), (4, 16384), (1, 4096)):
        h = torch.randn(shape, device=dev, dtype=torch.bfloat16) * 3.0
        ref = torch.clamp(h.float(), 0.0, 7.0).square_().to(torch.bfloat16)
        got = ml5_crelu2_act(h, 7.0)
        assert torch.equal(got, ref)

    # CUDA-graph capture + replay with CHANGED logits & inputs (assert BOTH weights and IDs!)
    l_buf = logits.clone()
    h_buf = torch.randn((4, 4096), device=dev, dtype=torch.bfloat16)
    _ = ml5_router_sigmoid_topk(l_buf, bias, 10, 1.5)
    _ = ml5_crelu2_act(h_buf, 7.0)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wg, ig = ml5_router_sigmoid_topk(l_buf, bias, 10, 1.5)
        hg = ml5_crelu2_act(h_buf, 7.0)
    l_new = torch.randn((4, 512), device=dev, dtype=torch.float32)
    h_new = torch.randn((4, 4096), device=dev, dtype=torch.bfloat16) * 2.5
    l_buf.copy_(l_new)
    h_buf.copy_(h_new)
    g.replay()
    torch.cuda.synchronize()
    p_new = torch.sigmoid(l_new + bias)
    wn_ref, in_ref = p_new.topk(10, dim=-1)
    wn_ref = (wn_ref / wn_ref.sum(-1, keepdim=True) * 1.5).float().contiguous()
    assert torch.equal(ig, in_ref.to(torch.int32))
    torch.testing.assert_close(wg, wn_ref, rtol=1e-6, atol=1e-6)
    assert torch.equal(hg, torch.clamp(h_new.float(), 0.0, 7.0).square_().to(torch.bfloat16))
