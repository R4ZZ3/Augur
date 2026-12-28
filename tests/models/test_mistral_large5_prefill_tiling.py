"""Unit tests for Mistral Large 5 lossless prefill tiling (WideConnection, _crelu2, GDP, SparseMQA)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import freetoken.core as core_mod
from freetoken.core import Batch, Context, Req, SamplingParams, get_global_ctx
from freetoken.models.mistral_large5.model import (
    GatedDeltaProduct,
    MistralLarge5Args,
    SparseMQA,
    WideConnection,
    _FFNBody,
    _SparseState,
    _crelu2,
    _ml5_prefill_tile,
)


def _check_os_import():
    import freetoken.models.mistral_large5.model as m

    assert hasattr(m, "os")


def test_ml5_prefill_tile_validation(monkeypatch):
    monkeypatch.delenv("FREETOKEN_ML5_PREFILL_TILE", raising=False)
    assert _ml5_prefill_tile() == 0

    monkeypatch.setenv("FREETOKEN_ML5_PREFILL_TILE", "1024")
    assert _ml5_prefill_tile() == 1024

    for bad in ("-64", "100", "1000"):
        monkeypatch.setenv("FREETOKEN_ML5_PREFILL_TILE", bad)
        with pytest.raises(ValueError, match="FREETOKEN_ML5_PREFILL_TILE"):
            _ml5_prefill_tile()


@pytest.mark.parametrize("T", [511, 512, 513, 1280])
@pytest.mark.parametrize("with_extra", [False, True])
def test_wide_connection_write_tiled_bit_exact(T: int, with_extra: bool):
    torch.manual_seed(0)
    n, dim = 3, 64
    wc = WideConnection(n=n, max_forget=0.1)
    wc.writer.write_logit = torch.randn(n, dtype=torch.float32)
    wc.writer.discount.retention_logit = torch.randn(n, dtype=torch.float32)

    streams = torch.randn(T, n * dim, dtype=torch.bfloat16)
    update = torch.randn(T, dim, dtype=torch.bfloat16)
    extra = torch.randn(T, dim, dtype=torch.bfloat16) if with_extra else None

    # Reference untiled
    flat = streams.view(T, n, dim)
    retention = 1.0 - wc.max_forget * torch.sigmoid(-wc.writer.discount.retention_logit.float())
    write = 2.0 * torch.sigmoid(wc.writer.write_logit.float())
    u_ref = update if extra is None else (update + extra)
    ref = (
        flat.float() * retention[None, :, None]
        + u_ref.float()[:, None, :] * write[None, :, None]
    ).to(streams.dtype).reshape(T, n * dim)

    got = wc.write(streams, update, extra)
    assert torch.equal(got, ref)
    streams_ip = streams.clone()
    with torch.inference_mode():
        got_ip = wc.write(streams_ip, update, extra, inplace=True)
    assert torch.equal(got_ip, ref)
    if T > 512:
        assert got_ip.data_ptr() == streams_ip.data_ptr()


@pytest.mark.parametrize("T", [511, 512, 513, 1280])
def test_crelu2_tiled_matches_untiled(monkeypatch, T: int):
    torch.manual_seed(1)
    body = _FFNBody(hidden=64, inter=128)
    body.w1.weight = torch.randn(128, 64, dtype=torch.bfloat16) * 0.1
    body.w2.weight = torch.randn(64, 128, dtype=torch.bfloat16) * 0.1
    x = torch.randn(T, 64, dtype=torch.bfloat16)

    h = torch.matmul(x, body.w1.weight.t())
    h = torch.clamp(h.float(), 0.0, 16.0).square_().to(x.dtype)
    ref = torch.matmul(h, body.w2.weight.t())
    # With tile=0, W1/W2 GEMM M-dimension is unchanged -> BIT-EXACT match!
    monkeypatch.setenv("FREETOKEN_ML5_PREFILL_TILE", "0")
    got_exact = _crelu2(x, body, 16.0)
    assert torch.equal(got_exact, ref)
    # With tile=512, matches closely
    monkeypatch.setenv("FREETOKEN_ML5_PREFILL_TILE", "512")
    got_tiled = _crelu2(x, body, 16.0)
    assert torch.allclose(got_tiled, ref, atol=1e-3, rtol=1e-3)


def _tiny_args() -> MistralLarge5Args:
    return MistralLarge5Args(
        pattern="M-*",
        sublayer_blocks=(0, 0, 1),
        block_mixers=("linear_attention", "full_attention"),
        block_ffns=("dense", "none"),
        num_layers=2,
        hidden_size=128,
        num_heads=4,
        vocab_size=256,
        intermediate_size=256,
        head_dim=64,
        num_kv_heads=1,
        rope_theta=10000.0,
        norm_eps=1e-5,
        max_position=4096,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        linear_decay_lower_bound=None,
        linear_norm_eps=1e-5,
        index_topk=64,
        index_n_heads=2,
        index_head_dim=32,
        index_rope_head_dim=0,
        index_norm_eps=1e-6,
        index_sharing=("full",),
        index_match_nope=True,
        fp8_indexer=False,
        fp8_kv_cache=False,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        wide_residual_write_init_scale=0.01,
        wide_residual_retention_init=0.999,
        activation_tanh_clamp_scale=16.0,
        num_experts=4,
        num_experts_per_tok=2,
        routed_scale=1.0,
        moe_intermediate_size=128,
        expert_latent_size=64,
        expert_latent_rms_norm=True,
        shortcut_moe_pos1=True,
        router_bias_space="score",
        scoring_func="sigmoid",
        unemb_logits_in_fp32=True,
        vision_config=None,
        mtp_config=None,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fla GDP kernels")
@pytest.mark.parametrize("T,cached_len,tile", [(127, 0, 128), (128, 0, 128), (129, 0, 128), (256, 0, 128), (192, 64, 128), (195, 64, 128), (1025, 0, 1024), (1088, 0, 1024)])
def test_gdp_tiled_prefill_matches_untiled_and_track_snapshot(monkeypatch, T: int, cached_len: int, tile: int):
    dev = torch.device("cuda")
    torch.manual_seed(7)
    args = _tiny_args()
    gdp = GatedDeltaProduct(args, layer_id=0)
    for attr in ("wq", "wk", "wv", "wo_gate", "wo", "q_conv1d", "k_conv1d", "v_conv1d", "w_decay", "w_beta"):
        bag = getattr(gdp, attr)
        bag.weight = (torch.randn_like(bag.weight) * 0.05).to(dev)
    gdp.o_norm.weight = torch.ones_like(gdp.o_norm.weight, device=dev)
    gdp.decay.A_log = torch.full_like(gdp.decay.A_log, -2.0, device=dev)
    gdp.decay.dt_bias = torch.zeros_like(gdp.decay.dt_bias, device=dev)
    gdp._finalize()

    conv_dim = gdp.q_dim + gdp.k_dim + gdp.v_dim

    def _make_pool(seed: int):
        torch.manual_seed(seed)
        rec = torch.randn(1, 4, args.linear_num_value_heads, args.linear_value_head_dim, args.linear_key_head_dim, dtype=torch.float32, device=dev) * 0.1
        conv = torch.randn(1, 4, conv_dim, args.linear_conv_kernel_dim - 1, dtype=torch.bfloat16, device=dev) * 0.1
        pool = SimpleNamespace(
            recurrent_states=rec,
            conv_states=conv,
            local_index=lambda lid: 0,
            _group=SimpleNamespace(num_householder=args.linear_num_householder),
        )
        return pool

    x = (torch.randn(T, args.hidden_size, dtype=torch.bfloat16, device=dev) * 0.2)

    def _run(tile_val: int):
        monkeypatch.setenv("FREETOKEN_ML5_PREFILL_TILE", str(tile_val))
        ctx = Context(page_size=1)
        monkeypatch.setattr(core_mod, "_GLOBAL_CTX", ctx)
        pool = _make_pool(123)
        req = Req(
            input_ids=torch.zeros(cached_len + T, dtype=torch.int32),
            table_idx=0, cached_len=cached_len, output_len=8, uid=1,
            sampling_params=SamplingParams(temperature=0.0, max_tokens=8),
            cache_handle=SimpleNamespace(cached_len=cached_len),
            linear_slot_idx=1, mamba_ping_pong=(2, 3),
        )
        batch = Batch(reqs=[req], phase="prefill")
        batch.padded_reqs = [req]
        with ctx.forward_batch(batch):
            out = gdp.forward(x, pool)
        torch.cuda.synchronize(dev)
        return out, pool.recurrent_states.clone(), pool.conv_states.clone()

    out_ref, rec_ref, conv_ref = _run(0)
    out_til, rec_til, conv_til = _run(tile)

    assert (out_ref.float() - out_til.float()).abs().max().item() < 1e-2
    # Live slot 1 state
    assert (rec_ref[0, 1] - rec_til[0, 1]).abs().max().item() < 1e-3
    assert (conv_ref[0, 1].float() - conv_til[0, 1].float()).abs().max().item() < 1e-3
    # Tracked ping-pong slot 2 state (hybrid_radix snapshot) - rounded through k_dtype when local_b == L!
    assert (rec_ref[0, 2] - rec_til[0, 2]).abs().max().item() < 2e-3
    assert (conv_ref[0, 2].float() - conv_til[0, 2].float()).abs().max().item() < 1e-3


class _FakeKVCache:
    def __init__(self, num_rows: int, n_kv: int, head_dim: int, device: torch.device):
        self.num_rows = num_rows
        self.kv_format = SimpleNamespace(quantized=False)
        self.k = torch.zeros(num_rows, n_kv, head_dim, dtype=torch.bfloat16, device=device)
        self.v = torch.zeros(num_rows, n_kv, head_dim, dtype=torch.bfloat16, device=device)

    def store_kv(self, k: torch.Tensor, v: torch.Tensor, loc: torch.Tensor, layer_id: int) -> None:
        self.k[loc] = k.reshape(-1, self.k.shape[1], self.k.shape[2])
        self.v[loc] = v.reshape(-1, self.v.shape[1], self.v.shape[2])

    def kv_rows(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k, self.v


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SparseMQA Triton kernels")
@pytest.mark.parametrize("T,cached_len,phys_off", [(127, 0, 0), (128, 0, 17), (129, 0, 33), (130, 40, 25)])
def test_sparse_mqa_tiled_prefill_matches_untiled_with_relocation(monkeypatch, T: int, cached_len: int, phys_off: int):
    dev = torch.device("cuda")
    torch.manual_seed(11)
    args = _tiny_args()
    mqa = SparseMQA(args, layer_id=1, block_idx=0, sharing="full", leader=0)
    mqa.wq.weight = (torch.randn_like(mqa.wq.weight) * 0.05).to(dev)
    mqa.wk.weight = (torch.randn_like(mqa.wk.weight) * 0.05).to(dev)
    mqa.wv.weight = (torch.randn_like(mqa.wv.weight) * 0.05).to(dev)
    mqa.wo.weight = (torch.randn_like(mqa.wo.weight) * 0.05).to(dev)
    assert mqa.indexer is not None
    for bag in (mqa.indexer.wq_b, mqa.indexer.wk, mqa.indexer.weights_proj):
        bag.weight = (torch.randn_like(bag.weight) * 0.05).to(dev)
    mqa.indexer.k_norm.weight = torch.ones_like(mqa.indexer.k_norm.weight, device=dev)
    mqa.indexer.k_norm.bias = torch.zeros_like(mqa.indexer.k_norm.bias, device=dev)
    mqa.indexer.q_input_norm.weight = torch.ones_like(mqa.indexer.q_input_norm.weight, device=dev)
    mqa.indexer.q_input_norm.bias = torch.zeros_like(mqa.indexer.q_input_norm.bias, device=dev)
    mqa._finalize()

    dl = cached_len + T
    num_rows = phys_off + dl + 16
    x_full = torch.randn(dl, args.hidden_size, dtype=torch.bfloat16, device=dev) * 0.2
    x_ext = x_full[cached_len:]
    page_table = torch.zeros((2, dl + 16), dtype=torch.int32, device=dev)
    # Non-contiguous relocated physical mapping
    phys_all = torch.arange(phys_off, phys_off + dl, dtype=torch.int32, device=dev)
    page_table[0, :dl] = phys_all

    def _run(tile_val: int):
        monkeypatch.setenv("FREETOKEN_ML5_PREFILL_TILE", str(tile_val))
        kv = _FakeKVCache(num_rows, args.num_kv_heads, args.head_dim, dev)
        ctx = Context(page_size=1)
        ctx.kv_cache = kv
        ctx.page_table = page_table
        monkeypatch.setattr(core_mod, "_GLOBAL_CTX", ctx)
        st = _SparseState()
        # Seed cached prefix KV + slab identically when cached_len > 0
        if cached_len > 0:
            req_p = Req(
                input_ids=torch.zeros(cached_len, dtype=torch.int32),
                table_idx=0, cached_len=0, output_len=8, uid=1,
                sampling_params=SamplingParams(temperature=0.0, max_tokens=8),
                cache_handle=SimpleNamespace(cached_len=0),
            )
            bp = Batch(reqs=[req_p], phase="prefill")
            bp.padded_reqs = [req_p]
            bp.out_loc = phys_all[:cached_len]
            with ctx.forward_batch(bp):
                _ = mqa.forward(x_full[:cached_len], st, mqa)
        req = Req(
            input_ids=torch.zeros(dl, dtype=torch.int32),
            table_idx=0, cached_len=cached_len, output_len=8, uid=2,
            sampling_params=SamplingParams(temperature=0.0, max_tokens=8),
            cache_handle=SimpleNamespace(cached_len=cached_len),
        )
        b = Batch(reqs=[req], phase="prefill")
        b.padded_reqs = [req]
        b.out_loc = phys_all[cached_len:]
        with ctx.forward_batch(b):
            out = mqa.forward(x_ext, st, mqa)
        torch.cuda.synchronize(dev)
        return out, kv.k.clone(), kv.v.clone(), st.slabs[0].clone()

    out_ref, k_ref, v_ref, slab_ref = _run(0)
    out_til, k_til, v_til, slab_til = _run(64)

    assert (out_ref.float() - out_til.float()).abs().max().item() < 1e-2
    assert (k_ref.float() - k_til.float()).abs().max().item() < 1e-2
    assert (v_ref.float() - v_til.float()).abs().max().item() < 1e-2
    assert (slab_ref.float() - slab_til.float()).abs().max().item() < 1e-2
