"""Verify-mode equivalence tests for Mistral Large 5 GDP (num_householder > 1, K != V)."""

from __future__ import annotations

import pytest
import torch

from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.models.config import LinearGatedDeltaGroupConfig
from freetoken.models.mistral_large5.config import build_params_shim, load_args
from freetoken.models.mistral_large5.model import (
    GatedDeltaProduct,
    MistralLarge5ForConditionalGeneration,
)
from freetoken.models.mistral_large5.weight import _is_fp32_leaf


def test_embed_and_lm_head_stay_bf16():
    assert not _is_fp32_leaf("model.embed_tokens.weight")
    assert not _is_fp32_leaf("lm_head.weight")
    assert _is_fp32_leaf("model.norm.weight")
    assert _is_fp32_leaf("model.layers.0.attention_norm.weight")
    assert _is_fp32_leaf("model.layers.0.attention.decay.A_log")


def test_linear_verify_scratch_householder_and_asymmetric_kv_shapes():
    group = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=(0, 1),
        num_key_heads=4,
        num_value_heads=8,
        key_head_dim=128,
        value_head_dim=256,
        conv_kernel_dim=4,
        output_gate="silu",
        num_householder=3,
        variant="gdn",
    )
    pool = LinearStatePool(group, num_slots=4, dtype=torch.bfloat16, device=torch.device("cpu"), tp_size=1)
    assert pool.recurrent_states.shape == (2, 4, 8, 256, 128)
    pool.attach_verify_scratch(max_bs=2, rows_per_req=4)
    scratch = pool.verify_scratch
    assert scratch is not None
    assert scratch.nh == 3
    sk, sv, sg, sb = scratch.stash
    assert sk.shape == (2, 2, 12, 4, 128)
    assert sv.shape == (2, 2, 12, 8, 256)
    assert sg.shape == (2, 2, 12, 8)
    assert sb.shape == (2, 2, 12, 8)
    assert scratch.conv_window.shape == (2, 2, 4, pool.conv_states.shape[2], 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton FLA verify test")
@pytest.mark.parametrize("accept_count", [1, 2, 3, 4])
def test_gdp_verify_and_commit_matches_sequential_decode(accept_count: int):
    from types import SimpleNamespace
    import freetoken.core as ft_core

    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(42 + accept_count)

    # Minimal synthetic params matching NemoChonk GDP geometry (nh=3, dk=128, dv=64)
    params = {
        "dim": 256,
        "n_layers": 2,
        "hidden_dim": 512,
        "n_heads": 4,
        "n_kv_heads": 1,
        "head_dim": 64,
        "vocab_size": 1024,
        "rope_theta": 10000,
        "norm_eps": 1e-5,
        "max_position_embeddings": 4096,
        "tied_embeddings": False,
        "nope": "nope",
        "dtype": "float32",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "hybrid_layer_pattern": "M-",
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
        },
        "moe": {
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 128,
            "expert_latent_dim": 64,
            "num_shared_experts": 1,
            "routed_scale": 3.16,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
            "shortcut_moe_pos1": True,
            "expert_latent_rms_norm": True,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1, "init": 0.999},
                "write_init_scale": 0.01,
            }
        },
    }
    shim = build_params_shim(params)
    args = load_args(shim)

    group = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=(0,),
        num_key_heads=args.linear_num_key_heads,
        num_value_heads=args.linear_num_value_heads,
        key_head_dim=args.linear_key_head_dim,
        value_head_dim=args.linear_value_head_dim,
        conv_kernel_dim=args.linear_conv_kernel_dim,
        output_gate="silu",
        num_householder=args.linear_num_householder,
        variant="gdn",
    )

    gdp = GatedDeltaProduct(args, layer_id=0)
    sd = {}
    for k, v in gdp.state_dict().items():
        if k.endswith("A_log"):
            sd[k] = torch.randn_like(v, device=device) * 0.1 - 1.0
        elif k.endswith("dt_bias"):
            sd[k] = torch.randn_like(v, device=device) * 0.1
        elif k.endswith("o_norm.weight"):
            sd[k] = torch.ones_like(v, device=device, dtype=dtype)
        else:
            sd[k] = (torch.randn_like(v, device=device, dtype=dtype) * 0.05)
    gdp.load_state_dict(sd)
    gdp._finalize()

    # Two identical pools with non-zero initial conv + recurrent state
    pool_seq = LinearStatePool(group, num_slots=4, dtype=dtype, device=device, tp_size=1)
    pool_ver = LinearStatePool(group, num_slots=4, dtype=dtype, device=device, tp_size=1)
    pool_ver.attach_verify_scratch(max_bs=2, rows_per_req=4)

    init_conv = torch.randn_like(pool_seq.conv_states[:, 1]) * 0.1
    init_rec = torch.randn_like(pool_seq.recurrent_states[:, 1]) * 0.1
    pool_seq.conv_states[:, 1].copy_(init_conv)
    pool_seq.recurrent_states[:, 1].copy_(init_rec)
    pool_ver.conv_states[:, 1].copy_(init_conv)
    pool_ver.recurrent_states[:, 1].copy_(init_rec)

    xs = torch.randn(4, args.hidden_size, dtype=dtype, device=device) * 0.2

    # 1. Verify all 4 tokens at once, then commit only accept_count
    fla_ver = SimpleNamespace(
        cu_seqlens=torch.tensor([0, 4], dtype=torch.int32, device=device),
        cache_indices=torch.tensor([1], dtype=torch.int32, device=device),
        has_initial_state=torch.tensor([True], dtype=torch.bool, device=device),
        fresh_state_indices=None,
        track_dst=None,
        verify_scratch=pool_ver.verify_scratch,
    )
    batch_ver = SimpleNamespace(is_prefill=False, phase="verify", fla_metadata=fla_ver)
    ctx_ver = ft_core.Context(page_size=1, linear_state_pool=pool_ver)
    prev_ctx = ft_core._GLOBAL_CTX
    ft_core._GLOBAL_CTX = ctx_ver
    try:
        with ctx_ver.forward_batch(batch_ver):
            out_ver = gdp.forward(xs, pool_ver)

        # Live recurrent state must NOT have changed before commit
        assert torch.equal(pool_ver.recurrent_states[:, 1], init_rec)

        pool_ver.commit_verify([1], [accept_count])

        # 2. Sequential 1-token decode for accept_count steps, then check all 4 outputs + committed state
        ctx_seq = ft_core.Context(page_size=1, linear_state_pool=pool_seq)
        ft_core._GLOBAL_CTX = ctx_seq
        seq_outs = []
        for t in range(4):
            fla_dec = SimpleNamespace(
                cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=device),
                cache_indices=torch.tensor([1], dtype=torch.int32, device=device),
                has_initial_state=torch.tensor([True], dtype=torch.bool, device=device),
                fresh_state_indices=None,
                track_dst=None,
                verify_scratch=None,
            )
            batch_dec = SimpleNamespace(is_prefill=False, phase="decode", fla_metadata=fla_dec)
            with ctx_seq.forward_batch(batch_dec):
                seq_outs.append(gdp.forward(xs[t : t + 1], pool_seq))
            if t + 1 == accept_count:
                conv_ref = pool_seq.conv_states[:, 1].clone()
                rec_ref = pool_seq.recurrent_states[:, 1].clone()
    finally:
        ft_core._GLOBAL_CTX = prev_ctx

    out_seq = torch.cat(seq_outs, dim=0)
    torch.testing.assert_close(out_ver, out_seq, atol=2e-2, rtol=2e-2)
    # 1 BF16 ULP difference can occur between batched [4, H] and single-row [1, H] qkvg matmul
    torch.testing.assert_close(pool_ver.conv_states[:, 1], conv_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(pool_ver.recurrent_states[:, 1], rec_ref, atol=1e-3, rtol=1e-3)
