from __future__ import annotations

import pytest
import safetensors.torch
import torch

from freetoken.layers.quantization import QuantConfig
from freetoken.models.qwen4_exp.weight import _mtp_expert_scheme, iter_mtp_expert_pieces


def _compressed_tensors_nvfp4_quant() -> QuantConfig:
    hf_cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": [r"re:.*mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "strategy": "tensor_group",
                        "group_size": 16,
                        "symmetric": True,
                        "dynamic": False,
                        "scale_dtype": "torch.float8_e4m3fn",
                    },
                    "input_activations": None,
                    "format": "nvfp4-pack-quantized",
                }
            },
            "ignore": [],
        }
    }
    return QuantConfig.from_hf(hf_cfg)


def _modelopt_nvfp4_quant() -> QuantConfig:
    hf_cfg = {
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "exclude_modules": ["lm_head"],
        }
    }
    return QuantConfig.from_hf(hf_cfg)


def _add_ct_expert(tensors: dict[str, torch.Tensor], e: int, *, include_input: tuple[str, ...] = ()) -> None:
    # Valid group-16 toy shapes: N=16, K=16 -> packed (16, 8) uint8, scale (16, 1) fp8.
    for proj in ("gate", "up", "down"):
        base = f"mtp.layers.0.mlp.experts.{e}.{proj}_proj"
        tensors[f"{base}.weight_packed"] = torch.full((16, 8), e + 1, dtype=torch.uint8)
        tensors[f"{base}.weight_scale"] = torch.ones((16, 1), dtype=torch.float8_e4m3fn)
        tensors[f"{base}.weight_global_scale"] = torch.tensor([4.0 + e], dtype=torch.float32)
        if proj in include_input:
            tensors[f"{base}.input_global_scale"] = torch.tensor([2.0], dtype=torch.float32)


def test_iter_mtp_expert_pieces_compressed_tensors_nvfp4(tmp_path):
    tensors: dict[str, torch.Tensor] = {}
    for e in range(2):
        _add_ct_expert(tensors, e)
    safetensors.torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    quant = _compressed_tensors_nvfp4_quant()
    scheme = _mtp_expert_scheme(quant)
    assert scheme is not None and str(scheme.kind) == "nvfp4"

    pieces = list(iter_mtp_expert_pieces(str(tmp_path), quant_config=quant))
    assert len(pieces) == 2
    by_expert = {e0: piece for _, e0, _, piece in pieces}
    assert set(by_expert) == {0, 1}
    for e in (0, 1):
        p = by_expert[e]
        assert set(p) == {
            "gate", "gate_scale", "gate_global",
            "up", "up_scale", "up_global",
            "down", "down_scale", "down_global",
        }
        assert p["gate"].shape == (1, 16, 8) and p["gate"].dtype == torch.uint8
        assert p["gate_scale"].shape == (1, 16, 1) and p["gate_scale"].dtype == torch.float8_e4m3fn
        assert p["down_global"].shape == (1, 1) and p["down_global"].dtype == torch.float32
        assert torch.allclose(p["down_global"], torch.tensor([[1.0 / (4.0 + e)]]))


def test_iter_mtp_expert_pieces_compressed_tensors_full_input_reciprocal(tmp_path):
    tensors: dict[str, torch.Tensor] = {}
    for e in range(2):
        _add_ct_expert(tensors, e, include_input=("gate", "up", "down"))
    safetensors.torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    pieces = list(iter_mtp_expert_pieces(str(tmp_path), quant_config=_compressed_tensors_nvfp4_quant()))
    assert len(pieces) == 2
    for _, _, _, p in pieces:
        assert torch.allclose(p["gate_input"], torch.tensor([[0.5]]))
        assert torch.allclose(p["up_input"], torch.tensor([[0.5]]))
        assert torch.allclose(p["down_input"], torch.tensor([[0.5]]))


@pytest.mark.parametrize(
    "inputs_per_expert",
    [
        # Missing one projection on one expert
        [("gate", "up", "down"), ("gate", "down")],
        # Same projection missing across all experts
        [("gate", "down"), ("gate", "down")],
    ],
)
def test_iter_mtp_expert_pieces_partial_input_scale_dropped(tmp_path, inputs_per_expert):
    tensors: dict[str, torch.Tensor] = {}
    for e, inc in enumerate(inputs_per_expert):
        _add_ct_expert(tensors, e, include_input=inc)
    safetensors.torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    pieces = list(iter_mtp_expert_pieces(str(tmp_path), quant_config=_compressed_tensors_nvfp4_quant()))
    assert len(pieces) == 2
    for _, _, _, p in pieces:
        assert not any(k.endswith("_input") for k in p)
        assert len(p) == 9


def test_iter_mtp_expert_pieces_modelopt_nvfp4_with_input_scale(tmp_path):
    tensors = {}
    for proj in ("gate", "up", "down"):
        base = f"mtp.layers.0.mlp.experts.0.{proj}_proj"
        tensors[f"{base}.weight"] = torch.zeros((16, 8), dtype=torch.uint8)
        tensors[f"{base}.weight_scale"] = torch.ones((16, 1), dtype=torch.float8_e4m3fn)
        tensors[f"{base}.weight_scale_2"] = torch.tensor([0.25], dtype=torch.float32)
        tensors[f"{base}.input_scale"] = torch.tensor([0.5], dtype=torch.float32)
    safetensors.torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    quant = _modelopt_nvfp4_quant()
    pieces = list(iter_mtp_expert_pieces(str(tmp_path), quant_config=quant))
    assert len(pieces) == 1
    _, e0, e1, p = pieces[0]
    assert (e0, e1) == (0, 1)
    assert torch.allclose(p["gate_global"], torch.tensor([[0.25]]))
    assert torch.allclose(p["gate_input"], torch.tensor([[0.5]]))


def test_iter_mtp_expert_pieces_bf16_stacked_unchanged(tmp_path):
    tensors = {
        "mtp.layers.0.mlp.experts.gate_up_proj": torch.zeros((2, 16, 16), dtype=torch.bfloat16),
        "mtp.layers.0.mlp.experts.down_proj": torch.zeros((2, 16, 8), dtype=torch.bfloat16),
    }
    safetensors.torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    pieces = list(iter_mtp_expert_pieces(str(tmp_path), quant_config=None))
    assert len(pieces) == 1
    layer_id, e0, e1, p = pieces[0]
    assert (layer_id, e0, e1) == (0, 0, 2)
    assert set(p) == {"gate_up", "down"}


def test_mtp_draft_hub_id_uses_draft_quant_config_not_target(monkeypatch):
    """Cross-quant MTP swap via HF Hub ID (e.g. FP8 1207 MTP draft on NVFP4 target) must read draft's QuantConfig."""
    from types import SimpleNamespace
    import freetoken.models.qwen4_exp.mtp as mtp_mod
    import freetoken.utils as ft_utils

    fp8_hf_cfg = {
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        }
    }
    captured: dict[str, object] = {}

    monkeypatch.setattr(ft_utils, "cached_load_hf_config", lambda path: fp8_hf_cfg if path == "Qwen/Qwen4-35B-A3B-FP8" else {})

    def _fake_init(self, config, target_model, quant=None):
        captured["draft_quant"] = quant
        raise RuntimeError("stop-after-quant-resolution")

    monkeypatch.setattr(mtp_mod.Qwen4ExpMTPDraft, "__init__", _fake_init)
    target_cfg = SimpleNamespace(quant=_compressed_tensors_nvfp4_quant())
    with pytest.raises(RuntimeError, match="stop-after-quant-resolution"):
        mtp_mod.Qwen4ExpMTPDraft.load(target_cfg, None, "Qwen/Qwen4-35B-A3B-FP8", torch.device("cpu"), torch.bfloat16)

    dq = captured["draft_quant"]
    assert dq is not None
    scheme = _mtp_expert_scheme(dq)
    assert scheme is not None and str(scheme.kind) == "fp8_block"
