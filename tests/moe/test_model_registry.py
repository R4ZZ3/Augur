import pytest

from freetoken.moe.model_registry import (
    MODEL_SPECS,
    resolve_checkpoint_path,
    resolve_model_spec,
    select_vram_tier,
    validate_trace_selection,
)


def test_resolve_models_and_vram_tiers():
    ink = resolve_model_spec("inkling2")
    assert ink.hf_id == "thinkingmachines/Inkling-2-Mini"
    assert resolve_model_spec("thinkingmachines/Inkling-2-Mini").key == "inkling2"
    assert select_vram_tier(ink, 16).context_tokens == 65536
    assert select_vram_tier(ink, 12).vram_gb == 12
    assert select_vram_tier(ink, 8).vram_gb == 8

    qwen = resolve_model_spec("qwen36")
    assert qwen.hf_id == "Qwen/Qwen3.6-35B-A3B-FP8"
    assert select_vram_tier(qwen, 24).context_tokens == 65536
    assert select_vram_tier(qwen, 16).vram_gb == 16

    q4 = resolve_model_spec("qwen4")
    assert q4.hf_id == "RadixArk/Qwen4-35B-A3B-NVFP4"
    assert resolve_model_spec("RadixArk/Qwen4-35B-A3B-NVFP4").key == "qwen4-mtp"
    assert resolve_model_spec("RadixArk/Qwen4-35B-A3B-NVFP4", spec_algo="dflash").key == "qwen4"
    assert select_vram_tier(q4, 16).num_pages == 384
    assert select_vram_tier(q4, 16).context_tokens == 24576
    assert q4.default_env["FREETOKEN_SPEC_CONF_STOP"] == "0.0"
    assert q4.default_env["FREETOKEN_SPEC_ADMIT_MARGIN"] == "0.0"
    assert q4.default_env["FREETOKEN_SPEC_PREFETCH"] == "0"
    assert q4.default_env["FREETOKEN_OVERLAP_RESIDENT"] == "1"
    assert q4.default_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "4"
    assert q4.default_env["FREETOKEN_SPEC_FETCH_FRAC"] == "0.30"
    assert q4.default_env["FREETOKEN_DFLASH_PRUNE_VOCAB"] == "1"
    assert q4.default_env["FREETOKEN_DFLASH_MLP_FP8"] == "1"
    assert "routing" in q4.allowed_trace_names()
    assert "accept" in q4.allowed_trace_names()


def test_trace_manifest_validation():
    ink = MODEL_SPECS["inkling2"]
    assert "routing" in ink.allowed_trace_names()
    assert "accept" in ink.allowed_trace_names()
    assert "dspark_adapt" in ink.allowed_trace_names(include_planned=True)

    sel, warns = validate_trace_selection(ink, ["routing", "accept"])
    assert [t.name for t in sel] == ["routing", "accept"]
    assert warns == []

    sel2, warns2 = validate_trace_selection(ink, ["routing", "dspark_adapt"])
    assert len(sel2) == 2
    assert len(warns2) == 1 and "planned" in warns2[0]

    with pytest.raises(ValueError, match="not supported"):
        validate_trace_selection(ink, ["nonexistent_trace"])


def test_resolve_checkpoint_path(tmp_path, monkeypatch):
    local_file = tmp_path / "local_pred.pt"
    local_file.write_bytes(b"ok")
    assert resolve_checkpoint_path(str(local_file)) == str(local_file)

    calls = []

    def fake_dl(repo_id: str, filename: str):
        calls.append((repo_id, filename))
        return f"/cached/{repo_id}/{filename}"

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_dl)

    assert (
        resolve_checkpoint_path("hf://RASMUS/inkling-2-mini-spec-predictor/predictor_dspark_k7_token_v17_inkling_base.pt")
        == "/cached/RASMUS/inkling-2-mini-spec-predictor/predictor_dspark_k7_token_v17_inkling_base.pt"
    )
    assert (
        resolve_checkpoint_path("RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor:predictor_v13_opencode_ft.pt")
        == "/cached/RASMUS/qwen3.6-35b-a3b-fp8-spec-predictor/predictor_v13_opencode_ft.pt"
    )
    assert (
        resolve_checkpoint_path("RASMUS/inkling-2-mini-spec-predictor")
        == "/cached/RASMUS/inkling-2-mini-spec-predictor/predictor_dspark_k7_token_v17_inkling_base.pt"
    )
    assert (
        resolve_checkpoint_path("auto", model_hint="/mnt/e/qwen4_nvfp4_model_dir", kind="predictor")
        == f"/cached/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor/{MODEL_SPECS['qwen4-mtp'].default_predictor_file}"
    )
    assert (
        resolve_checkpoint_path("auto", model_hint="/mnt/e/qwen4_nvfp4_model_dir", kind="predictor", spec_algo="dflash")
        == f"/cached/RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor/{MODEL_SPECS['qwen4'].default_predictor_file}"
    )
    assert (
        resolve_checkpoint_path("auto", model_hint="thinkingmachines/Inkling-2-Mini", kind="accept_head")
        == "/cached/RASMUS/inkling-2-mini-spec-predictor/accept_head_v17_inkling.pt"
    )
    assert resolve_checkpoint_path("auto", model_hint="qwen4", kind="accept_head") == ""
    assert len(calls) == 6
