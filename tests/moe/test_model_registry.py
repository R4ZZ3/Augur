import pytest

from freetoken.moe.model_registry import (
    MODEL_SPECS,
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
    assert resolve_model_spec("RadixArk/Qwen4-35B-A3B-NVFP4").key == "qwen4"
    assert select_vram_tier(q4, 16).num_pages == 384
    assert select_vram_tier(q4, 16).context_tokens == 24576
    assert q4.default_env["FREETOKEN_SPEC_CONF_STOP"] == "0.30"
    assert q4.default_env["FREETOKEN_SPEC_CONF_MIN_ROWS"] == "2"
    assert q4.default_env["FREETOKEN_SPEC_ADMIT_MARGIN"] == "-0.05"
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
