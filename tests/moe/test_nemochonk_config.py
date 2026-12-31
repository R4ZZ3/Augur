from __future__ import annotations

from freetoken.moe.nemochonk_config import (
    NEMO_MIN_HOST_RAM_TOTAL_GIB,
    resolve_nemochonk_launch,
)


def test_wsl2_56gb_wslconfig_memtotal_is_accepted_when_avail_ram_suffices():
    # Windows 11 64 GB host with .wslconfig memory=56GB exposes ~54.9 GiB MemTotal in /proc/meminfo
    assert NEMO_MIN_HOST_RAM_TOTAL_GIB <= 54.9
    plan = resolve_nemochonk_launch(
        platform_name="WSL2",
        is_wddm=True,
        vram_gib=31.8,
        ram_total_gib=54.9,
        ram_avail_gib=53.2,
        env={},
    )
    assert plan.ram_ok is True
    assert plan.host_ram_viable is True
    assert plan.embed_weights == "gpu"
    assert plan.full_pin_ok is True
    assert plan.blocking == []


def test_32gb_wsl2_default_cap_is_still_rejected():
    plan = resolve_nemochonk_launch(
        platform_name="WSL2",
        is_wddm=True,
        vram_gib=31.8,
        ram_total_gib=31.2,
        ram_avail_gib=29.0,
        env={},
    )
    assert plan.ram_ok is False
    assert plan.host_ram_viable is False
    assert any("Total host RAM" in b for b in plan.blocking)


def test_reserve_host_cores_passthrough_and_validation():
    import pytest

    # Default is 0 on both arms
    plan0 = resolve_nemochonk_launch(
        platform_name="Windows Native",
        is_wddm=True,
        vram_gib=16.0,
        ram_total_gib=63.8,
        ram_avail_gib=52.0,
        env={},
    )
    assert plan0.common_env["FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"] == "0"
    assert plan0.track1_env["FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"] == "0"

    # Validated overrides 1, 2, 8 propagate cleanly to both arms
    for val in ("1", "2", "8"):
        plan = resolve_nemochonk_launch(
            platform_name="WSL2",
            is_wddm=True,
            vram_gib=31.8,
            ram_total_gib=54.9,
            ram_avail_gib=53.0,
            env={"FREETOKEN_CPU_MOE_RESERVE_HOST_CORES": val},
        )
        assert plan.common_env["FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"] == val
        assert plan.track1_env["FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"] == val

    # Fallback LRU command also honors override when pin budget fails
    plan_fb = resolve_nemochonk_launch(
        platform_name="WSL2",
        is_wddm=True,
        vram_gib=16.0,
        ram_total_gib=54.9,
        ram_avail_gib=53.0,
        env={"FREETOKEN_CPU_MOE_RESERVE_HOST_CORES": "2"},
    )
    assert plan_fb.full_pin_ok is False
    assert plan_fb.fallback_lru_env is not None
    assert plan_fb.fallback_lru_env["FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"] == "2"

    # Invalid values fail closed
    for bad in ("-1", "9", "abc"):
        with pytest.raises(ValueError, match="FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"):
            resolve_nemochonk_launch(
                platform_name="Windows Native",
                is_wddm=True,
                vram_gib=16.0,
                ram_total_gib=63.8,
                ram_avail_gib=52.0,
                env={"FREETOKEN_CPU_MOE_RESERVE_HOST_CORES": bad},
            )


def test_32gb_gen5_defaults_promoted_with_sparse_wdown_off():
    for plat in ("WSL2", "Windows Native"):
        plan = resolve_nemochonk_launch(
            platform_name=plat,
            is_wddm=True,
            vram_gib=31.8,
            ram_total_gib=54.9 if plat == "WSL2" else 63.8,
            ram_avail_gib=53.0,
            env={},
        )
        assert plan.max_fetch == 10
        assert plan.speculative_token_map == "auto"
        assert plan.common_env["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "1"
        assert plan.common_env["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "1"
        assert plan.common_env["FREETOKEN_MTP_ROW_SELECT"] == "1"
        assert plan.common_env["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
        assert plan.common_env["FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"] == "0"
        assert plan.track1_env["FREETOKEN_OVERLAP_RESIDENT"] == "0"
        assert plan.track1_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "10"
        assert plan.track1_env["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "1"


def test_32gb_explicit_cli_and_env_opt_outs_win():
    plan = resolve_nemochonk_launch(
        platform_name="WSL2",
        is_wddm=True,
        vram_gib=31.8,
        ram_total_gib=54.9,
        ram_avail_gib=53.0,
        cli_max_fetch=3,
        cli_speculative_token_map="none",
        env={
            "FREETOKEN_ML5_PREMIXER_OVERLAP": "0",
            "FREETOKEN_MTP_ROW_SELECT": "0",
            "FREETOKEN_CRELU2_GROUPED_PREFILL": "0",
            "FREETOKEN_SPEC_FETCH_SCRATCH": "4",
            "FREETOKEN_SPEC_SCRATCH_MIN_ROWS": "2",
        },
    )
    assert plan.max_fetch == 3
    assert plan.speculative_token_map is None
    assert plan.common_env["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "0"
    assert plan.common_env["FREETOKEN_MTP_ROW_SELECT"] == "0"
    assert plan.common_env["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "0"
    assert plan.track1_env["FREETOKEN_OVERLAP_RESIDENT"] == "1"
    assert plan.track1_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "4"
    assert plan.track1_env["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "2"
