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


def test_32gb_pcie_gen5_autoconfig_matrix_and_overrides(monkeypatch, capsys):
    """Verify 32 GB PCIe Gen5 / sm_120 Arm 6 recipe activation, Gen4 fallback, and overrides."""
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    from freetoken.probe import HardwareInfo, _format_human, recommend_profile

    # 1. Explicit PCIe Gen5 on 32 GB (Native Windows, WSL2, Linux) activates Arm 6 recipe
    for plat, wddm in (("Windows Native", True), ("WSL2", True), ("Linux", False)):
        plan = resolve_nemochonk_launch(
            platform_name=plat,
            is_wddm=wddm,
            vram_gib=31.8,
            ram_total_gib=64.0,
            ram_avail_gib=54.0,
            env={},
            pcie_gen=5,
            compute_major=12,
        )
        assert plan.is_gen5_32g is True
        assert plan.max_fetch == 10
        assert plan.speculative_token_map == "auto"
        assert plan.common_env["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "1"
        assert plan.common_env["FREETOKEN_MTP_ROW_SELECT"] == "1"
        assert plan.common_env["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "1"
        assert plan.common_env["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
        assert plan.track1_env["FREETOKEN_OVERLAP_RESIDENT"] == "0"
        assert plan.track1_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "10"
        assert plan.track1_env["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "1"
        assert plan.track1_env["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "1"

    # 2. WSL2 where nvidia-smi reports [N/A] for pcie.link.gen.max falls back to compute_major >= 12
    plan_wsl_na = resolve_nemochonk_launch(
        platform_name="WSL2",
        is_wddm=True,
        vram_gib=31.8,
        ram_total_gib=54.9,
        ram_avail_gib=53.0,
        env={},
        pcie_gen=None,
        compute_major=12,
    )
    assert plan_wsl_na.is_gen5_32g is True
    assert plan_wsl_na.max_fetch == 10
    assert plan_wsl_na.embed_weights == "gpu"
    assert plan_wsl_na.track1_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "10"

    # 3. Explicit PCIe Gen4 riser on sm_120 (pcie_gen=4) OR Gen4 sm_89 OR unknown static 32 GB stays conservative
    for pgen, cmaj in ((4, 12), (4, 8), (None, 8), (None, None)):
        plan_g4 = resolve_nemochonk_launch(
            platform_name="Linux",
            is_wddm=False,
            vram_gib=32.0,
            ram_total_gib=64.0,
            ram_avail_gib=54.0,
            env={},
            pcie_gen=pgen,
            compute_major=cmaj,
        )
        assert plan_g4.is_gen5_32g is False
        assert plan_g4.max_fetch == 3
        assert plan_g4.speculative_token_map is None
        assert plan_g4.common_env["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "0"
        assert plan_g4.common_env["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "0"
        assert plan_g4.common_env["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
        assert plan_g4.track1_env["FREETOKEN_OVERLAP_RESIDENT"] == "1"
        assert plan_g4.track1_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "4"
        assert plan_g4.track1_env["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "2"
        assert plan_g4.track1_env["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "0"

    # 4. 16 GB GPU with PCIe Gen5 does NOT activate 32 GB Gen5 defaults (keeps 16 GB defaults intact)
    plan_16g_gen5 = resolve_nemochonk_launch(
        platform_name="Windows Native",
        is_wddm=True,
        vram_gib=16.0,
        ram_total_gib=64.0,
        ram_avail_gib=54.0,
        env={},
        pcie_gen=5,
        compute_major=12,
    )
    assert plan_16g_gen5.is_gen5_32g is False
    assert plan_16g_gen5.max_fetch == 2
    assert plan_16g_gen5.moe_cache_size == 1152
    assert plan_16g_gen5.common_env["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "1"
    assert plan_16g_gen5.track1_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "4"

    # 5. Explicit CLI/env overrides work cleanly on 32 GB Gen5 (including SPARSE_WDOWN=1 and PREMIXER=0 auto-flip)
    plan_ovr = resolve_nemochonk_launch(
        platform_name="WSL2",
        is_wddm=True,
        vram_gib=31.8,
        ram_total_gib=54.9,
        ram_avail_gib=53.0,
        env={
            "FREETOKEN_CPU_MOE_SPARSE_WDOWN": "1",
            "FREETOKEN_ML5_PREMIXER_OVERLAP": "0",
            "FREETOKEN_SPEC_TOKEN_MAP": "none",
        },
        cli_max_fetch=6,
        pcie_gen=5,
        compute_major=12,
    )
    assert plan_ovr.max_fetch == 6
    assert plan_ovr.speculative_token_map is None
    assert plan_ovr.common_env["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "1"
    assert plan_ovr.common_env["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "0"
    assert plan_ovr.track1_env["FREETOKEN_OVERLAP_RESIDENT"] == "1"
    # Resolved Gen5 note must reflect overrides cleanly and distinguish queried vs inferred
    assert any("queried PCIe Gen5" in n and "max_fetch=6" in n and "SPARSE_WDOWN=1" in n and "token_map=none" in n for n in plan_ovr.notes)
    assert any("inferred from sm_120" in n for n in plan_wsl_na.notes)

    with pytest.raises(ValueError, match="pcie_gen"):
        resolve_nemochonk_launch(
            platform_name="Linux", is_wddm=False, vram_gib=32.0, pcie_gen=0
        )

    # 6. End-to-end probe -> bench_ab (--pcie-gen round-trip) & serve-config --pcie-gen 5 consistency
    hw5090 = HardwareInfo(
        platform_name="WSL2",
        is_wddm=True,
        gpu_name="NVIDIA GeForce RTX 5090",
        vram_total_mib=32607,
        vram_free_mib=29000,
        compute_cap="sm_120",
        compute_major=12,
        compute_minor=0,
        nvcc_version="13.5",
        nvcc_ok=True,
        phys_cores=16,
        logical_cpus=32,
        ram_total_gib=55.0,
        ram_avail_gib=53.0,
        disk_free_gib=200.0,
        pcie_gen=None,
    )
    doc = recommend_profile(hw5090, preset="nemochonk-nano-95b")
    assert doc["status"] == "ok"
    assert doc["settings"]["is_gen5_32g"] is True
    assert doc["settings"]["pcie_gen_source"] == "inferred_sm120"
    assert doc["settings"]["moe_hybrid_max_fetch"] == 10
    assert doc["settings"]["speculative_token_map"] == "auto"
    assert "--pcie-gen 5" in (doc["bench_command"] or "")
    assert "--max-fetch 10" in (doc["bench_command"] or "")
    assert "--speculative-token-map auto" in (doc["bench_command"] or "")
    human = _format_human(doc)
    assert "--pcie-gen 5" in human

    # Explicit --pcie-gen 4 override on sm_120 forces conservative Gen4 defaults & propagates to bench_argv
    doc_g4 = recommend_profile(hw5090, preset="nemochonk-nano-95b", pcie_gen=4)
    assert doc_g4["settings"]["is_gen5_32g"] is False
    assert doc_g4["settings"]["pcie_gen_source"] == "queried"
    assert doc_g4["settings"]["moe_hybrid_max_fetch"] == 3
    assert "--pcie-gen 4" in (doc_g4["bench_command"] or "")

    # Round-trip bench_argv through bench_ab.build_preset WITHOUT passing compute_major/pcie_gen
    repo_root = Path(__file__).resolve().parents[2]
    b_spec = importlib.util.spec_from_file_location("bench_ab_gen5_rt", repo_root / "scripts" / "bench_ab.py")
    assert b_spec is not None and b_spec.loader is not None
    bench_ab = importlib.util.module_from_spec(b_spec)
    b_spec.loader.exec_module(bench_ab)
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "WSL2")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--predictor", default="auto")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--slots", type=int, default=0)
    ap.add_argument("--auto-slots-b", action="store_true")
    ap.add_argument("--memory-ratio", type=float, default=None)
    ap.add_argument("--num-pages", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--pin-budget-gb", type=float, default=None)
    ap.add_argument("--ple-backend", default=None)
    ap.add_argument("--ple-cache-mb", type=int, default=None)
    ap.add_argument("--embed-weights", default=None)
    ap.add_argument("--speculative-token-map", default=None)
    ap.add_argument("--pcie-gen", type=int, default=None)
    ap.add_argument("--max-fetch", type=int, default=None)
    ap.add_argument("--max-prefill-length", type=int, default=None)
    rt_args = ap.parse_args(doc["bench_argv"][2:])
    rt_cmd, rt_cenv, rt_aenv = bench_ab.build_preset(rt_args, 32607, ram_gib=(55.0, 53.0))
    assert rt_cmd[rt_cmd.index("--moe-hybrid-max-fetch") + 1] == "10"
    assert rt_cenv["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "1"
    assert rt_cenv["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "1"
    assert rt_cenv["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
    assert rt_aenv["FREETOKEN_SPEC_FETCH_SCRATCH"] == "10"
    assert rt_aenv["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "1"
    assert rt_aenv["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "1"

    spec = importlib.util.spec_from_file_location("predictor_cli_gen5_test", repo_root / "tools" / "predictor_cli.py")
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    import freetoken.moe.nemochonk_config as nc_mod
    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("WSL2", True))
    rc = cli_mod.cmd_serve_config(
        SimpleNamespace(
            model="nemochonk-nano-95b", vram=32, port=8000, collect="", record_dir="",
            state_dir=".", profile="auto", embed_weights=None, pin_budget_gb=None,
            speculative_token_map=None, pcie_gen=5,
        )
    )
    assert rc == 0
    sc_doc = json.loads(capsys.readouterr().out)
    assert sc_doc["status"] == "ok"
    assert "--moe-hybrid-max-fetch 10" in sc_doc["server_flags"]
    assert "--speculative-token-map auto" in sc_doc["server_flags"]
    assert sc_doc["env"]["FREETOKEN_SPEC_FETCH_SCRATCH"] == "10"
    assert sc_doc["env"]["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "1"
    assert sc_doc["env"]["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "1"
    assert sc_doc["env"]["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "1"
    assert sc_doc["env"]["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
    # Regression guard: tier_note and policies must not contradict Gen5 32 GB defaults
    assert "pending direct 5090/WSL2 validation" not in sc_doc["tier_note"]
    assert "max_fetch=10" in sc_doc["tier_note"]
    assert "fetch_scratch=10" in sc_doc["policies"]["admission_gate"]
