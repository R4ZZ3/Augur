"""Unit and regression tests for torch-free hardware probing (ft probe) and CPU auto-pool layout."""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from freetoken.moe import cpu_topology
from freetoken.probe import HardwareInfo, recommend_profile

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_bench_ab():
    spec = importlib.util.spec_from_file_location("bench_ab_under_test", _REPO_ROOT / "scripts" / "bench_ab.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_bench_argv(bench_argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--predictor", default="auto")
    ap.add_argument("--slots", type=int, default=0)
    ap.add_argument("--auto-slots-b", action="store_true")
    ap.add_argument("--memory-ratio", type=float, default=None)
    ap.add_argument("--num-pages", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--pin-budget-gb", type=float, default=None)
    ap.add_argument("--ple-backend", choices=("pinned", "disk"), default=None)
    ap.add_argument("--ple-cache-mb", type=int, default=None)
    assert bench_argv[:2] == ["python", "scripts/bench_ab.py"]
    return ap.parse_args(bench_argv[2:])


def _hw(
    *,
    platform_name: str = "Windows Native",
    is_wddm: bool = True,
    gpu_name: str = "RTX 4080",
    vram_gib: float = 16.0,
    vram_free_gib: float | None = None,
    compute_major: int = 8,
    compute_minor: int = 9,
    nvcc_version: str | None = "13.0",
    nvcc_ok: bool = True,
    phys_cores: int = 6,
    logical_cpus: int = 12,
    ram_total_gib: float = 64.0,
    ram_avail_gib: float = 52.0,
    disk_free_gib: float = 120.0,
) -> HardwareInfo:
    mib = int(vram_gib * 1024)
    free_mib = int(vram_free_gib * 1024) if vram_free_gib is not None else max(0, mib - 900)
    return HardwareInfo(
        platform_name=platform_name,
        is_wddm=is_wddm,
        gpu_name=gpu_name,
        vram_total_mib=mib,
        vram_free_mib=free_mib,
        compute_cap=f"sm_{compute_major}{compute_minor}",
        compute_major=compute_major,
        compute_minor=compute_minor,
        nvcc_version=nvcc_version,
        nvcc_ok=nvcc_ok,
        phys_cores=phys_cores,
        logical_cpus=logical_cpus,
        ram_total_gib=ram_total_gib,
        ram_avail_gib=ram_avail_gib,
        disk_free_gib=disk_free_gib,
    )


def test_probe_8gb_laptop_picks_inkling2():
    doc = recommend_profile(_hw(gpu_name="RTX 4060", vram_gib=8.0, ram_total_gib=32.0, ram_avail_gib=24.0, phys_cores=8, logical_cpus=16))
    assert doc["status"] == "ok"
    assert doc["recommended_preset"] == "inkling2"
    assert doc["settings"]["memory_ratio"] == 0.84
    assert doc["settings"]["max_seq_len"] == 16384
    assert 14 <= doc["settings"]["pin_budget_gb"] <= 16
    assert doc["bench_command"] is not None


def test_probe_12gb_32gb_ram_picks_qwen4_mtp_disk_with_hot_ple():
    doc = recommend_profile(_hw(gpu_name="RTX 4070", vram_gib=12.0, ram_total_gib=32.0, ram_avail_gib=28.0, phys_cores=6, logical_cpus=12))
    assert doc["status"] == "ok"
    assert doc["recommended_preset"] == "qwen4-mtp"
    assert doc["settings"]["memory_ratio"] == 0.84
    assert doc["settings"]["ple_backend_flag"] == "auto"
    assert doc["settings"]["ple_backend_expected"] == "disk"
    assert doc["settings"]["ple_cache_mb"] == 2048
    assert doc["settings"]["pin_budget_gb"] == 20
    assert doc["settings"]["recommended_env"] == {"FREETOKEN_PIN_BUDGET_GB": "20", "FREETOKEN_PLE_CACHE_MB": "2048"}


def test_probe_64gb_wsl2_qwen4_mtp_respects_wsl_pin_cap_and_emits_explicit_disk():
    doc = recommend_profile(
        _hw(platform_name="WSL2", is_wddm=True, gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0),
        preset="qwen4-mtp",
    )
    assert doc["status"] == "ok"
    assert doc["settings"]["ple_backend_expected"] == "disk"
    assert doc["settings"]["ple_cache_mb"] == 2048
    assert doc["settings"]["pin_budget_gb"] == 24
    assert "--ple-backend disk" in (doc["bench_command"] or "")
    assert "--pin-budget-gb 24" in (doc["bench_command"] or "")


def test_probe_16gb_64gb_win_qwen4_fp8_disk_zero_ple_cache():
    doc = recommend_profile(_hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0), preset="qwen4-fp8")
    assert doc["status"] == "ok"
    assert doc["recommended_preset"] == "qwen4-fp8"
    assert doc["settings"]["memory_ratio"] == 0.86
    assert doc["settings"]["ple_backend_expected"] == "disk"
    assert doc["settings"]["ple_cache_mb"] == 0
    assert doc["settings"]["pin_budget_gb"] == 35
    assert doc["settings"]["recommended_env"] == {"FREETOKEN_PIN_BUDGET_GB": "35"}
    assert doc["settings"]["speculative_num_steps"] == 3


def test_probe_32gb_5090_linux_auto_selects_qwen4_fp8_and_warns_nvfp4_fits():
    doc = recommend_profile(
        _hw(
            platform_name="Linux",
            is_wddm=False,
            gpu_name="RTX 5090",
            vram_gib=32.0,
            compute_major=12,
            compute_minor=0,
            phys_cores=16,
            logical_cpus=32,
            ram_total_gib=96.0,
            ram_avail_gib=82.0,
        )
    )
    assert doc["status"] == "ok"
    assert doc["recommended_preset"] == "qwen4-fp8"
    assert doc["settings"]["memory_ratio"] == 0.88
    assert doc["settings"]["max_seq_len"] == 65536
    assert doc["settings"]["ple_backend_expected"] == "pinned"
    assert doc["settings"]["pin_budget_gb"] is None
    assert any("100% in 32+ GB VRAM" in w for w in doc["warnings"])


def test_probe_insufficient_ram_and_bad_nvcc_suppress_launch_command():
    doc = recommend_profile(
        _hw(vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=22.0, nvcc_version="12.9", nvcc_ok=False),
        preset="qwen4-fp8",
    )
    assert doc["status"] == "insufficient"
    assert doc["settings"]["pin_budget_gb"] is None
    assert doc["settings"]["ple_backend_expected"] == "insufficient"
    assert doc["bench_command"] is None
    assert doc["bench_argv"] is None
    assert any("nvcc >= 13.0" in w for w in doc["warnings"])
    assert any("below estimated" in w for w in doc["warnings"])


def test_probe_low_free_vram_and_unknown_hardware_suppress_command():
    busy_gpu = recommend_profile(_hw(vram_gib=16.0, vram_free_gib=4.0), preset="qwen4-mtp")
    assert busy_gpu["status"] == "insufficient"
    assert busy_gpu["bench_command"] is None
    assert busy_gpu["bench_argv"] is None
    assert any("Live free VRAM" in w for w in busy_gpu["warnings"])

    # Exact qwen4-fp8 boundary checks: 0 GiB, 12 GiB (<13), 13 GiB (passes), unknown compute cap (0, 0)
    zero_free = recommend_profile(_hw(vram_gib=16.0, vram_free_gib=0.0), preset="qwen4-fp8")
    assert zero_free["status"] == "insufficient"
    assert zero_free["bench_command"] is None
    assert zero_free["bench_argv"] is None

    below_min = recommend_profile(_hw(vram_gib=16.0, vram_free_gib=12.0), preset="qwen4-fp8")
    assert below_min["status"] == "insufficient"
    assert below_min["bench_command"] is None
    assert below_min["bench_argv"] is None

    at_min = recommend_profile(_hw(vram_gib=16.0, vram_free_gib=13.0), preset="qwen4-fp8")
    assert at_min["status"] == "ok"
    assert at_min["bench_command"] is not None
    assert at_min["bench_argv"] is not None

    unknown_cc = recommend_profile(_hw(vram_gib=16.0, compute_major=0, compute_minor=0), preset="qwen4-fp8")
    assert unknown_cc["status"] == "unknown"
    assert unknown_cc["bench_command"] is None
    assert unknown_cc["bench_argv"] is None

    unknown = recommend_profile(_hw(vram_gib=0.0, vram_free_gib=0.0, ram_total_gib=0.0, ram_avail_gib=0.0))
    assert unknown["status"] == "unknown"
    assert unknown["bench_command"] is None
    assert unknown["bench_argv"] is None


def test_probe_qwen36_requires_draft_before_emitting_command():
    hw = _hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0)
    no_draft = recommend_profile(hw, preset="qwen36")
    assert no_draft["status"] == "ok"
    assert no_draft["bench_command"] is None
    assert any("--draft" in w for w in no_draft["warnings"])

    with_draft = recommend_profile(hw, preset="qwen36", draft="RadixArk/Qwen3.6-Draft")
    assert with_draft["status"] == "ok"
    assert with_draft["bench_command"] is not None
    assert "--draft RadixArk/Qwen3.6-Draft" in with_draft["bench_command"]


@pytest.mark.parametrize(
    "hw,preset,draft",
    [
        (_hw(gpu_name="RTX 4060", vram_gib=8.0, ram_total_gib=32.0, ram_avail_gib=24.0), "inkling2", None),
        (_hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0), "qwen4-mtp", None),
        (_hw(platform_name="WSL2", is_wddm=True, gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0), "qwen4-mtp", None),
        (_hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0), "qwen4-fp8", None),
        (_hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0), "qwen4-swift-fp8", None),
        (_hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0), "thinkingcap-nvfp4", None),
        (_hw(platform_name="Linux", is_wddm=False, gpu_name="RTX 5090", vram_gib=32.0, compute_major=12, compute_minor=0, ram_total_gib=96.0, ram_avail_gib=82.0), "qwen4-fp8", None),
        (_hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0), "qwen36", "RadixArk/Qwen3.6-Draft"),
    ],
)
def test_emitted_bench_commands_pass_bench_ab_build_preset_consistently(hw, preset, draft):
    bench_ab = _load_bench_ab()
    doc = recommend_profile(hw, preset=preset, draft=draft)
    assert doc["status"] == "ok"
    assert doc["bench_argv"] is not None
    args = _parse_bench_argv(doc["bench_argv"])
    base_cmd, common_env, _augur_env = bench_ab.build_preset(args, hw.vram_total_mib)

    s = doc["settings"]
    assert base_cmd[base_cmd.index("--memory-ratio") + 1] == f"{s['memory_ratio']:.2f}"
    assert base_cmd[base_cmd.index("--num-pages") + 1] == str(s["num_pages"])
    assert base_cmd[base_cmd.index("--max-seq-len-override") + 1] == str(s["max_seq_len"])
    if s["ple_backend_flag"]:
        assert base_cmd[base_cmd.index("--ple-backend") + 1] == s["ple_backend_expected"]
        if s["ple_cache_mb"] > 0:
            assert common_env.get("FREETOKEN_PLE_CACHE_MB") == str(s["ple_cache_mb"])
    if s["pin_budget_gb"] is not None:
        assert float(common_env["FREETOKEN_PIN_BUDGET_GB"]) == float(s["pin_budget_gb"])
    if draft:
        assert base_cmd[base_cmd.index("--speculative-draft-model-path") + 1] == draft


def test_probe_is_strictly_torch_free_in_fresh_subprocess():
    code = (
        "import sys, json\n"
        "class _BlockTorch:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise AssertionError(f'Forbidden torch import during probe: {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTorch())\n"
        "from freetoken import probe\n"
        "hw = probe.probe_hardware()\n"
        "doc = probe.recommend_profile(hw)\n"
        "assert 'torch' not in sys.modules\n"
        "print(json.dumps({'status': doc['status'], 'preset': doc['recommended_preset']}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["status"] in ("ok", "insufficient", "unknown")


@pytest.mark.parametrize(
    "phys_cores,reserve_host,flag_sync,exp_workers,exp_coord",
    [
        ([0, 2, 4, 6], 0, True, 3, 6),
        ([0, 2, 4, 6], 1, True, 2, 4),
        ([0, 2, 4, 6, 8, 10], 0, True, 5, 10),
        ([0, 2, 4, 6, 8, 10], 1, True, 4, 8),
        ([0, 2, 4, 6, 8, 10, 12, 14], 1, True, 6, 12),
        ([0, 2, 4, 6, 8, 10], 1, False, 5, -1),
        ([0, 2], 1, True, 2, -1),
    ],
)
def test_resolve_auto_pool_layout_generic_topologies(monkeypatch, phys_cores, reserve_host, flag_sync, exp_workers, exp_coord):
    monkeypatch.setattr(cpu_topology, "physical_core_cpus", lambda: list(phys_cores))
    w, cids, coord = cpu_topology.resolve_auto_pool_layout(0, flag_sync=flag_sync, reserve_host_cores=reserve_host)
    assert w == exp_workers
    assert len(cids) == exp_workers
    assert coord == exp_coord
    if coord >= 0:
        assert coord not in cids


def test_resolve_auto_pool_layout_explicit_pin_coord(monkeypatch):
    monkeypatch.setattr(cpu_topology, "physical_core_cpus", lambda: [0, 2, 4, 6, 8, 10])
    w_free, cids_free, coord_free = cpu_topology.resolve_auto_pool_layout(4, flag_sync=True, pin_coord_explicit=False)
    assert (w_free, cids_free, coord_free) == (4, [0, 2, 4, 6], -1)
    w_pin, cids_pin, coord_pin = cpu_topology.resolve_auto_pool_layout(4, flag_sync=True, pin_coord_explicit=True)
    assert (w_pin, cids_pin, coord_pin) == (4, [0, 2, 4, 6], 8)


def test_cli_probe_json_runs(capsys, monkeypatch):
    from freetoken import cli
    from freetoken import probe as probe_mod

    monkeypatch.setattr(probe_mod, "probe_hardware", lambda path_for_disk=None: _hw())
    rc = cli.main(["probe", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["recommended_preset"] == "qwen4-mtp"
    assert payload["bench_command"] is not None


def test_model_registry_and_bench_ab_swift_and_thinkingcap():
    from freetoken.moe.model_registry import resolve_model_spec

    swift = resolve_model_spec("ukisai/Swift-Qwen4-35B-A3B-FP8")
    assert swift.key == "qwen4-swift-fp8"
    assert swift.default_predictor_file == "predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt"
    assert resolve_model_spec(r"E:\swift_qwen4_fp8_model_dir").key == "qwen4-swift-fp8"

    tcap = resolve_model_spec("bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4")
    assert tcap.key == "thinkingcap-nvfp4"
    assert tcap.default_predictor_file == "predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt"
    assert resolve_model_spec(r"E:\thinkingcap_qwen4_nvfp4_model_dir").key == "thinkingcap-nvfp4"

    # Drafter- and quant-aware resolution for stock Qwen4 (MTP is default winner; DFlash2 selected when spec_algo='dflash').
    nvfp4_mtp = resolve_model_spec("RadixArk/Qwen4-35B-A3B-NVFP4")
    assert nvfp4_mtp.key == "qwen4-mtp"
    assert nvfp4_mtp.default_predictor_file == "predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt"
    assert resolve_model_spec("RadixArk/Qwen4-35B-A3B-NVFP4", spec_algo="mtp", expert_quant="nvfp4").key == "qwen4-mtp"
    assert resolve_model_spec("RadixArk/Qwen4-35B-A3B-NVFP4", spec_algo="dflash", expert_quant="nvfp4").key == "qwen4"
    assert resolve_model_spec("qwen4").key == "qwen4"
    assert resolve_model_spec("qwen4", spec_algo="mtp", expert_quant="nvfp4").key == "qwen4-mtp"
    assert resolve_model_spec("qwen4", spec_algo="mtp", expert_quant="fp8_block").key == "qwen4-fp8"

    fp8_mtp = resolve_model_spec("Qwen/Qwen4-35B-A3B-FP8")
    assert fp8_mtp.key == "qwen4-fp8"
    assert fp8_mtp.default_predictor_file == "predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt"
    assert resolve_model_spec("Qwen4-35B-A3B-FP8").key == "qwen4-fp8"
    assert resolve_model_spec("Qwen/Qwen4-35B-A3B-FP8", spec_algo="mtp", expert_quant="fp8_block").key == "qwen4-fp8"
    assert resolve_model_spec("Qwen/Qwen4-35B-A3B-FP8", spec_algo="dflash", expert_quant="fp8_block").key == "qwen4"

    # Arbitrary local folder name without 'qwen4'/'fp8' in path falls back cleanly via (model_type, expert_quant, spec_algo).
    assert resolve_model_spec(r"E:\models\m1", spec_algo="mtp", expert_quant="fp8_block", model_type="qwen4_exp").key == "qwen4-fp8"
    assert resolve_model_spec(r"E:\models\m1", spec_algo="mtp", expert_quant="nvfp4", model_type="qwen4_exp").key == "qwen4-mtp"
    assert resolve_model_spec(r"E:\models\m1", spec_algo="dflash", expert_quant="nvfp4", model_type="qwen4_exp").key == "qwen4"

    # Negative parent-dir checks, runtime model_type priority, relative dir + dflash override, and HF cache snapshot paths.
    assert resolve_model_spec(r"E:\swift\Qwen4-35B-A3B-NVFP4").key == "qwen4-mtp"
    assert resolve_model_spec(r"E:\qwen4\Inkling-2-Mini", spec_algo="dspark", model_type="inkling2_loop").key == "inkling2"
    assert resolve_model_spec(r"E:\qwen4\Inkling-2-Mini").key == "inkling2"
    assert resolve_model_spec(r"E:\qwen4\Qwen3.6-35B-A3B-FP8", spec_algo="dflash", model_type="qwen3_5_moe").key == "qwen36"
    assert resolve_model_spec(r"E:\qwen4\Qwen3.6-35B-A3B-FP8").key == "qwen36"
    # Bare vs ./ relative path symmetry under runtime metadata + conflicting basename with runtime model_type.
    assert resolve_model_spec("qwen4-mtp", spec_algo="mtp", expert_quant="fp8_block", model_type="qwen4_exp").key == "qwen4-fp8"
    assert resolve_model_spec("./qwen4-mtp", spec_algo="mtp", expert_quant="fp8_block", model_type="qwen4_exp").key == "qwen4-fp8"
    assert resolve_model_spec("qwen4-fp8", spec_algo="mtp", expert_quant="nvfp4", model_type="qwen4_exp").key == "qwen4-mtp"
    assert resolve_model_spec("./qwen4-fp8", spec_algo="mtp", expert_quant="nvfp4", model_type="qwen4_exp").key == "qwen4-mtp"
    assert resolve_model_spec("qwen4-fp8", spec_algo="dflash").key == "qwen4"
    assert resolve_model_spec(r"E:\models\inkling2", spec_algo="mtp", expert_quant="fp8_block", model_type="qwen4_exp").key == "qwen4-fp8"
    assert resolve_model_spec("/cache/models--ukisai--Swift-Qwen4-35B-A3B-FP8/snapshots/abc123").key == "qwen4-swift-fp8"
    assert resolve_model_spec("/cache/models--bottlecapai--ThinkingCap-Qwen4-35B-A3B-NVFP4/snapshots/abc123").key == "thinkingcap-nvfp4"

    bench_ab = _load_bench_ab()
    args_swift = _parse_bench_argv([
        "python", "scripts/bench_ab.py", "--preset", "qwen4-swift-fp8", "--model", "ukisai/Swift-Qwen4-35B-A3B-FP8",
    ])
    _, _, env_swift = bench_ab.build_preset(args_swift, 16376)
    assert env_swift["FREETOKEN_SPEC_PREDICTOR"].endswith("/predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt")

    args_q4mtp = _parse_bench_argv([
        "python", "scripts/bench_ab.py", "--preset", "qwen4-mtp", "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
    ])
    _, common_q4mtp, env_q4mtp = bench_ab.build_preset(args_q4mtp, 16376)
    assert common_q4mtp.get("FREETOKEN_MTP_FP8") == "1"
    assert env_q4mtp["FREETOKEN_SPEC_PREDICTOR"].endswith(
        "/predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt"
    )

    args_q4mtp_ov = _parse_bench_argv([
        "python", "scripts/bench_ab.py", "--preset", "qwen4-mtp", "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
        "--predictor", "hf://RASMUS/qwen4-35b-a3b-nvfp4-spec-predictor/predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt",
    ])
    _, _, env_q4mtp_ov = bench_ab.build_preset(args_q4mtp_ov, 16376)
    assert env_q4mtp_ov["FREETOKEN_SPEC_PREDICTOR"].endswith("/predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt")

    args_tcap = _parse_bench_argv([
        "python", "scripts/bench_ab.py", "--preset", "thinkingcap-nvfp4", "--model", "bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4",
    ])
    _, common_tcap, env_tcap = bench_ab.build_preset(args_tcap, 16376)
    assert "FREETOKEN_MTP_FP8" not in common_tcap
    assert env_tcap["FREETOKEN_SPEC_PREDICTOR"].endswith("/predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt")

    args_tcap_ov = _parse_bench_argv([
        "python", "scripts/bench_ab.py", "--preset", "thinkingcap-nvfp4", "--model", "bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4",
        "--predictor", "/tmp/custom_tcap.pt",
    ])
    _, _, env_tcap_ov = bench_ab.build_preset(args_tcap_ov, 16376)
    assert env_tcap_ov["FREETOKEN_SPEC_PREDICTOR"] == "/tmp/custom_tcap.pt"


@pytest.mark.parametrize(
    "model_hint,spec_algo,expert_quant,model_type,expected_file",
    [
        ("RadixArk/Qwen4-35B-A3B-NVFP4", "mtp", "nvfp4", "qwen4_exp", "predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt"),
        ("RadixArk/Qwen4-35B-A3B-NVFP4", "dflash", "nvfp4", "qwen4_exp", "predictor_dflash2_k7_qwen4_v3_h8_w512_base.pt"),
        ("Qwen/Qwen4-35B-A3B-FP8", "mtp", "fp8_block", "qwen4_exp", "predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt"),
        ("ukisai/Swift-Qwen4-35B-A3B-FP8", "mtp", "fp8_block", "qwen4_exp", "predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt"),
        ("bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4", "mtp", "nvfp4", "qwen4_exp", "predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt"),
        (r"E:\opaque_local_folder", "mtp", "fp8_block", "qwen4_exp", "predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt"),
        (r"E:\opaque_local_folder", "mtp", "nvfp4", "qwen4_exp", "predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt"),
        ("thinkingmachines/Inkling-2-Mini", "dspark", "nvfp4", "inkling2", "predictor_dspark_k7_token_v17_inkling_base.pt"),
    ],
)
def test_resolve_checkpoint_path_auto_is_drafter_and_quant_aware(
    monkeypatch, model_hint, spec_algo, expert_quant, model_type, expected_file
):
    import huggingface_hub
    from freetoken.moe.model_registry import resolve_checkpoint_path

    seen = {}

    def _fake_dl(*, repo_id: str, filename: str):
        seen["repo_id"] = repo_id
        seen["filename"] = filename
        return f"/cache/{repo_id}/{filename}"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)
    out = resolve_checkpoint_path(
        "auto",
        model_hint=model_hint,
        kind="predictor",
        spec_algo=spec_algo,
        expert_quant=expert_quant,
        model_type=model_type,
    )
    assert seen["filename"] == expected_file
    assert out.endswith(f"/{expected_file}")
