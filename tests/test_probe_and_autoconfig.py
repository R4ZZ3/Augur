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
    ap.add_argument("--profile", choices=("default", "gnomon"), default=None)
    ap.add_argument("--slots", type=int, default=0)
    ap.add_argument("--auto-slots-b", action="store_true")
    ap.add_argument("--memory-ratio", type=float, default=None)
    ap.add_argument("--num-pages", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--pin-budget-gb", type=float, default=None)
    ap.add_argument("--ple-backend", choices=("pinned", "disk"), default=None)
    ap.add_argument("--ple-cache-mb", type=int, default=None)
    ap.add_argument("--embed-weights", choices=("host", "gpu"), default=None)
    ap.add_argument("--speculative-token-map", default=None)
    ap.add_argument("--pcie-gen", type=int, default=None)
    ap.add_argument("--max-fetch", type=int, default=None)
    ap.add_argument("--max-prefill-length", type=int, default=None)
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


def test_profile_default_leaves_every_model_predictor_unchanged(monkeypatch):
    import huggingface_hub
    from freetoken import cli
    from freetoken.moe.model_registry import MODEL_SPECS, resolve_checkpoint_path, resolve_profile
    from freetoken.server.args import parse_args

    monkeypatch.delenv("FREETOKEN_PROFILE", raising=False)
    monkeypatch.delenv("FREETOKEN_SPEC_PREDICTOR", raising=False)

    assert resolve_profile() == "default"
    assert resolve_profile("default") == "default"

    expected_defaults = {
        "inkling2": "predictor_dspark_k7_token_v17_inkling_base.pt",
        "qwen36": "predictor_dflash2_k7_token_v13_sep.pt",
        "qwen4": "predictor_dflash2_k7_qwen4_v3_h8_w512_base.pt",
        "qwen4-mtp": "predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt",
        "qwen4-fp8": "predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt",
        "qwen4-swift-fp8": "predictor_mtp1207_k3_swift_v8c_ft_v3_w512.pt",
        "thinkingcap-nvfp4": "predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt",
        "nemochonk-nano-95b": "predictor_nemochonk_mxfp4_v3_premix_default_w256_d96.pt",
    }
    assert set(MODEL_SPECS) == set(expected_defaults)

    seen_files: dict[str, str] = {}

    def _fake_dl(*, repo_id: str, filename: str):
        seen_files[filename] = repo_id
        return f"/cache/{repo_id}/{filename}"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)

    for key, expected_file in expected_defaults.items():
        spec = MODEL_SPECS[key]
        assert spec.default_predictor_file == expected_file
        assert spec.predictor_file_for_profile(None) == expected_file
        assert spec.predictor_file_for_profile("default") == expected_file
        out_omitted = resolve_checkpoint_path("auto", model_hint=key, kind="predictor")
        out_default = resolve_checkpoint_path("auto", model_hint=key, kind="predictor", profile="default")
        assert out_omitted.endswith(f"/{expected_file}")
        assert out_default.endswith(f"/{expected_file}")

    server_args, _ = parse_args([
        "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
        "--dtype", "bfloat16",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
    ])
    assert server_args.profile == "default"
    assert server_args.spec_predictor is None

    doc = recommend_profile(_hw())
    assert doc["settings"]["profile"] == "default"
    assert doc["settings"]["predictor_file"] == expected_defaults["qwen4-mtp"]
    assert "--profile" not in (doc["bench_command"] or "")

    with pytest.raises(ValueError, match="Unknown profile"):
        resolve_profile("unknown_profile")
    # Ensure cli.main(["resolve", ...]) default leaves qwen4-mtp untouched
    rc = cli.main(["resolve", "--model", "qwen4-mtp", "--json"])
    assert rc == 0


def test_profile_gnomon_resolves_specialized_and_falls_back_with_info_log(monkeypatch, caplog, capsys):
    import logging
    import huggingface_hub
    from freetoken import cli
    from freetoken.moe.model_registry import resolve_checkpoint_path

    monkeypatch.delenv("FREETOKEN_PROFILE", raising=False)
    monkeypatch.delenv("FREETOKEN_SPEC_PREDICTOR", raising=False)

    downloads: list[tuple[str, str]] = []

    def _fake_dl(*, repo_id: str, filename: str):
        downloads.append((repo_id, filename))
        return f"/cache/{repo_id}/{filename}"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)

    # Specialized Gnomon models (both stock NVFP4 v14_C and FP8 v15_C verified)
    out_nvfp4 = resolve_checkpoint_path(
        "auto",
        model_hint="RadixArk/Qwen4-35B-A3B-NVFP4",
        spec_algo="mtp",
        expert_quant="nvfp4",
        model_type="qwen4_exp",
        profile="gnomon",
    )
    assert out_nvfp4.endswith("/predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt")

    out_fp8 = resolve_checkpoint_path(
        "auto",
        model_hint="Qwen/Qwen4-35B-A3B-FP8",
        spec_algo="mtp",
        expert_quant="fp8_block",
        model_type="qwen4_exp",
        profile="gnomon",
    )
    assert out_fp8.endswith("/predictor_mtp1207_fp8_k3_fp8_gnomon_v15_C_h8_d97_w512.pt")

    # Fallback models without a Gnomon entry must fall back cleanly with an info log
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="freetoken.moe.model_registry"):
        out_ink = resolve_checkpoint_path(
            "auto",
            model_hint="thinkingmachines/Inkling-2-Mini",
            spec_algo="dspark",
            model_type="inkling2",
            profile="gnomon",
        )
        out_tcap = resolve_checkpoint_path(
            "auto",
            model_hint="bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4",
            spec_algo="mtp",
            expert_quant="nvfp4",
            model_type="qwen4_exp",
            profile="gnomon",
        )
    assert out_ink.endswith("/predictor_dspark_k7_token_v17_inkling_base.pt")
    assert out_tcap.endswith("/predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt")
    assert any("inkling2" in rec.message and "gnomon" in rec.message for rec in caplog.records)
    assert any("thinkingcap-nvfp4" in rec.message and "gnomon" in rec.message for rec in caplog.records)

    # CLI resolve + bench_ab + probe end-to-end with --profile gnomon
    for model_key, expected_file in (
        ("qwen4-mtp", "predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt"),
        ("qwen4-fp8", "predictor_mtp1207_fp8_k3_fp8_gnomon_v15_C_h8_d97_w512.pt"),
        ("inkling2", "predictor_dspark_k7_token_v17_inkling_base.pt"),
        ("thinkingcap-nvfp4", "predictor_mtp1207_k4_qwen4_scratch_h8_w512.pt"),
    ):
        rc = cli.main(["resolve", "--model", model_key, "--profile", "gnomon", "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["profile"] == "gnomon"
        assert payload["predictor_file"] == expected_file
        assert payload["predictor"].endswith(f"/{expected_file}")
        assert payload["explicit_override"] is False

    bench_ab = _load_bench_ab()
    doc_gnomon = recommend_profile(_hw(), preset="qwen4-mtp", profile="gnomon")
    assert doc_gnomon["settings"]["profile"] == "gnomon"
    assert doc_gnomon["settings"]["predictor_file"] == "predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt"
    assert doc_gnomon["bench_argv"] is not None
    assert "--profile" in doc_gnomon["bench_argv"]
    _, _, env_q4mtp_g = bench_ab.build_preset(_parse_bench_argv(doc_gnomon["bench_argv"]), 16376)
    assert env_q4mtp_g["FREETOKEN_SPEC_PREDICTOR"].endswith(
        "/predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt"
    )
    assert env_q4mtp_g["FREETOKEN_PROFILE"] == "gnomon"

    doc_fp8_gnomon = recommend_profile(_hw(), preset="qwen4-fp8", profile="gnomon")
    assert doc_fp8_gnomon["settings"]["profile"] == "gnomon"
    assert doc_fp8_gnomon["settings"]["predictor_file"] == "predictor_mtp1207_fp8_k3_fp8_gnomon_v15_C_h8_d97_w512.pt"
    assert doc_fp8_gnomon["bench_argv"] is not None
    assert "--profile" in doc_fp8_gnomon["bench_argv"]

    args_fp8_g = _parse_bench_argv([
        "python", "scripts/bench_ab.py", "--preset", "qwen4-fp8", "--model", "Qwen/Qwen4-35B-A3B-FP8",
        "--profile", "gnomon",
    ])
    _, _, env_fp8_g = bench_ab.build_preset(args_fp8_g, 16376)
    assert env_fp8_g["FREETOKEN_SPEC_PREDICTOR"].endswith(
        "/predictor_mtp1207_fp8_k3_fp8_gnomon_v15_C_h8_d97_w512.pt"
    )
    assert env_fp8_g["FREETOKEN_PROFILE"] == "gnomon"


def test_explicit_predictor_overrides_profile_gnomon(monkeypatch, capsys):
    import huggingface_hub
    from freetoken import cli
    from freetoken.moe.model_registry import resolve_checkpoint_path
    from freetoken.server.args import parse_args

    monkeypatch.delenv("FREETOKEN_PROFILE", raising=False)
    monkeypatch.delenv("FREETOKEN_SPEC_PREDICTOR", raising=False)

    dl_calls: list[tuple[str, str]] = []

    def _fake_dl(*, repo_id: str, filename: str):
        dl_calls.append((repo_id, filename))
        return f"/cache/{repo_id}/{filename}"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)

    # Local path overrides --profile gnomon without hitting HF Hub
    assert resolve_checkpoint_path("/tmp/custom_pred.pt", model_hint="qwen4-mtp", profile="gnomon") == "/tmp/custom_pred.pt"
    assert dl_calls == []

    # Explicit hf:// URI overrides --profile gnomon
    out_uri = resolve_checkpoint_path("hf://customorg/customrepo/custom.pt", model_hint="qwen4-mtp", profile="gnomon")
    assert out_uri == "/cache/customorg/customrepo/custom.pt"
    assert dl_calls == [("customorg/customrepo", "custom.pt")]

    # CLI resolve: explicit --predictor beats --profile gnomon
    rc = cli.main(["resolve", "--model", "qwen4-mtp", "--profile", "gnomon", "--predictor", "/tmp/custom_pred.pt", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["profile"] == "gnomon"
    assert payload["predictor"] == "/tmp/custom_pred.pt"
    assert payload["explicit_override"] is True

    # Env FREETOKEN_SPEC_PREDICTOR overrides --profile gnomon when --predictor is unset
    monkeypatch.setenv("FREETOKEN_SPEC_PREDICTOR", "/tmp/env_custom.pt")
    rc = cli.main(["resolve", "--model", "qwen4-mtp", "--profile", "gnomon", "--json"])
    assert rc == 0
    payload_env = json.loads(capsys.readouterr().out)
    assert payload_env["predictor"] == "/tmp/env_custom.pt"
    assert payload_env["explicit_override"] is True

    # Explicit CLI --predictor auto overrides FREETOKEN_SPEC_PREDICTOR and uses --profile gnomon
    rc = cli.main(["resolve", "--model", "qwen4-mtp", "--profile", "gnomon", "--predictor", "auto", "--json"])
    assert rc == 0
    payload_auto = json.loads(capsys.readouterr().out)
    assert payload_auto["predictor_file"] == "predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt"
    assert payload_auto["explicit_override"] is False

    # bench_ab: explicit --predictor overrides --profile gnomon
    bench_ab = _load_bench_ab()
    args_ov = _parse_bench_argv([
        "python", "scripts/bench_ab.py", "--preset", "qwen4-mtp", "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
        "--profile", "gnomon", "--predictor", "/tmp/custom_pred.pt",
    ])
    _, _, env_ov = bench_ab.build_preset(args_ov, 16376)
    assert env_ov["FREETOKEN_SPEC_PREDICTOR"] == "/tmp/custom_pred.pt"

    # server parse_args preserves both --profile gnomon and explicit --predictor
    server_args, _ = parse_args([
        "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
        "--dtype", "bfloat16",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
        "--profile", "gnomon",
        "--predictor", "/tmp/custom_pred.pt",
    ])
    assert server_args.profile == "gnomon"
    assert server_args.spec_predictor == "/tmp/custom_pred.pt"


def test_profile_env_fallback_and_cli_precedence(monkeypatch, capsys):
    import huggingface_hub
    from freetoken import cli
    from freetoken import probe as probe_mod
    from freetoken.moe.model_registry import resolve_checkpoint_path, resolve_profile
    from freetoken.server.args import parse_args

    monkeypatch.setenv("FREETOKEN_PROFILE", "gnomon")
    monkeypatch.delenv("FREETOKEN_SPEC_PREDICTOR", raising=False)
    monkeypatch.setattr(probe_mod, "probe_hardware", lambda path_for_disk=None: _hw())
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda *, repo_id, filename: f"/cache/{repo_id}/{filename}",
    )

    # Env fallback works across resolve_profile, resolve_checkpoint_path, cli resolve, cli probe, server args, bench_ab
    assert resolve_profile() == "gnomon"
    assert resolve_checkpoint_path("auto", model_hint="qwen4-mtp").endswith(
        "/predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt"
    )

    assert cli.main(["resolve", "--model", "qwen4-mtp", "--json"]) == 0
    res_env = json.loads(capsys.readouterr().out)
    assert res_env["profile"] == "gnomon"
    assert res_env["predictor_file"] == "predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt"

    assert cli.main(["probe", "--json"]) == 0
    probe_env = json.loads(capsys.readouterr().out)
    assert probe_env["settings"]["profile"] == "gnomon"
    assert "--profile gnomon" in (probe_env["bench_command"] or "")

    srv_env, _ = parse_args([
        "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
        "--dtype", "bfloat16",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
    ])
    assert srv_env.profile == "gnomon"

    bench_ab = _load_bench_ab()
    _, _, bench_env = bench_ab.build_preset(
        _parse_bench_argv([
            "python", "scripts/bench_ab.py", "--preset", "qwen4-mtp", "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
        ]),
        16376,
    )
    assert bench_env["FREETOKEN_SPEC_PREDICTOR"].endswith(
        "/predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt"
    )

    # CLI --profile default takes precedence over FREETOKEN_PROFILE=gnomon everywhere
    assert resolve_profile("default") == "default"
    assert resolve_checkpoint_path("auto", model_hint="qwen4-mtp", profile="default").endswith(
        "/predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt"
    )

    assert cli.main(["resolve", "--model", "qwen4-mtp", "--profile", "default", "--json"]) == 0
    res_cli = json.loads(capsys.readouterr().out)
    assert res_cli["profile"] == "default"
    assert res_cli["predictor_file"] == "predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt"

    assert cli.main(["probe", "--profile", "default", "--json"]) == 0
    probe_cli = json.loads(capsys.readouterr().out)
    assert probe_cli["settings"]["profile"] == "default"
    # With FREETOKEN_PROFILE=gnomon in env, emitted bench_argv MUST preserve explicit --profile default!
    assert "--profile default" in (probe_cli["bench_command"] or "")
    _, _, probe_roundtrip_env = bench_ab.build_preset(_parse_bench_argv(probe_cli["bench_argv"]), 16376)
    assert probe_roundtrip_env["FREETOKEN_PROFILE"] == "default"
    assert probe_roundtrip_env["FREETOKEN_SPEC_PREDICTOR"].endswith(
        "/predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt"
    )

    srv_cli, _ = parse_args([
        "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
        "--dtype", "bfloat16",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
        "--profile", "default",
    ])
    assert srv_cli.profile == "default"

    _, _, bench_cli = bench_ab.build_preset(
        _parse_bench_argv([
            "python", "scripts/bench_ab.py", "--preset", "qwen4-mtp", "--model", "RadixArk/Qwen4-35B-A3B-NVFP4",
            "--profile", "default",
        ]),
        16376,
    )
    assert bench_cli["FREETOKEN_SPEC_PREDICTOR"].endswith(
        "/predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt"
    )
    assert bench_cli["FREETOKEN_PROFILE"] == "default"


def test_engine_build_decode_hooks_profile_gnomon_enables_auto_predictor(monkeypatch):
    from types import SimpleNamespace
    from freetoken.engine.engine import _build_decode_hooks
    from freetoken.moe.spec_routes import SpecRouteHooks

    monkeypatch.delenv("FREETOKEN_SPEC_RECORD_DIR", raising=False)
    monkeypatch.delenv("FREETOKEN_SPEC_PREDICTOR", raising=False)
    monkeypatch.delenv("FREETOKEN_PROFILE", raising=False)

    fake_model = SimpleNamespace(num_moe_layers=40, num_experts=256, num_experts_per_tok=8)

    # --profile gnomon alone (no --predictor, no FREETOKEN_SPEC_PREDICTOR) must enable SpecRouteHooks(predictor="auto")
    cfg_gnm = SimpleNamespace(
        expert_predictor=None,
        spec_predictor=None,
        profile="gnomon",
        moe_demand_copy_stripes=16,
        decode_rows_per_req=5,
        model_config=fake_model,
    )
    hooks_gnm = _build_decode_hooks(cfg_gnm)
    assert isinstance(hooks_gnm, SpecRouteHooks)
    assert hooks_gnm.predictor_path == "auto"
    assert hooks_gnm._profile == "gnomon"

    # Explicit --predictor "" disables prediction even when --profile gnomon is passed
    cfg_off = SimpleNamespace(
        expert_predictor=None,
        spec_predictor="",
        profile="gnomon",
        moe_demand_copy_stripes=0,
        decode_rows_per_req=5,
        model_config=fake_model,
    )
    assert _build_decode_hooks(cfg_off) is None

    # Explicit empty FREETOKEN_SPEC_PREDICTOR="" in env also disables SpecRouteHooks even when profile=gnomon
    monkeypatch.setenv("FREETOKEN_SPEC_PREDICTOR", "")
    assert not isinstance(_build_decode_hooks(cfg_gnm), SpecRouteHooks)
    monkeypatch.delenv("FREETOKEN_SPEC_PREDICTOR", raising=False)

    # Default profile with no predictor leaves SpecRouteHooks disabled (preserves existing default behavior)
    cfg_def = SimpleNamespace(
        expert_predictor=None,
        spec_predictor=None,
        profile="default",
        moe_demand_copy_stripes=0,
        decode_rows_per_req=5,
        model_config=fake_model,
    )
    assert _build_decode_hooks(cfg_def) is None


def test_bench_ab_plain_lru_baseline_isolated_under_inherited_gnomon_profile(monkeypatch):
    """Arm A (plain_lru) must not load a predictor even when FREETOKEN_PROFILE=gnomon is inherited."""
    import importlib.util
    import os
    from pathlib import Path
    from types import SimpleNamespace
    from freetoken.engine.engine import _build_decode_hooks
    from freetoken.moe.spec_routes import SpecRouteHooks

    bench_path = Path(__file__).resolve().parent.parent / "scripts" / "bench_ab.py"
    spec = importlib.util.spec_from_file_location("bench_ab_test_mod_iso", bench_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    monkeypatch.setenv("FREETOKEN_PROFILE", "gnomon")
    monkeypatch.delenv("FREETOKEN_SPEC_PREDICTOR", raising=False)
    monkeypatch.delenv("FREETOKEN_SPEC_RECORD_DIR", raising=False)

    def _make_args(profile: str | None) -> SimpleNamespace:
        return SimpleNamespace(
            preset="qwen4-mtp",
            model="RadixArk/Qwen4-35B-A3B-NVFP4",
            draft="",
            predictor="",
            accept_head="",
            profile=profile,
            slots=3800,
            auto_slots_b=False,
            memory_ratio=None,
            num_pages=None,
            max_seq_len=None,
            pin_budget_gb=44.0,
            ple_backend="pinned",
            ple_cache_mb=0,
        )

    def _build_hooks_in_child_env(child_env: dict[str, str]):
        with monkeypatch.context() as mp:
            for k in ("FREETOKEN_PROFILE", "FREETOKEN_SPEC_PREDICTOR", "FREETOKEN_SPEC_RECORD_DIR"):
                if k in child_env:
                    mp.setenv(k, child_env[k])
                else:
                    mp.delenv(k, raising=False)
            cfg = SimpleNamespace(
                expert_predictor=None,
                spec_predictor=None,
                profile=None,
                moe_demand_copy_stripes=16,
                decode_rows_per_req=5,
                model_config=SimpleNamespace(num_moe_layers=40, num_experts=256, num_experts_per_tok=8),
            )
            return _build_decode_hooks(cfg)

    # Case 1: inherited FREETOKEN_PROFILE=gnomon, --profile omitted
    _, common_env, augur_env = mod.build_preset(_make_args(None), 16376)
    arm_a_env = {**os.environ, **common_env, **mod.OFF_TRACK1_ENV}
    arm_b_env = {**os.environ, **common_env, **augur_env}
    assert arm_a_env["FREETOKEN_PROFILE"] == "default"
    assert arm_a_env["FREETOKEN_SPEC_PREDICTOR"] == ""
    assert not isinstance(_build_hooks_in_child_env(arm_a_env), SpecRouteHooks)
    hooks_b = _build_hooks_in_child_env(arm_b_env)
    assert isinstance(hooks_b, SpecRouteHooks)
    assert hooks_b.predictor_path.endswith("/predictor_mtp1207_nvfp4_k4_nvfp4_gnomon_v14_C_h8_d97_w512.pt")

    # Case 2: inherited FREETOKEN_PROFILE=gnomon, explicit --profile default -> Arm B gets v9_C
    _, common_def, augur_def = mod.build_preset(_make_args("default"), 16376)
    arm_a_def_env = {**os.environ, **common_def, **mod.OFF_TRACK1_ENV}
    arm_b_def_env = {**os.environ, **common_def, **augur_def}
    assert not isinstance(_build_hooks_in_child_env(arm_a_def_env), SpecRouteHooks)
    hooks_b_def = _build_hooks_in_child_env(arm_b_def_env)
    assert isinstance(hooks_b_def, SpecRouteHooks)
    assert hooks_b_def.predictor_path.endswith("/predictor_mtp1207_nvfp4_k4_nvfp4_v9_C_ft_pair_g085_w512.pt")

    # Case 3: qwen4-fp8 under inherited FREETOKEN_PROFILE=gnomon (Arm A isolated, Arm B gets v15_C or v3_w512 on default)
    def _make_fp8_args(profile: str | None) -> SimpleNamespace:
        return SimpleNamespace(
            preset="qwen4-fp8",
            model="Qwen/Qwen4-35B-A3B-FP8",
            draft="",
            predictor="",
            accept_head="",
            profile=profile,
            slots=2150,
            auto_slots_b=False,
            memory_ratio=None,
            num_pages=None,
            max_seq_len=None,
            pin_budget_gb=35.0,
            ple_backend="auto",
            ple_cache_mb=0,
        )

    _, fp8_common, fp8_augur = mod.build_preset(_make_fp8_args(None), 16376)
    fp8_arm_a = {**os.environ, **fp8_common, **mod.OFF_TRACK1_ENV}
    fp8_arm_b = {**os.environ, **fp8_common, **fp8_augur}
    assert fp8_arm_a["FREETOKEN_PROFILE"] == "default"
    assert fp8_arm_a["FREETOKEN_SPEC_PREDICTOR"] == ""
    assert not isinstance(_build_hooks_in_child_env(fp8_arm_a), SpecRouteHooks)
    hooks_fp8_b = _build_hooks_in_child_env(fp8_arm_b)
    assert isinstance(hooks_fp8_b, SpecRouteHooks)
    assert hooks_fp8_b.predictor_path.endswith("/predictor_mtp1207_fp8_k3_fp8_gnomon_v15_C_h8_d97_w512.pt")

    _, fp8_common_def, fp8_augur_def = mod.build_preset(_make_fp8_args("default"), 16376)
    fp8_arm_a_def = {**os.environ, **fp8_common_def, **mod.OFF_TRACK1_ENV}
    fp8_arm_b_def = {**os.environ, **fp8_common_def, **fp8_augur_def}
    assert not isinstance(_build_hooks_in_child_env(fp8_arm_a_def), SpecRouteHooks)
    hooks_fp8_b_def = _build_hooks_in_child_env(fp8_arm_b_def)
    assert isinstance(hooks_fp8_b_def, SpecRouteHooks)
    assert hooks_fp8_b_def.predictor_path.endswith("/predictor_mtp1207_k4_qwen4_v3_mtp_scratch_h8_w512.pt")


def test_nemochonk_registry_probe_and_bench_ab(monkeypatch):
    from types import SimpleNamespace
    from freetoken.moe.model_registry import resolve_model_spec, resolve_predictor_uri

    # Model registry resolution by key, HF ID, local dir basename, and runtime model_type
    spec = resolve_model_spec("nemochonk-nano-95b")
    assert spec.key == "nemochonk-nano-95b"
    assert spec.hf_id == "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    assert spec.predictor_hf_repo == "RASMUS/nemochonk-nano-95b-mxfp4-spec-predictor"
    assert spec.default_predictor_file == "predictor_nemochonk_mxfp4_v3_premix_default_w256_d96.pt"
    assert resolve_model_spec("mistralai/NemoChonk-Nano-95B-A7B-Preview").key == "nemochonk-nano-95b"
    assert resolve_model_spec(r"E:\nemochonk_nano_mxfp4").key == "nemochonk-nano-95b"
    assert resolve_model_spec("custom_local_dir", model_type="mistral_large5").key == "nemochonk-nano-95b"

    # --profile gnomon falls back cleanly to v3_premix_default_w256_d96 (no separate specialist override wired)
    uri_def = resolve_predictor_uri("auto", model_hint="nemochonk-nano-95b", profile="default")
    uri_gnm = resolve_predictor_uri("auto", model_hint="nemochonk-nano-95b", profile="gnomon")
    assert uri_def == "hf://RASMUS/nemochonk-nano-95b-mxfp4-spec-predictor/predictor_nemochonk_mxfp4_v3_premix_default_w256_d96.pt"
    assert uri_gnm == uri_def

    # Hardware probe: 16 GB / 64 GB Native Windows -> fixed 1,152 slots (with 24K draft map) + MTP_EXPERTS_CPU=1 + overlap prefill
    doc16 = recommend_profile(
        _hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=52.0),
        preset="nemochonk-nano-95b",
    )
    assert doc16["status"] == "ok"
    assert doc16["recommended_preset"] == "nemochonk-nano-95b"
    assert doc16["settings"]["max_seq_len"] == 16384
    assert doc16["settings"]["speculative_num_steps"] == 3
    assert doc16["settings"]["moe_cache_auto"] is False
    assert doc16["settings"]["moe_cache_size"] == 1152
    assert doc16["settings"]["speculative_token_map"] == "auto"
    assert doc16["settings"]["disable_moe_prefill_overlap"] is False
    assert doc16["settings"]["moe_strategy"] == "hybrid"
    assert doc16["settings"]["moe_hybrid_max_fetch"] == 2
    assert doc16["settings"]["max_prefill_length"] == 1536
    assert doc16["settings"]["mm_disable"] == "vision"
    assert doc16["settings"]["pin_budget_gb"] == 47
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPARSE_PREFILL"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_PREFETCH"] == "0"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_STAGE"] == "0"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_HYBRID_3WAY"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_ADMIT_GATE"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_ADMIT_MARGIN"] == "0.0"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_VICTIM_QUEUE"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_OVERLAP_RESIDENT"] == "0"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_MTP_ROW_SELECT"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_ROW_WEIGHT"] == "1.0"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_FETCH_SCRATCH"] == "4"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "2"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_HYBRID_FETCH"] == "recency"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_SPEC_AUTO_SPLIT"] == "0"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_MTP_OFFLOAD_SLOTS"] == "0"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_MTP_EXPERTS_CPU"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_BANK_CUDA_ALLOC"] == "1"
    assert doc16["settings"]["recommended_env"]["FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"] == "0"
    assert doc16["settings"]["opt_in_auto_split_env"] is None
    assert "--slots 1152" in (doc16["bench_command"] or "")

    from freetoken.probe import _format_human
    human16 = _format_human(doc16)
    assert "--moe-cache-size 1152" in human16
    assert "--disable-moe-prefill-overlap" not in human16
    assert "--moe-cache-auto" not in human16
    assert "Adaptive PCIe/CPU Split" not in human16

    # Hardware probe: 32 GB / 64 GB Linux -> 64k context, uncapped pin budget, auto MoE cache, resident MTP
    doc32 = recommend_profile(
        _hw(
            platform_name="Linux",
            is_wddm=False,
            gpu_name="RTX 5090",
            vram_gib=32.0,
            compute_major=12,
            compute_minor=0,
            ram_total_gib=64.0,
            ram_avail_gib=54.0,
        ),
        preset="nemochonk-nano-95b",
    )
    assert doc32["status"] == "ok"
    assert doc32["settings"]["max_seq_len"] == 65536
    assert doc32["settings"]["pin_budget_gb"] is None
    assert doc32["settings"]["moe_cache_auto"] is True
    assert doc32["settings"]["moe_cache_size"] is None
    assert doc32["settings"]["is_gen5_32g"] is True
    assert doc32["settings"]["moe_hybrid_max_fetch"] == 10
    assert doc32["settings"]["speculative_token_map"] == "auto"
    assert doc32["settings"]["recommended_env"]["FREETOKEN_MTP_EXPERTS_CPU"] == "0"
    assert doc32["settings"]["recommended_env"]["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "1"
    assert doc32["settings"]["recommended_env"]["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "1"
    assert doc32["settings"]["recommended_env"]["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
    assert doc32["settings"]["recommended_env"]["FREETOKEN_SPEC_FETCH_SCRATCH"] == "10"
    assert doc32["settings"]["recommended_env"]["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "1"
    assert doc32["settings"]["recommended_env"]["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "1"
    assert "FREETOKEN_BANK_CUDA_ALLOC" not in doc32["settings"]["recommended_env"]
    assert doc32["settings"]["opt_in_auto_split_env"] is None
    assert "--slots" not in (doc32["bench_command"] or "")
    human32 = _format_human(doc32)
    assert "--moe-cache-auto" in human32
    assert "--disable-moe-prefill-overlap" not in human32
    assert "Adaptive PCIe/CPU Split" not in human32

    # Hardware probe: 32 GB RAM rejected cleanly as insufficient
    doc_low_ram = recommend_profile(
        _hw(gpu_name="RTX 4080", vram_gib=16.0, ram_total_gib=32.0, ram_avail_gib=28.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_low_ram["status"] == "insufficient"
    assert doc_low_ram["bench_command"] is None

    # Full probe -> bench_ab roundtrip and child-env isolation under hostile inherited overrides
    import os
    from freetoken.engine.engine import _build_decode_hooks
    from freetoken.moe.spec_routes import SpecRouteHooks

    for k, v in {
        "FREETOKEN_SPEC_EMA_ONLY": "1",
        "FREETOKEN_SPEC_PREFETCH": "1",
        "FREETOKEN_SPEC_STAGE": "1",
        "FREETOKEN_SPEC_HYBRID_3WAY": "1",
        "FREETOKEN_SPEC_ADMIT_GATE": "1",
        "FREETOKEN_SPEC_VICTIM_QUEUE": "1",
        "FREETOKEN_OVERLAP_RESIDENT": "1",
        "FREETOKEN_SPEC_FETCH_SCRATCH": "4",
        "FREETOKEN_SPEC_AUTO_SPLIT": "1",
        "FREETOKEN_MTP_OFFLOAD_SLOTS": "64",
        "FREETOKEN_HYBRID_FETCH": "freq",
        "FREETOKEN_CPU_MOE_RESERVE_HOST_CORES": "1",
    }.items():
        monkeypatch.setenv(k, v)

    bench_ab = _load_bench_ab()
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    parsed16 = _parse_bench_argv(doc16["bench_argv"])
    assert parsed16.slots == 1152
    base_cmd, common_env, augur_env = bench_ab.build_preset(parsed16, 16376)
    assert "--disable-moe-prefill-overlap" not in base_cmd
    assert "--moe-demand-copy-stripes" not in base_cmd
    assert "--moe-hybrid-max-fetch" in base_cmd and base_cmd[base_cmd.index("--moe-hybrid-max-fetch") + 1] == "2"
    assert "--max-prefill-length" in base_cmd and "1536" in base_cmd
    assert "--num-pages" in base_cmd and base_cmd[base_cmd.index("--num-pages") + 1] == "16384"
    assert "--max-seq-len-override" in base_cmd and base_cmd[base_cmd.index("--max-seq-len-override") + 1] == "16384"
    assert "--speculative-token-map" in base_cmd and base_cmd[base_cmd.index("--speculative-token-map") + 1] == "auto"
    assert "--tool-call-parser" in base_cmd and "mistral_large5" in base_cmd
    assert common_env["FREETOKEN_MTP_EXPERTS_CPU"] == "1"
    assert common_env["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "1"
    assert common_env["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "1"
    assert common_env["FREETOKEN_MTP_ROW_SELECT"] == "1"

    # Verify explicit --num-pages / --max-seq-len / --slots overrides and tier slot defaults
    custom_args = SimpleNamespace(
        preset="nemochonk-nano-95b",
        model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        draft=None,
        predictor="auto",
        profile=None,
        slots=768,
        auto_slots_b=False,
        memory_ratio=None,
        num_pages=20480,
        max_seq_len=24576,
        pin_budget_gb=None,
        ple_backend=None,
        ple_cache_mb=None,
    )
    custom_cmd, _, _ = bench_ab.build_preset(custom_args, 16376)
    assert custom_cmd[custom_cmd.index("--num-pages") + 1] == "20480"
    assert custom_cmd[custom_cmd.index("--max-seq-len-override") + 1] == "24576"
    assert bench_ab._resolve_effective_slots("nemochonk-nano-95b", 0, 16376) == 1152
    assert bench_ab._resolve_effective_slots("nemochonk-nano-95b", 0, 16376, has_token_map=False) == 1216
    assert bench_ab._resolve_effective_slots("nemochonk-nano-95b", 768, 16376) == 768
    assert bench_ab._resolve_effective_slots("nemochonk-nano-95b", 0, 32768) == 0
    cmd32, common32, _ = bench_ab.build_preset(custom_args, 32768)
    assert common32["FREETOKEN_MTP_EXPERTS_CPU"] == "0"
    assert cmd32[cmd32.index("--moe-hybrid-max-fetch") + 1] == "3"

    # Verify actual child environments neutralize every hostile inherited env var on Arm A,
    # while Arm B honors validated FREETOKEN_SPEC_AUTO_SPLIT=1 (still zeroed on Arm A via OFF_TRACK1_ENV).
    arm_a_env = {**os.environ, **common_env, **bench_ab.OFF_TRACK1_ENV}
    arm_b_env = {**os.environ, **common_env, **augur_env}
    for env_dict in (arm_a_env, arm_b_env):
        assert env_dict["FREETOKEN_SPEC_EMA_ONLY"] == "0"
        assert env_dict["FREETOKEN_SPEC_PREFETCH"] == "0"
        assert env_dict["FREETOKEN_SPEC_STAGE"] == "0"
        assert env_dict["FREETOKEN_HYBRID_FETCH"] == "recency"
        assert env_dict["FREETOKEN_MTP_OFFLOAD_SLOTS"] == "0"
        # Validated FREETOKEN_CPU_MOE_RESERVE_HOST_CORES override passes through equally to both arms
        assert env_dict["FREETOKEN_CPU_MOE_RESERVE_HOST_CORES"] == "1"
    assert arm_a_env["FREETOKEN_SPEC_AUTO_SPLIT"] == "0"
    assert arm_b_env["FREETOKEN_SPEC_AUTO_SPLIT"] == "1"
    # Arm A (Plain LRU) disables all Track 1 flags even under hostile inherited env
    assert arm_a_env["FREETOKEN_SPEC_HYBRID_3WAY"] == "0"
    assert arm_a_env["FREETOKEN_SPEC_ADMIT_GATE"] == "0"
    assert arm_a_env["FREETOKEN_SPEC_VICTIM_QUEUE"] == "0"
    assert arm_a_env["FREETOKEN_OVERLAP_RESIDENT"] == "0"
    assert arm_a_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "0"
    # Arm B (Augur) enables Track 1 3-way hybrid + v3_premix_default_w256_d96 predictor
    assert arm_b_env["FREETOKEN_SPEC_HYBRID_3WAY"] == "1"
    assert arm_b_env["FREETOKEN_SPEC_ADMIT_GATE"] == "1"
    assert arm_b_env["FREETOKEN_SPEC_ADMIT_MARGIN"] == "0.0"
    assert arm_b_env["FREETOKEN_SPEC_VICTIM_QUEUE"] == "1"
    assert arm_b_env["FREETOKEN_OVERLAP_RESIDENT"] == "1"
    assert arm_b_env["FREETOKEN_SPEC_ROW_WEIGHT"] == "1.0"
    assert arm_b_env["FREETOKEN_SPEC_FETCH_SCRATCH"] == "4"
    assert arm_b_env["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "2"
    assert arm_b_env["FREETOKEN_SPEC_PREDICTOR"] == uri_def

    def _build_nc_hooks(child_env: dict[str, str]):
        with monkeypatch.context() as mp:
            for k in (
                "FREETOKEN_PROFILE",
                "FREETOKEN_SPEC_PREDICTOR",
                "FREETOKEN_SPEC_RECORD_DIR",
                "FREETOKEN_SPEC_EMA_ONLY",
            ):
                if k in child_env:
                    mp.setenv(k, child_env[k])
                else:
                    mp.delenv(k, raising=False)
            cfg = SimpleNamespace(
                expert_predictor=None,
                spec_predictor=None,
                profile=None,
                moe_demand_copy_stripes=16,
                decode_rows_per_req=4,
                model_config=SimpleNamespace(num_moe_layers=28, num_experts=512, num_experts_per_tok=10),
            )
            return _build_decode_hooks(cfg)

    assert not isinstance(_build_nc_hooks(arm_a_env), SpecRouteHooks)
    hooks_b = _build_nc_hooks(arm_b_env)
    assert isinstance(hooks_b, SpecRouteHooks)
    assert hooks_b.predictor_path == uri_def


def test_sep_v10_fut_only_checkpoint_forces_prefetch_and_stage_off(tmp_path, monkeypatch):
    import torch
    import freetoken.moe.spec_routes as sr_mod
    from freetoken.moe.spec_routes import PER_STEP_INPUTS, SpecRouteHooks

    monkeypatch.setattr(sr_mod, "StripedDemand", lambda *a, **kw: None)

    # Build a minimal fut.*-only sep_v10 checkpoint (no now.* weights)
    L, E, D, W = 2, 8, 16, 8
    ckpt = {
        "config": {
            "arch": "sep_v10",
            "layers": L,
            "experts": E,
            "top_k": 2,
            "rows": 4,
            "hidden_size": D,
            "inputs": list(PER_STEP_INPUTS),
            "ema_decay": 0.96,
            "threshold": 0.5,
            "max_per_layer": 2,
        },
        "state": {
            "fut.norm.weight": torch.ones(D),
            "fut.norm.bias": torch.zeros(D),
            "fut.inp.weight": torch.zeros(W, D + 4),
            "fut.inp.bias": torch.zeros(W),
            "fut.mid.weight": torch.zeros(W, W),
            "fut.mid.bias": torch.zeros(W),
            "fut.pool.weight": torch.zeros(1, W + 4),
            "fut.pool.bias": torch.zeros(1),
            "fut.scale": torch.zeros(4, L, 1),
            "fut.gate.weight": torch.zeros(4 * L, W),
            "fut.gate.bias": torch.zeros(4 * L),
            "fut.head.weight": torch.zeros(L * E, W),
            "fut.head.bias": torch.zeros(L * E),
        },
    }
    ckpt_path = tmp_path / "fut_only_sep_v10.pt"
    torch.save(ckpt, ckpt_path)

    # Bare launch: FREETOKEN_SPEC_PREFETCH unset (defaults to "1") and STAGE="1" must NOT crash!
    monkeypatch.delenv("FREETOKEN_SPEC_PREFETCH", raising=False)
    monkeypatch.setenv("FREETOKEN_SPEC_STAGE", "1")
    monkeypatch.setenv("FREETOKEN_SPEC_EVICT", "1")
    monkeypatch.setenv("FREETOKEN_SPEC_PREDICT_GRAPH", "0")
    monkeypatch.setenv("FREETOKEN_SPEC_AFTER_GRAPH", "0")

    hooks = SpecRouteHooks(
        num_layers=L,
        num_experts=E,
        top_k=2,
        rows=4,
        stripes=0,
        record_dir=None,
        predictor_path=str(ckpt_path),
    )
    hooks._load_predictor(torch.device("cpu"))
    assert hooks.prefetch is False
    assert hooks.stage is False
    assert hooks.learned is not None
    # Verify _predict executes cleanly with now=None (no TypeError at prefetch/stage lines)
    hooks.ema = torch.zeros(L, E)
    hooks.last = torch.zeros(L, E)
    hooks.anchor = torch.zeros(L, E)
    hooks._predict(
        torch.zeros(4, D),
        torch.full((3, 2), 0.5),
        torch.zeros(4, dtype=torch.long),
    )
    assert int(hooks.learned.valid.item()) == 1


def test_spec_route_hooks_begin_copy_returns_none_for_multi_pool_with_prefetch_events():
    """Verify SpecRouteHooks.begin_copy returns None cleanly (not a broken closure) when
    prefetch events are active and the cache has multiple pools."""
    from types import SimpleNamespace
    from freetoken.moe.spec_routes import SpecRouteHooks

    hooks = object.__new__(SpecRouteHooks)
    hooks.stage = False
    hooks.events = [object(), object()]
    hooks.defer = False
    hooks.lead = 1

    multi_pool_cache = SimpleNamespace(pool_sizes=[256, 256])
    assert hooks.begin_copy(multi_pool_cache, 0) is None


def test_born_pinned_default_opt_in_and_skip_pin_veto(monkeypatch):
    from freetoken.moe import host_banks

    monkeypatch.delenv("FREETOKEN_BANK_CUDA_ALLOC", raising=False)
    monkeypatch.delenv("FREETOKEN_SKIP_BANK_PIN", raising=False)
    assert host_banks.born_pinned_default() is False

    monkeypatch.setenv("FREETOKEN_BANK_CUDA_ALLOC", "1")
    assert host_banks.born_pinned_default() is True

    monkeypatch.setenv("FREETOKEN_SKIP_BANK_PIN", "1")
    assert host_banks.born_pinned_default() is False
    monkeypatch.delenv("FREETOKEN_SKIP_BANK_PIN", raising=False)

    monkeypatch.setenv("FREETOKEN_BANK_CUDA_ALLOC", "0")
    assert host_banks.born_pinned_default() is False


def test_mtp_cpu_layer_offset_prefill_and_donor_validation(monkeypatch):
    import torch
    from types import SimpleNamespace
    from freetoken.layers.moe import OffloadMoELayer

    calls = []

    class _FakeExec:
        max_tokens = 4

        def decode(self, layer_id, x, w, ids):
            calls.append(("cpu", layer_id, x.shape[0]))
            return x + float(layer_id)

    donor_stage = [torch.zeros((8, 4), dtype=torch.float32)]
    donor_inval = []

    class _FakeDonor:
        prefill_copy_stream = None
        bank_schema = ("gate_up_packed",)
        _prefill_buffer_layer = [0, None]
        _prefill_buffer_released = [False, True]

        def _stage_fits(self, n):
            return True

        def _invalidate_prefill_buffer(self, buf, lid):
            donor_inval.append((buf, lid))

        def stage_views(self, lid, buf):
            return tuple(donor_stage)

    src_bank = torch.arange(32, dtype=torch.float32).view(8, 4)

    class _FakeMtpCache:
        cache_size = 1
        prefill_overlap = False
        bank_schema = ("gate_up_packed",)
        cpu_executor = _FakeExec()
        cpu_exec_layer_offset = 28
        _prefill_donor_cache = _FakeDonor()
        banks = [([src_bank], torch.zeros((1, 4)))]

        def is_cpu_layer(self, lid):
            return lid == 0

        def prefill_step(self, lid):
            return lid

    layer = object.__new__(OffloadMoELayer)
    layer.layer_id = 0
    layer.num_experts = 8
    layer.top_k = 2
    layer.offload_cache = _FakeMtpCache()
    layer.quant_method = SimpleNamespace(kernel=SimpleNamespace(name="crelu2"))
    layer._expert_gemm = lambda c, x, w, ids, **kw: (calls.append(("gpu_stage", x.shape[0], kw["is_prefill"])), x + 100.0)[1]

    # Decode uses layer_id + cpu_exec_layer_offset = 28
    out_dec = layer._decode_routed(torch.zeros((2, 4)), torch.ones((2, 2)), torch.zeros((2, 2), dtype=torch.int32))
    assert calls[-1] == ("cpu", 28, 2)
    assert torch.all(out_dec == 28.0)

    # Small prefill (T <= 16) runs on CPU executor chunked to max_tokens=4 with layer_offset=28
    out_small = layer._prefill_routed(torch.zeros((6, 4)), torch.ones((6, 2)), torch.zeros((6, 2), dtype=torch.int32))
    assert calls[-2:] == [("cpu", 28, 4), ("cpu", 28, 2)]
    assert out_small.shape == (6, 4)

    # Large prefill (T > 16) with matching donor borrows donor staging buffer and runs GPU prefill GEMM
    out_big = layer._prefill_routed(torch.zeros((20, 4)), torch.ones((20, 2)), torch.zeros((20, 2), dtype=torch.int32))
    assert donor_inval == [(0, 0)]
    assert torch.equal(donor_stage[0], src_bank)
    assert calls[-1] == ("gpu_stage", 20, True)
    assert torch.all(out_big == 100.0)

    # Donor mismatch (different dtype or schema) falls back cleanly to CPU executor without touching donor
    donor_inval.clear()
    calls.clear()
    layer.offload_cache._prefill_donor_cache.bank_schema = ("different_role",)
    out_mismatch = layer._prefill_routed(torch.zeros((20, 4)), torch.ones((20, 2)), torch.zeros((20, 2), dtype=torch.int32))
    assert donor_inval == []
    assert all(c[0] == "cpu" and c[1] == 28 for c in calls)
    assert out_mismatch.shape == (20, 4)

    # Shape/dtype mismatch also falls back cleanly to CPU executor
    calls.clear()
    layer.offload_cache._prefill_donor_cache.bank_schema = ("gate_up_packed",)
    donor_stage[0] = torch.zeros((8, 4), dtype=torch.float16)
    out_dtype_mismatch = layer._prefill_routed(torch.zeros((20, 4)), torch.ones((20, 2)), torch.zeros((20, 2), dtype=torch.int32))
    assert donor_inval == []
    assert all(c[0] == "cpu" and c[1] == 28 for c in calls)
    assert out_dtype_mismatch.shape == (20, 4)


def test_standalone_mtp_cpu_executor_health_and_graph_fallback(monkeypatch):
    import pytest
    import torch
    from types import SimpleNamespace
    import freetoken.engine.engine as eng_mod

    # 1. Poisoned standalone _mtp_cpu_executor raises via _check_cpu_moe_executors_healthy
    class _HealthyExec:
        def __init__(self):
            self.checked = 0

        def raise_if_unhealthy(self):
            self.checked += 1

    class _PoisonedExec:
        def raise_if_unhealthy(self):
            raise RuntimeError("standalone mtp cpu executor coordinator dead")

    eng = object.__new__(eng_mod.Engine)
    eng.cpu_moe_executor = _HealthyExec()
    eng._mtp_cpu_executor = _PoisonedExec()
    with pytest.raises(RuntimeError, match="standalone mtp cpu executor coordinator dead"):
        eng._check_cpu_moe_executors_healthy()
    assert eng.cpu_moe_executor.checked == 1

    # 2. Standalone _init_mtp_standalone_cpu_executor invokes _disable_unsafe_cpu_moe_graphs
    disabled_calls = []

    class _FakeCpuExec:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        def graph_capture_safe(self, dtype):
            return False

    monkeypatch.setattr("freetoken.moe.cpu_executor.CpuMoeExecutor", _FakeCpuExec)
    monkeypatch.setattr(
        eng_mod,
        "_disable_unsafe_cpu_moe_graphs",
        lambda cfg, ex, dt, grp: disabled_calls.append((cfg, ex, dt, grp)),
    )

    attached = {}

    class _FakeMtpCache:
        num_layers = 1
        decode_target = "cpu"
        cpu_executor = None

        def set_cpu_executor(self, ex, *, layer_offset=0):
            self.cpu_executor = ex
            attached["offset"] = layer_offset

    mtp_cache = _FakeMtpCache()
    mtp_layer = SimpleNamespace(
        top_k=10,
        activation="clamped_relu2_no_mul",
        apply_router_weight_on_input=False,
        alpha=1.0,
        limit=None,
        quant_method=SimpleNamespace(cpu_spec=lambda: ("mxfp4_crelu2", {})),
    )
    eng2 = object.__new__(eng_mod.Engine)
    eng2.device = torch.device("cpu")
    eng2.dtype = torch.bfloat16
    eng2.tp_cpu_group = None
    eng2.spec = SimpleNamespace(
        proposer=SimpleNamespace(draft=SimpleNamespace(_mtp_offload_cache=mtp_cache, _mtp_cpu_layer=mtp_layer))
    )
    cfg = SimpleNamespace(
        max_running_req=1,
        cuda_graph_max_bs=1,
        cuda_graph_bs=None,
        decode_rows_per_req=4,
        moe_cpu_threads=0,
    )
    eng2._init_mtp_standalone_cpu_executor(cfg)
    assert attached["offset"] == 0
    assert eng2._mtp_cpu_executor is mtp_cache.cpu_executor
    assert len(disabled_calls) == 1 and disabled_calls[0][1] is eng2._mtp_cpu_executor


def test_overlap_short_prompt_uses_sparse_prefill(monkeypatch):
    import torch
    from types import SimpleNamespace
    from freetoken.layers.moe import OffloadMoELayer

    monkeypatch.setenv("FREETOKEN_SPARSE_PREFILL", "1")
    routed = []

    class _FakeOverlapCache:
        cache_size = 1216
        prefill_overlap = True
        _unpinned_layers = frozenset()

        def prefill_step(self, lid):
            return lid

        def release_prefill_layer(self, lid, step):
            pass

        def alphas_for_layer(self, lid):
            return None

    layer = object.__new__(OffloadMoELayer)
    layer.layer_id = 0
    layer.num_experts = 512
    layer.top_k = 10
    layer.offload_cache = _FakeOverlapCache()
    layer.quant_method = SimpleNamespace(kernel=SimpleNamespace(name="crelu2"))
    layer._prefill_sparse = lambda c, x, w, ids: (routed.append(("sparse", x.shape[0])), x)[1]
    layer._wait_prefill_overlap = lambda c, step: (routed.append(("overlap", step)), ())[1]
    layer._expert_gemm = lambda c, x, w, ids, **kw: x

    layer._prefill_routed(torch.zeros((64, 4)), torch.ones((64, 10)), torch.zeros((64, 10), dtype=torch.int32))
    layer._prefill_routed(torch.zeros((200, 4)), torch.ones((200, 10)), torch.zeros((200, 10), dtype=torch.int32))
    assert routed == [("sparse", 64), ("overlap", 0)]


def test_multi_pool_short_prefill_overlap_fallback_and_local_pool_sparse_cap(monkeypatch):
    """Regression: with --moe-cache-scope per-layer (pool_sizes=[44]*28, global 1,216),
    T=8 / top_k=10 / 80 distinct IDs must (a) take normal overlap staging when prefill_overlap=True,
    (b) never call ensure_experts with > 44 IDs when prefill_overlap=False, and
    (c) fall back to dense materialize_layer when pool_slots < top_k."""
    import torch
    from types import SimpleNamespace
    from freetoken.layers.moe import OffloadMoELayer

    monkeypatch.setenv("FREETOKEN_SPARSE_PREFILL", "1")
    ensure_sizes = []
    events = []

    class _MultiPoolCache:
        def __init__(self, overlap: bool, local_slots: int):
            self.cache_size = 1216
            self.pool_sizes = ([44] * 12 + [43] * 16) if local_slots == 44 else [local_slots] * 28
            self.prefill_overlap = overlap
            self._unpinned_layers = frozenset()
            self.learned_evict = None
            self._local = local_slots

        def pool_slots(self, lid):
            return self._local

        def prefill_step(self, lid):
            return lid

        def release_prefill_layer(self, lid, step):
            pass

        def alphas_for_layer(self, lid):
            return None

        def alphas_for_slots(self, lid):
            return None

        def pool_bank_views(self, lid):
            return ()

        def stage_views(self, lid, buf):
            return ()

        def ensure_experts(self, lid, ids):
            ensure_sizes.append(int(ids.numel()))
            assert int(ids.numel()) <= self._local, f"ensure_experts exceeded local pool cap: {ids.numel()} > {self._local}"

        def copy_missing(self):
            pass

        def materialize_layer(self, lid):
            events.append(("materialize", lid))

    topk_ids_80 = torch.arange(80, dtype=torch.int32).view(8, 10)
    x8 = torch.zeros((8, 4))
    w8 = torch.ones((8, 10))

    # Case 1: multi-pool + prefill_overlap=True -> skips T<=128 shortcut, uses normal overlap staging
    layer = object.__new__(OffloadMoELayer)
    layer.layer_id = 0
    layer.num_experts = 512
    layer.top_k = 10
    layer.offload_cache = _MultiPoolCache(overlap=True, local_slots=44)
    layer.quant_method = SimpleNamespace(kernel=SimpleNamespace(name="crelu2"))
    layer._wait_prefill_overlap = lambda c, step: (events.append(("overlap", step)), ())[1]
    layer._expert_gemm = lambda c, x, w, ids, **kw: x
    out1 = layer._prefill_routed(x8, w8, topk_ids_80)
    assert out1.shape == (8, 4)
    assert events == [("overlap", 0)]
    assert ensure_sizes == []

    # Case 2: multi-pool + prefill_overlap=False -> sparse chunks strictly <= 44 local slots (2 calls of 40)
    events.clear()
    layer.offload_cache = _MultiPoolCache(overlap=False, local_slots=44)
    out2 = layer._prefill_routed(x8, w8, topk_ids_80)
    assert out2.shape == (8, 4)
    assert ensure_sizes == [40, 40]
    assert events == []

    # Case 3: pool_slots < top_k (cannot fit even 1 token) -> falls back to dense materialize_layer
    ensure_sizes.clear()
    events.clear()
    layer.offload_cache = _MultiPoolCache(overlap=False, local_slots=8)
    out3 = layer._prefill_routed(x8, w8, topk_ids_80)
    assert out3.shape == (8, 4)
    assert ensure_sizes == []
    assert events == [("materialize", 0)]

    # Case 4: direct _prefill_sparse assertion on pool_cap < top_k leaves learned_evict untouched
    import pytest
    c_bad = _MultiPoolCache(overlap=False, local_slots=8)
    sentinel_learned = object()
    c_bad.learned_evict = sentinel_learned
    layer.offload_cache = c_bad
    with pytest.raises(AssertionError, match="_prefill_sparse pool capacity"):
        layer._prefill_sparse(c_bad, x8, w8, topk_ids_80)
    assert c_bad.learned_evict is sentinel_learned


def test_serve_config_deduplicates_flags_and_merges_tier_extra_env(monkeypatch, capsys):
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import freetoken.moe.nemochonk_config as nc_mod

    cli_path = Path(__file__).resolve().parents[1] / "tools" / "predictor_cli.py"
    spec = importlib.util.spec_from_file_location("predictor_cli_test", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    # Flag merge deduplication: later tier overrides earlier default cleanly without duplicates
    merged = cli_mod._merge_cli_flags(
        ["--num-pages", "16384", "--moe-hybrid-max-fetch", "3", "--pretouch-host-banks"],
        ["--moe-hybrid-max-fetch", "2", "--num-pages", "16384", "--pretouch-host-banks", "--moe-cache-size", "1216"],
    )
    assert merged.count("--moe-hybrid-max-fetch") == 1
    assert merged[merged.index("--moe-hybrid-max-fetch") + 1] == "2"
    assert merged.count("--num-pages") == 1
    assert merged.count("--pretouch-host-banks") == 1
    assert merged[merged.index("--moe-cache-size") + 1] == "1216"

    # Actual serve-config output across 16, 24, 32 GB for nemochonk-nano-95b has zero duplicate flags
    # and emits matching per-tier FREETOKEN_MTP_EXPERTS_CPU / slots / max_fetch across platforms.
    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("Windows Native", True))
    for vram in (16, 24, 32):
        args = SimpleNamespace(
            model="nemochonk-nano-95b",
            vram=vram,
            port=8000,
            collect="",
            record_dir="",
            state_dir=".",
            profile="auto",
        )
        rc = cli_mod.cmd_serve_config(args)
        assert rc == 0
        doc = json.loads(capsys.readouterr().out)
        toks = doc["server_flags"].split()
        for flag in ("--num-pages", "--max-seq-len-override", "--max-prefill-length", "--moe-hybrid-max-fetch"):
            assert toks.count(flag) == 1, (vram, flag, toks)
        if vram == 16:
            assert doc["env"]["FREETOKEN_MTP_EXPERTS_CPU"] == "1"
            assert toks[toks.index("--moe-hybrid-max-fetch") + 1] == "2"
            assert "--moe-cache-auto" not in toks
            assert toks[toks.index("--moe-cache-size") + 1] == "1152"
            assert toks[toks.index("--speculative-token-map") + 1] == "auto"
        else:
            assert doc["env"]["FREETOKEN_MTP_EXPERTS_CPU"] == "0"
            assert "--moe-cache-auto" in toks
            assert toks[toks.index("--moe-hybrid-max-fetch") + 1] == "3"
            assert "--speculative-token-map" not in toks

    # Plain Linux 16 GB keeps opt-in turbo bundle off (1216 slots, no --speculative-token-map).
    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("Linux", False))
    assert cli_mod.cmd_serve_config(
        SimpleNamespace(model="nemochonk-nano-95b", vram=16, port=8000, collect="", record_dir="", state_dir=".", profile="auto")
    ) == 0
    doc_lin16 = json.loads(capsys.readouterr().out)
    toks_lin16 = doc_lin16["server_flags"].split()
    assert toks_lin16[toks_lin16.index("--moe-cache-size") + 1] == "1216"
    assert "--speculative-token-map" not in toks_lin16

    # WSL2 16 GB fails closed (46.13 GiB host-embed pin > WDDM cap) with Plain-LRU fallback,
    # while WSL2 32 GB succeeds with --embed-weights gpu + --moe-cache-auto.
    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("WSL2", True))
    assert cli_mod.cmd_serve_config(
        SimpleNamespace(model="nemochonk-nano-95b", vram=16, port=8000, collect="", record_dir="", state_dir=".", profile="auto")
    ) == 0
    doc_wsl16 = json.loads(capsys.readouterr().out)
    assert doc_wsl16["status"] == "insufficient_pin_budget"
    assert doc_wsl16["server_flags"] is None
    assert doc_wsl16["fallback_lru_command"] is not None
    assert cli_mod.cmd_serve_config(
        SimpleNamespace(model="nemochonk-nano-95b", vram=32, port=8000, collect="", record_dir="", state_dir=".", profile="auto")
    ) == 0
    doc_wsl32 = json.loads(capsys.readouterr().out)
    assert doc_wsl32["status"] == "ok"
    toks_wsl32 = doc_wsl32["server_flags"].split()
    assert toks_wsl32[toks_wsl32.index("--embed-weights") + 1] == "gpu"
    assert "--moe-cache-auto" in toks_wsl32


def test_nemochonk_arm_cmd_overlap_and_platform_bank_cuda_alloc(monkeypatch, capsys):
    import importlib.util
    import json
    import pytest
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    bench_ab = _load_bench_ab()
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")

    # 1. Explicit Arm A / Arm B argv rules for nemochonk-nano-95b across <512, 512, 768, 1024, 1216, auto
    args16 = SimpleNamespace(
        preset="nemochonk-nano-95b",
        model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        draft=None,
        predictor="auto",
        profile=None,
        slots=0,
        auto_slots_b=False,
        memory_ratio=None,
        num_pages=None,
        max_seq_len=None,
        pin_budget_gb=None,
        ple_backend=None,
        ple_cache_mb=None,
    )
    base_cmd16, _, _ = bench_ab.build_preset(args16, 16376)

    with pytest.raises(SystemExit, match="requires --slots >= 512"):
        bench_ab._resolve_effective_slots("nemochonk-nano-95b", 256, 16376)
    with pytest.raises(SystemExit, match="requires --slots >= 512"):
        bench_ab._build_arm_cmd(base_cmd16, "nemochonk-nano-95b", 256)

    for s in (512, 768):
        eff = bench_ab._resolve_effective_slots("nemochonk-nano-95b", s, 16376)
        assert eff == s
        cmd_a = bench_ab._build_arm_cmd(base_cmd16, "nemochonk-nano-95b", eff)
        cmd_b = bench_ab._build_arm_cmd(base_cmd16, "nemochonk-nano-95b", eff)
        for cmd in (cmd_a, cmd_b):
            assert cmd[cmd.index("--moe-cache-size") + 1] == str(s)
            assert "--disable-moe-prefill-overlap" in cmd
            assert "--moe-cache-auto" not in cmd

    for s in (1024, 1216):
        eff = bench_ab._resolve_effective_slots("nemochonk-nano-95b", s, 16376)
        assert eff == s
        cmd_a = bench_ab._build_arm_cmd(base_cmd16, "nemochonk-nano-95b", eff)
        cmd_b = bench_ab._build_arm_cmd(base_cmd16, "nemochonk-nano-95b", eff)
        for cmd in (cmd_a, cmd_b):
            assert cmd[cmd.index("--moe-cache-size") + 1] == str(s)
            assert "--disable-moe-prefill-overlap" not in cmd

    # Auto mode on 32 GB (and default 16 GB -> 1216)
    eff_auto32 = bench_ab._resolve_effective_slots("nemochonk-nano-95b", 0, 32768)
    assert eff_auto32 == 0
    cmd_auto = bench_ab._build_arm_cmd(base_cmd16, "nemochonk-nano-95b", eff_auto32)
    assert "--moe-cache-auto" in cmd_auto
    assert "--disable-moe-prefill-overlap" not in cmd_auto
    # Auto Arm A resolving to 768 slots forces --disable-moe-prefill-overlap on matched Arm B
    cmd_b_matched_768 = bench_ab._build_arm_cmd(base_cmd16, "nemochonk-nano-95b", 768)
    assert "--disable-moe-prefill-overlap" in cmd_b_matched_768

    # 2. Mocked platform rows for FREETOKEN_BANK_CUDA_ALLOC in probe.py and bench_ab.py
    #    (16 GB WSL2 on 64 GB RAM cannot full-pin host embeds -> tested separately; 32 GB WSL2 uses GPU embeds + 45)
    for plat_name, is_wddm, vram_gib, gpu_mib, expect_cuda_alloc, expect_embed in (
        ("Windows Native", True, 16.0, 16376, True, "host"),
        ("WSL2", True, 32.0, 32607, False, "gpu"),
        ("Linux", False, 16.0, 16376, False, "host"),
    ):
        monkeypatch.delenv("FREETOKEN_BANK_CUDA_ALLOC", raising=False)
        monkeypatch.delenv("FREETOKEN_PIN_BUDGET_GB", raising=False)
        monkeypatch.delenv("FREETOKEN_EMBED_WEIGHTS", raising=False)
        doc = recommend_profile(
            _hw(
                platform_name=plat_name,
                is_wddm=is_wddm,
                gpu_name="RTX 5090" if vram_gib >= 30.0 else "RTX 4080",
                vram_gib=vram_gib,
                ram_total_gib=64.0,
                ram_avail_gib=54.0,
            ),
            preset="nemochonk-nano-95b",
        )
        assert doc["status"] == "ok", (plat_name, doc["warnings"])
        assert doc["settings"]["embed_weights"] == expect_embed
        if expect_cuda_alloc:
            assert doc["settings"]["recommended_env"].get("FREETOKEN_BANK_CUDA_ALLOC") == "1"
        else:
            assert "FREETOKEN_BANK_CUDA_ALLOC" not in doc["settings"]["recommended_env"]

        monkeypatch.setattr(bench_ab, "detect_platform", lambda p=plat_name: p)
        cmd_p, cenv, _ = bench_ab.build_preset(args16, gpu_mib)
        assert cmd_p[cmd_p.index("--embed-weights") + 1] == expect_embed
        if expect_cuda_alloc:
            assert cenv.get("FREETOKEN_BANK_CUDA_ALLOC") == "1"
        else:
            assert "FREETOKEN_BANK_CUDA_ALLOC" not in cenv

    # Explicit FREETOKEN_BANK_CUDA_ALLOC=0 opt-out preserved on Windows Native
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    monkeypatch.setenv("FREETOKEN_BANK_CUDA_ALLOC", "0")
    _, cenv_optout, _ = bench_ab.build_preset(args16, 16376)
    assert "FREETOKEN_BANK_CUDA_ALLOC" not in cenv_optout

    # 3. serve-config aligns Native Windows BANK_CUDA_ALLOC=1 (with "0" opt-out) and omits on Linux/WSL2
    import freetoken.moe.nemochonk_config as nc_mod

    cli_path = Path(__file__).resolve().parents[1] / "tools" / "predictor_cli.py"
    spec = importlib.util.spec_from_file_location("predictor_cli_plat_test", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    sc_args = SimpleNamespace(
        model="nemochonk-nano-95b", vram=16, port=8000, collect="", record_dir="", state_dir=".", profile="auto"
    )
    monkeypatch.delenv("FREETOKEN_BANK_CUDA_ALLOC", raising=False)
    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("Windows Native", True))
    assert cli_mod.cmd_serve_config(sc_args) == 0
    assert json.loads(capsys.readouterr().out)["env"].get("FREETOKEN_BANK_CUDA_ALLOC") == "1"

    monkeypatch.setenv("FREETOKEN_BANK_CUDA_ALLOC", "0")
    assert cli_mod.cmd_serve_config(sc_args) == 0
    assert "FREETOKEN_BANK_CUDA_ALLOC" not in json.loads(capsys.readouterr().out)["env"]

    monkeypatch.delenv("FREETOKEN_BANK_CUDA_ALLOC", raising=False)
    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("Linux", False))
    assert cli_mod.cmd_serve_config(sc_args) == 0
    assert "FREETOKEN_BANK_CUDA_ALLOC" not in json.loads(capsys.readouterr().out)["env"]

    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("WSL2", True))
    sc_args32 = SimpleNamespace(
        model="nemochonk-nano-95b", vram=32, port=8000, collect="", record_dir="", state_dir=".", profile="auto"
    )
    assert cli_mod.cmd_serve_config(sc_args32) == 0
    assert "FREETOKEN_BANK_CUDA_ALLOC" not in json.loads(capsys.readouterr().out)["env"]


def test_5090_autoconfig_prefill_mtp_placement_and_clean_warnings(monkeypatch, capsys):
    import importlib.util
    import json
    import pytest
    from pathlib import Path
    from types import SimpleNamespace
    import torch
    from freetoken.models.mistral_large5.mtp import _resolve_mtp_placement
    from freetoken.probe import _format_human

    # 1. Explicit --preset nemochonk-nano-95b on RTX 5090 32 GB has ZERO stale Qwen4 warnings
    #    and emits max_prefill_length=4096 + Serve Config hint in human output
    doc5090 = recommend_profile(
        _hw(
            platform_name="Windows Native",
            is_wddm=True,
            gpu_name="NVIDIA GeForce RTX 5090",
            vram_gib=32.0,
            compute_major=12,
            compute_minor=0,
            ram_total_gib=64.0,
            ram_avail_gib=54.0,
        ),
        preset="nemochonk-nano-95b",
    )
    assert doc5090["status"] == "ok"
    assert doc5090["settings"]["max_prefill_length"] == 4096
    assert doc5090["settings"]["max_seq_len"] == 65536
    assert doc5090["settings"]["moe_cache_auto"] is True
    assert doc5090["settings"]["recommended_env"]["FREETOKEN_MTP_EXPERTS_CPU"] == "0"
    assert doc5090["settings"]["recommended_env"]["FREETOKEN_BANK_CUDA_ALLOC"] == "1"
    assert not any("Qwen4" in w for w in doc5090["warnings"]), doc5090["warnings"]
    human5090 = _format_human(doc5090)
    assert "serve-config --model nemochonk-nano-95b --vram 32" in human5090

    # Auto-probe (no preset) on 32 GB mentions both Qwen4-FP8 and NemoChonk-Nano-95B
    doc5090_auto = recommend_profile(
        _hw(
            platform_name="Windows Native",
            is_wddm=True,
            gpu_name="NVIDIA GeForce RTX 5090",
            vram_gib=32.0,
            compute_major=12,
            compute_minor=0,
            ram_total_gib=64.0,
            ram_avail_gib=54.0,
        ),
        preset=None,
    )
    assert any("NemoChonk-Nano-95B" in w for w in doc5090_auto["warnings"])

    # 2. bench_ab.py uses --max-prefill-length 1536 on 16 GB, 4096 on 32 GB, and honors --max-fetch / --max-prefill-length
    bench_ab = _load_bench_ab()
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    base_args = dict(
        preset="nemochonk-nano-95b",
        model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        draft=None,
        predictor="auto",
        profile=None,
        slots=0,
        auto_slots_b=False,
        memory_ratio=None,
        num_pages=None,
        max_seq_len=None,
        max_fetch=None,
        max_prefill_length=None,
        pin_budget_gb=None,
        ple_backend=None,
        ple_cache_mb=None,
    )
    cmd16, _, _ = bench_ab.build_preset(SimpleNamespace(**base_args), 16376)
    assert cmd16[cmd16.index("--max-prefill-length") + 1] == "1536"
    assert cmd16[cmd16.index("--moe-hybrid-max-fetch") + 1] == "2"

    cmd32, _, _ = bench_ab.build_preset(SimpleNamespace(**base_args), 32607)
    assert cmd32[cmd32.index("--max-prefill-length") + 1] == "4096"
    assert cmd32[cmd32.index("--moe-hybrid-max-fetch") + 1] == "3"

    # Inherited FREETOKEN_SPEC_MAX_FETCH / FREETOKEN_SPEC_FETCH_FRAC are neutralized on BOTH NemoChonk arms
    monkeypatch.setenv("FREETOKEN_SPEC_MAX_FETCH", "4")
    monkeypatch.setenv("FREETOKEN_SPEC_FETCH_FRAC", "0.30")
    cmd_ovr, cenv_ovr, aenv_ovr = bench_ab.build_preset(
        SimpleNamespace(**{**base_args, "max_fetch": 6, "max_prefill_length": 8192}), 32607
    )
    assert cmd_ovr[cmd_ovr.index("--moe-hybrid-max-fetch") + 1] == "6"
    assert cmd_ovr[cmd_ovr.index("--max-prefill-length") + 1] == "8192"
    import os
    for merged_env in (
        {**os.environ, **cenv_ovr, **bench_ab.OFF_TRACK1_ENV},
        {**os.environ, **cenv_ovr, **aenv_ovr},
    ):
        assert merged_env["FREETOKEN_SPEC_MAX_FETCH"] == "0"
        assert merged_env["FREETOKEN_SPEC_FETCH_FRAC"] == "0"

    # Negative/zero overrides and non-NemoChonk presets fail cleanly (never silently ignored)
    with pytest.raises(SystemExit, match="--max-fetch must be >= 0"):
        bench_ab.build_preset(SimpleNamespace(**{**base_args, "max_fetch": -1}), 32607)
    with pytest.raises(SystemExit, match="--max-prefill-length must be > 0"):
        bench_ab.build_preset(SimpleNamespace(**{**base_args, "max_prefill_length": 0}), 32607)
    with pytest.raises(SystemExit, match="only supported with --preset nemochonk-nano-95b"):
        bench_ab.build_preset(
            SimpleNamespace(**{**base_args, "preset": "qwen4-fp8", "model": "Qwen/Qwen4-35B-A3B-FP8", "max_fetch": 4}),
            32607,
        )
    with pytest.raises(SystemExit, match="only supported with --preset nemochonk-nano-95b"):
        bench_ab.build_preset(
            SimpleNamespace(**{**base_args, "preset": "qwen4-mtp", "model": "RadixArk/Qwen4-35B-A3B-NVFP4", "max_prefill_length": 4096}),
            16376,
        )

    # Serve Config hint uses each model's actual supported tiers (8/12/16/24/32), exact 22/30 GiB Nemo cutoffs,
    # and suppresses requires_draft presets (qwen36) at both 8 GB and 16 GB
    doc8_ink = recommend_profile(_hw(vram_gib=8.0, ram_total_gib=32.0, ram_avail_gib=26.0), preset="inkling2")
    assert "serve-config --model inkling2 --vram 8" in _format_human(doc8_ink)
    doc12_q4 = recommend_profile(_hw(vram_gib=12.0, ram_total_gib=32.0, ram_avail_gib=28.0), preset="qwen4-mtp")
    assert doc12_q4["status"] == "ok"
    assert "serve-config --model qwen4-mtp --vram 12" in _format_human(doc12_q4)
    for v_q36 in (8.0, 16.0):
        doc_q36 = recommend_profile(_hw(vram_gib=v_q36, ram_total_gib=64.0, ram_avail_gib=54.0), preset="qwen36", draft="dummy/draft")
        assert doc_q36["status"] == "ok"
        assert "Serve Config:" not in _format_human(doc_q36)
    doc22_nc = recommend_profile(_hw(vram_gib=22.0, ram_total_gib=64.0, ram_avail_gib=54.0), preset="nemochonk-nano-95b")
    assert "serve-config --model nemochonk-nano-95b --vram 24" in _format_human(doc22_nc)
    doc30_nc = recommend_profile(_hw(vram_gib=30.0, ram_total_gib=64.0, ram_avail_gib=54.0), preset="nemochonk-nano-95b")
    assert "serve-config --model nemochonk-nano-95b --vram 32" in _format_human(doc30_nc)

    # 3. serve-config --model nemochonk-nano-95b emits 1536 on 16 GB and 4096 on 24/32 GB
    import freetoken.moe.nemochonk_config as nc_mod

    cli_path = Path(__file__).resolve().parents[1] / "tools" / "predictor_cli.py"
    spec = importlib.util.spec_from_file_location("predictor_cli_5090_test", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("Windows Native", True))
    for vram, exp_mpl in ((16, "1536"), (24, "4096"), (32, "4096")):
        rc = cli_mod.cmd_serve_config(
            SimpleNamespace(
                model="nemochonk-nano-95b", vram=vram, port=8000, collect="", record_dir="", state_dir=".", profile="auto"
            )
        )
        assert rc == 0
        toks = json.loads(capsys.readouterr().out)["server_flags"].split()
        assert toks[toks.index("--max-prefill-length") + 1] == exp_mpl
    monkeypatch.setattr(nc_mod, "detect_host_platform", lambda: ("WSL2", True))
    assert cli_mod.cmd_serve_config(
        SimpleNamespace(
            model="nemochonk-nano-95b", vram=32, port=8000, collect="", record_dir="", state_dir=".", profile="auto"
        )
    ) == 0
    toks_wsl32 = json.loads(capsys.readouterr().out)["server_flags"].split()
    assert toks_wsl32[toks_wsl32.index("--max-prefill-length") + 1] == "4096"
    assert toks_wsl32[toks_wsl32.index("--embed-weights") + 1] == "gpu"

    # 4. _resolve_mtp_placement with real with_resident_moe(target_cfg) wrapper + target_model.config
    import dataclasses
    from freetoken.spec.mtp.proposer import with_resident_moe

    @dataclasses.dataclass
    class _FakeModelCfg:
        moe_strategy: str
        decode_target: str = "gpu"

    monkeypatch.delenv("FREETOKEN_MTP_EXPERTS_CPU", raising=False)
    monkeypatch.delenv("FREETOKEN_MTP_OFFLOAD_SLOTS", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    target_hyb = SimpleNamespace(config=_FakeModelCfg(moe_strategy="hybrid"))
    wrapped_hyb = with_resident_moe(target_hyb.config)
    assert wrapped_hyb.moe_strategy == "fused"

    target_off = SimpleNamespace(config=_FakeModelCfg(moe_strategy="offload"))
    wrapped_off = with_resident_moe(target_off.config)

    # 16 GB hybrid (wrapped with with_resident_moe!) -> auto CPU MTP; offload -> GPU resident; explicit offload slots -> GPU offload
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(total_memory=16 * (1 << 30)))
    assert _resolve_mtp_placement(wrapped_hyb, target_model=target_hyb) == (True, 0)
    monkeypatch.setenv("FREETOKEN_MTP_EXPERTS_CPU", "auto")
    assert _resolve_mtp_placement(wrapped_hyb, target_model=target_hyb) == (True, 0)
    monkeypatch.delenv("FREETOKEN_MTP_EXPERTS_CPU", raising=False)
    assert _resolve_mtp_placement(wrapped_off, target_model=target_off) == (False, 0)
    monkeypatch.setenv("FREETOKEN_MTP_OFFLOAD_SLOTS", "128")
    assert _resolve_mtp_placement(wrapped_hyb, target_model=target_hyb) == (False, 128)
    monkeypatch.delenv("FREETOKEN_MTP_OFFLOAD_SLOTS", raising=False)
    monkeypatch.setenv("FREETOKEN_MTP_EXPERTS_CPU", "0")
    assert _resolve_mtp_placement(wrapped_hyb, target_model=target_hyb) == (False, 0)

    monkeypatch.delenv("FREETOKEN_MTP_EXPERTS_CPU", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(total_memory=32 * (1 << 30)))
    assert _resolve_mtp_placement(wrapped_hyb, target_model=target_hyb) == (False, 0)
    monkeypatch.setenv("FREETOKEN_MTP_EXPERTS_CPU", "1")
    assert _resolve_mtp_placement(wrapped_hyb, target_model=target_hyb) == (True, 0)
    monkeypatch.setenv("FREETOKEN_MTP_EXPERTS_CPU", "invalid_val")
    with pytest.raises(ValueError, match="must be 0, 1, or auto"):
        _resolve_mtp_placement(wrapped_hyb, target_model=target_hyb)


def test_nemochonk_unified_resolver_thresholds_feasibility_and_hostile_env(monkeypatch, capsys):
    """Verify single NemoChonk resolver across probe, bench_ab, and serve-config:
    - 22 vs 30 GiB cutoffs (WSL2 offers GPU embeds + 45 ONLY at >=30 GiB, never inferred at 16/22/24 GiB)
    - Insufficient pin budget & RAM headroom fail closed with Plain LRU --moe-cpu-layers auto fallback
    - Plain Linux omits FREETOKEN_PIN_BUDGET_GB unless explicitly supplied
    - Hostile inherited env: Arm A zeroed by OFF_TRACK1_ENV; Arm B honors AUTO_SPLIT/FETCH_SCRATCH/SCRATCH_MIN_ROWS;
      shared grouped/tile/row/embed apply equally to both arms; MAX_FETCH/FETCH_FRAC neutralized on both.
    """
    import importlib.util
    import json
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from freetoken.probe import _format_human

    bench_ab = _load_bench_ab()
    cli_path = Path(__file__).resolve().parents[1] / "tools" / "predictor_cli.py"
    spec = importlib.util.spec_from_file_location("predictor_cli_unified_test", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    for k in (
        "FREETOKEN_PIN_BUDGET_GB",
        "FREETOKEN_EMBED_WEIGHTS",
        "FREETOKEN_BANK_CUDA_ALLOC",
        "FREETOKEN_CRELU2_GROUPED_PREFILL",
        "FREETOKEN_ML5_PREFILL_TILE",
        "FREETOKEN_MTP_ROW_SELECT",
        "FREETOKEN_MTP_EXPERTS_CPU",
        "FREETOKEN_SPEC_AUTO_SPLIT",
        "FREETOKEN_SPEC_FETCH_SCRATCH",
        "FREETOKEN_SPEC_SCRATCH_MIN_ROWS",
        "FREETOKEN_SPEC_MAX_FETCH",
        "FREETOKEN_SPEC_FETCH_FRAC",
        "FREETOKEN_PROFILE",
    ):
        monkeypatch.delenv(k, raising=False)

    # 1. Native Windows 64 GB with ONLY 48.0 GiB avail MUST NOT return OK with pin_gb=43!
    doc_win_tight = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=48.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_win_tight["status"] == "insufficient"
    assert doc_win_tight["bench_command"] is None
    assert doc_win_tight["fallback_lru_command"] is not None
    assert "--moe-cpu-layers auto" in doc_win_tight["fallback_lru_command"]
    assert "$env:FREETOKEN_SPEC_EVICT='0'" in doc_win_tight["fallback_lru_command"]
    assert "Plain LRU Fallback" in _format_human(doc_win_tight)

    # 2. Explicit --pin-budget-gb 44 on Native Windows host embeds fails closed (44 < 46.13 required)
    doc_low_pin = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=55.0),
        preset="nemochonk-nano-95b",
        pin_budget_gb=44.0,
    )
    assert doc_low_pin["status"] == "insufficient"
    assert doc_low_pin["bench_command"] is None

    # 3. Plain Linux omits FREETOKEN_PIN_BUDGET_GB everywhere unless explicitly supplied
    doc_linux = recommend_profile(
        _hw(platform_name="Linux", is_wddm=False, vram_gib=32.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_linux["status"] == "ok"
    assert doc_linux["settings"]["pin_budget_gb"] is None
    assert "FREETOKEN_PIN_BUDGET_GB" not in doc_linux["settings"]["recommended_env"]
    assert "--pin-budget-gb" not in (doc_linux["bench_command"] or "")

    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Linux")
    base_args = dict(
        preset="nemochonk-nano-95b",
        model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        draft=None, predictor="auto", profile=None, slots=0, auto_slots_b=False,
        memory_ratio=None, num_pages=None, max_seq_len=None, max_fetch=None,
        max_prefill_length=None, embed_weights=None, pin_budget_gb=None,
        ple_backend=None, ple_cache_mb=None,
    )
    _, cenv_lin, _ = bench_ab.build_preset(SimpleNamespace(**base_args), 32607, ram_gib=(64.0, 54.0))
    assert "FREETOKEN_PIN_BUDGET_GB" not in cenv_lin

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "6.8.0-generic")
    sc_args_32 = SimpleNamespace(
        model="nemochonk-nano-95b", vram=32, port=8000, collect="", record_dir="", state_dir=".", profile="auto",
        embed_weights=None, pin_budget_gb=None,
    )
    assert cli_mod.cmd_serve_config(sc_args_32) == 0
    doc_sc_lin = json.loads(capsys.readouterr().out)
    assert doc_sc_lin["status"] == "ok"
    assert "FREETOKEN_PIN_BUDGET_GB" not in doc_sc_lin["env"]

    # 4. WSL2 22/24/16 GiB NEVER infers --embed-weights gpu; 64 GB WSL2 suppresses Track 1 & gives Plain LRU fallback
    for vram_small in (16.0, 22.0, 24.0):
        doc_wsl_small = recommend_profile(
            _hw(platform_name="WSL2", is_wddm=True, vram_gib=vram_small, ram_total_gib=64.0, ram_avail_gib=54.0),
            preset="nemochonk-nano-95b",
        )
        assert doc_wsl_small["settings"]["embed_weights"] == "host"
        assert doc_wsl_small["status"] == "insufficient"
        assert doc_wsl_small["bench_command"] is None
        assert doc_wsl_small["fallback_lru_command"] is not None
        assert "--moe-cpu-layers auto" in doc_wsl_small["fallback_lru_command"]

    # 128 GB WSL2 16 GB CAN full-pin host embeds (0.45 * 128 = 57.6 >= 47)
    doc_wsl_128 = recommend_profile(
        _hw(platform_name="WSL2", is_wddm=True, vram_gib=16.0, ram_total_gib=128.0, ram_avail_gib=96.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_wsl_128["status"] == "ok"
    assert doc_wsl_128["settings"]["embed_weights"] == "host"
    assert doc_wsl_128["settings"]["pin_budget_gb"] == 47

    # 5. WSL2 >=30 GiB with 64 GB guest RAM offers Elja's GPU embeds + 45 recipe; 32 GB guest RAM fails closed
    doc_wsl_5090 = recommend_profile(
        _hw(platform_name="WSL2", is_wddm=True, gpu_name="RTX 5090", vram_gib=30.0, compute_major=12, compute_minor=0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_wsl_5090["status"] == "ok"
    assert doc_wsl_5090["settings"]["embed_weights"] == "gpu"
    assert doc_wsl_5090["settings"]["pin_budget_gb"] == 45
    assert "--embed-weights gpu" in _format_human(doc_wsl_5090)
    assert "--embed-weights gpu" in (doc_wsl_5090["bench_command"] or "")
    assert "--pin-budget-gb 45" in (doc_wsl_5090["bench_command"] or "")

    doc_wsl_32g_ram = recommend_profile(
        _hw(platform_name="WSL2", is_wddm=True, gpu_name="RTX 5090", vram_gib=32.0, compute_major=12, compute_minor=0, ram_total_gib=32.0, ram_avail_gib=28.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_wsl_32g_ram["status"] == "insufficient"
    assert doc_wsl_32g_ram["bench_command"] is None

    # serve-config on WSL2 32 GB vs 16 GB
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "5.15.153.1-microsoft-standard-WSL2")
    assert cli_mod.cmd_serve_config(sc_args_32) == 0
    doc_sc_wsl32 = json.loads(capsys.readouterr().out)
    assert doc_sc_wsl32["status"] == "ok"
    assert doc_sc_wsl32["env"]["FREETOKEN_PIN_BUDGET_GB"] == "45"
    assert "--embed-weights gpu" in doc_sc_wsl32["server_flags"]
    assert "--moe-hybrid-max-fetch 3" in doc_sc_wsl32["server_flags"]
    assert doc_sc_wsl32["env"]["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "0"
    assert doc_sc_wsl32["env"]["FREETOKEN_MTP_ROW_SELECT"] == "0"
    assert doc_sc_wsl32["env"]["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "0"
    assert doc_sc_wsl32["env"]["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
    assert doc_sc_wsl32["env"]["FREETOKEN_OVERLAP_RESIDENT"] == "1"
    assert "--speculative-token-map" not in doc_sc_wsl32["server_flags"]

    sc_args_16 = SimpleNamespace(**{**vars(sc_args_32), "vram": 16})
    assert cli_mod.cmd_serve_config(sc_args_16) == 0
    doc_sc_wsl16 = json.loads(capsys.readouterr().out)
    assert doc_sc_wsl16["status"] == "insufficient_pin_budget"
    assert doc_sc_wsl16["server_flags"] is None
    assert "--moe-cpu-layers auto" in (doc_sc_wsl16["fallback_lru_command"] or "")

    # bench_ab fails closed on 16 GB WSL2 with Plain LRU fallback hint
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "WSL2")
    with pytest.raises(SystemExit, match="--moe-cpu-layers auto"):
        bench_ab.build_preset(SimpleNamespace(**base_args), 16376, ram_gib=(64.0, 54.0))

    # 6. Hostile inherited env across ALL launchers (bench_ab Arm A vs Arm B, probe, serve-config)
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("FREETOKEN_SPEC_AUTO_SPLIT", "1")
    monkeypatch.setenv("FREETOKEN_SPEC_FETCH_SCRATCH", "8")
    monkeypatch.setenv("FREETOKEN_SPEC_SCRATCH_MIN_ROWS", "1")
    monkeypatch.setenv("FREETOKEN_SPEC_MAX_FETCH", "4")
    monkeypatch.setenv("FREETOKEN_SPEC_FETCH_FRAC", "0.30")
    monkeypatch.setenv("FREETOKEN_CRELU2_GROUPED_PREFILL", "1")
    monkeypatch.setenv("FREETOKEN_ML5_PREFILL_TILE", "1024")
    monkeypatch.setenv("FREETOKEN_MTP_ROW_SELECT", "1")
    monkeypatch.setenv("FREETOKEN_EMBED_WEIGHTS", "gpu")
    monkeypatch.setenv("FREETOKEN_BANK_CUDA_ALLOC", "0")

    # Explicit CLI --embed-weights host overrides env FREETOKEN_EMBED_WEIGHTS=gpu!
    cmd_h, cenv_h, aenv_h = bench_ab.build_preset(
        SimpleNamespace(**{**base_args, "embed_weights": "host", "max_prefill_length": 3072}),
        16376,
        ram_gib=(64.0, 54.0),
    )
    assert cmd_h[cmd_h.index("--embed-weights") + 1] == "host"
    assert cmd_h[cmd_h.index("--max-prefill-length") + 1] == "3072"
    env_a_eff = {**os.environ, **cenv_h, **bench_ab.OFF_TRACK1_ENV}
    env_b_eff = {**os.environ, **cenv_h, **aenv_h}

    # Equal on both arms: grouped, tile, row_select, BANK_CUDA_ALLOC=0 opt-out, neutralized MAX_FETCH/FETCH_FRAC
    for e_arm in (env_a_eff, env_b_eff):
        assert e_arm["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "1"
        assert e_arm["FREETOKEN_ML5_PREFILL_TILE"] == "1024"
        assert e_arm["FREETOKEN_MTP_ROW_SELECT"] == "1"
        assert e_arm["FREETOKEN_BANK_CUDA_ALLOC"] == "0"
        assert e_arm["FREETOKEN_SPEC_MAX_FETCH"] == "0"
        assert e_arm["FREETOKEN_SPEC_FETCH_FRAC"] == "0"

    # Arm A zeroes Track-1 knobs; Arm B honors validated AUTO_SPLIT / FETCH_SCRATCH / SCRATCH_MIN_ROWS
    assert env_a_eff["FREETOKEN_SPEC_AUTO_SPLIT"] == "0"
    assert env_a_eff["FREETOKEN_SPEC_FETCH_SCRATCH"] == "0"
    assert env_a_eff["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "0"
    assert env_b_eff["FREETOKEN_SPEC_AUTO_SPLIT"] == "1"
    assert env_b_eff["FREETOKEN_SPEC_FETCH_SCRATCH"] == "8"
    assert env_b_eff["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "1"

    # probe & serve-config honor validated env and respect BANK_CUDA_ALLOC=0 opt-out
    doc_hostile = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=32.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_hostile["status"] == "ok"
    assert doc_hostile["settings"]["embed_weights"] == "gpu"
    assert doc_hostile["settings"]["recommended_env"]["FREETOKEN_SPEC_AUTO_SPLIT"] == "1"
    assert doc_hostile["settings"]["recommended_env"]["FREETOKEN_SPEC_FETCH_SCRATCH"] == "8"
    assert doc_hostile["settings"]["recommended_env"]["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "1"
    assert doc_hostile["settings"]["recommended_env"]["FREETOKEN_CRELU2_GROUPED_PREFILL"] == "1"
    assert doc_hostile["settings"]["recommended_env"]["FREETOKEN_ML5_PREFILL_TILE"] == "1024"
    assert doc_hostile["settings"]["recommended_env"]["FREETOKEN_MTP_ROW_SELECT"] == "1"
    assert doc_hostile["settings"]["recommended_env"]["FREETOKEN_SPEC_MAX_FETCH"] == "0"
    assert doc_hostile["settings"]["recommended_env"]["FREETOKEN_SPEC_FETCH_FRAC"] == "0"
    assert "FREETOKEN_BANK_CUDA_ALLOC" not in doc_hostile["settings"]["recommended_env"]

    assert cli_mod.cmd_serve_config(sc_args_32) == 0
    doc_sc_h = json.loads(capsys.readouterr().out)
    assert doc_sc_h["status"] == "ok"
    assert "--embed-weights gpu" in doc_sc_h["server_flags"]
    assert doc_sc_h["env"]["FREETOKEN_SPEC_AUTO_SPLIT"] == "1"
    assert doc_sc_h["env"]["FREETOKEN_SPEC_FETCH_SCRATCH"] == "8"
    assert doc_sc_h["env"]["FREETOKEN_SPEC_SCRATCH_MIN_ROWS"] == "1"
    assert "FREETOKEN_BANK_CUDA_ALLOC" not in doc_sc_h["env"]

    # Invalid env values fail fast
    monkeypatch.setenv("FREETOKEN_ML5_PREFILL_TILE", "100")
    with pytest.raises(SystemExit, match="multiple of 64"):
        bench_ab.build_preset(SimpleNamespace(**base_args), 16376, ram_gib=(64.0, 54.0))

    # 7. Astra round-trip & fail-closed checks:
    #    (a) probe --embed-weights host under conflicting FREETOKEN_EMBED_WEIGHTS=gpu forwards --embed-weights host
    #        in BOTH bench_argv and Serve Config hint, and round-trips through bench_ab as host (never reverting to gpu!)
    for k in (
        "FREETOKEN_ML5_PREFILL_TILE", "FREETOKEN_CRELU2_GROUPED_PREFILL", "FREETOKEN_MTP_ROW_SELECT",
        "FREETOKEN_SPEC_AUTO_SPLIT", "FREETOKEN_SPEC_FETCH_SCRATCH", "FREETOKEN_SPEC_SCRATCH_MIN_ROWS",
        "FREETOKEN_SPEC_MAX_FETCH", "FREETOKEN_SPEC_FETCH_FRAC", "FREETOKEN_BANK_CUDA_ALLOC", "FREETOKEN_PIN_BUDGET_GB",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FREETOKEN_EMBED_WEIGHTS", "gpu")
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    doc_rt16 = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
        embed_weights="host",
    )
    assert doc_rt16["status"] == "ok"
    assert doc_rt16["settings"]["embed_weights"] == "host"
    assert "--embed-weights" in doc_rt16["bench_argv"]
    assert doc_rt16["bench_argv"][doc_rt16["bench_argv"].index("--embed-weights") + 1] == "host"
    assert "--embed-weights host --speculative-token-map auto --pin-budget-gb 47" in _format_human(doc_rt16)
    rt_args = _parse_bench_argv(doc_rt16["bench_argv"])
    rt_cmd, _, _ = bench_ab.build_preset(rt_args, 16376, ram_gib=(64.0, 54.0))
    assert rt_cmd[rt_cmd.index("--embed-weights") + 1] == "host"

    #    (b) WSL2 32 GB (128 GB RAM) with explicit embed_weights=host forwards --embed-weights host & round-trips as host
    monkeypatch.delenv("FREETOKEN_EMBED_WEIGHTS", raising=False)
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "WSL2")
    doc_rt_wsl = recommend_profile(
        _hw(platform_name="WSL2", is_wddm=True, vram_gib=32.0, ram_total_gib=128.0, ram_avail_gib=96.0),
        preset="nemochonk-nano-95b",
        embed_weights="host",
    )
    assert doc_rt_wsl["status"] == "ok"
    assert doc_rt_wsl["bench_argv"][doc_rt_wsl["bench_argv"].index("--embed-weights") + 1] == "host"
    rt_wsl_cmd, _, _ = bench_ab.build_preset(_parse_bench_argv(doc_rt_wsl["bench_argv"]), 32607, ram_gib=(128.0, 96.0))
    assert rt_wsl_cmd[rt_wsl_cmd.index("--embed-weights") + 1] == "host"

    #    (c) bench_ab rejects !plan.full_pin_ok even when ram_gib=None and low budget came ONLY from env
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    monkeypatch.setenv("FREETOKEN_PIN_BUDGET_GB", "44")
    with pytest.raises(SystemExit, match="below required"):
        bench_ab.build_preset(SimpleNamespace(**base_args), 16376, ram_gib=None)
    monkeypatch.delenv("FREETOKEN_PIN_BUDGET_GB", raising=False)

    #    (d) Inadequate RAM (32 GiB WSL guest / 28 avail) or missing nvcc MUST suppress fallback_lru_command;
    #        52 total / 50 avail MUST stay blocked even with explicit pin_budget_gb=45!
    assert doc_wsl_32g_ram["fallback_lru_command"] is None
    assert doc_wsl_32g_ram["fallback_lru_argv"] is None
    doc_wsl_52g = recommend_profile(
        _hw(platform_name="WSL2", is_wddm=True, vram_gib=32.0, ram_total_gib=52.0, ram_avail_gib=50.0),
        preset="nemochonk-nano-95b",
        pin_budget_gb=45.0,
    )
    assert doc_wsl_52g["status"] == "insufficient"
    assert doc_wsl_52g["bench_command"] is None
    assert doc_wsl_52g["fallback_lru_command"] is None

    doc_no_nvcc = recommend_profile(
        _hw(platform_name="WSL2", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0, nvcc_version=None, nvcc_ok=False),
        preset="nemochonk-nano-95b",
    )
    assert doc_no_nvcc["status"] == "insufficient"
    assert doc_no_nvcc["fallback_lru_command"] is None

    #    (e) Native Windows fallback uses PowerShell syntax, preserves explicit --pin-budget-gb, and serve-config preserves --port
    doc_win_lowpin = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
        pin_budget_gb=40.0,
    )
    assert doc_win_lowpin["status"] == "insufficient"
    assert doc_win_lowpin["fallback_lru_command"] is not None
    assert "$env:FREETOKEN_PIN_BUDGET_GB='40'" in doc_win_lowpin["fallback_lru_command"]
    assert "$env:FREETOKEN_SPEC_RECORD_DIR=''" in doc_win_lowpin["fallback_lru_command"]

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "5.15.153.1-microsoft-standard-WSL2")
    sc_port_args = SimpleNamespace(**{**vars(sc_args_16), "port": 31234})
    assert cli_mod.cmd_serve_config(sc_port_args) == 0
    doc_sc_port = json.loads(capsys.readouterr().out)
    assert doc_sc_port["plan_basis"] == "static_tier_estimate"
    assert "--port 31234" in (doc_sc_port["fallback_lru_command"] or "")

    #    (f) Verify real engine._build_decode_hooks returns None under hostile inherited env for BOTH fallback_lru_env and OFF_TRACK1_ENV!
    from freetoken.engine.engine import _build_decode_hooks

    fake_cfg = SimpleNamespace(
        expert_predictor=None,
        profile="default",
        spec_predictor=None,
        decode_rows_per_req=4,
        moe_demand_copy_stripes=0,
        model_config=SimpleNamespace(num_moe_layers=28, num_experts=512, num_experts_per_tok=10),
    )
    hostile = {
        "FREETOKEN_SPEC_RECORD_DIR": "/tmp/hostile_rec",
        "FREETOKEN_SPEC_EMA_ONLY": "1",
        "FREETOKEN_SPEC_LOG_STATS": "1",
        "FREETOKEN_PROFILE": "gnomon",
        "FREETOKEN_SPEC_PREDICTOR": "auto",
    }
    for clear_env in (doc_win_lowpin["fallback_lru_env"], bench_ab.OFF_TRACK1_ENV):
        assert clear_env is not None
        for k, v in hostile.items():
            monkeypatch.setenv(k, v)
        for k, v in clear_env.items():
            monkeypatch.setenv(k, v)
        assert _build_decode_hooks(fake_cfg) is None


def test_nemochonk_ps_quoting_try_finally_and_scan_all_misses(monkeypatch):
    """Verify PowerShell literal quoting + try/finally env scoping and Arm-B-only SCAN_ALL_MISSES."""
    import os
    from types import SimpleNamespace
    from freetoken.moe.nemochonk_config import _ps_quote, format_env_command

    # 1. PowerShell single-quote escaping preserves spaces, $, &, and embedded single quotes verbatim.
    tricky = r"E:\My Models\Nemo$Chonk & 'Test'\model"
    assert _ps_quote(tricky) == r"'E:\My Models\Nemo$Chonk & ''Test''\model'"
    cmd_ps = format_env_command(
        "Windows Native",
        {"FREETOKEN_SPEC_EVICT": "0", "FREETOKEN_SPEC_RECORD_DIR": ""},
        ["python", "-m", "freetoken.server", "--model-path", tricky],
    )
    assert cmd_ps.startswith("$__old=@{}; try { ")
    assert "} finally {" in cmd_ps
    assert "& python -m freetoken.server --model-path 'E:\\My Models\\Nemo$Chonk & ''Test''\\model'" in cmd_ps

    # On Windows, actually execute a harmless PowerShell echo command generated by format_env_command
    # and prove both (a) tricky characters arrive verbatim and (b) outer env vars are restored!
    if sys.platform == "win32":
        probe_cmd = format_env_command(
            "Windows Native",
            {"FREETOKEN_SPEC_EVICT": "0", "FREETOKEN_TMP_NEW_VAR": "inside"},
            [
                sys.executable,
                "-c",
                "import os,sys; print(sys.argv[1] + '|' + os.environ.get('FREETOKEN_SPEC_EVICT','') + '|' + os.environ.get('FREETOKEN_TMP_NEW_VAR',''))",
                tricky,
            ],
        )
        ps_script = (
            "$env:FREETOKEN_SPEC_EVICT='outer_keep'; "
            "Remove-Item Env:FREETOKEN_TMP_NEW_VAR -ErrorAction SilentlyContinue; "
            + probe_cmd
            + "; Write-Output ('AFTER|' + $env:FREETOKEN_SPEC_EVICT + '|' + [bool](Test-Path Env:FREETOKEN_TMP_NEW_VAR))"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
        assert lines[-2] == f"{tricky}|0|inside"
        assert lines[-1] == "AFTER|outer_keep|False"

    # 2. FREETOKEN_SPEC_SCAN_ALL_MISSES defaults to '0', passes to Arm B only, and is zeroed on Arm A.
    bench_ab = _load_bench_ab()
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    monkeypatch.setenv("FREETOKEN_SPEC_SCAN_ALL_MISSES", "1")
    args = SimpleNamespace(
        preset="nemochonk-nano-95b",
        model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        draft=None, predictor="auto", profile=None, slots=0, auto_slots_b=False,
        memory_ratio=None, num_pages=None, max_seq_len=None, max_fetch=None,
        max_prefill_length=None, embed_weights=None, pin_budget_gb=None,
        ple_backend=None, ple_cache_mb=None,
    )
    _, cenv, aenv = bench_ab.build_preset(args, 16376, ram_gib=(64.0, 54.0))
    env_a = {**os.environ, **cenv, **bench_ab.OFF_TRACK1_ENV}
    env_b = {**os.environ, **cenv, **aenv}
    assert env_a["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "0"
    assert env_b["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "1"

    doc = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=32.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert doc["status"] == "ok"
    assert doc["settings"]["recommended_env"]["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "1"

    monkeypatch.delenv("FREETOKEN_SPEC_SCAN_ALL_MISSES", raising=False)
    # 32 GB tier keeps turbo bundle opt-in pending direct 5090 validation; 16 GB Native Windows enables it by default.
    doc_def32 = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=32.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_def32["settings"]["recommended_env"]["FREETOKEN_SPEC_SCAN_ALL_MISSES"] == "0"
    assert doc_def32["settings"]["recommended_env"]["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "0"
    assert doc_def32["settings"]["recommended_env"]["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
    assert doc_def32["settings"]["recommended_env"]["FREETOKEN_MTP_ROW_SELECT"] == "0"
    assert doc_def32["settings"]["recommended_env"]["FREETOKEN_OVERLAP_RESIDENT"] == "1"
    assert doc_def32["settings"]["speculative_token_map"] is None

    doc_def16 = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_def16["settings"]["recommended_env"]["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "1"
    assert doc_def16["settings"]["recommended_env"]["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "1"
    assert doc_def16["settings"]["recommended_env"]["FREETOKEN_MTP_ROW_SELECT"] == "1"
    assert doc_def16["settings"]["recommended_env"]["FREETOKEN_OVERLAP_RESIDENT"] == "0"
    assert doc_def16["settings"]["speculative_token_map"] == "auto"
    assert doc_def16["settings"]["moe_cache_size"] == 1152

    # 16 GB Linux keeps turbo bundle opt-in at 1,216 slots
    doc_lin16 = recommend_profile(
        _hw(platform_name="Linux", is_wddm=False, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_lin16["settings"]["recommended_env"]["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "0"
    assert doc_lin16["settings"]["recommended_env"]["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
    assert doc_lin16["settings"]["speculative_token_map"] is None
    assert doc_lin16["settings"]["moe_cache_size"] == 1216

    # 3. Option A flags pass through equally to both A/B arms (including explicit =0 opt-out & OVERLAP_RESIDENT auto-flip).
    monkeypatch.setenv("FREETOKEN_ML5_PREMIXER_OVERLAP", "0")
    monkeypatch.setenv("FREETOKEN_CPU_MOE_SPARSE_WDOWN", "0")
    monkeypatch.delenv("FREETOKEN_OVERLAP_RESIDENT", raising=False)
    _, cenv2, aenv2 = bench_ab.build_preset(args, 16376, ram_gib=(64.0, 54.0))
    assert cenv2["FREETOKEN_ML5_PREMIXER_OVERLAP"] == "0"
    assert cenv2["FREETOKEN_CPU_MOE_SPARSE_WDOWN"] == "0"
    assert aenv2["FREETOKEN_OVERLAP_RESIDENT"] == "1"
    assert "FREETOKEN_ML5_PREMIXER_OVERLAP" not in aenv2
    assert "FREETOKEN_CPU_MOE_SPARSE_WDOWN" not in aenv2
    monkeypatch.setenv("FREETOKEN_ML5_PREMIXER_OVERLAP", "bogus")
    with pytest.raises(ValueError, match="FREETOKEN_ML5_PREMIXER_OVERLAP"):
        recommend_profile(
            _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
            preset="nemochonk-nano-95b",
        )


def test_resolve_token_map_path_and_nemochonk_optout(monkeypatch, tmp_path, capsys):
    """Verify auto/hf:///none draft token-map resolution, cwd shadow safety, SHA-256 checks, fallback consistency, and quoting."""
    import dataclasses
    import hashlib
    import importlib.util
    from types import SimpleNamespace
    import huggingface_hub
    from freetoken.moe.model_registry import MODEL_SPECS, resolve_token_map_path
    from freetoken.probe import _format_human
    from freetoken.spec.mtp.proposer import MTPProposer

    # 1. Opt-out tokens return empty string without hitting HF Hub
    for opt_out in ("", "none", "OFF", "0", "false"):
        assert resolve_token_map_path(opt_out, model_hint="nemochonk-nano-95b") == ""

    # 2. Existing local file returned unchanged
    local_bin = tmp_path / "custom_map.bin"
    local_bytes = (b"\x00\x00\x00\x00\x01\x00\x00\x00")
    local_bin.write_bytes(local_bytes)
    assert resolve_token_map_path(str(local_bin), model_hint="nemochonk-nano-95b") == str(local_bin)

    # 3. Models without a registered draft map return "" for "auto"
    assert resolve_token_map_path("auto", model_hint="qwen4-mtp") == ""
    assert resolve_token_map_path("auto", model_hint="unknown-model-xyz") == ""

    # 4. Stray cwd file named 'auto' must NOT shadow reserved 'auto' resolution; './auto' stays local!
    nc_spec = MODEL_SPECS["nemochonk-nano-95b"]
    good_file = tmp_path / nc_spec.default_spec_token_map_file
    good_file.write_bytes(local_bytes)
    good_sha = hashlib.sha256(local_bytes).hexdigest()
    shadow_auto = tmp_path / "auto"
    shadow_auto.write_bytes(b"shadow_garbage")
    monkeypatch.chdir(tmp_path)

    dl_calls: list[tuple[str, str]] = []

    def _fake_dl(*, repo_id: str, filename: str):
        dl_calls.append((repo_id, filename))
        return str(good_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)
    # Explicit ./auto resolves locally without hitting HF Hub
    assert resolve_token_map_path("./auto", model_hint="nemochonk-nano-95b") == "./auto"
    assert dl_calls == []

    # Bare 'auto' MUST still hit HF Hub and fail closed on SHA-256 mismatch despite cwd/auto existing!
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_token_map_path("auto", model_hint="nemochonk-nano-95b")
    assert dl_calls == [(nc_spec.predictor_hf_repo, nc_spec.default_spec_token_map_file)]

    # Explicit hf:// URI also fails closed on SHA-256 mismatch
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_token_map_path(f"hf://{nc_spec.predictor_hf_repo}/{nc_spec.default_spec_token_map_file}")

    # Matching SHA-256 succeeds for both "auto" and explicit "hf://"
    patched_spec = dataclasses.replace(nc_spec, default_spec_token_map_sha256=good_sha)
    monkeypatch.setitem(MODEL_SPECS, "nemochonk-nano-95b", patched_spec)
    assert resolve_token_map_path("auto", model_hint="mistralai/NemoChonk-Nano-95B-A7B-Preview") == str(good_file)
    assert resolve_token_map_path(
        f"hf://{nc_spec.predictor_hf_repo}/{nc_spec.default_spec_token_map_file}"
    ) == str(good_file)

    # 5. MTPProposer.adjust_config resolves "auto" -> local file and "none" -> None via override()
    overrides: dict[str, object] = {}

    class _DummyDraft:
        @staticmethod
        def check_source(_p, _t):
            return None

    monkeypatch.setattr(MTPProposer, "_draft_class", classmethod(lambda cls, _cfg: _DummyDraft))
    base_cfg = SimpleNamespace(
        tp_info=SimpleNamespace(size=1),
        hf_config=SimpleNamespace(architectures=["MistralLarge5ForCausalLM"]),
        model_spec=SimpleNamespace(spec_drafts=(("mtp", "dummy:Dummy"),)),
        use_dummy_weight=False,
        speculative_draft_model_path=None,
        model_path="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        speculative_algorithm="mtp",
        speculative_token_map="auto",
        model_config=SimpleNamespace(tie_word_embeddings=False, vocab_size=262144, model_type="mistral_large5"),
    )
    MTPProposer.adjust_config(base_cfg, lambda k, v: overrides.__setitem__(k, v))
    assert overrides["speculative_token_map"] == str(good_file)

    overrides.clear()
    base_cfg.speculative_token_map = "none"
    MTPProposer.adjust_config(base_cfg, lambda k, v: overrides.__setitem__(k, v))
    assert overrides["speculative_token_map"] is None

    # 6. Opting out via FREETOKEN_SPEC_TOKEN_MAP=none restores 1,216 slots on 16 GB across probe, bench_ab, serve-config
    monkeypatch.setenv("FREETOKEN_SPEC_TOKEN_MAP", "none")
    doc_nomap = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert doc_nomap["status"] == "ok"
    assert doc_nomap["settings"]["speculative_token_map"] is None
    assert doc_nomap["settings"]["moe_cache_size"] == 1216
    assert "--slots 1216" in (doc_nomap["bench_command"] or "")
    assert "--speculative-token-map none" in (doc_nomap["bench_command"] or "")
    assert "--speculative-token-map none" in _format_human(doc_nomap)

    # Custom map path with spaces & quotes is safely quoted in probe Serve Config hint
    tricky_map = r"E:\My Maps\map 'v3' & test.bin"
    monkeypatch.setenv("FREETOKEN_SPEC_TOKEN_MAP", tricky_map)
    doc_custom_win = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
    )
    assert "--speculative-token-map 'E:\\My Maps\\map ''v3'' & test.bin'" in _format_human(doc_custom_win)
    monkeypatch.setenv("FREETOKEN_SPEC_TOKEN_MAP", "none")

    bench_ab = _load_bench_ab()
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    parsed_nomap = _parse_bench_argv(doc_nomap["bench_argv"])
    cmd_nomap, _, _ = bench_ab.build_preset(parsed_nomap, 16376, ram_gib=(64.0, 54.0))
    assert "--speculative-token-map" not in cmd_nomap

    cli_path = _REPO_ROOT / "tools" / "predictor_cli.py"
    spec = importlib.util.spec_from_file_location("predictor_cli_tmap_test", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    monkeypatch.setattr(sys, "platform", "win32")
    rc = cli_mod.cmd_serve_config(
        SimpleNamespace(
            model="nemochonk-nano-95b", vram=16, port=8000, collect="", record_dir="", state_dir=".",
            profile="auto", embed_weights=None, pin_budget_gb=None, speculative_token_map=None,
        )
    )
    assert rc == 0
    doc_sc_nomap = json.loads(capsys.readouterr().out)
    assert "--speculative-token-map" not in doc_sc_nomap["server_flags"]
    assert "--moe-cache-size 1216" in doc_sc_nomap["server_flags"]

    # 7. Plain-LRU fallback on 16 GB Native Windows (insufficient pin budget) uses full vocab + 1,216 slots cleanly
    monkeypatch.delenv("FREETOKEN_SPEC_TOKEN_MAP", raising=False)
    doc_fb16 = recommend_profile(
        _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
        preset="nemochonk-nano-95b",
        pin_budget_gb=40.0,
    )
    assert doc_fb16["status"] == "insufficient"
    assert doc_fb16["fallback_lru_argv"] is not None
    assert "--speculative-token-map" not in doc_fb16["fallback_lru_argv"]
    assert doc_fb16["fallback_lru_argv"][doc_fb16["fallback_lru_argv"].index("--moe-cache-size") + 1] == "1216"


def test_nemochonk_admit_margin_and_zero_scratch_override(monkeypatch):
    """Verify FREETOKEN_SPEC_ADMIT_MARGIN and FREETOKEN_SPEC_FETCH_SCRATCH=0 validate and isolate to Arm B."""
    import os
    from types import SimpleNamespace

    bench_ab = _load_bench_ab()
    monkeypatch.setattr(bench_ab, "detect_platform", lambda: "Windows Native")
    monkeypatch.setenv("FREETOKEN_SPEC_ADMIT_MARGIN", "-0.10")
    monkeypatch.setenv("FREETOKEN_SPEC_FETCH_SCRATCH", "0")
    args = SimpleNamespace(
        preset="nemochonk-nano-95b",
        model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
        draft=None, predictor="auto", profile=None, slots=0, auto_slots_b=False,
        memory_ratio=None, num_pages=None, max_seq_len=None, max_fetch=None,
        max_prefill_length=None, embed_weights=None, pin_budget_gb=None,
        ple_backend=None, ple_cache_mb=None,
    )
    _, cenv, aenv = bench_ab.build_preset(args, 16376, ram_gib=(64.0, 54.0))
    env_a = {**os.environ, **cenv, **bench_ab.OFF_TRACK1_ENV}
    env_b = {**os.environ, **cenv, **aenv}
    assert env_a["FREETOKEN_SPEC_ADMIT_MARGIN"] == "0.0"
    assert env_a["FREETOKEN_SPEC_FETCH_SCRATCH"] == "0"
    assert env_b["FREETOKEN_SPEC_ADMIT_MARGIN"] == "-0.1"
    assert env_b["FREETOKEN_SPEC_FETCH_SCRATCH"] == "0"

    for raw_ok, exp_ok in (("-0.5", "-0.5"), ("0.5", "0.5"), ("-0.1234567", "-0.1234567"), ("-0.0", "0.0")):
        monkeypatch.setenv("FREETOKEN_SPEC_ADMIT_MARGIN", raw_ok)
        doc_ok = recommend_profile(
            _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
            preset="nemochonk-nano-95b",
        )
        assert doc_ok["settings"]["recommended_env"]["FREETOKEN_SPEC_ADMIT_MARGIN"] == exp_ok

    for bad in ("-0.6", "0.6", "nan", "inf", "bogus"):
        monkeypatch.setenv("FREETOKEN_SPEC_ADMIT_MARGIN", bad)
        with pytest.raises(ValueError, match="FREETOKEN_SPEC_ADMIT_MARGIN"):
            recommend_profile(
                _hw(platform_name="Windows Native", is_wddm=True, vram_gib=16.0, ram_total_gib=64.0, ram_avail_gib=54.0),
                preset="nemochonk-nano-95b",
            )
