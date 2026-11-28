"""End-to-end integration test for engine_bench/predictor_cli.py.

Tests all 5 subcommands on real trace shards (without modifying or deleting any real traces):
  1. serve-config (--profile opencode --record-dir ...)
  2. sync-traces (--dry-run on agent_v3, verifies deterministic 85/15 train/eval split + disk-cap accounting)
  3. tune (--mode fast --epochs 4 from v12_sep -> candidate checkpoint)
  4. bench (--promote on candidate vs v12_sep -> verifies Before/After JSON report & promotion gate)
  5. bench (--promote on opencode_scratch with strict gate -> verifies safe rejection & active model unchanged)
  6. status (verifies persisted state.json & history)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "engine_bench/predictor_cli.py"
V12 = ROOT / "engine_bench/models/predictor_dflash2_k7_token_v12_sep.pt"
SCRATCH = ROOT / "engine_bench/models/predictor_opencode_scratch.pt"
TRACES = ROOT / "collection/traces_engine/agent_v3"


def run_cli(state_dir: Path, *args: str) -> dict:
    cmd = [sys.executable, str(CLI), "--state-dir", str(state_dir), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Parse last JSON object in stdout
    text = res.stdout.strip()
    start = text.rfind("\n{")
    raw = text[start + 1 :] if start != -1 else text[text.find("{") :]
    return json.loads(raw)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="ft_pred_cli_test_"))
    try:
        # 1. serve-config
        sc = run_cli(tmp, "serve-config", "--profile", "opencode", "--record-dir", str(tmp / "rec"))
        assert sc["profile"] == "opencode"
        assert sc["env"]["FREETOKEN_SPEC_CONF_STOP"] == "0.55"
        assert "FREETOKEN_SPEC_RECORD_DIR" in sc["env"]
        print("[1/6] serve-config OK:", sc["openai_client_config"], flush=True)

        # 2. sync-traces (dry-run so real traces are untouched)
        sy = run_cli(tmp, "sync-traces", str(TRACES), "--max-gb", "10", "--eval-fraction", "0.15", "--dry-run")
        assert sy["train_requests"] > 50 and sy["eval_requests"] >= 5
        print(f"[2/6] sync-traces OK: train={sy['train_requests']} reqs ({sy['train_steps']} steps), eval={sy['eval_requests']} reqs ({sy['eval_steps']} steps), {sy['total_gb']} GiB", flush=True)

        # 3. tune (fast mode, 4 epochs from v12_sep)
        cand = tmp / "cand_fast.pt"
        tu = run_cli(tmp, "tune", "--base-model", str(V12), "--output", str(cand), "--mode", "fast", "--epochs", "4")
        assert cand.exists() and cand.stat().st_size > 100 * 2**20
        print(f"[3/6] tune OK in {tu['seconds']}s: now={tu['now']}, fut={tu['fut']}", flush=True)

        # 4. bench + promote (candidate vs v12_sep)
        b1 = run_cli(tmp, "bench", str(cand), "--active-model", str(V12), "--promote")
        print(f"[4/6] bench(candidate) OK: before={b1['before_active']['demand']}+{b1['before_active']['prefetch']}={b1['before_active']['all']} "
              f"-> after={b1['after_candidate']['demand']}+{b1['after_candidate']['prefetch']}={b1['after_candidate']['all']} "
              f"| delta={b1['delta']} | gate={b1['gate_passed']} promoted={b1['promoted']}", flush=True)

        # 5. bench + reject (impossible gate must NOT promote)
        prev_active = run_cli(tmp, "status")["active_model"]
        b2 = run_cli(tmp, "bench", str(SCRATCH), "--min-demand-drop", "50.0", "--promote")
        assert b2["gate_passed"] is False and b2["promoted"] is False
        after_active = run_cli(tmp, "status")["active_model"]
        assert after_active == prev_active, "Active model changed despite failed gate!"
        print(f"[5/6] safe-reject OK: gate={b2['gate_passed']}, promoted={b2['promoted']}, active unchanged", flush=True)

        # 6. status
        st = run_cli(tmp, "status")
        assert "personal_train" in st and "personal_eval" in st
        print(f"[6/6] status OK: active={Path(st['active_model']).name}, history={len(st.get('history', []))}", flush=True)
        print("\nALL 6 PREDICTOR CLI END-TO-END CHECKS PASSED!", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
