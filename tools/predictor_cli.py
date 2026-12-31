"""Self-Improving Local MoE Predictor CLI (`freetoken-predictor`).

Provides a harness-agnostic local loop so any user running FreeToken as an OpenAI-compatible
local server (for opencode, pi, gnomon, chat, etc.) can:
  1. `serve-config` : print ready-to-run server flags + client config for a chosen harness profile,
                      with passive disk-capped trace recording enabled.
  2. `sync-traces`  : enforce a ring-buffer disk cap (`--max-gb`) on recorded trace shards and
                      automatically maintain a deterministic 90/10 personal train/eval manifest split.
  3. `tune`         : fast (~2 min) head+gate+scale fine-tune (or `--mode full`) from a base
                      checkpoint on the user's own traces + refreshed top-2048 GPU token table.
  4. `bench`        : evaluate `active` vs `candidate` checkpoint in exact `learned_ensure` replay
                      on the user's personal held-out eval split, print a Before/After report,
                      and safely promote (`--promote`) ONLY if the candidate beats the active model.
  5. `status`       : show active checkpoint, profile, trace counts, disk usage, and history.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATE_DIR = ROOT / "engine_bench/predictor_state"

PROFILES: dict[str, dict[str, Any]] = {
    "auto": {
        "description": "Multi-harness balanced default (coding, chat, and agent loops)",
        "conf_stop": "0.55",
        "prefetch_threshold": "0.65",
        "hybrid_3way": "0",
        "hybrid_cpu_cap": "2",
        "hybrid_cpu_thresh": "0.30",
        "token_gpu_topk": "2048",
    },
    "short": {
        "description": "Short coding/chat prompts (enables 3-way learned-hybrid on 6+ core CPUs)",
        "conf_stop": "0.55",
        "prefetch_threshold": "0.65",
        "hybrid_3way": "1",
        "hybrid_cpu_cap": "2",
        "hybrid_cpu_thresh": "0.30",
        "token_gpu_topk": "2048",
    },
    "opencode": {
        "description": "OpenCode multi-turn coding agent profile (long context + tool calls)",
        "model": str(ROOT / "engine_bench/models/predictor_v13_opencode_ft.pt"),
        "conf_stop": "0.55",
        "prefetch_threshold": "0.65",
        "hybrid_3way": "0",
        "hybrid_cpu_cap": "1",
        "hybrid_cpu_thresh": "0.30",
        "token_gpu_topk": "2048",
    },
    "pi": {
        "description": "Pi agent harness profile (OpenAI-compatible local server)",
        "model": str(ROOT / "engine_bench/models/predictor_v13_pi_ft.pt"),
        "conf_stop": "0.55",
        "prefetch_threshold": "0.65",
        "hybrid_3way": "0",
        "hybrid_cpu_cap": "1",
        "hybrid_cpu_thresh": "0.30",
        "token_gpu_topk": "2048",
    },
    "gnomon": {
        "description": "Gnomon agent harness profile (OpenAI-compatible local server)",
        "conf_stop": "0.55",
        "prefetch_threshold": "0.65",
        "hybrid_3way": "0",
        "hybrid_cpu_cap": "1",
        "hybrid_cpu_thresh": "0.30",
        "token_gpu_topk": "2048",
    },
}


def load_state(state_dir: Path) -> dict[str, Any]:
    path = state_dir / "state.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "active_model": str(ROOT / "engine_bench/models/predictor_dflash2_k7_token_v13_sep.pt"),
        "profile": "auto",
        "history": [],
    }


def save_state(state_dir: Path, state: dict[str, Any]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def sync_traces(traces_dir: Path, out_dir: Path, max_gb: float = 5.0, eval_fraction: float = 0.10, dry_run: bool = False) -> dict[str, Any]:
    """Enforce ring-buffer disk cap (oldest shards deleted first) and build deterministic 90/10 train/eval manifests."""
    import torch

    req_dir = traces_dir / "requests" if (traces_dir / "requests").is_dir() else traces_dir
    files = sorted(req_dir.glob("request_*.pt"), key=lambda p: p.stat().st_mtime)
    max_bytes = int(max_gb * (2**30))
    total_bytes = sum(p.stat().st_size for p in files)
    pruned: list[str] = []
    while files and total_bytes > max_bytes:
        oldest = files.pop(0)
        sz = oldest.stat().st_size
        if not dry_run:
            oldest.unlink()
        total_bytes -= sz
        pruned.append(oldest.name)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    skipped = 0
    for idx, path in enumerate(files):
        rec = torch.load(path, weights_only=True, mmap=True)
        n = int(rec["verify_steps"])
        overflow = bool(rec["overflow"])
        del rec
        if overflow or n < 1:
            skipped += 1
            continue
        seq = int(path.name.split("_")[1]) if len(path.name.split("_")) > 1 and path.name.split("_")[1].isdigit() else idx
        h = int(hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        row = {"sequence": seq, "prompt_id": f"personal_{path.stem}", "verify_steps": n, "file": path.name}
        if h < eval_fraction:
            eval_rows.append(row)
        else:
            train_rows.append(row)

    # Guarantee at least 2 eval requests when >= 10 valid traces exist
    if not eval_rows and len(train_rows) >= 10:
        eval_rows.append(train_rows.pop())
        eval_rows.append(train_rows.pop())

    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in (("personal_train", train_rows), ("personal_eval", eval_rows)):
        sdir = out_dir / split
        sdir.mkdir(parents=True, exist_ok=True)
        manifest = {"arm": "personal_passive_record", "requests_dir": str(req_dir), "requests": rows}
        (sdir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    summary = {
        "requests_dir": str(req_dir),
        "kept_files": len(files),
        "pruned_files": len(pruned),
        "skipped_invalid": skipped,
        "total_gb": round(total_bytes / (2**30), 3),
        "max_gb": max_gb,
        "train_requests": len(train_rows),
        "eval_requests": len(eval_rows),
        "train_steps": sum(r["verify_steps"] for r in train_rows),
        "eval_steps": sum(r["verify_steps"] for r in eval_rows),
    }
    return summary


def _import_registry():
    py_dir = str(ROOT / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from freetoken.moe import model_registry
    return model_registry


def cmd_models(args: argparse.Namespace) -> int:
    reg = _import_registry()
    if args.json:
        print(json.dumps({k: v.to_dict() for k, v in reg.MODEL_SPECS.items()}, indent=2))
        return 0
    for key, spec in reg.MODEL_SPECS.items():
        ready = ", ".join(t.name for t in spec.traces if t.status == "ready")
        planned = ", ".join(t.name for t in spec.traces if t.status != "ready")
        tiers = "/".join(f"{g}GB" for g in sorted(spec.vram_tiers))
        print(f"[{key}] {spec.hf_id} ({spec.weight_gb:.1f} GB)")
        print(f"  Arch      : {spec.arch}")
        print(f"  Drafter   : {spec.drafter}")
        print(f"  VRAM tiers: {tiers}")
        print(f"  Traces    : ready=[{ready}]" + (f" | planned=[{planned}]" if planned else ""))
        for pk, pv in spec.policy_summary.items():
            print(f"    - {pk}: {pv}")
        print()
    return 0


def cmd_traces(args: argparse.Namespace) -> int:
    reg = _import_registry()
    spec = reg.resolve_model_spec(args.model)
    if args.json:
        print(json.dumps({"model": spec.key, "hf_id": spec.hf_id, "traces": [t.__dict__ for t in spec.traces]}, indent=2))
        return 0
    print(f"Allowed trace collection types for [{spec.key}] ({spec.hf_id}):\n")
    for t in spec.traces:
        print(f"  - {t.name:<14} [{t.status.upper():<7}]  cost: {t.disk_cost}")
        print(f"      env   : {t.env_flag}")
        print(f"      trains: {t.trains}")
        print(f"      notes : {t.notes}")
    return 0


def _merge_cli_flags(*flag_lists: list[str] | tuple[str, ...]) -> list[str]:
    """Merge CLI flag sequences left-to-right, letting later occurrences override earlier ones
    without duplicating `--flag value` pairs or bare boolean flags."""
    # Parse each sequence into (flag, optional_value) tokens in order, keeping last override in place
    entries: list[tuple[str, str | None]] = []
    idx_of: dict[str, int] = {}
    for seq in flag_lists:
        i = 0
        n = len(seq)
        while i < n:
            tok = str(seq[i])
            if tok.startswith("--"):
                val: str | None = None
                if i + 1 < n and not str(seq[i + 1]).startswith("--"):
                    val = str(seq[i + 1])
                    i += 2
                else:
                    i += 1
                if tok in idx_of:
                    entries[idx_of[tok]] = (tok, val)
                else:
                    idx_of[tok] = len(entries)
                    entries.append((tok, val))
            else:
                entries.append((tok, None))
                i += 1
    merged: list[str] = []
    for tok, val in entries:
        merged.append(tok)
        if val is not None:
            merged.append(val)
    return merged


def cmd_serve_config(args: argparse.Namespace) -> int:
    if getattr(args, "model", ""):
        reg = _import_registry()
        spec = reg.resolve_model_spec(args.model)
        tier = reg.select_vram_tier(spec, args.vram)
        warnings: list[str] = []
        fallback_lru_env: dict[str, str] | None = None
        fallback_lru_argv: list[str] | None = None
        fallback_lru_command: str | None = None
        full_pin_ok = True
        plan_basis = "static_tier_estimate"
        if spec.key == "nemochonk-nano-95b":
            from freetoken.moe.nemochonk_config import detect_host_platform, resolve_nemochonk_launch

            plat, is_wddm = detect_host_platform()
            plan = resolve_nemochonk_launch(
                platform_name=plat,
                is_wddm=is_wddm,
                vram_gib=float(args.vram),
                env=os.environ,
                model_ref=spec.hf_id,
                port=int(args.port),
                cli_embed_weights=getattr(args, "embed_weights", None),
                cli_pin_budget_gb=getattr(args, "pin_budget_gb", None),
                cli_speculative_token_map=getattr(args, "speculative_token_map", None),
                pcie_gen=getattr(args, "pcie_gen", None),
            )
            full_pin_ok = plan.full_pin_ok
            fallback_lru_env = plan.fallback_lru_env
            fallback_lru_argv = plan.fallback_lru_argv
            fallback_lru_command = plan.fallback_lru_command
            warnings.append(
                "Static tier estimate (live host RAM not probed); run `python -m freetoken.cli probe --preset nemochonk-nano-95b` to validate live RAM headroom."
            )
            warnings.extend(plan.notes)
            warnings.extend(plan.blocking)
            env = {**plan.common_env, **plan.track1_env}
            if spec.default_predictor_file:
                env.setdefault("FREETOKEN_SPEC_PREDICTOR", "auto")
            extra_nemo_flags = [
                "--memory-ratio", f"{plan.memory_ratio:.2f}",
                "--num-pages", str(plan.num_pages),
                "--max-seq-len-override", str(plan.max_seq_len),
                "--max-prefill-length", str(plan.max_prefill_length),
                "--embed-weights", plan.embed_weights,
                "--moe-hybrid-max-fetch", str(plan.max_fetch),
                *(["--moe-cache-auto"] if plan.moe_cache_auto else ["--moe-cache-size", str(plan.moe_cache_size)]),
                *(["--speculative-token-map", plan.speculative_token_map] if plan.speculative_token_map else []),
            ]
            nemo_drop_tmap = plan.speculative_token_map is None
        else:
            env = dict(spec.default_env)
            if getattr(tier, "extra_env", None):
                env.update(tier.extra_env)
            if spec.default_predictor_file:
                env.setdefault("FREETOKEN_SPEC_PREDICTOR", "auto")
            if spec.default_accept_head_file:
                env.setdefault("FREETOKEN_SPEC_ACCEPT_HEAD", "auto")
            extra_nemo_flags = []
            nemo_drop_tmap = False
        collect_list = [c.strip() for c in args.collect.split(",") if c.strip()] if args.collect else []
        if collect_list:
            selected, trace_warnings = reg.validate_trace_selection(spec, collect_list)
            warnings.extend(trace_warnings)
            rec_dir = args.record_dir or str(Path(args.state_dir) / f"traces_{spec.key}")
            if any(t.name in ("routing", "accept") for t in selected):
                env["FREETOKEN_SPEC_RECORD_DIR"] = str(Path(rec_dir) / "requests")
        elif args.record_dir:
            env["FREETOKEN_SPEC_RECORD_DIR"] = str(Path(args.record_dir) / "requests")
        base_spec_flags: list[str] = list(spec.default_cli_flags)
        if nemo_drop_tmap and "--speculative-token-map" in base_spec_flags:
            idx_tm = base_spec_flags.index("--speculative-token-map")
            del base_spec_flags[idx_tm : idx_tm + 2]
        flags = _merge_cli_flags(
            [
                "--model", spec.hf_id,
                "--host", "127.0.0.1", "--port", str(args.port),
                "--memory-ratio", str(tier.memory_ratio),
                "--num-pages", str(tier.num_pages),
                "--max-seq-len-override", str(tier.context_tokens),
            ],
            base_spec_flags,
            (() if spec.key == "nemochonk-nano-95b" else tier.extra_cli_flags),
            extra_nemo_flags,
        )
        out = {
            "status": "ok" if full_pin_ok else "insufficient_pin_budget",
            "plan_basis": plan_basis,
            "model": spec.key,
            "hf_id": spec.hf_id,
            "vram_tier_gb": tier.vram_gb,
            "tier_note": tier.note,
            "policies": spec.policy_summary,
            "collect_traces": collect_list,
            "warnings": warnings,
            "env": env if full_pin_ok else {},
            "server_flags": (" ".join(flags) if full_pin_ok else None),
            "fallback_lru_env": fallback_lru_env,
            "fallback_lru_argv": fallback_lru_argv,
            "fallback_lru_command": fallback_lru_command,
            "openai_client_config": {
                "baseURL": f"http://127.0.0.1:{args.port}/v1",
                "apiKey": "local-augur",
                "model": spec.hf_id,
            },
        }
        print(json.dumps(out, indent=2))
        return 0

    state = load_state(Path(args.state_dir))
    prof = PROFILES[args.profile]
    env = {
        "FREETOKEN_SPEC_PREDICTOR": prof.get("model", state["active_model"]),
        "FREETOKEN_SPEC_PREFETCH_THRESHOLD": prof["prefetch_threshold"],
        "FREETOKEN_SPEC_PREFETCH_LEAD": "1",
        "FREETOKEN_OVERLAP_RESIDENT": "1",
        "FREETOKEN_SPEC_EVICT_GLOBAL": "1",
        "FREETOKEN_SPEC_PREDICT_GRAPH": "1",
        "FREETOKEN_SPEC_AFTER_GRAPH": "1",
        "FREETOKEN_SPEC_CONF_STOP": prof["conf_stop"],
        "FREETOKEN_SPEC_TOKEN_GPU_TOPK": prof["token_gpu_topk"],
        "FREETOKEN_SPEC_HYBRID_3WAY": prof["hybrid_3way"],
        "FREETOKEN_SPEC_HYBRID_CPU_CAP": prof["hybrid_cpu_cap"],
        "FREETOKEN_SPEC_HYBRID_CPU_THRESH": prof["hybrid_cpu_thresh"],
    }
    if args.record_dir:
        env["FREETOKEN_SPEC_RECORD_DIR"] = str(Path(args.record_dir) / "requests")
    moe_flags = "--moe-strategy hybrid --moe-hybrid-max-fetch 8" if prof["hybrid_3way"] == "1" else "--moe-strategy offload"
    out = {
        "profile": args.profile,
        "description": prof["description"],
        "env": env,
        "server_flags": f"--embed-weights host {moe_flags} --spec-method dflash --spec-num-draft-tokens 7 --port {args.port}",
        "openai_client_config": {
            "baseURL": f"http://127.0.0.1:{args.port}/v1",
            "apiKey": "local-freetoken",
            "model": "Qwen/Qwen3.6-35B-A3B-FP8",
        },
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_sync_traces(args: argparse.Namespace) -> int:
    summary = sync_traces(Path(args.traces_dir), Path(args.state_dir) / "manifests", max_gb=args.max_gb, eval_fraction=args.eval_fraction, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    import torch

    sys.path.insert(0, str(ROOT / "analysis"))
    import train_engine_predictor as trainer
    import proto_arch_round2 as r2
    import train_sep_v10 as v10
    import train_sep_v11 as v11
    import exp_agent_specialization as exp

    state_dir = Path(args.state_dir)
    state = load_state(state_dir)
    base_path = Path(args.base_model or state["active_model"])
    train_manifest_dir = Path(args.train_dir) if args.train_dir else state_dir / "manifests/personal_train"
    out_model = Path(args.output) if args.output else state_dir / f"candidate_{int(time.time())}.pt"
    out_model.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    t0 = time.monotonic()
    saved_base = torch.load(base_path, map_location="cpu", weights_only=True)
    paths = trainer.load_requests({"trace_dirs": (train_manifest_dir,)})
    if len(paths) < 5:
        print(f"ERROR: need at least 5 training requests, found {len(paths)} in {train_manifest_dir}", flush=True)
        return 1

    cfg = {**v11.CONFIG}
    data = v11.load_light_train_data(paths, cfg, device)
    sel_count = max(1, len(paths) // 10)
    train_count = len(paths) - sel_count
    req_idx = data.request_of_step
    train_steps = torch.nonzero(req_idx < train_count).flatten()
    select_steps = torch.nonzero(req_idx >= train_count).flatten()
    data.build_token_table(train_steps, folds=0)

    torch.manual_seed(cfg["seed"])
    now_net = v10.NowNetV10(data.hidden.shape[-1], data.layers, data.experts, data.top_k, width=cfg["now_width"], num_heads=cfg["num_heads"], dropout=cfg["dropout"]).to(device)
    fut_net = v10.FutureNetV10(data.hidden.shape[-1], data.layers, data.experts, width=cfg["fut_width"], dropout=cfg["dropout"]).to(device)
    exp.load_weights_from_saved(now_net, fut_net, saved_base)

    if args.mode == "fast":
        ft_cfg = {**cfg, "learning_rate": 5e-4, "warmup_batches": 25, "max_epochs": args.epochs, "patience": 2, "learning_rate_drops": 0}
        for net in (now_net, fut_net):
            for name, p in net.named_parameters():
                p.requires_grad = any(k in name for k in ("head", "gate", "scale"))
    else:
        ft_cfg = {**cfg, "learning_rate": 2e-4, "warmup_batches": 50, "max_epochs": args.epochs, "patience": 2}

    info_now = r2.fit_single(now_net, "now", data, train_steps, select_steps, ft_cfg)
    info_fut = r2.fit_single(fut_net, "future", data, train_steps, select_steps, ft_cfg)
    exp.save_model(now_net, fut_net, data, out_model, cfg)
    dt = round(time.monotonic() - t0, 1)
    result = {
        "mode": args.mode,
        "base_model": str(base_path),
        "candidate_model": str(out_model),
        "train_requests": train_count,
        "select_requests": sel_count,
        "seconds": dt,
        "now": info_now,
        "fut": info_fut,
    }
    print(json.dumps(result, indent=2), flush=True)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    import torch

    sys.path.insert(0, str(ROOT / "analysis"))
    import train_engine_predictor as trainer
    import train_sep_v11 as v11

    state_dir = Path(args.state_dir)
    state = load_state(state_dir)
    active_path = Path(args.active_model or state["active_model"])
    cand_path = Path(args.candidate)
    eval_dir = Path(args.eval_dir) if args.eval_dir else state_dir / "manifests/personal_eval"

    device = torch.device("cuda")
    reqs = trainer.load_requests({"trace_dirs": (eval_dir,)})
    if len(reqs) < 2:
        print(f"ERROR: need at least 2 eval requests, found {len(reqs)} in {eval_dir}", flush=True)
        return 1
    slots = torch.load(reqs[0], weights_only=True, mmap=True)["geometry"]["slots"]
    d = trainer.Data(reqs, {**trainer.CONFIG, "store_target": False}, device, device)
    steps = torch.arange(d.steps, device=device)
    warm = min(2, max(0, len(reqs) - 2))
    counted = d.request_of_step >= warm

    saved_act = torch.load(active_path, map_location="cpu", weights_only=True)
    saved_cand = torch.load(cand_path, map_location="cpu", weights_only=True)
    r_act = v11.eval_saved_v10_model(saved_act, d, steps, counted, slots, device, topk=2048)
    r_cand = v11.eval_saved_v10_model(saved_cand, d, steps, counted, slots, device, topk=2048)

    ga, gc = r_act["replay"]["p65_glb"], r_cand["replay"]["p65_glb"]
    delta_all = gc["all"] - ga["all"]
    delta_dem = gc["demand"] - ga["demand"]
    # Safe promotion gate: candidate must strictly reduce blocking demand copies AND not increase total copies by > 0.5
    passed = (delta_dem <= -args.min_demand_drop) and (delta_all <= 0.5)
    promoted = False
    if passed and args.promote:
        state["active_model"] = str(cand_path)
        state.setdefault("history", []).append({
            "ts": int(time.time()),
            "promoted": str(cand_path),
            "replaced": str(active_path),
            "delta_demand": round(delta_dem, 2),
            "delta_all": round(delta_all, 2),
        })
        save_state(state_dir, state)
        promoted = True

    report = {
        "eval_dir": str(eval_dir),
        "eval_requests": len(reqs),
        "slots": slots,
        "before_active": {"model": str(active_path), "auc": round(r_act["auc"], 4), "demand": round(ga["demand"], 2), "prefetch": round(ga["prefetch"], 2), "all": round(ga["all"], 2)},
        "after_candidate": {"model": str(cand_path), "auc": round(r_cand["auc"], 4), "demand": round(gc["demand"], 2), "prefetch": round(gc["prefetch"], 2), "all": round(gc["all"], 2)},
        "delta": {"demand": round(delta_dem, 2), "all": round(delta_all, 2)},
        "gate_passed": passed,
        "promoted": promoted,
    }
    print(json.dumps(report, indent=2), flush=True)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    state = load_state(state_dir)
    for split in ("personal_train", "personal_eval"):
        mp = state_dir / "manifests" / split / "manifest.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            state[split] = {"requests": len(m["requests"]), "steps": sum(r["verify_steps"] for r in m["requests"])}
    print(json.dumps(state, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="freetoken-predictor", description="Self-improving local MoE route predictor CLI")
    p.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("models", help="List supported models, verified per-model policies, and VRAM tiers")
    pm.add_argument("--json", action="store_true")
    pm.set_defaults(func=cmd_models)

    ptr = sub.add_parser("traces", help="Show allowed trace collection types for a model")
    ptr.add_argument("--model", required=True, help="Model key or HF id (e.g. inkling2, qwen36)")
    ptr.add_argument("--json", action="store_true")
    ptr.set_defaults(func=cmd_traces)

    ps = sub.add_parser("serve-config", help="Print server & OpenAI client config for a model/VRAM tier or harness profile")
    ps.add_argument("--model", default="", help="Model key or HF id (e.g. inkling2, qwen36)")
    ps.add_argument("--vram", type=int, default=16, help="NVIDIA GPU VRAM in GB (8, 12, 16, 24, 32)")
    ps.add_argument("--embed-weights", choices=("host", "gpu"), default=None, help="Optional NemoChonk embedding placement override")
    ps.add_argument("--speculative-token-map", default=None, help="Optional NemoChonk draft vocab map override ('auto', path, 'hf://...', or 'none'/'off')")
    ps.add_argument("--pin-budget-gb", type=float, default=None, help="Optional explicit host pinned-RAM budget override in GiB (NemoChonk)")
    ps.add_argument("--pcie-gen", type=int, default=None, help="Optional PCIe link generation (e.g. 5 for RTX 5090 Gen5 defaults on NemoChonk)")
    ps.add_argument("--collect", default="", help="Comma-separated trace types to enable (see `traces --model <name>`)")
    ps.add_argument("--profile", choices=sorted(PROFILES), default="auto")
    ps.add_argument("--port", type=int, default=8000)
    ps.add_argument("--record-dir", default="")
    ps.set_defaults(func=cmd_serve_config)

    py = sub.add_parser("sync-traces", help="Enforce disk cap on trace shards & build 90/10 train/eval manifests")
    py.add_argument("traces_dir")
    py.add_argument("--max-gb", type=float, default=5.0)
    py.add_argument("--eval-fraction", type=float, default=0.10)
    py.add_argument("--dry-run", action="store_true")
    py.set_defaults(func=cmd_sync_traces)

    pt = sub.add_parser("tune", help="Fine-tune predictor on personal/harness traces")
    pt.add_argument("--base-model", default="")
    pt.add_argument("--train-dir", default="")
    pt.add_argument("--output", default="")
    pt.add_argument("--mode", choices=("fast", "full"), default="fast")
    pt.add_argument("--epochs", type=int, default=6)
    pt.set_defaults(func=cmd_tune)

    pb = sub.add_parser("bench", help="Evaluate before/after replay on held-out eval split & optionally promote")
    pb.add_argument("candidate")
    pb.add_argument("--active-model", default="")
    pb.add_argument("--eval-dir", default="")
    pb.add_argument("--min-demand-drop", type=float, default=0.5)
    pb.add_argument("--promote", action="store_true")
    pb.set_defaults(func=cmd_bench)

    pst = sub.add_parser("status", help="Show active model, trace counts, and promotion history")
    pst.set_defaults(func=cmd_status)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
