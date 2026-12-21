from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TextIO


def _print_help(file: TextIO) -> None:
    print(
        """usage: ft <command> [args]

Commands:
  serve       Start the FreeToken API server
  shell       Chat with a FreeToken server in the terminal
  ctl         Query and manage a running FreeToken server
  daemon      Run the FreeToken supervisor (persistent engine service)
  launch      Configure and launch an agent against a FreeToken server
  checkpoint  Convert an HF safetensors checkpoint to FTW
  bench       Run a benchmark ("bench bw" = CPU vs PCIe bandwidth, "bench serve" = API speed)
  probe       Inspect GPU/CPU/RAM/CUDA and print auto-configured Augur settings
  resolve     Resolve model spec and predictor selection for a model and opt-in profile

Use "ft <command> --help" for command-specific options.
Use "ft --version" to print the FreeToken version.""",
        file=file,
    )


def _run_serve(argv: list[str]) -> int:
    from freetoken.server import launch_server

    launch_server(argv=argv, prog="ft serve")
    return 0


def _run_shell(argv: list[str]) -> int:
    from freetoken.shell import main

    return main(argv, prog="ft shell")


def _run_launch(argv: list[str]) -> int:
    from freetoken.launch import main

    return main(argv, prog="ft launch")


def _run_checkpoint(argv: list[str]) -> int:
    from freetoken.checkpoint.__main__ import main

    return main(argv, prog="ft checkpoint")


def _run_ctl(argv: list[str]) -> int:
    from freetoken.control_cli import main

    return main(argv, prog="ft ctl")


def _run_daemon(argv: list[str]) -> int:
    from freetoken.daemon import main  # torch-free supervisor

    return main(argv, prog="ft daemon")


def _print_bench_help(file: TextIO) -> None:
    print(
        """usage: ft bench <subcommand> [args]

Subcommands:
  bw      Benchmark CPU vs PCIe bandwidth and pick the MoE backend (hybrid/offload)
  serve   Benchmark prefill / decode speed of a running ft serve through its API

Use "ft bench <subcommand> --help" for subcommand-specific options.""",
        file=file,
    )


def _run_bench(argv: list[str]) -> int:
    if not argv:
        _print_bench_help(sys.stderr)
        return 2
    sub = argv[0]
    if sub in {"-h", "--help"}:
        _print_bench_help(sys.stdout)
        return 0
    if sub == "bw":
        from freetoken.moe.benchbw import main

        return main(argv[1:], prog="ft bench bw")
    if sub == "serve":
        from freetoken.benchmark.serve import main

        return main(argv[1:], prog="ft bench serve")
    print(f"unknown ft bench subcommand: {sub}", file=sys.stderr)
    _print_bench_help(sys.stderr)
    return 2


def _run_probe(argv: list[str]) -> int:
    from freetoken.probe import main

    return main(argv, prog="ft probe")


def _run_resolve(argv: list[str]) -> int:
    import argparse
    import json
    import os

    from freetoken.moe.model_registry import (
        SUPPORTED_PROFILES,
        resolve_model_spec,
        resolve_profile,
    )

    ap = argparse.ArgumentParser(
        prog="ft resolve",
        description="Resolve model registry spec and predictor selection without loading weights.",
    )
    ap.add_argument("--model", required=True, help="Model key, HF repo ID, or local path")
    ap.add_argument(
        "--profile",
        choices=list(SUPPORTED_PROFILES),
        default=None,
        help="Opt-in workload profile ('default' or 'gnomon'; falls back to FREETOKEN_PROFILE, default 'default')",
    )
    ap.add_argument(
        "--predictor",
        default=None,
        help="Explicit predictor path/URI or 'auto' (overrides FREETOKEN_SPEC_PREDICTOR and --profile when explicit)",
    )
    ap.add_argument("--spec-algo", default=None, help="Optional speculative algorithm hint (e.g. mtp, dflash, dspark)")
    ap.add_argument("--expert-quant", default=None, help="Optional expert quantization hint (e.g. nvfp4, fp8_block)")
    ap.add_argument("--model-type", default=None, help="Optional runtime model_type hint (e.g. qwen4_exp)")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = ap.parse_args(argv)

    effective_profile = resolve_profile(args.profile)
    spec = resolve_model_spec(
        args.model,
        spec_algo=args.spec_algo,
        expert_quant=args.expert_quant,
        model_type=args.model_type,
    )
    raw_predictor = args.predictor if args.predictor is not None else os.environ.get("FREETOKEN_SPEC_PREDICTOR")
    predictor_spec = (raw_predictor or "").strip() or "auto"
    explicit_override = predictor_spec.lower() != "auto"
    if explicit_override:
        predictor_uri = predictor_spec
        predictor_file = predictor_spec
    else:
        predictor_file = spec.predictor_file_for_profile(effective_profile)
        predictor_uri = (
            f"hf://{spec.predictor_hf_repo}/{predictor_file}"
            if predictor_file and spec.predictor_hf_repo
            else ""
        )
    payload = {
        "model": spec.key,
        "hf_id": spec.hf_id,
        "profile": effective_profile,
        "predictor_hf_repo": spec.predictor_hf_repo,
        "predictor_file": predictor_file,
        "predictor": predictor_uri,
        "explicit_override": explicit_override,
    }
    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"model={payload['model']} profile={payload['profile']} predictor={payload['predictor']}")
    return 0


COMMANDS = {
    "serve": "_run_serve",
    "shell": "_run_shell",
    "ctl": "_run_ctl",
    "daemon": "_run_daemon",
    "launch": "_run_launch",
    "checkpoint": "_run_checkpoint",
    "bench": "_run_bench",
    "probe": "_run_probe",
    "resolve": "_run_resolve",
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _print_help(sys.stderr)
        return 2
    if args[0] in {"-h", "--help"}:
        _print_help(sys.stdout)
        return 0
    if args[0] in {"-V", "--version"}:
        from freetoken.version import __version__

        print(f"freetoken version {__version__}")
        return 0

    command = args[0]
    runner_name = COMMANDS.get(command)
    if runner_name is None:
        print(f"unknown ft command: {command}", file=sys.stderr)
        _print_help(sys.stderr)
        return 2

    runner = globals()[runner_name]
    return runner(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
