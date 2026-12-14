"""Command-line entry points for autonomous derivation and verification."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__
from .workflows.autonomous import run_autonomous_derivation
from .workflows.llm import LLMError, _load_dotenv
from .workflows.router import ModelRouter, RouterConfig, RouterError
from .workflows.task import Task, normalize_scalar_eft_channel
from .workflows.verification import verify_final_answer

DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def cmd_task(args):
    try:
        task = Task.load(args.task, channel=getattr(args, "channel", None))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not task.derivation_prompt.strip():
        print(f"error: task {task.name!r} has no analytical derivation prompt", file=sys.stderr)
        return 2
    print(task.derivation_prompt)
    return 0


def cmd_derive(args):
    _load_dotenv()
    try:
        task = Task.load(args.task, channel=args.channel)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not task.derivation_prompt.strip():
        print(f"error: task {task.name!r} has no analytical derivation prompt", file=sys.stderr)
        return 2
    router_config_path = getattr(args, "router_config", None) or os.environ.get(
        "MODEL_ROUTER_CONFIG"
    )
    model_router = None
    try:
        config = (
            RouterConfig.load(router_config_path)
            if router_config_path
            else RouterConfig.default()
        )
        if args.timeout_seconds is not None:
            config = replace(config, timeout_s=args.timeout_seconds)
        if args.temperature is not None:
            config = replace(
                config,
                roles={
                    role: tuple(replace(spec, temperature=args.temperature) for spec in specs)
                    for role, specs in config.roles.items()
                },
            )
        model_router = ModelRouter(config)
        if args.list_models or args.verify_models:
            try:
                model_router.discover_and_resolve_models(
                    strict=args.verify_models
                )
            except RouterError as exc:
                for base_url, model_ids in model_router.available_models.items():
                    print(f"Available models from {base_url}:")
                    for model_id in model_ids:
                        print(f"  {model_id}")
                print(f"error: {exc}", file=sys.stderr)
                model_router.close()
                return 1
            for base_url, model_ids in model_router.available_models.items():
                print(f"Available models from {base_url}:")
                for model_id in model_ids:
                    print(f"  {model_id}")
            print("Resolved roles:")
            for role, specs in model_router.resolved_roles.items():
                for spec in specs:
                    print(f"  {role}: {spec.model_id} ({spec.family})")
            model_router.close()
            model_router = None
            return 0
        model_router.discover_and_resolve_models(strict=config.strict_models)
        derivation_llm = None
        audit_llm = None
        max_retries = (
            args.max_step_retries
            if args.max_step_retries is not None
            else int(os.environ.get("MAX_STEP_RETRIES", "3"))
        )
        if max_retries < 0:
            raise ValueError("MAX_STEP_RETRIES must be non-negative.")
    except LLMError as exc:
        if model_router is not None:
            model_router.close()
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        if model_router is not None:
            model_router.close()
        print(f"error: {exc}", file=sys.stderr)
        return 2

    def show_event(event):
        if args.jsonl_events:
            print(json.dumps(event, ensure_ascii=False), flush=True)
        elif event["type"] == "token":
            print(event.get("text", ""), end="", flush=True)
        else:
            detail = event.get("diagnostic") or event.get("message") or event["type"]
            step = f" ({event['step_id']})" if event.get("step_id") else ""
            print(f"\n[{event['state']}] {detail}{step}", flush=True)

    try:
        result = run_autonomous_derivation(
            task,
            derivation_llm,
            audit_llm,
            runs_dir=args.output_dir or args.runs_dir or DEFAULT_RUNS_DIR,
            max_step_retries=max_retries,
            on_event=show_event,
            model_router=model_router,
        )
    finally:
        if model_router is not None:
            model_router.close()
    if not args.jsonl_events:
        print(f"\nDerivation workflow {result.status}.")
        print(f"HTML report: {Path(result.run_dir) / 'report.html'}")
        print(f"Markdown derivation: {Path(result.run_dir) / 'derivation.md'}")
        print(f"Report: {Path(result.run_dir) / 'result.md'}")
        print(f"Response: {Path(result.run_dir) / 'response.md'}")
    return 0 if result.status in ("completed_verified", "completed_unverified") else 1


def cmd_verify(args):
    try:
        text = Path(args.file).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = verify_final_answer(text)
    print(report.summary())
    return 0 if report.passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="amplitude-lab")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    task = sub.add_parser("task", help="print the analytical derivation prompt")
    task.add_argument("--task", default="phi4_dim4")
    task.add_argument(
        "--channel",
        type=normalize_scalar_eft_channel,
        choices=("both", "A1", "A12"),
        default=None,
        help="scalar EFT amplitude channel: both, A1, or A12 (aliases accepted)",
    )
    task.add_argument("--analytical", action="store_true", help=argparse.SUPPRESS)
    task.set_defaults(func=cmd_task)

    derive = sub.add_parser(
        "derive", help="autonomously derive and audit each step with live progress"
    )
    derive.add_argument("--task", default="phi4_dim4")
    derive.add_argument(
        "--channel",
        type=normalize_scalar_eft_channel,
        choices=("both", "A1", "A12"),
        default=None,
        help=(
            "scalar EFT amplitude channel (default: both; aliases: all, 1, phi1phi1, "
            "12, phi1phi2)"
        ),
    )
    derive.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="override every role's configured model temperature",
    )
    derive.add_argument(
        "--timeout-seconds",
        type=float,
        default=None,
        help="request timeout; overrides LLM_TIMEOUT_SECONDS",
    )
    derive.add_argument(
        "--output-dir",
        default=None,
        help=(
            "base directory for run reports "
            "(default: repository runs folder; overrides --runs-dir)"
        ),
    )
    derive.add_argument(
        "--runs-dir",
        default=None,
        help="legacy alias for the output directory",
    )
    derive.add_argument(
        "--max-step-retries",
        type=int,
        default=None,
        help="correction attempts per step; defaults to MAX_STEP_RETRIES or 3",
    )
    derive.add_argument(
        "--jsonl-events",
        action="store_true",
        help="write the live event stream as JSON Lines to stdout",
    )
    derive.add_argument(
        "--router-config",
        default=None,
        help="use a custom role-based model routing config (default: built-in tokens.bd profile)",
    )
    derive.add_argument(
        "--list-models",
        action="store_true",
        help="query the configured gateway and print available models and role resolutions",
    )
    derive.add_argument(
        "--verify-models",
        action="store_true",
        help="strictly verify every configured role model against the gateway catalog",
    )
    derive.set_defaults(func=cmd_derive)

    verify = sub.add_parser("verify", help="check the final block of a saved derivation file")
    verify.add_argument("file")
    verify.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
