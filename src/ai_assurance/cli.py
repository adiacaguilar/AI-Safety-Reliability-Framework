"""Command-line entry point: ``ai-assure``."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from ai_assurance import __version__
from ai_assurance.dataset import Dataset
from ai_assurance.errors import AssuranceError
from ai_assurance.gate import GatePolicy, compare
from ai_assurance.report import EvalReport
from ai_assurance.runner import run_eval
from ai_assurance.scorers import BUILTIN, Scorer
from ai_assurance.targets import resolve_target


def _run(args: argparse.Namespace) -> int:
    dataset = Dataset.load_jsonl(args.dataset)
    if args.tag:
        dataset = dataset.filter(args.tag)
    scorers: list[Scorer] = [BUILTIN[name]() for name in args.scorer]
    report = run_eval(
        dataset,
        resolve_target(args.target),
        scorers,
        target_name=args.target,
        repeats=args.repeats,
    )
    if args.out:
        report.save(args.out)
    print(
        json.dumps(
            {
                "dataset": report.dataset,
                "target": report.target,
                "n": report.n_results,
                "error_rate": report.error_rate,
                "summary": {k: v.model_dump() for k, v in report.summary.items()},
            },
            indent=2,
        )
    )
    return 0


def _gate(args: argparse.Namespace) -> int:
    policy = GatePolicy(
        max_pass_rate_drop=args.max_drop,
        max_error_rate_increase=args.max_error_increase,
    )
    result = compare(EvalReport.load(args.baseline), EvalReport.load(args.candidate), policy)
    print(result.model_dump_json(indent=2))
    return 0 if result.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-assure", description="AI evaluation and gating")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="evaluate a target on a JSONL dataset")
    run.add_argument("--dataset", type=pathlib.Path, required=True)
    run.add_argument("--target", required=True, help="package.module:function (trusted code)")
    run.add_argument("--scorer", action="append", choices=sorted(BUILTIN), required=True)
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--tag")
    run.add_argument("--out", type=pathlib.Path)
    run.set_defaults(func=_run)

    gate = sub.add_parser("gate", help="compare candidate to baseline; exit 1 on regression")
    gate.add_argument("baseline", type=pathlib.Path)
    gate.add_argument("candidate", type=pathlib.Path)
    gate.add_argument("--max-drop", type=float, default=0.0)
    gate.add_argument("--max-error-increase", type=float, default=0.0)
    gate.set_defaults(func=_gate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code: int = args.func(args)
    except (AssuranceError, ValidationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
