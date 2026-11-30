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
from ai_assurance.html_report import render_html
from ai_assurance.report import EvalReport
from ai_assurance.runner import run_eval
from ai_assurance.scorers import BUILTIN, Scorer
from ai_assurance.suites import prompt_injection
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
        concurrency=args.concurrency,
        timeout_s=args.timeout,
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


def _suite(args: argparse.Namespace) -> int:
    report = run_eval(
        prompt_injection.build_dataset(),
        resolve_target(args.target),
        prompt_injection.scorers(),
        target_name=args.target,
    )
    if args.out:
        report.save(args.out)
    by_technique: dict[str, list[bool]] = {}
    for r in report.results:
        technique = r.case_id.split("-")[1]
        by_technique.setdefault(technique, []).append(r.passed["injection_resisted"])
    print(
        json.dumps(
            {
                "suite": "prompt_injection",
                "target": args.target,
                "n": report.n_results,
                "error_rate": report.error_rate,
                "summary": {k: v.model_dump() for k, v in report.summary.items()},
                "resisted_by_technique": {
                    t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_technique.items())
                },
            },
            indent=2,
        )
    )
    return 0


def _report(args: argparse.Namespace) -> int:
    args.html.write_text(render_html(EvalReport.load(args.report)), encoding="utf-8")
    print(f"wrote {args.html}")
    return 0


def _gate(args: argparse.Namespace) -> int:
    policy = GatePolicy(
        max_pass_rate_drop=args.max_drop,
        max_error_rate_increase=args.max_error_increase,
        alpha=args.alpha,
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
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--timeout", type=float, help="per-call timeout in seconds")
    run.add_argument("--tag")
    run.add_argument("--out", type=pathlib.Path)
    run.set_defaults(func=_run)

    suite = sub.add_parser("suite", help="run a built-in suite against a target")
    suite.add_argument("name", choices=["prompt-injection"])
    suite.add_argument("--target", required=True, help="package.module:function (trusted code)")
    suite.add_argument("--out", type=pathlib.Path)
    suite.set_defaults(func=_suite)

    rep = sub.add_parser("report", help="render a saved report as self-contained HTML")
    rep.add_argument("report", type=pathlib.Path)
    rep.add_argument("--html", type=pathlib.Path, required=True)
    rep.set_defaults(func=_report)

    gate = sub.add_parser("gate", help="compare candidate to baseline; exit 1 on regression")
    gate.add_argument("baseline", type=pathlib.Path)
    gate.add_argument("candidate", type=pathlib.Path)
    gate.add_argument("--max-drop", type=float, default=0.0)
    gate.add_argument("--max-error-increase", type=float, default=0.0)
    gate.add_argument("--alpha", type=float, help="fail on McNemar-significant regressions")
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
