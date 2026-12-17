"""S3: how often does the gate raise a false alarm, and how much regression can it detect?

    uv run python benchmarks/s3_gate_calibration.py [--sims 2000]

Monte Carlo study that drives the real ``ai_assurance.compare`` with synthetic reports.

Noise model (a re-run of the same non-deterministic system): each case is either stable (always
passes or always fails, 80% pass rate) or flip-prone (passes with probability 0.5 on every run).
Baseline and candidate are sampled independently. Under H0 the candidate is the same system;
under H1 each candidate pass is additionally turned into a failure with probability chosen so the
expected pass rate drops by ``delta`` percentage points.

Gate rules compared:
  naive       fail on any pass-rate drop (max_pass_rate_drop=0, no significance test)
  tolerance   fail on a drop above 2 points (max_pass_rate_drop=0.02)
  mcnemar     fail only on a significant case-level regression (alpha=0.05)
Writes benchmarks/results/s3_gate_calibration.json.
"""

from __future__ import annotations

import argparse
import random
from typing import Any

from _common import write_result

from ai_assurance import CaseResult, EvalReport, GatePolicy, ScorerSummary, compare

BASE_PASS = 0.8
RULES = {
    "naive": GatePolicy(max_pass_rate_drop=0.0),
    "tolerance": GatePolicy(max_pass_rate_drop=0.02),
    "mcnemar": GatePolicy(max_pass_rate_drop=1.0, alpha=0.05),
}
SIZES = (50, 100, 250, 450, 1000)
FLIP_FRACTIONS = (0.05, 0.20)
DELTAS = (0.0, 0.02, 0.05, 0.10)


def _report(passes: list[bool]) -> EvalReport:
    """Minimal report with exactly the fields ``compare`` reads (skips bootstrap CIs)."""
    n = len(passes)
    results = [
        CaseResult.model_construct(
            case_id=str(i), repeat=0, output="", error=None, latency_s=0.0,
            scores={"s": float(p)}, passed={"s": p}, details={},
        )
        for i, p in enumerate(passes)
    ]  # fmt: skip
    k = sum(passes)
    summary = ScorerSummary.model_construct(
        n=n, passes=k, pass_rate=k / n, pass_rate_ci95=(0.0, 1.0),
        mean_score=k / n, mean_score_ci95=(0.0, 1.0),
    )  # fmt: skip
    return EvalReport.model_construct(
        schema_version=2, dataset="sim", target="t", scorers=["s"], n_results=n,
        error_rate=0.0, latency_p50_s=0.0, latency_p95_s=0.0, summary={"s": summary},
        results=results,
    )  # fmt: skip


def simulate(n: int, flip: float, delta: float, sims: int, rng: random.Random) -> dict[str, float]:
    fails = dict.fromkeys(RULES, 0)
    for _ in range(sims):
        probs = [0.5 if rng.random() < flip else float(rng.random() < BASE_PASS) for _ in range(n)]
        mean = sum(probs) / n
        degrade = min(1.0, delta / mean) if mean > 0 else 0.0
        base = [rng.random() < q for q in probs]
        cand = [rng.random() < q and rng.random() >= degrade for q in probs]
        b, c = _report(base), _report(cand)
        for name, policy in RULES.items():
            fails[name] += not compare(b, c, policy).passed
    return {name: k / sims for name, k in fails.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)  # noqa: S311 - simulation
    cells: list[dict[str, Any]] = []
    for flip in FLIP_FRACTIONS:
        for delta in DELTAS:
            for n in SIZES:
                rates = simulate(n, flip, delta, args.sims, rng)
                cells.append({"flip_fraction": flip, "delta": delta, "n": n, "fail_rate": rates})
    payload: dict[str, Any] = {
        "sims_per_cell": args.sims,
        "seed": args.seed,
        "base_pass_rate": BASE_PASS,
        "rules": {k: v.model_dump() for k, v in RULES.items()},
        "cells": cells,
    }
    write_result("s3_gate_calibration", payload)

    print(f"S3 gate calibration ({args.sims} simulations per cell) -> s3_gate_calibration.json")
    for flip in FLIP_FRACTIONS:
        print(f"\nflip-prone cases: {flip:.0%}. Cells show how often the gate FAILS the change.")
        print("| true drop | rule | " + " | ".join(f"n={n}" for n in SIZES) + " |")
        print("|---|---|" + "---|" * len(SIZES))
        for delta in DELTAS:
            for rule in RULES:
                row = [
                    c["fail_rate"][rule]
                    for c in cells
                    if c["flip_fraction"] == flip and c["delta"] == delta
                ]
                label = "none (H0)" if delta == 0 else f"{delta:.0%}"
                print(f"| {label} | {rule} | " + " | ".join(f"{r:.1%}" for r in row) + " |")


if __name__ == "__main__":
    main()
