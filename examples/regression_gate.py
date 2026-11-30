"""Evaluate two versions of a target and gate the candidate against the baseline.

uv run python examples/regression_gate.py
"""

import pathlib

from ai_assurance import Dataset, GatePolicy, NumericMatch, compare, run_eval
from ai_assurance.targets import reference_calculator, sloppy_calculator

dataset = Dataset.load_jsonl(pathlib.Path(__file__).with_name("arithmetic.jsonl"))
scorers = [NumericMatch()]

baseline = run_eval(dataset, reference_calculator, scorers, target_name="v1")
candidate = run_eval(dataset, sloppy_calculator, scorers, target_name="v2")

for report in (baseline, candidate):
    s = report.summary["numeric"]
    lo, hi = s.pass_rate_ci95
    print(f"{report.target}: pass rate {s.pass_rate:.1%}  (95% CI {lo:.1%} - {hi:.1%}, n={s.n})")

result = compare(baseline, candidate, GatePolicy(max_pass_rate_drop=0.02))
print(f"\ngate passed: {result.passed}")
for violation in result.violations:
    print(f"  violation: {violation}")
print(f"  regressed cases: {result.regressed_cases['numeric']}")
