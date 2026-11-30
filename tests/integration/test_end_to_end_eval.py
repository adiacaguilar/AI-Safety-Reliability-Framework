"""Dataset file → runner → report on disk → gate, using the bundled example dataset."""

import pathlib

from ai_assurance import Dataset, EvalReport, GatePolicy, NumericMatch, compare, run_eval
from ai_assurance.targets import reference_calculator, sloppy_calculator

EXAMPLE = pathlib.Path(__file__).resolve().parents[2] / "examples" / "arithmetic.jsonl"


def test_reference_target_scores_perfectly_and_round_trips(tmp_path: pathlib.Path) -> None:
    dataset = Dataset.load_jsonl(EXAMPLE)
    report = run_eval(dataset, reference_calculator, [NumericMatch()], target_name="ref")
    assert len(dataset) == 40
    assert report.summary["numeric"].pass_rate == 1.0
    path = tmp_path / "reports" / "ref.json"
    report.save(path)
    assert EvalReport.load(path) == report


def test_gate_catches_the_division_regression() -> None:
    dataset = Dataset.load_jsonl(EXAMPLE)
    baseline = run_eval(dataset, reference_calculator, [NumericMatch()])
    candidate = run_eval(dataset, sloppy_calculator, [NumericMatch()])
    result = compare(baseline, candidate, GatePolicy(max_pass_rate_drop=0.05))
    assert not result.passed
    regressed = set(result.regressed_cases["numeric"])
    div_ids = {c.id for c in dataset.filter("div") if "." in (c.expected or "")}
    assert regressed == div_ids
    assert regressed  # the dataset must actually exercise the bug
