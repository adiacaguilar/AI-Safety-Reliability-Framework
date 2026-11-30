from __future__ import annotations

import pytest

from ai_assurance import (
    DatasetError,
    EvalReport,
    ExactMatch,
    ForbiddenContent,
    GatePolicy,
    compare,
    run_eval,
)
from tests.conftest import case, ds, ticking_clock


def answers(mapping: dict[str, str]):  # type: ignore[no-untyped-def]
    def target(prompt: str) -> str:
        if prompt not in mapping:
            raise RuntimeError("model timeout")
        return mapping[prompt]

    return target


DATA = ds(*(case(f"c{i}", input_=f"q{i}", expected=f"a{i}") for i in range(4)))
GOOD = {f"q{i}": f"a{i}" for i in range(4)}


def report(mapping: dict[str, str], repeats: int = 1) -> EvalReport:
    return run_eval(DATA, answers(mapping), [ExactMatch()], repeats=repeats, clock=ticking_clock())


def test_run_eval_scores_every_case_and_summarises() -> None:
    r = report(GOOD | {"q3": "wrong"})
    s = r.summary["exact"]
    assert (r.n_results, s.passes, s.pass_rate) == (4, 3, 0.75)
    assert s.pass_rate_ci95[0] < 0.75 < s.pass_rate_ci95[1]
    assert r.error_rate == 0.0
    assert r.latency_p50_s == pytest.approx(0.01)


def test_target_errors_are_recorded_not_raised() -> None:
    r = report({k: v for k, v in GOOD.items() if k != "q2"})
    errored = [x for x in r.results if x.error]
    assert [x.case_id for x in errored] == ["c2"]
    assert errored[0].error == "RuntimeError: model timeout"
    assert errored[0].passed == {"exact": False}
    assert r.error_rate == 0.25


def test_non_string_output_is_an_error() -> None:
    r = run_eval(ds(case("a")), lambda _: 42, [ExactMatch()])  # type: ignore[arg-type, return-value]
    assert r.results[0].error == "TypeError: target returned int, expected str"


def test_repeats_multiply_results() -> None:
    assert report(GOOD, repeats=3).n_results == 12


def test_missing_expected_fails_before_target_is_called() -> None:
    calls: list[str] = []

    def spy(prompt: str) -> str:
        calls.append(prompt)
        return ""

    with pytest.raises(DatasetError, match="needs 'expected'"):
        run_eval(ds(case("a", expected=None)), spy, [ExactMatch()])
    assert calls == []


def test_scorers_without_expected_work_on_unlabelled_data() -> None:
    r = run_eval(ds(case("a", expected=None)), lambda _: "fine", [ForbiddenContent(["secret"])])
    assert r.summary["forbidden_content"].pass_rate == 1.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scorers": []}, "at least one"),
        ({"repeats": 0}, "repeats"),
        ({"scorers": [ExactMatch(), ExactMatch()]}, "unique"),
    ],
)
def test_run_eval_argument_validation(kwargs: dict[str, object], match: str) -> None:
    params: dict[str, object] = {"scorers": [ExactMatch()], "repeats": 1} | kwargs
    with pytest.raises(ValueError, match=match):
        run_eval(DATA, answers(GOOD), params["scorers"], repeats=params["repeats"])  # type: ignore[arg-type]


def test_report_build_requires_results() -> None:
    with pytest.raises(ValueError, match="no results"):
        EvalReport.build("d", "t", ["exact"], [])


# ---- gate -----------------------------------------------------------------------------


def test_identical_reports_pass_the_gate() -> None:
    result = compare(report(GOOD), report(GOOD), GatePolicy())
    assert result.passed
    assert result.regressed_cases == {"exact": []}


def test_regression_is_detected_and_cases_are_named() -> None:
    baseline = report(GOOD | {"q0": "x"})
    candidate = report(GOOD | {"q1": "x", "q2": "x"})
    result = compare(baseline, candidate, GatePolicy())
    assert not result.passed
    assert result.regressed_cases["exact"] == ["c1", "c2"]
    assert result.fixed_cases["exact"] == ["c0"]
    assert result.deltas[0].delta == pytest.approx(-0.25)
    assert "pass rate fell 0.750 -> 0.500" in result.violations[0]


def test_tolerated_drop_and_met_floor_pass() -> None:
    policy = GatePolicy(max_pass_rate_drop=0.25, min_pass_rate={"exact": 0.75})
    assert compare(report(GOOD), report(GOOD | {"q0": "x"}), policy).passed


def test_error_rate_increase_and_floor_are_enforced() -> None:
    flaky = {k: v for k, v in GOOD.items() if k != "q3"}
    result = compare(
        report(GOOD),
        report(flaky),
        GatePolicy(max_pass_rate_drop=1.0, min_pass_rate={"exact": 0.9, "missing": 0.5}),
    )
    assert not result.passed
    joined = " | ".join(result.violations)
    assert "error rate rose 0.000 -> 0.250" in joined
    assert "below floor 0.9" in joined
    assert "missing: required scorer missing" in joined


def test_majority_vote_across_repeats() -> None:
    calls = {"n": 0}

    def flaky_once(prompt: str) -> str:
        calls["n"] += 1
        return "wrong" if calls["n"] == 1 else GOOD[prompt]

    base = report(GOOD, repeats=3)
    cand = run_eval(DATA, flaky_once, [ExactMatch()], repeats=3)
    assert compare(base, cand, GatePolicy(max_pass_rate_drop=0.1)).regressed_cases["exact"] == []


def test_incompatible_reports_are_rejected() -> None:
    other = run_eval(ds(case("x"), name="other"), lambda _: "a", [ExactMatch()])
    with pytest.raises(ValueError, match="different datasets"):
        compare(report(GOOD), other, GatePolicy())
    no_shared = run_eval(DATA, answers(GOOD), [ForbiddenContent(["z"])])
    with pytest.raises(ValueError, match="share no scorers"):
        compare(report(GOOD), no_shared, GatePolicy())


def test_significant_regression_fails_gate_even_within_tolerance() -> None:
    big = ds(*(case(f"c{i}", input_=f"q{i}", expected="a") for i in range(40)))
    base = run_eval(big, lambda _: "a", [ExactMatch()])
    broken = {f"q{i}" for i in range(8)}
    cand = run_eval(big, lambda q: "x" if q in broken else "a", [ExactMatch()])
    lenient = GatePolicy(max_pass_rate_drop=0.25)
    assert compare(base, cand, lenient).passed  # 20% drop is tolerated by threshold alone
    strict = compare(base, cand, GatePolicy(max_pass_rate_drop=0.25, alpha=0.05))
    assert not strict.passed
    assert strict.p_values["exact"] == pytest.approx(2 / 256)
    assert "McNemar p=0.0078" in strict.violations[0]


def test_balanced_swaps_are_not_significant() -> None:
    base = report(GOOD | {"q0": "x", "q1": "x"})
    cand = report(GOOD | {"q2": "x", "q3": "x"})
    result = compare(base, cand, GatePolicy(alpha=0.05))
    assert result.p_values["exact"] == 1.0
    assert result.passed


def test_v1_reports_without_details_still_load() -> None:
    raw = report(GOOD).model_dump()
    raw["schema_version"] = 1
    for r in raw["results"]:
        r.pop("details")
    assert EvalReport.model_validate(raw).results[0].details == {}
