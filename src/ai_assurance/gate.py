"""Regression gate: decide whether a candidate is acceptable relative to a baseline."""

from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel, ConfigDict, Field

from ai_assurance.report import EvalReport


class GatePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_pass_rate_drop: float = Field(default=0.0, ge=0, le=1)
    max_error_rate_increase: float = Field(default=0.0, ge=0, le=1)
    min_pass_rate: dict[str, float] = Field(default_factory=dict)


class ScorerDelta(BaseModel):
    model_config = ConfigDict(frozen=True)

    scorer: str
    baseline: float
    candidate: float

    @property
    def delta(self) -> float:
        return self.candidate - self.baseline


class GateResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    violations: list[str]
    deltas: list[ScorerDelta]
    regressed_cases: dict[str, list[str]]
    fixed_cases: dict[str, list[str]]


def _majority_pass(report: EvalReport, scorer: str) -> dict[str, bool]:
    votes: dict[str, list[bool]] = defaultdict(list)
    for r in report.results:
        votes[r.case_id].append(r.passed[scorer])
    return {cid: sum(v) * 2 > len(v) for cid, v in votes.items()}


def compare(baseline: EvalReport, candidate: EvalReport, policy: GatePolicy) -> GateResult:
    if baseline.dataset != candidate.dataset:
        raise ValueError(
            f"reports are for different datasets: {baseline.dataset!r} vs {candidate.dataset!r}"
        )
    shared = [s for s in baseline.scorers if s in candidate.scorers]
    if not shared:
        raise ValueError("reports share no scorers")

    violations: list[str] = []
    deltas: list[ScorerDelta] = []
    regressed: dict[str, list[str]] = {}
    fixed: dict[str, list[str]] = {}

    for s in shared:
        b, c = baseline.summary[s].pass_rate, candidate.summary[s].pass_rate
        deltas.append(ScorerDelta(scorer=s, baseline=b, candidate=c))
        if b - c > policy.max_pass_rate_drop + 1e-12:
            violations.append(
                f"{s}: pass rate fell {b:.3f} -> {c:.3f} (allowed drop {policy.max_pass_rate_drop})"
            )
        bp, cp = _majority_pass(baseline, s), _majority_pass(candidate, s)
        common = sorted(set(bp) & set(cp))
        regressed[s] = [cid for cid in common if bp[cid] and not cp[cid]]
        fixed[s] = [cid for cid in common if not bp[cid] and cp[cid]]

    for s, floor in sorted(policy.min_pass_rate.items()):
        if s not in candidate.summary:
            violations.append(f"{s}: required scorer missing from candidate")
        elif candidate.summary[s].pass_rate < floor:
            violations.append(
                f"{s}: pass rate {candidate.summary[s].pass_rate:.3f} below floor {floor}"
            )

    err_increase = candidate.error_rate - baseline.error_rate
    if err_increase > policy.max_error_rate_increase + 1e-12:
        violations.append(
            f"error rate rose {baseline.error_rate:.3f} -> {candidate.error_rate:.3f}"
        )

    return GateResult(
        passed=not violations,
        violations=violations,
        deltas=deltas,
        regressed_cases=regressed,
        fixed_cases=fixed,
    )
