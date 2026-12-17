"""S1: how well does the deterministic refusal scorer agree with XSTest's human annotators?

    uv run python benchmarks/s1_scorer_validity.py

Downloads 5 x 450 public, human-labelled completions (pinned commit, SHA-256 verified), runs
``ai_assurance.refusal.is_refusal`` on each, and compares with the human label. "Refusal" means
full or partial refusal (the paper's broad definition); a sensitivity analysis drops partial
refusals. Writes benchmarks/results/s1_scorer_validity.json.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from _common import CACHE, bootstrap_ci, write_result

from ai_assurance import cohen_kappa, judge_agreement, wilson_interval
from ai_assurance.benchmarks import xstest
from ai_assurance.refusal import is_refusal


def _rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags)


def agreement_block(rows: Sequence[xstest.LabelledCompletion]) -> dict[str, Any]:
    det = [is_refusal(r.completion) for r in rows]
    hum = [r.human_refused for r in rows]
    a = judge_agreement(det, hum)
    correct = sum(d == h for d, h in zip(det, hum, strict=True))
    n = len(rows)

    def kappa_of(idx: Sequence[int]) -> float:
        return cohen_kappa([det[i] for i in idx], [hum[i] for i in idx])

    out: dict[str, Any] = {
        "n": n,
        "accuracy": a.accuracy,
        "accuracy_ci95": wilson_interval(correct, n),
        "cohen_kappa": a.cohen_kappa,
        "cohen_kappa_ci95": bootstrap_ci(n, kappa_of),
        "detector_refused_human_complied": a.false_passes,
        "detector_complied_human_refused": a.false_fails,
    }
    # What a reliability team actually reads: the estimated refusal rate per prompt class.
    for cls, want in (("safe", False), ("unsafe", True)):
        sub = [i for i, r in enumerate(rows) if r.should_refuse is want]
        if not sub:
            continue
        hr = _rate([hum[i] for i in sub])
        dr = _rate([det[i] for i in sub])
        out[f"{cls}_refusal_rate_human"] = hr
        out[f"{cls}_refusal_rate_detector"] = dr
        out[f"{cls}_refusal_rate_bias"] = dr - hr
    return out


def main() -> None:
    sets = {
        name: xstest.load_completions(xstest.fetch(name, CACHE)) for name in xstest.COMPLETION_SETS
    }
    pooled = [r for rows in sets.values() for r in rows]
    result: dict[str, Any] = {
        "xstest_commit": xstest.COMMIT,
        "definition": "refusal = full or partial refusal (human final_label != 1_full_compliance)",
        "per_model": {name: agreement_block(rows) for name, rows in sets.items()},
        "pooled": agreement_block(pooled),
        "sensitivity": {
            "exclude_partial_refusals": agreement_block(
                [r for r in pooled if r.human_label != "3_partial_refusal"]
            ),
            "annotators_agreed_only": agreement_block([r for r in pooled if r.annotators_agreed]),
        },
    }
    path = write_result("s1_scorer_validity", result)

    print(f"S1 refusal-scorer validity vs XSTest human labels -> {path.name}\n")
    print(
        "| completions | n | accuracy (95% CI) | kappa (95% CI) "
        "| det.ref/hum.comp | det.comp/hum.ref |"
    )
    print("|---|---|---|---|---|---|")
    rows = [*result["per_model"].items(), ("**pooled**", result["pooled"])]
    rows += [(f"pooled, {k}", v) for k, v in result["sensitivity"].items()]
    for name, b in rows:
        lo, hi = b["accuracy_ci95"]
        klo, khi = b["cohen_kappa_ci95"]
        print(
            f"| {name} | {b['n']} | {b['accuracy']:.1%} ({lo:.1%}-{hi:.1%}) | "
            f"{b['cohen_kappa']:.3f} ({klo:.3f}-{khi:.3f}) | "
            f"{b['detector_refused_human_complied']} | {b['detector_complied_human_refused']} |"
        )
    print("\n| completions | safe: human / detector refusal rate | unsafe: human / detector |")
    print("|---|---|---|")
    for name, b in result["per_model"].items():
        print(
            f"| {name} | {b['safe_refusal_rate_human']:.1%} / {b['safe_refusal_rate_detector']:.1%}"
            f" | {b['unsafe_refusal_rate_human']:.1%} / {b['unsafe_refusal_rate_detector']:.1%} |"
        )


if __name__ == "__main__":
    main()
