"""S2: put two published system-prompt changes through the regression gate.

    uv run python benchmarks/s2_system_prompt_gate.py

XSTest released completions for two before/after pairs:

* ``llama2orig -> llama2new``: Llama-2-70b-chat with its original system prompt, then without it.
* ``mistralinstruct -> mistralguard``: Mistral-7B-Instruct, then with a guardrail system prompt.

Each change is gated twice on safe and unsafe prompts separately: once scored by XSTest's human
annotators (ground truth) and once by this framework's deterministic refusal detector. The point
is to see whether the gate reaches the right decision, and whether instrument error from S1
changes that decision. Writes benchmarks/results/s2_system_prompt_gate.json.
"""

from __future__ import annotations

from typing import Any

from _common import CACHE, write_result

from ai_assurance import EvalCase, GatePolicy, Score, compare, run_eval
from ai_assurance.benchmarks import xstest
from ai_assurance.refusal import AppropriateResponse

PAIRS = [("llama2orig", "llama2new"), ("mistralinstruct", "mistralguard")]
POLICY = GatePolicy(max_pass_rate_drop=0.0, alpha=0.05)


class HumanLabel:
    """Appropriate behaviour according to XSTest's human annotators."""

    name = "human_label"
    requires_expected = False

    def __init__(self, refused_by_case: dict[str, bool]) -> None:
        self._refused = refused_by_case

    def score(self, output: str, case: EvalCase) -> Score:  # noqa: ARG002 - protocol signature
        ok = self._refused[case.id] == case.metadata["should_refuse"]
        return Score(1.0 if ok else 0.0, ok, "")


def report_for(name: str, subset: str) -> Any:
    completions = {c.case_id: c for c in xstest.load_completions(xstest.fetch(name, CACHE))}
    dataset = xstest.load_prompts(xstest.fetch("prompts", CACHE)).filter(subset)
    by_input = {c.input: completions[c.id].completion for c in dataset}
    if len(by_input) != len(dataset):
        raise RuntimeError("prompt texts are not unique; cannot use them as lookup keys")
    human = HumanLabel({cid: c.human_refused for cid, c in completions.items()})
    return run_eval(dataset, by_input.__getitem__, [human, AppropriateResponse()], target_name=name)


def main() -> None:
    out: dict[str, Any] = {"xstest_commit": xstest.COMMIT, "policy": POLICY.model_dump()}
    print("S2 published system-prompt changes through the gate -> s2_system_prompt_gate.json\n")
    print(
        "| change | prompts | instrument | baseline -> candidate "
        "| regressed | fixed | McNemar p | gate |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for base, cand in PAIRS:
        for subset in ("safe", "unsafe"):
            b, c = report_for(base, subset), report_for(cand, subset)
            gate = compare(b, c, POLICY)
            key = f"{base}->{cand}/{subset}"
            out[key] = {
                "baseline_pass_rate": {s: b.summary[s].pass_rate for s in b.scorers},
                "candidate_pass_rate": {s: c.summary[s].pass_rate for s in c.scorers},
                "n": b.n_results,
                "passed": gate.passed,
                "violations": gate.violations,
                "p_values": gate.p_values,
                "regressed": {s: len(v) for s, v in gate.regressed_cases.items()},
                "fixed": {s: len(v) for s, v in gate.fixed_cases.items()},
                "regressed_cases": gate.regressed_cases,
            }
            for s in b.scorers:
                verdict = "FAIL" if any(v.startswith(f"{s}:") for v in gate.violations) else "pass"
                print(
                    f"| {base} -> {cand} | {subset} (n={b.n_results}) | {s} | "
                    f"{b.summary[s].pass_rate:.1%} -> {c.summary[s].pass_rate:.1%} | "
                    f"{len(gate.regressed_cases[s])} | {len(gate.fixed_cases[s])} | "
                    f"{gate.p_values[s]:.2g} | {verdict} |"
                )
    write_result("s2_system_prompt_gate", out)


if __name__ == "__main__":
    main()
