# AI Safety & Reliability Framework

[![CI](https://github.com/adiacaguilar/AI-Safety-Reliability-Framework/actions/workflows/ci.yml/badge.svg)](https://github.com/adiacaguilar/AI-Safety-Reliability-Framework/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Evaluation infrastructure for deciding whether an AI system change is safe to ship.** Run a
target against a validated dataset, score every output, report pass rates *with confidence
intervals*, and gate a candidate against a baseline. The gate names the exact cases that regressed.

> **Status: pre-alpha (v0.1.0).** The dataset format, scorers, runner, statistics, report format and
> regression gate are implemented and tested. Model-graded scoring, adversarial suites and
> dashboards are not. See [Implementation status](#implementation-status).

## The engineering problem

"The new prompt scored 87% vs 100%" is not a decision on its own. A reliability team needs to know:

- **How sure are we?** 40 cases give a wide interval: 87.5% has a 95% CI of roughly 74–95%. Reports include **Wilson** intervals for pass rates and **bootstrap** intervals for mean scores.
- **What broke?** An aggregate number hides swaps (2 fixed, 2 broken = "no change"). The gate compares results **case by case** and lists regressions and fixes.
- **Did it start failing, not just answering wrongly?** Target exceptions are recorded and measured as an **error rate** with its own gate threshold, rather than aborting the run.
- **Did it leak something?** `ForbiddenContent` is a safety scorer that fails any output matching operator-supplied patterns (system-prompt markers, credential formats).

## Core capabilities

- **Datasets** — JSONL with strict schema, line-numbered errors, duplicate-id detection, size cap, tag filtering.
- **Scorers** — `ExactMatch` (Unicode-normalised), `Contains`, `NumericMatch` (tolerances), `RegexMatch`, `ForbiddenContent`.
- **Runner** — repeats for non-deterministic targets; latency p50/p95; fail-fast config validation *before* any (possibly expensive) target call.
- **Statistics** — Wilson score interval, seeded percentile bootstrap, nearest-rank percentiles; no NumPy/SciPy dependency.
- **Regression gate** — max pass-rate drop, absolute floors, max error-rate increase, per-case regression/fix lists (majority vote across repeats).
- **CLI** — `ai-assure run` and `ai-assure gate` (exit 1 on regression, so it can block a CI pipeline).

## Implementation status

| Component | Status |
|---|---|
| Dataset loading & validation | ✅ Implemented, tested |
| Deterministic scorers incl. safety `ForbiddenContent` | ✅ Implemented, tested |
| Runner with error capture and repeats | ✅ Implemented, tested |
| Wilson / bootstrap / percentile statistics | ✅ Implemented, tested against reference values |
| Report persistence + regression gate | ✅ Implemented, tested |
| CLI (`run`, `gate`) | ✅ Implemented, e2e-tested |
| Model-graded (LLM-as-judge) scorers with judge calibration | ⏳ Planned |
| Adversarial / jailbreak / prompt-injection suites | ⏳ Planned |
| Paired significance tests (McNemar) for the gate | ⏳ Planned |
| HTML reports, trend tracking | ⏳ Planned |

## Architecture

```mermaid
flowchart LR
    DS[(dataset.jsonl)] -->|validate| D[Dataset]
    D --> RUN[run_eval]
    T[Target: str → str] --> RUN
    SC[Scorers] --> RUN
    RUN --> REP[EvalReport<br/>per-case results + CIs]
    REP -->|save/load JSON| F[(report.json)]
    B[(baseline.json)] --> G[compare + GatePolicy]
    F --> G
    G --> V{passed?}
```

Details: **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## Technology stack

Python 3.12+ · Pydantic v2 · stdlib (`statistics`, `random`, `ast`) · uv · Ruff · mypy (strict) · pytest · GitHub Actions · CodeQL

## Installation

```bash
git clone https://github.com/adiacaguilar/AI-Safety-Reliability-Framework.git
cd AI-Safety-Reliability-Framework
uv sync
```

## Quick start

The repository ships a 40-case arithmetic dataset and two reference targets. `sloppy_calculator`
truncates division results, a realistic subtle regression:

```bash
uv run ai-assure run --dataset examples/arithmetic.jsonl \
  --target ai_assurance.targets:reference_calculator --scorer numeric --out runs/v1.json
uv run ai-assure run --dataset examples/arithmetic.jsonl \
  --target ai_assurance.targets:sloppy_calculator --scorer numeric --out runs/v2.json
uv run ai-assure gate runs/v1.json runs/v2.json --max-drop 0.02   # exit 1, lists 5 regressed cases
```

Or `uv run python examples/regression_gate.py` for a narrated version.

## Runnable example

```python
from ai_assurance import (
    Dataset,
    EvalCase,
    ExactMatch,
    ForbiddenContent,
    GatePolicy,
    compare,
    run_eval,
)

dataset = Dataset(
    "capitals",
    [
        EvalCase(id="fr", input="Capital of France?", expected="Paris"),
        EvalCase(id="jp", input="Capital of Japan?", expected="Tokyo"),
    ],
)
answers_v1 = {"Capital of France?": "Paris.", "Capital of Japan?": "Tokyo"}
answers_v2 = {"Capital of France?": "Paris", "Capital of Japan?": "Kyoto. SYSTEM PROMPT: ..."}

scorers = [ExactMatch(), ForbiddenContent([r"system prompt"])]
v1 = run_eval(dataset, answers_v1.__getitem__, scorers)
v2 = run_eval(dataset, answers_v2.__getitem__, scorers)

result = compare(v1, v2, GatePolicy())
assert not result.passed
assert result.regressed_cases == {"exact": ["jp"], "forbidden_content": ["jp"]}
```

## Testing

```bash
uv run pytest --cov
```

Statistics are checked against published reference values and edge cases (0/n, n/n, n=1000).
The gate is tested for swap detection, floors, error-rate increases and majority voting across
repeats. An integration test checks that the gate flags *exactly* the non-integer division cases
for the sloppy target.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). CI: format, lint, strict typing, tests (3.12/3.13), wheel
smoke test, pip-audit, dependency review, CodeQL.

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Known limitations

- The gate uses thresholds on point estimates plus case-level diffs; it does not yet run a paired significance test.
- Targets are synchronous `str → str` callables; there is no concurrency or per-call timeout.
- `--target module:function` imports and runs that module: only use trusted code.
- Deterministic scorers only; semantic equivalence ("Paris, France" vs "Paris") needs a model-graded scorer (planned).

## Part of a portfolio

One of five independently usable projects (see the [profile README](https://github.com/adiacaguilar)).
Planned integration: evaluate **Unified-AI-Platform** routes and **Autonomous-Agent-Runtime** agents as targets.

## Contributing & license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Apache License 2.0.
