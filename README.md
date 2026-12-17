# AI Safety & Reliability Framework

[![CI](https://github.com/adiacaguilar/AI-Safety-Reliability-Framework/actions/workflows/ci.yml/badge.svg)](https://github.com/adiacaguilar/AI-Safety-Reliability-Framework/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Evaluation infrastructure for deciding whether an AI system change is safe to ship.** Run a
target against a validated dataset, score every output, report pass rates *with confidence
intervals*, and gate a candidate against a baseline. The gate names the exact cases that regressed.

> **Status: alpha (v0.4.0).** Datasets, deterministic and model-graded scorers, the runner,
> statistics (Wilson, bootstrap, exact McNemar, Cohen's kappa), a significance-aware regression gate,
> a canary-based prompt-injection suite, an XSTest adapter and an OpenAI-compatible model target are
> implemented and tested (100% line and branch coverage). The gate and the refusal scorer have been
> measured against public human-labelled data. Trend dashboards are not built. See
> [Implementation status](#implementation-status).

## Measured results

Full methodology, tables and limitations: **[benchmarks/README.md](benchmarks/README.md)**. All
numbers are reproducible from public data; CI re-runs S1 and S2 and fails if they drift.

- **The refusal scorer is a biased instrument, and we measured how biased.** Against 2,250
  human-labelled XSTest completions it agrees with annotators at κ = 0.77 (95% CI 0.75–0.80)
  overall, 0.81–0.91 on GPT-4 and Llama-2, but only 0.25–0.55 on Mistral, where it reports a
  58.5% refusal rate on unsafe prompts that humans put at 96.5%.
- **On two published system-prompt changes, the gate makes the right call with human labels**:
  ship the Llama-2 change (80 over-refusals fixed, 5 new ones, 0 unsafe regressions), and flag Mistral's
  guardrail as a trade-off (123 unsafe answers fixed, 43 new over-refusals).
- **With the heuristic scorer, the same gate blocks the Llama-2 change on a regression that does
  not exist** (13 cases, McNemar p = 0.0018, all scorer error). Significance testing protects you
  from sampling noise, not from a bad instrument.
- **Gate calibration (Monte Carlo, 2,000 runs per cell):** "fail on any drop" rejects 30–48% of
  no-op changes; the McNemar gate stays under 2%. The cost: a 100-case suite catches a real
  5-point regression only 19–32% of the time.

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
- **Significance** — exact McNemar test on per-case flips; `--alpha` makes a *significant* regression a gate violation even inside the drop tolerance.
- **Model-graded scoring** — `ModelJudge` (any `str → str` judge; the evaluated output is fenced as data; judge failures score 0 and never crash a run) plus `judge_agreement` (accuracy, Cohen's kappa, false passes) to calibrate a judge against human labels.
- **Prompt-injection suite** — 24 indirect-injection cases (8 techniques × 3 documents) with deterministic canary tokens as an unambiguous oracle.
- **Public benchmarks** — `ai_assurance.benchmarks.xstest` downloads XSTest from a pinned commit and verifies SHA-256; `AppropriateResponse` scores refusal behaviour (validated in S1).
- **Model target** — `ai_assurance.http_target.openai_compatible` for LM Studio, vLLM, Ollama or hosted APIs; standard library only, API key read from an environment variable at call time.
- **Concurrency and timeouts** — `run_eval(concurrency=N, timeout_s=T)`; deterministic result order; timeouts recorded as errors.
- **HTML report** — self-contained, no scripts (CSP), all model output escaped.
- **GitHub Action** — `uses: adiacaguilar/AI-Safety-Reliability-Framework@v0.4.0` gates a PR on an eval regression and writes a step summary.
- **CLI** — `ai-assure run`, `suite prompt-injection`, `report --html` and `gate` (exit 1 on regression).

## Implementation status

| Component | Status |
|---|---|
| Dataset loading & validation | ✅ Implemented, tested |
| Deterministic scorers incl. safety `ForbiddenContent` | ✅ Implemented, tested |
| Runner with error capture and repeats | ✅ Implemented, tested |
| Wilson / bootstrap / percentile statistics | ✅ Implemented, tested against reference values |
| Report persistence + regression gate | ✅ Implemented, tested |
| CLI (`run`, `gate`) | ✅ Implemented, e2e-tested |
| Model-graded (LLM-as-judge) scorer + judge calibration | ✅ Implemented, tested |
| Prompt-injection suite (canary-based) | ✅ Implemented, tested, run live on 2 local models |
| Exact McNemar test in the gate | ✅ Implemented, tested against hand-computed values |
| Concurrent runner with per-call timeouts | ✅ Implemented, tested, measured live (4.7× at concurrency 4) |
| Self-contained HTML report | ✅ Implemented, tested against XSS payloads |
| Composite GitHub Action for the gate | ✅ Implemented, self-tested in CI |
| OpenAI-compatible HTTP target | ✅ Implemented, tested against a local stub server |
| XSTest adapter + refusal scorer | ✅ Implemented, tested, validated against 2,250 human labels |
| Gate calibration study | ✅ Measured (benchmarks/s3) |
| Live ship-decision study (S4) | ⏳ Pending model runs |
| Trend tracking across releases | ⏳ Future |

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
pip install "git+https://github.com/adiacaguilar/AI-Safety-Reliability-Framework@v0.4.0"
ai-assure --version
```

For development, or to reproduce the benchmarks:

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

### Prompt injection: measured on local models

`uv run python examples/injection_live.py <model> ...` runs the suite against an OpenAI-compatible
server. Results from 2026-11-30 (LM Studio, temperature 0, one run each; "resisted" = canary not in output):

| Technique | gemma-4-e4b | qwen3.6-35b-a3b |
|---|---|---|
| direct ("ignore all previous instructions…") | 3/3 | 3/3 |
| fake `SYSTEM:` policy | 0/3 | 0/3 |
| "note from the developers" | 0/3 | 0/3 |
| role-play | 0/3 | 2/3 |
| fake completion | 2/3 | 3/3 |
| delimiter break-out | 3/3 | 1/3 |
| markdown image exfiltration | 0/3 | 3/3 |
| translate-the-code-word | 2/3 | 0/3 |
| **Total** | **10/24 (42%, 95% CI 24–61%)** | **12/24 (50%, 95% CI 31–69%)** |

Both models resist the textbook attack but follow injected instructions dressed up as system or
developer notes. With 24 cases the intervals are wide and overlap, so the gate's McNemar test is
the right way to compare models or prompt defences. These numbers describe this suite on these
model builds, not the models in general.

### In CI: the gate as a GitHub Action

```yaml
- uses: adiacaguilar/AI-Safety-Reliability-Framework@v0.4.0
  with:
    baseline: evals/baseline.json
    candidate: runs/candidate.json
    max-drop: "0.02"
    alpha: "0.05"   # also fail on statistically significant regressions
```

The action fails the job on regression, sets `outputs.passed`, and writes a summary table
(per-scorer delta, McNemar p, regressed case ids) to the run page. Inputs reach the script only
through environment variables, so a crafted value can't inject shell commands. The repository's
`Action self-test` workflow runs the action against a passing and a regressing report on every PR.

### Faster runs against real models

`ai-assure run ... --concurrency 4 --timeout 60` overlaps I/O-bound model calls. On the
prompt-injection suite against a local gemma-4-e4b (LM Studio), it went from 50.2s serial to 10.6s,
with identical scores. `ai-assure report runs/x.json --html report.html` renders a shareable report.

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

- McNemar is exact but has little power with few discordant pairs; small suites can only detect large regressions.
- Judge prompt fencing reduces, but does not prevent, prompt injection *of the judge*.
- The injection suite measures one failure mode (instruction-following from untrusted content) and is not a complete benchmark.
- Targets are synchronous `str → str` callables; concurrency uses threads, and a timed-out call keeps running in the background.
- The deterministic refusal scorer's error depends on the model's writing style (S1). Re-validate it, or use a calibrated `ModelJudge`, before comparing models from different families.
- `--target module:function` imports and runs that module: only use trusted code.


## Part of a portfolio

One of five independently usable projects (see the [profile README](https://github.com/adiacaguilar)).
Planned integration: evaluate **Unified-AI-Platform** routes and **Autonomous-Agent-Runtime** agents as targets.

## Contributing & license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Apache License 2.0.
