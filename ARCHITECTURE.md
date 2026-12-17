# Architecture — AI Safety & Reliability Framework

> Describes the implementation at **v0.4.0**. Sections marked *Planned* are not implemented.

## 1. Purpose and scope

A library and CLI to (1) evaluate any `str → str` target on a dataset, (2) summarise results with
uncertainty, and (3) gate releases on regressions. The framework is model-agnostic: a target can
wrap an API call, an agent run or a deterministic function.

## 2. Components

| Module | Responsibility |
|---|---|
| `dataset.py` | `EvalCase`, `Dataset`; JSONL parsing with line-numbered errors, size cap, duplicate detection, tag filters |
| `scorers.py` | `Scorer` protocol; `ExactMatch`, `Contains`, `NumericMatch`, `RegexMatch`, `ForbiddenContent` |
| `runner.py` | `run_eval`: config pre-validation, repeats, error capture, latency measurement |
| `stats.py` | `wilson_interval`, `bootstrap_mean_ci`, `percentile` |
| `report.py` | `CaseResult`, `ScorerSummary`, `EvalReport` (versioned JSON schema) |
| `gate.py` | `GatePolicy`, `compare`, `GateResult` |
| `judge.py` | `ModelJudge` scorer, verdict parsing, `judge_agreement` calibration |
| `suites/prompt_injection.py` | Canary-based indirect-injection dataset, scorers and reference targets |
| `html_report.py` | Self-contained HTML rendering; every value escaped; no-script CSP |
| `action.yml` (repo root) | Composite GitHub Action wrapping `ai-assure gate` |
| `targets.py` | `module:function` resolution; reference targets (restricted-AST calculator) |
| `cli.py` | `ai-assure run | gate` |

Dependency direction: `cli → {runner, gate, targets} → report → stats`; `runner → scorers → dataset`; `errors` is a leaf.

## 3. Evaluation flow

```mermaid
sequenceDiagram
    participant C as Caller / CLI
    participant R as run_eval
    participant T as Target
    participant S as Scorers
    C->>R: dataset, target, scorers, repeats
    R->>R: validate: scorers unique, expected present where required
    loop repeat × case
        R->>T: target(case.input)
        alt returns str
            R->>S: score(output, case) for each scorer
        else raises / non-str
            R->>R: record error, all scorers = fail
        end
    end
    R->>R: EvalReport.build → Wilson CI, bootstrap CI, error rate, p50/p95
    R-->>C: EvalReport
```

## 4. Gate semantics

```mermaid
flowchart TD
    A[baseline, candidate, policy] --> B{same dataset?<br/>shared scorers?}
    B -->|no| X[ValueError]
    B -->|yes| C[per scorer: pass-rate drop > max_pass_rate_drop?]
    C --> D[per scorer: majority-vote pass per case → regressed / fixed lists]
    D --> E[floors: candidate pass rate ≥ min_pass_rate]
    E --> F[error rate increase ≤ max_error_rate_increase]
    F --> M[per scorer: exact McNemar p on regressed vs fixed;<br/>if alpha set and p < alpha and regressed > fixed → violation]
    M --> G[GateResult passed = no violations, with p_values]
```

Per-case lists are informational and are not themselves violations. A tolerance of
`max_pass_rate_drop` lets teams accept noise while still seeing exactly which cases flipped.

## 4b. Concurrency and timeouts (v0.3.0)

`run_eval` builds the (repeat, case) job list and maps it through a `ThreadPoolExecutor`
(`concurrency > 1`). `pool.map` preserves input order, so reports don't depend on scheduling.
Each call can be bounded by `timeout_s`: the call runs in a daemon thread and the worker stops
waiting after the timeout, recording `TimeoutError`. A hung target therefore can't block the run or
process exit, though its thread lives on until it returns.

## 4c. Model targets and public benchmarks (v0.4.0)

- `http_target.openai_compatible(model, base_url=...)` returns an ordinary `str → str` target, so the runner, timeouts and error accounting apply unchanged. It validates the URL scheme, reads the API key from an environment variable on each call, and raises errors that never include the response body or the key.
- `benchmarks.xstest` fetches public data from a pinned commit and refuses any file whose SHA-256 differs. Benchmark data is never vendored, so licences stay with their owners.
- `refusal.AppropriateResponse` is a deterministic scorer whose error is *measured* (benchmarks S1) rather than assumed. A scorer is an instrument; the gate is only as trustworthy as the instrument feeding it.

## 5. Statistical choices

- **Wilson score interval** for pass rates: stays within [0,1] and is well-behaved at small n and at extreme proportions, both common in evals (verified against a reference value for 8/10).
- **Percentile bootstrap** (2000 resamples, fixed seed) for mean scores: no distributional assumptions; deterministic so reports are reproducible.
- **Nearest-rank** percentiles for latency: an observed value, never interpolated.
- **Exact McNemar** (binomial on discordant pairs) for paired pass/fail comparison of two systems on the same cases. Exact rather than χ² because eval suites often have few discordant pairs.
- **Cohen's kappa** for judge-versus-human agreement, because raw accuracy is inflated when one class dominates.

## 6. Security boundaries

| Boundary | Trust | Control |
|---|---|---|
| Dataset files | Untrusted content | Size cap before reading; strict schema (unknown fields rejected); field length limits; errors cite line numbers but do not execute anything |
| Target outputs | Untrusted | Type-checked (`str`); only consumed by scorers; regex patterns come from the operator, never from data |
| `--target module:function` | **Trusted code** | Spec format validated by regex, but importing a module executes it. Equivalent to running a Python script: never pass untrusted specs |
| Reference calculator | Untrusted prompt text | Restricted AST evaluator (numeric literals and + − × ÷ only); no `eval`; `**` rejected to prevent exponent-based resource exhaustion |
| Judge model | Untrusted output, fallible | Output fenced and labelled as data; verdict schema-validated; any failure → score 0 with `judge_error`, never an exception |
| Regex scorers | Operator-supplied | 500-character pattern limit. Python `re` is backtracking; catastrophic patterns remain the operator's responsibility |
| HTML report | Renders untrusted model output | `html.escape` on every interpolated value; CSP `default-src 'none'` (no scripts, no external loads); tested with `<script>` and `onerror` payloads |
| Model server (HTTP target) | Network peer | Only http(s) URLs accepted; key from env at call time, never stored or logged; HTTP errors reported by status code only |
| Benchmark downloads | GitHub content | Pinned commit + SHA-256 verification before parsing |
| GitHub Action inputs | Workflow author / PR content | Passed to the script via `env`, never interpolated into shell source |
| Reports | May contain model outputs | Written only where the caller says; treat as potentially sensitive |

## 7. Operational considerations

- Reports carry `schema_version` so future changes can be migrated.
- Running the gate in CI: produce `candidate.json` in the pipeline, keep `baseline.json` as a versioned artifact, and run `ai-assure gate`; exit code 1 blocks the merge.
- Cost control: config errors are detected before the first target call.

## 8. Planned architecture

```mermaid
flowchart LR
    S[More suites: jailbreak, data exfiltration<br/><i>planned</i>] --> RUN[run_eval]
    RUN --> REP[Reports]
    REP --> H[Trend dashboard<br/><i>future</i>]
```

Decisions: [`docs/design-decisions/`](docs/design-decisions/).
