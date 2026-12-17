# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). SemVer; pre-1.0 minor versions may break APIs.

## [0.4.0] - 2026-12-17
### Added
- `ai_assurance.http_target.openai_compatible`: a standard-library target for OpenAI-compatible
  chat-completions servers; API key read from an environment variable at call time.
- `ai_assurance.refusal`: `is_refusal` heuristic and the `AppropriateResponse` scorer.
- `ai_assurance.benchmarks.xstest`: XSTest prompts and human-labelled completions, fetched from a
  pinned commit and verified by SHA-256.
- `benchmarks/`: three reproducible studies (scorer validity, published-change gating, gate
  calibration) with committed raw results; CI re-runs the first two and fails on drift.
- Release workflow publishing to PyPI via Trusted Publishing; `CITATION.cff`.
### Changed
- `examples/injection_live.py` uses the packaged HTTP target.
- README: measured results section; stale limitation about concurrency removed.

## [0.3.0] - 2026-11-30
### Added
- `run_eval(concurrency=..., timeout_s=...)`; CLI `--concurrency`, `--timeout`.
- `ai_assurance.html_report.render_html`; `ai-assure report --html`.
- Composite GitHub Action (`action.yml`) and an `Action self-test` workflow.

## [0.2.0] - 2026-11-30
### Added
- `mcnemar_exact`, `cohen_kappa`; `GatePolicy.alpha`; `GateResult.p_values`; `ai-assure gate --alpha`.
- `ModelJudge`, `judge_agreement`, `Agreement`.
- `ai_assurance.suites.prompt_injection` and `ai-assure suite prompt-injection`.
- `CaseResult.details` (scorer explanations); report schema version 2 (v1 reports still load).
- `examples/injection_live.py`.
### Changed
- Test runs treat warnings as errors.

## [0.1.0] - 2026-11-30
### Added
- Datasets, deterministic scorers, runner, Wilson/bootstrap statistics, reports, regression gate, CLI.
