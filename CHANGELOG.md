# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). SemVer; pre-1.0 minor versions may break APIs.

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
