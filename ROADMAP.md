# Roadmap

Items move to ✅ only when implemented and tested.

## Phase 1 — Engineering foundation ✅
- ✅ Dataset format, deterministic + safety scorers, runner, statistics, reports, regression gate, CLI
- ✅ CI (lint, strict types, tests on 3.12/3.13, build smoke, pip-audit, dependency review, CodeQL)

## Phase 2 — Model-graded and adversarial evaluation ✅ (v0.2.0)
- ✅ `ModelJudge` and judge-agreement calibration (accuracy, Cohen's kappa)
- ✅ Canary-based prompt-injection suite, run live on two local models
- ✅ Exact McNemar test in the gate (`--alpha`)

## Phase 3 — Continuous assurance ✅ (v0.3.0)
- ✅ Concurrent runner with per-call timeouts
- ✅ Self-contained HTML report
- ✅ GitHub Action wrapper for `ai-assure gate` (self-tested in CI)

## Phase 4 — Measured evidence (v0.4.0)
- ✅ OpenAI-compatible HTTP target in the package
- ✅ XSTest adapter, refusal scorer validated against 2,250 human labels (S1)
- ✅ Published system-prompt changes through the gate (S2); gate calibration study (S3)
- ⏳ Live ship-decision study (S4): script ready; first qwen run invalid (empty answers), not yet rerun
- ⏳ PyPI release via Trusted Publishing

## Future (unscheduled)
- Trend tracking across releases
- Jailbreak and data-exfiltration suites for agent targets
- Cost accounting per run
