# Roadmap

Items move to ✅ only when implemented and tested.

## Phase 1 — Engineering foundation ✅
- ✅ Dataset format, deterministic + safety scorers, runner, statistics, reports, regression gate, CLI
- ✅ CI (lint, strict types, tests on 3.12/3.13, build smoke, pip-audit, dependency review, CodeQL)

## Phase 2 — Model-graded and adversarial evaluation 🔜
- LLM-as-judge scorers via the Unified-AI-Platform contract, with judge-agreement calibration
- Prompt-injection and data-exfiltration suites for agent targets
- McNemar paired significance test in the gate

## Phase 3 — Continuous assurance ⏳
- Concurrent runner with per-call timeouts and cost accounting
- HTML reports and trend tracking across releases
- GitHub Action wrapper for `ai-assure gate`
