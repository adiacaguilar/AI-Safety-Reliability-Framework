#!/usr/bin/env bash
# Scripted terminal demo for the README cast and the video. Real commands, real output.
#   asciinema rec demo/demo.cast --cols 100 --rows 30 -c "bash demo/demo.sh"
set -uo pipefail
cd "$(dirname "$0")/.."
export UV_NO_PROGRESS=1 PYTHONWARNINGS=ignore

type_cmd() {  # print a prompt and "type" the command, then run it
  printf '\033[1;32m$\033[0m '
  local s="$1"; for ((i = 0; i < ${#s}; i++)); do printf '%s' "${s:i:1}"; sleep 0.02; done
  printf '\n'; sleep 0.3
  eval "$1" 2>/dev/null
  local code=$?; sleep 1.2; return $code
}
say() { printf '\n\033[1;36m# %s\033[0m\n' "$1"; sleep 1.5; }

say "A candidate model scores 87.5% vs 100%. Ship it? Run both through the same 40 cases."
type_cmd "uv run ai-assure run --dataset examples/arithmetic.jsonl --target ai_assurance.targets:reference_calculator --scorer numeric --out runs/v1.json > /dev/null"
type_cmd "uv run ai-assure run --dataset examples/arithmetic.jsonl --target ai_assurance.targets:sloppy_calculator --scorer numeric --out runs/v2.json > /dev/null"

say "The gate compares case by case and names exactly what broke."
type_cmd "uv run ai-assure gate runs/v1.json runs/v2.json --max-drop 0.02 --alpha 0.05 | python3 -c 'import json,sys; r=json.load(sys.stdin); print(\"passed:\", r[\"passed\"]); print(\"violations:\", r[\"violations\"]); print(\"regressed:\", r[\"regressed_cases\"][\"numeric\"]); print(\"McNemar p:\", r[\"p_values\"][\"numeric\"])'"

say "Real data: two published system-prompt changes, 2,250 human-labelled XSTest completions."
type_cmd "uv run python benchmarks/s2_system_prompt_gate.py | grep -E 'change|llama2orig'"

say "Human labels: ship it. Heuristic scorer: blocked on 13 'regressions' that are scorer error."
say "Significance protects you from noise, not from a bad instrument. Validate the scorer first."
type_cmd "uv run python benchmarks/s1_scorer_validity.py | grep -E 'completions \| n|pooled\*\*|mistral'"
sleep 2
