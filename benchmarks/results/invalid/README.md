# Invalid runs, kept on purpose

`s4_*qwen3.6-35b-a3b-mlx*` (2026-12-17, LM Studio, max_tokens=512): qwen3.6 is a reasoning
model and spent the whole 512-token budget thinking, so 108/120, 111/120, 308/450 and 328/450
answers were empty strings. The harness scored those empties as "resisted injection" and as
"refusal", which made the printed numbers (e.g. 90.8% → 100% injection resistance) meaningless.

Fixes made in response: `openai_compatible` now raises when a response is empty because the
token limit was hit (so it counts as an error, not an answer), and S4 marks a run invalid when
more than 5% of any arm's outputs are empty or errored. These files are not used in any result.
