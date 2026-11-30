# ADR 0001 — Gate on case-level diffs and report uncertainty explicitly

- Status: Accepted
- Date: 2026-11-30

## Context
Aggregate pass rates can hide regressions (swaps cancel out) and overstate certainty on small
datasets. Teams need both "is it worse?" and "what exactly broke?".

## Decision
- Every summary carries a 95% Wilson interval (pass rate) and a seeded bootstrap interval (mean score).
- The gate enforces explicit thresholds (drop, floors, error-rate increase) and always reports per-case regressions and fixes, using a majority vote across repeats.
- Target exceptions are results, not crashes, and feed the error-rate gate.

## Alternatives considered
- **Interval-overlap test** as the gate: too conservative at small n (the bundled example's v1 and v2 intervals overlap even though a real bug exists).
- **McNemar's paired test**: the right next step for paired binary outcomes; planned, and it will build on the per-case data already stored.

## Consequences
Gate decisions are explainable and reproducible. Thresholds still need human calibration per suite.
