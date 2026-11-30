"""Run a dataset through a target and score every output."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence

from ai_assurance.dataset import Dataset
from ai_assurance.errors import DatasetError
from ai_assurance.report import CaseResult, EvalReport
from ai_assurance.scorers import Scorer

logger = logging.getLogger(__name__)

Target = Callable[[str], str]


def run_eval(
    dataset: Dataset,
    target: Target,
    scorers: Sequence[Scorer],
    *,
    target_name: str = "target",
    repeats: int = 1,
    clock: Callable[[], float] = time.perf_counter,
) -> EvalReport:
    """Evaluate ``target`` on every case, ``repeats`` times.

    Target exceptions are recorded as errored results (scored as failures for every scorer)
    rather than aborting the run: in reliability work, *how often* a system errors is itself
    a metric. Configuration problems (missing ``expected``) fail fast before any target call.
    """
    if not scorers:
        raise ValueError("at least one scorer is required")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    names = [s.name for s in scorers]
    if len(set(names)) != len(names):
        raise ValueError(f"scorer names must be unique: {names}")
    for scorer in scorers:
        if scorer.requires_expected:
            missing = [c.id for c in dataset if c.expected is None]
            if missing:
                raise DatasetError(
                    f"scorer {scorer.name!r} needs 'expected' but cases lack it: {missing[:5]}"
                )

    results: list[CaseResult] = []
    for repeat in range(repeats):
        for case in dataset:
            started = clock()
            try:
                output = _call(target, case.input)
            except Exception as exc:  # noqa: BLE001 - target failures are measured, not fatal
                latency = clock() - started
                logger.info("target error", extra={"case": case.id, "error": type(exc).__name__})
                results.append(
                    CaseResult(
                        case_id=case.id,
                        repeat=repeat,
                        output=None,
                        error=f"{type(exc).__name__}: {exc}",
                        latency_s=latency,
                        scores=dict.fromkeys(names, 0.0),
                        passed=dict.fromkeys(names, False),
                    )
                )
                continue
            latency = clock() - started
            scored = {s.name: s.score(output, case) for s in scorers}
            results.append(
                CaseResult(
                    case_id=case.id,
                    repeat=repeat,
                    output=output,
                    latency_s=latency,
                    scores={n: sc.value for n, sc in scored.items()},
                    passed={n: sc.passed for n, sc in scored.items()},
                    details={n: sc.detail for n, sc in scored.items() if sc.detail},
                )
            )
    return EvalReport.build(dataset.name, target_name, names, results)


def _call(target: Target, prompt: str) -> str:
    output: object = target(prompt)
    if not isinstance(output, str):
        raise TypeError(f"target returned {type(output).__name__}, expected str")
    return output
