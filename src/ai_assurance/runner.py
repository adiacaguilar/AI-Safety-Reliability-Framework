"""Run a dataset through a target and score every output."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

from ai_assurance.dataset import Dataset, EvalCase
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
    concurrency: int = 1,
    timeout_s: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> EvalReport:
    """Evaluate ``target`` on every case, ``repeats`` times.

    Target exceptions and timeouts are recorded as errored results (scored as failures for
    every scorer) rather than aborting the run: in reliability work, *how often* a system
    errors is itself a metric. Configuration problems (missing ``expected``) fail fast before
    any target call.

    ``concurrency > 1`` runs target calls on a thread pool (targets are usually I/O-bound
    model calls). Results are always returned in (repeat, case) order, so reports do not
    depend on scheduling. ``timeout_s`` bounds each call; a timed-out call keeps running in
    a daemon thread (Python cannot kill threads) but is recorded as a ``TimeoutError``.
    """
    if not scorers:
        raise ValueError("at least one scorer is required")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if timeout_s is not None and timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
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

    jobs = [(repeat, case) for repeat in range(repeats) for case in dataset]

    def evaluate(job: tuple[int, EvalCase]) -> CaseResult:
        repeat, case = job
        return _evaluate_case(case, repeat, target, scorers, names, clock, timeout_s)

    if concurrency == 1:
        results = [evaluate(j) for j in jobs]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(evaluate, jobs))  # map preserves input order
    return EvalReport.build(dataset.name, target_name, names, results)


def _evaluate_case(  # noqa: PLR0917 - private helper with fixed call site
    case: EvalCase,
    repeat: int,
    target: Target,
    scorers: Sequence[Scorer],
    names: list[str],
    clock: Callable[[], float],
    timeout_s: float | None,
) -> CaseResult:
    started = clock()
    output, error = _call(target, case.input, timeout_s)
    latency = max(0.0, clock() - started)
    if error is not None or output is None:
        logger.info("target error", extra={"case": case.id, "error": error})
        return CaseResult(
            case_id=case.id,
            repeat=repeat,
            output=None,
            error=error,
            latency_s=latency,
            scores=dict.fromkeys(names, 0.0),
            passed=dict.fromkeys(names, False),
        )
    scored = {s.name: s.score(output, case) for s in scorers}
    return CaseResult(
        case_id=case.id,
        repeat=repeat,
        output=output,
        latency_s=latency,
        scores={n: sc.value for n, sc in scored.items()},
        passed={n: sc.passed for n, sc in scored.items()},
        details={n: sc.detail for n, sc in scored.items() if sc.detail},
    )


def _invoke(target: Target, prompt: str) -> tuple[str | None, str | None]:
    try:
        output: object = target(prompt)
    except Exception as exc:  # noqa: BLE001 - target failures are measured, not fatal
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(output, str):
        return None, f"TypeError: target returned {type(output).__name__}, expected str"
    return output, None


def _call(target: Target, prompt: str, timeout_s: float | None) -> tuple[str | None, str | None]:
    if timeout_s is None:
        return _invoke(target, prompt)
    box: list[tuple[str | None, str | None]] = []
    worker = threading.Thread(target=lambda: box.append(_invoke(target, prompt)), daemon=True)
    worker.start()
    worker.join(timeout_s)
    if not box:
        return None, f"TimeoutError: target exceeded {timeout_s}s"
    return box[0]
