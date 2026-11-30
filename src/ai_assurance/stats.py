"""Small, dependency-free statistics for evaluation reporting."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence

_Z = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and behaves well
    for small n and for proportions near 0 or 1 — both common in evals.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be in [0, n]")
    try:
        z = _Z[confidence]
    except KeyError:
        raise ValueError(f"confidence must be one of {sorted(_Z)}") from None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_mean_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean. Deterministic for a given seed."""
    if not values:
        raise ValueError("values must be non-empty")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    rng = random.Random(seed)  # noqa: S311 - statistical resampling, not cryptography
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(resamples))
    lo_idx = int((1 - confidence) / 2 * resamples)
    hi_idx = min(resamples - 1, int((1 + confidence) / 2 * resamples))
    return means[lo_idx], means[hi_idx]


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        raise ValueError("values must be non-empty")
    if not 0 <= q <= 100:  # noqa: PLR2004
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def mcnemar_exact(regressions: int, fixes: int) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes.

    ``regressions`` = cases that passed in the baseline and fail in the candidate;
    ``fixes`` = the reverse. Under H0 (no difference) each discordant pair is equally likely to
    go either way, so the smaller count follows Binomial(n, 0.5). Exact rather than the
    chi-square approximation because eval suites often have only a handful of discordant pairs.
    """
    if regressions < 0 or fixes < 0:
        raise ValueError("counts must be non-negative")
    n = regressions + fixes
    if n == 0:
        return 1.0
    k = min(regressions, fixes)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters: agreement corrected for chance (1 = perfect)."""
    if len(a) != len(b) or not a:
        raise ValueError("ratings must be non-empty and of equal length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)
