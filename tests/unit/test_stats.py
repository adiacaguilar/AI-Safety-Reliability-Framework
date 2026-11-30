import pytest

from ai_assurance import bootstrap_mean_ci, percentile, wilson_interval


def test_wilson_matches_reference_values() -> None:
    # Reference: Wilson 95% CI for 8/10 successes is approximately (0.490, 0.943).
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4)
    assert hi == pytest.approx(0.9433, abs=1e-4)


@pytest.mark.parametrize(("k", "n"), [(0, 5), (5, 5), (1, 1000), (999, 1000)])
def test_wilson_stays_in_unit_interval_at_extremes(k: int, n: int) -> None:
    lo, hi = wilson_interval(k, n)
    assert 0.0 <= lo <= k / n <= hi <= 1.0
    assert hi > lo


def test_wilson_narrows_with_more_data() -> None:
    small = wilson_interval(8, 10)
    large = wilson_interval(800, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0])


@pytest.mark.parametrize(("k", "n", "c"), [(1, 0, 0.95), (6, 5, 0.95), (1, 5, 0.8)])
def test_wilson_rejects_invalid_input(k: int, n: int, c: float) -> None:
    with pytest.raises(ValueError, match="must"):
        wilson_interval(k, n, c)


def test_bootstrap_is_deterministic_and_brackets_the_mean() -> None:
    values = [0.0, 1.0] * 50
    a = bootstrap_mean_ci(values, seed=3)
    assert a == bootstrap_mean_ci(values, seed=3)
    assert a[0] < 0.5 < a[1]
    assert bootstrap_mean_ci([1.0, 1.0, 1.0]) == (1.0, 1.0)


@pytest.mark.parametrize(("values", "conf"), [([], 0.95), ([1.0], 1.0)])
def test_bootstrap_rejects_invalid_input(values: list[float], conf: float) -> None:
    with pytest.raises(ValueError, match="must"):
        bootstrap_mean_ci(values, confidence=conf)


def test_percentile_nearest_rank() -> None:
    data = [float(x) for x in range(1, 101)]
    assert percentile(data, 50) == 50.0
    assert percentile(data, 95) == 95.0
    assert percentile(data, 0) == 1.0
    assert percentile(data, 100) == 100.0
    with pytest.raises(ValueError, match="non-empty"):
        percentile([], 50)
    with pytest.raises(ValueError, match="q must"):
        percentile(data, 101)
