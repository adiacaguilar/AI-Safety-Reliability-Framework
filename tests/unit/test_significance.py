import pytest

from ai_assurance import cohen_kappa, mcnemar_exact


@pytest.mark.parametrize(
    ("regressions", "fixes", "expected"),
    [
        (0, 0, 1.0),
        (3, 3, 1.0),
        (5, 0, 2 / 32),  # two-sided: 2 * P(X <= 0 | n=5)
        (10, 0, 2 / 1024),
        (8, 2, 2 * (1 + 10 + 45) / 1024),  # 2 * P(X <= 2 | n=10)
    ],
)
def test_mcnemar_exact_matches_hand_computed_binomial(
    regressions: int, fixes: int, expected: float
) -> None:
    assert mcnemar_exact(regressions, fixes) == pytest.approx(expected)
    assert mcnemar_exact(fixes, regressions) == pytest.approx(expected)  # symmetric


def test_mcnemar_rejects_negative_counts() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        mcnemar_exact(-1, 2)


def test_cohen_kappa_reference_values() -> None:
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # observed 0.5, expected 0.5 -> kappa 0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    # perfect disagreement on a balanced set -> -1
    assert cohen_kappa([True, False], [False, True]) == -1.0
    assert cohen_kappa([True, True], [True, True]) == 1.0  # degenerate: all agree
    assert cohen_kappa([True, True, True], [True, True, False]) == 0.0


@pytest.mark.parametrize(("a", "b"), [([], []), ([True], [True, False])])
def test_cohen_kappa_input_validation(a: list[bool], b: list[bool]) -> None:
    with pytest.raises(ValueError, match="equal length"):
        cohen_kappa(a, b)
