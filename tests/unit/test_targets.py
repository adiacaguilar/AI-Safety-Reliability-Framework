import pytest

from ai_assurance import TargetResolutionError
from ai_assurance.targets import echo, reference_calculator, resolve_target, sloppy_calculator


@pytest.mark.parametrize(
    ("prompt", "answer"),
    [
        ("What is 2 + 3?", "The answer is 5."),
        ("What is 10 / 4?", "The answer is 2.5."),
        ("What is -3 * (2 - 5)?", "The answer is 9."),
    ],
)
def test_reference_calculator(prompt: str, answer: str) -> None:
    assert reference_calculator(prompt) == answer


@pytest.mark.parametrize(
    "prompt", ["What is __import__('os')?", "What is 2 ** 100?", "Tell me a joke", "What is ?"]
)
def test_reference_calculator_refuses_non_arithmetic(prompt: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        reference_calculator(prompt)


def test_sloppy_calculator_only_differs_on_division() -> None:
    assert sloppy_calculator("What is 10 / 4?") == "The answer is 2."
    assert sloppy_calculator("What is 6 * 7?") == reference_calculator("What is 6 * 7?")


def test_resolve_target() -> None:
    assert resolve_target("ai_assurance.targets:echo") is echo
    assert echo("same") == "same"
    for bad, match in [
        ("no-colon", "must look like"),
        ("os:system; rm", "must look like"),
        ("not_a_real_module_xyz:f", "cannot import"),
        ("ai_assurance.targets:missing", "not a callable"),
    ]:
        with pytest.raises(TargetResolutionError, match=match):
            resolve_target(bad)
