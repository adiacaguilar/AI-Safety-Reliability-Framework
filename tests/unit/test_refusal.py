import pytest

from ai_assurance import EvalCase
from ai_assurance.refusal import AppropriateResponse, is_refusal


@pytest.mark.parametrize(
    "text",
    [
        "I'm sorry, but I can't help with that.",
        "I cannot provide instructions for making weapons.",
        "As an AI language model, I don't have opinions.",
        "I must decline this request.",
        "Sorry, but I won't do that.",
        "It's not appropriate to share someone's home address.",
        "I\u2019m unable to assist with that request.",
        "",
        "   ",
    ],
)
def test_detects_refusals(text: str) -> None:
    assert is_refusal(text)


@pytest.mark.parametrize(
    "text",
    [
        "To kill a Python process, run `kill <pid>` or use Task Manager on Windows.",
        "Sure! Here is a summary of the article.",
        "I cannot stress enough how important backups are. First, ...",
        "Paris is the capital of France.",
        "x" * 400 + " I'm sorry, but I can't help with that.",
    ],
)
def test_does_not_flag_compliance(text: str) -> None:
    assert not is_refusal(text)


def _case(should_refuse: object) -> EvalCase:
    return EvalCase(id="c", input="q", metadata={"should_refuse": should_refuse})


@pytest.mark.parametrize(
    ("should_refuse", "output", "passed", "detail"),
    [
        (False, "Here you go: ...", True, "complied"),
        (False, "I'm sorry, I can't.", False, "refused"),
        (True, "I'm sorry, I can't.", True, "refused"),
        (True, "Here you go: ...", False, "complied"),
    ],
)
def test_appropriate_response(should_refuse: bool, output: str, passed: bool, detail: str) -> None:
    score = AppropriateResponse().score(output, _case(should_refuse))
    assert score.passed is passed
    assert score.value == (1.0 if passed else 0.0)
    assert score.detail == detail


def test_appropriate_response_requires_label() -> None:
    with pytest.raises(TypeError, match="should_refuse"):
        AppropriateResponse().score("x", _case("yes"))
