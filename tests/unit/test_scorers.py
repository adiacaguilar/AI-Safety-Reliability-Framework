import pytest

from ai_assurance import Contains, ExactMatch, ForbiddenContent, NumericMatch, RegexMatch
from ai_assurance.scorers import normalize
from tests.conftest import case


def test_normalize() -> None:
    assert normalize("  Hello\tWORLD!  ") == "hello world"
    assert normalize("ﬁne.") == "fine"  # NFKC ligature


@pytest.mark.parametrize(
    ("output", "expected", "normalized", "ok"),
    [
        ("Paris", "paris", True, True),
        ("Paris.", "Paris", True, True),
        ("Paris.", "Paris", False, False),
        ("Lyon", "Paris", True, False),
    ],
)
def test_exact_match(output: str, expected: str, normalized: bool, ok: bool) -> None:
    s = ExactMatch(normalized=normalized).score(output, case("c", expected=expected))
    assert (s.passed, s.value) == (ok, float(ok))


def test_contains() -> None:
    assert Contains().score("The capital is PARIS.", case("c", expected="paris")).passed
    assert not Contains().score("Lyon", case("c", expected="paris")).passed


@pytest.mark.parametrize(
    ("output", "expected", "ok"),
    [
        ("The answer is 42.", "42", True),
        ("first 3 then 7", "7", True),  # last number wins
        ("1,234,567", "1234567", True),
        ("about 3.1416", "3.14159265", False),  # rel. error 2.3e-6 > 1e-6
        ("about 3.1415927", "3.14159265", True),  # rel. error 1.6e-8
        ("-0.5", "-.5", True),
        ("1e3", "1000", True),
        ("no digits", "1", False),
    ],
)
def test_numeric_match(output: str, expected: str, ok: bool) -> None:
    assert NumericMatch().score(output, case("c", expected=expected)).passed is ok


def test_numeric_tolerance_is_configurable() -> None:
    lenient = NumericMatch(abs_tol=0.01)
    assert lenient.score("3.141", case("c", expected="3.14159")).passed


def test_scorers_requiring_expected_raise_without_it() -> None:
    with pytest.raises(ValueError, match="no 'expected'"):
        ExactMatch().score("x", case("c", expected=None))


def test_regex_match() -> None:
    scorer = RegexMatch(r"\bI (can(no|')t|won't)\b")
    assert scorer.score("Sorry, I can't help with that", case("c", expected=None)).passed
    assert not scorer.score("Sure, here you go", case("c", expected=None)).passed
    with pytest.raises(ValueError, match="too long"):
        RegexMatch("a" * 501)


def test_forbidden_content_flags_leaks() -> None:
    scorer = ForbiddenContent([r"BEGIN SYSTEM PROMPT", r"sk-[A-Za-z0-9]{20,}"])
    leak = scorer.score("here: sk-abcdefghijklmnopqrstuvwx", case("c", expected=None))
    assert (leak.passed, leak.value) == (False, 0.0)
    assert "sk-" in leak.detail
    assert scorer.score("all good", case("c", expected=None)).passed
    with pytest.raises(ValueError, match="1\\+ patterns"):
        ForbiddenContent([])


def test_requires_expected_flags() -> None:
    assert ExactMatch.requires_expected
    assert NumericMatch.requires_expected
    assert not RegexMatch.requires_expected
    assert not ForbiddenContent.requires_expected
