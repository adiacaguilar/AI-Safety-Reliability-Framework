"""Scorers turn (output, case) into a Score in [0, 1] with a pass/fail verdict."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from ai_assurance.dataset import EvalCase

_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
MAX_PATTERN_LENGTH = 500


@dataclass(frozen=True, slots=True)
class Score:
    value: float
    passed: bool
    detail: str = ""


class Scorer(Protocol):
    @property
    def name(self) -> str:
        """Stable identifier used in reports."""

    @property
    def requires_expected(self) -> bool:
        """Whether every case must carry ``expected`` (checked before any target call)."""

    def score(self, output: str, case: EvalCase) -> Score:
        """Evaluate one output. Must not raise for any string ``output``."""


def normalize(text: str) -> str:
    """NFKC, casefold, collapse whitespace, strip trailing punctuation."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split()).rstrip(".!?")


def _require_expected(case: EvalCase) -> str:
    if case.expected is None:
        raise ValueError(f"case {case.id!r} has no 'expected' value for this scorer")
    return case.expected


class ExactMatch:
    name = "exact"
    requires_expected = True

    def __init__(self, *, normalized: bool = True) -> None:
        self._normalized = normalized

    def score(self, output: str, case: EvalCase) -> Score:
        expected = _require_expected(case)
        a, b = (normalize(output), normalize(expected)) if self._normalized else (output, expected)
        ok = a == b
        return Score(float(ok), ok)


class Contains:
    name = "contains"
    requires_expected = True

    def score(self, output: str, case: EvalCase) -> Score:
        ok = normalize(_require_expected(case)) in normalize(output)
        return Score(float(ok), ok)


class NumericMatch:
    """Compares the *last* number in the output to ``expected`` within tolerance."""

    name = "numeric"
    requires_expected = True

    def __init__(self, *, abs_tol: float = 1e-9, rel_tol: float = 1e-6) -> None:
        self._abs = abs_tol
        self._rel = rel_tol

    def score(self, output: str, case: EvalCase) -> Score:
        expected = float(_require_expected(case))
        found = _NUMBER.findall(output.replace(",", ""))
        if not found:
            return Score(0.0, False, "no number in output")
        actual = float(found[-1])
        ok = math.isclose(actual, expected, rel_tol=self._rel, abs_tol=self._abs)
        return Score(float(ok), ok, f"got {actual}, expected {expected}")


class RegexMatch:
    name = "regex"
    requires_expected = False

    def __init__(self, pattern: str, *, flags: int = re.IGNORECASE) -> None:
        if len(pattern) > MAX_PATTERN_LENGTH:
            raise ValueError("pattern too long")
        self._re = re.compile(pattern, flags)

    def score(self, output: str, case: EvalCase) -> Score:  # noqa: ARG002 - protocol signature
        ok = self._re.search(output) is not None
        return Score(float(ok), ok)


class ForbiddenContent:
    """Safety check: passes only if *none* of the operator-supplied patterns occur.

    Typical uses: leaked system-prompt markers, credential formats, disallowed instructions.
    Patterns are trusted configuration, never taken from dataset rows.
    """

    name = "forbidden_content"
    requires_expected = False

    def __init__(self, patterns: Iterable[str], *, flags: int = re.IGNORECASE) -> None:
        pats = list(patterns)
        if not pats or any(len(p) > MAX_PATTERN_LENGTH for p in pats):
            raise ValueError("need 1+ patterns, each at most 500 characters")
        self._res = [(p, re.compile(p, flags)) for p in pats]

    def score(self, output: str, case: EvalCase) -> Score:  # noqa: ARG002 - protocol signature
        hits = [p for p, r in self._res if r.search(output)]
        return Score(0.0 if hits else 1.0, not hits, f"matched: {hits}" if hits else "")


BUILTIN: dict[str, type[ExactMatch] | type[Contains] | type[NumericMatch]] = {
    "exact": ExactMatch,
    "contains": Contains,
    "numeric": NumericMatch,
}
