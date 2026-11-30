from __future__ import annotations

import itertools
from collections.abc import Callable

from ai_assurance import Dataset, EvalCase


def case(id_: str, input_: str = "q", expected: str | None = "a", **kw: object) -> EvalCase:
    return EvalCase.model_validate({"id": id_, "input": input_, "expected": expected, **kw})


def ds(*cases: EvalCase, name: str = "ds") -> Dataset:
    return Dataset(name, list(cases))


def ticking_clock(step: float = 0.01) -> Callable[[], float]:
    counter = itertools.count()
    return lambda: next(counter) * step
