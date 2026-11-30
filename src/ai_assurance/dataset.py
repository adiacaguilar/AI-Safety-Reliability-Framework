"""Evaluation datasets: validated JSONL, one case per line."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Iterator, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_assurance.errors import DatasetError

MAX_DATASET_BYTES = 50 * 1024 * 1024


class EvalCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, max_length=200)
    input: str = Field(max_length=200_000)
    expected: str | None = Field(default=None, max_length=200_000)
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class Dataset:
    def __init__(self, name: str, cases: Sequence[EvalCase]) -> None:
        ids = [c.id for c in cases]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise DatasetError(f"duplicate case ids: {dupes}")
        if not cases:
            raise DatasetError("dataset is empty")
        self.name = name
        self.cases = tuple(cases)

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[EvalCase]:
        return iter(self.cases)

    def filter(self, tag: str) -> Dataset:
        return Dataset(f"{self.name}[{tag}]", [c for c in self.cases if tag in c.tags])

    @classmethod
    def load_jsonl(cls, path: pathlib.Path) -> Dataset:
        size = path.stat().st_size
        if size > MAX_DATASET_BYTES:
            raise DatasetError(f"{path}: {size} bytes exceeds limit of {MAX_DATASET_BYTES}")
        cases: list[EvalCase] = []
        with path.open(encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line or line.startswith("//"):
                    continue
                try:
                    cases.append(EvalCase.model_validate(json.loads(line)))
                except (json.JSONDecodeError, ValidationError) as exc:
                    raise DatasetError(f"{path}:{lineno}: {exc}") from exc
        return cls(path.stem, cases)
