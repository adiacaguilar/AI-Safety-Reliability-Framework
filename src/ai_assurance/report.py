"""Evaluation reports: per-case results plus statistically honest summaries."""

from __future__ import annotations

import pathlib
import statistics
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from ai_assurance.stats import bootstrap_mean_ci, percentile, wilson_interval

SCHEMA_VERSION = 2  # v2 adds CaseResult.details; v1 reports still load


class CaseResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    repeat: int = Field(ge=0)
    output: str | None
    error: str | None = None
    latency_s: float = Field(ge=0)
    scores: dict[str, float]
    passed: dict[str, bool]
    details: dict[str, str] = Field(default_factory=dict)


class ScorerSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    n: int
    passes: int
    pass_rate: float
    pass_rate_ci95: tuple[float, float]
    mean_score: float
    mean_score_ci95: tuple[float, float]


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int = SCHEMA_VERSION
    dataset: str
    target: str
    scorers: list[str]
    n_results: int
    error_rate: float
    latency_p50_s: float
    latency_p95_s: float
    summary: dict[str, ScorerSummary]
    results: list[CaseResult]

    @classmethod
    def build(
        cls, dataset: str, target: str, scorers: Sequence[str], results: Sequence[CaseResult]
    ) -> EvalReport:
        if not results:
            raise ValueError("cannot build a report with no results")
        n = len(results)
        latencies = [r.latency_s for r in results]
        summary: dict[str, ScorerSummary] = {}
        for name in scorers:
            values = [r.scores[name] for r in results]
            passes = sum(r.passed[name] for r in results)
            summary[name] = ScorerSummary(
                n=n,
                passes=passes,
                pass_rate=passes / n,
                pass_rate_ci95=wilson_interval(passes, n),
                mean_score=statistics.fmean(values),
                mean_score_ci95=bootstrap_mean_ci(values),
            )
        return cls(
            dataset=dataset,
            target=target,
            scorers=list(scorers),
            n_results=n,
            error_rate=sum(r.error is not None for r in results) / n,
            latency_p50_s=percentile(latencies, 50),
            latency_p95_s=percentile(latencies, 95),
            summary=summary,
            results=list(results),
        )

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: pathlib.Path) -> EvalReport:
        return cls.model_validate_json(path.read_bytes())
