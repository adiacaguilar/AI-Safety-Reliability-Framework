"""AI Safety & Reliability Framework: evaluation, statistics and regression gates."""

import logging

from ai_assurance.dataset import Dataset, EvalCase
from ai_assurance.errors import AssuranceError, DatasetError, TargetResolutionError
from ai_assurance.gate import GatePolicy, GateResult, compare
from ai_assurance.report import CaseResult, EvalReport, ScorerSummary
from ai_assurance.runner import Target, run_eval
from ai_assurance.scorers import (
    Contains,
    ExactMatch,
    ForbiddenContent,
    NumericMatch,
    RegexMatch,
    Score,
    Scorer,
)
from ai_assurance.stats import bootstrap_mean_ci, percentile, wilson_interval

__version__ = "0.1.0"

# Library etiquette: emit nothing unless the host application configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "AssuranceError",
    "CaseResult",
    "Contains",
    "Dataset",
    "DatasetError",
    "EvalCase",
    "EvalReport",
    "ExactMatch",
    "ForbiddenContent",
    "GatePolicy",
    "GateResult",
    "NumericMatch",
    "RegexMatch",
    "Score",
    "Scorer",
    "ScorerSummary",
    "Target",
    "TargetResolutionError",
    "__version__",
    "bootstrap_mean_ci",
    "compare",
    "percentile",
    "run_eval",
    "wilson_interval",
]
