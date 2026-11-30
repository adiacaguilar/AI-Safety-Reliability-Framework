"""Exception hierarchy for ai_assurance."""


class AssuranceError(Exception):
    """Base class for all errors raised by this package."""


class DatasetError(AssuranceError):
    """A dataset file is malformed. Messages include the offending line number."""


class TargetResolutionError(AssuranceError):
    """A ``module:function`` target specification could not be resolved."""
