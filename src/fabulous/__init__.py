"""Confidence sets with local frequentist coverage from any simulation-based inference model."""

from fabulous import adapters, examples
from fabulous.grid import Grid
from fabulous.models import PosteriorModel, RatioModel, as_posterior, as_ratio
from fabulous.warnings import CalibrationWarning, DataReuseWarning, FabulousWarning, GridWarning

__all__ = [
    "CalibrationWarning",
    "DataReuseWarning",
    "FabulousWarning",
    "Grid",
    "GridWarning",
    "PosteriorModel",
    "RatioModel",
    "__version__",
    "adapters",
    "as_posterior",
    "as_ratio",
    "examples",
]

__version__ = "0.5.0.dev0"
