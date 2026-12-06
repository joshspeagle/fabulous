"""Confidence sets with local frequentist coverage from any simulation-based inference model."""

from fabulous import adapters, examples
from fabulous.calibration import Calibrator
from fabulous.grid import Grid
from fabulous.models import PosteriorModel, RatioModel, as_posterior, as_ratio
from fabulous.results import ConfidenceSets, PValues
from fabulous.statistics import ACORE, BFF, LogPosterior, PosteriorRatio, Statistic, Waldo
from fabulous.warnings import CalibrationWarning, DataReuseWarning, FabulousWarning, GridWarning

__all__ = [
    "ACORE",
    "BFF",
    "CalibrationWarning",
    "Calibrator",
    "ConfidenceSets",
    "DataReuseWarning",
    "FabulousWarning",
    "Grid",
    "GridWarning",
    "LogPosterior",
    "PValues",
    "PosteriorModel",
    "PosteriorRatio",
    "RatioModel",
    "Statistic",
    "Waldo",
    "__version__",
    "adapters",
    "as_posterior",
    "as_ratio",
    "examples",
]

__version__ = "0.5.0.dev0"
