"""Confidence sets with local frequentist coverage from any simulation-based inference model."""

from fabulous import examples
from fabulous.grid import Grid
from fabulous.warnings import CalibrationWarning, DataReuseWarning, FabulousWarning, GridWarning

__all__ = [
    "CalibrationWarning",
    "DataReuseWarning",
    "FabulousWarning",
    "Grid",
    "GridWarning",
    "__version__",
    "examples",
]

__version__ = "0.5.0.dev0"
