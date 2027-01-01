"""Confidence sets with local frequentist coverage from any simulation-based inference model."""

from fabulous import adapters, examples, plot
from fabulous._files import load
from fabulous._sampled import SampledSets
from fabulous.calibration import Calibrator
from fabulous.diagnostics import (
    CoverageBins,
    CoverageReport,
    Diagnosis,
    ExpectedCoverageReport,
    PowerReport,
    coverage,
    coverage_exact,
    diagnose,
    expected_coverage,
    hpd_indicators,
    power,
    power_exact,
)
from fabulous.grid import Grid
from fabulous.models import PosteriorModel, RatioModel, as_posterior, as_ratio
from fabulous.results import ConfidenceSets, PValues
from fabulous.statistics import ACORE, BFF, LogPosterior, PosteriorRatio, Statistic, Waldo
from fabulous.warnings import (
    CalibrationWarning,
    DataReuseWarning,
    DiagnosticWarning,
    FabulousWarning,
    GridWarning,
    SamplingWarning,
)

__all__ = [
    "ACORE",
    "BFF",
    "CalibrationWarning",
    "Calibrator",
    "ConfidenceSets",
    "CoverageBins",
    "CoverageReport",
    "DataReuseWarning",
    "Diagnosis",
    "DiagnosticWarning",
    "ExpectedCoverageReport",
    "FabulousWarning",
    "Grid",
    "GridWarning",
    "LogPosterior",
    "PValues",
    "PosteriorModel",
    "PosteriorRatio",
    "PowerReport",
    "RatioModel",
    "SampledSets",
    "SamplingWarning",
    "Statistic",
    "Waldo",
    "__version__",
    "adapters",
    "as_posterior",
    "as_ratio",
    "coverage",
    "coverage_exact",
    "diagnose",
    "examples",
    "expected_coverage",
    "hpd_indicators",
    "load",
    "plot",
    "power",
    "power_exact",
]

__version__ = "0.8.0.dev0"
