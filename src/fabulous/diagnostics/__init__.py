"""Coverage and power diagnostics of any region method."""

from fabulous.diagnostics._diagnose import Diagnosis, diagnose
from fabulous.diagnostics._estimate import coverage, expected_coverage, power
from fabulous.diagnostics._exact import coverage_exact, power_exact
from fabulous.diagnostics._hpd import hpd_indicators
from fabulous.diagnostics._reports import (
    CoverageBins,
    CoverageReport,
    ExpectedCoverageReport,
    PowerReport,
)

__all__ = [
    "CoverageBins",
    "CoverageReport",
    "Diagnosis",
    "ExpectedCoverageReport",
    "PowerReport",
    "coverage",
    "coverage_exact",
    "diagnose",
    "expected_coverage",
    "hpd_indicators",
    "power",
    "power_exact",
]
