"""Plots of confidence sets, p-values and diagnostics on matplotlib axes (spec §12)."""

from fabulous.plot._colors import style
from fabulous.plot._critical import critical_values
from fabulous.plot._reports import coverage, expected_coverage, pairs, power
from fabulous.plot._sets import compare, pvalues, sets

__all__ = [
    "compare",
    "coverage",
    "critical_values",
    "expected_coverage",
    "pairs",
    "power",
    "pvalues",
    "sets",
    "style",
]
