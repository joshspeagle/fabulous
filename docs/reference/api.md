---
myst:
  html_meta:
    description: "Every public class and function of fabulous: statistics, the calibrator, grids, confidence sets, p-values, diagnostics, warnings and plots."
---

# API

Import the package as `import fabulous as fab`. Methods that take both parameters and observations take `theta` before `x`. Methods that evaluate a parameter grid take `grid` first.

For the first complete example, use the [quickstart](../quickstart.md). For the notation used in formulas, see [Theory](../theory.md).

```{eval-rst}
.. currentmodule:: fabulous

Statistics
----------

.. autosummary::
   :toctree: generated

   Statistic
   LogPosterior
   PosteriorRatio
   Waldo
   ACORE
   BFF
   PosteriorModel
   RatioModel
   as_posterior
   as_ratio

Calibration and sets
--------------------

.. autosummary::
   :toctree: generated

   Calibrator
   Grid
   ConfidenceSets
   SampledSets
   PValues
   hpd_indicators
   load

Diagnostics
-----------

.. autosummary::
   :toctree: generated

   diagnose
   Diagnosis
   coverage
   coverage_exact
   CoverageReport
   CoverageBins
   expected_coverage
   ExpectedCoverageReport
   power
   power_exact
   PowerReport

Warnings
--------

The :doc:`page of warnings <warnings>` explains each message.

.. autosummary::
   :toctree: generated

   FabulousWarning
   CalibrationWarning
   DataReuseWarning
   DiagnosticWarning
   GridWarning
   SamplingWarning

Modules
-------

.. autosummary::
   :toctree: generated

   plot
   examples
   adapters
   calibration.backends
```
