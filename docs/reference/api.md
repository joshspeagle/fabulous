# API

Every public name is reached from the package, imported as `import fabulous as fab`.
Wherever a function or method takes both parameters and observations, the parameters
come first: `theta` before `x`, and a grid of parameters before `x`, as in the models'
`log_prob(theta, x)`. The theory keeps the notation λ(x; θ).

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
   PValues
   hpd_indicators

Diagnostics
-----------

.. autosummary::
   :toctree: generated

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

.. autosummary::
   :toctree: generated

   FabulousWarning
   CalibrationWarning
   DataReuseWarning
   GridWarning

Modules
-------

.. autosummary::
   :toctree: generated

   plot
   examples
   adapters
   calibration.backends
```
