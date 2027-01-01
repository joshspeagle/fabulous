---
myst:
  html_meta:
    description: "The ideas behind calibrated confidence sets: coverage, the Neyman construction, separate simulations, statistics, calibration and nuisances."
---

# Concepts

A confidence set is a rule you apply to data. To assess its coverage at a given parameter value, imagine repeating the experiment with that value held fixed. The coverage is the fraction of resulting sets that contain it.

- [Local and average coverage](coverage.md) explains why a credible region's coverage can vary across parameter values.
- [The Neyman construction](neyman.md) turns tests at individual parameter values into a set for the observed data.
- [Training, calibration and test pairs](data-split.md) says which simulations each step may read, and measures what goes wrong when two steps share them.
- [Statistics](statistics.md) connects the score used by each test to an inference model.
- [Calibration](calibration.md) describes how to estimate the tests' critical values from simulations.
- [Nuisance parameters, power and priors](nuisances-power-priors.md) explains how the construction handles extra parameters and what changes set size.
- [Theory and notation](../theory.md) gives the formal definitions and assumptions.

```{toctree}
:hidden:

coverage
neyman
data-split
statistics
calibration
nuisances-power-priors
Theory and notation <../theory>
```
