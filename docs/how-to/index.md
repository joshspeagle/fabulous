---
myst:
  html_meta:
    description: Guides to wrapping a model, choosing and tuning a calibrator, handling nuisance parameters, saving results and checking coverage.
---

# How-to guides

Choose a recipe for the part of the workflow you are adapting.

## Connect and calibrate a model

- [Wrap your model](wrap-your-model.md). Match your model's output to a test statistic.
- [Calibrate an `sbi` likelihood or ratio network](calibrate-sbi-likelihoods-and-ratios.md). Use the networks of `NLE` and `NRE`, and avoid the unnormalized densities built from them.
- [Choose a calibrator](choose-a-calibrator.md). Compare calibration methods against exact coverage on a reference problem.
- [Size the calibration budget](size-the-budget.md). Estimate how many simulations you need to calibrate a tail quantile.
- [Tune the calibration learner](tune-the-learner.md). Choose a learner's options with `GridSearchCV`, and read from a learning curve whether more pairs would help.

## Build sets across a parameter space

- [Handle nuisance parameters](handle-nuisances.md). Calibrate with parameters that affect the simulator and report a set for the parameters of interest.
- [Go beyond a regular grid](go-beyond-a-grid.md). Test a single candidate, refine an existing grid, sample candidates from a prior, or describe a set of four or more parameters by draws.

## Use the results

- [Use p-values](use-p-values.md). Test one value of θ, with or without nuisance parameters, and read sets at any level.
- [Save results and make tables of them](save-and-tabulate.md). Write a file that opens without the calibrator, or continue in pandas or xarray.

## Diagnose the result

- [Check coverage in many dimensions](check-coverage-in-many-dimensions.md). Use membership checks and pairwise diagnostic plots.
- [Read a calibration plot](../gallery/calibration.md). Match the pattern in a plot to its meaning and its remedy.
- [Check marginal calibration](check-marginal-calibration.md). Compare simulation-based calibration, TARP, and coverage estimates with local checks.
- [Compare the power of two methods](compare-power.md). Take the difference in set volume on the same test pairs, with its standard error.
- [Look up a warning](../reference/warnings.md). Find a message, what it means, and what to do.

```{toctree}
:hidden:

wrap-your-model
Calibrate an sbi likelihood or ratio <calibrate-sbi-likelihoods-and-ratios>
choose-a-calibrator
size-the-budget
tune-the-learner
handle-nuisances
Go beyond a regular grid <go-beyond-a-grid>
use-p-values
Save and tabulate results <save-and-tabulate>
check-coverage-in-many-dimensions
check-marginal-calibration
compare-power
```
