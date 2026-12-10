# How-to guides

Choose a recipe for the part of the workflow you are adapting.

## Connect and calibrate a model

- [Wrap your model](wrap-your-model.md). Match your model's output to a test statistic.
- [Choose a calibrator](choose-a-calibrator.md). Compare calibration methods against exact coverage on a reference problem.
- [Size the calibration budget](size-the-budget.md). Estimate how many simulations you need to calibrate a tail quantile.

## Build sets across a parameter space

- [Handle nuisance parameters](handle-nuisances.md). Calibrate with parameters that affect the simulator and report a set for the parameters of interest.
- [Go beyond a regular grid](go-beyond-a-grid.md). Test a single candidate, refine an existing grid, or sample candidates from a prior.

## Diagnose the result

- [Check coverage in many dimensions](check-coverage-in-many-dimensions.md). Use membership checks and pairwise diagnostic plots.
- [Check marginal calibration](check-marginal-calibration.md). Compare simulation-based calibration, TARP, and coverage estimates with local checks.

```{toctree}
:hidden:

wrap-your-model
choose-a-calibrator
size-the-budget
handle-nuisances
Go beyond a regular grid <go-beyond-a-grid>
check-coverage-in-many-dimensions
check-marginal-calibration
```
