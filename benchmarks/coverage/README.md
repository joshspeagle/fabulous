# Coverage of two commits

`run.py` compares the package of the working tree with that of another commit: the
coverage of the sets that each calibrates, the time and the peak memory. Run it from the
repository root:

```bash
python benchmarks/coverage/run.py --against main
python benchmarks/coverage/run.py --against main --examples scale step --methods quantile \
    --sizes 10000 50000 --levels 0.9 --seeds 5 --jobs 2
```

By default it runs every example with `"quantile"`, `"pvalue"` and
`"quantile_conformal"` at 10,000 pairs, the levels 0.68, 0.90 and 0.95 and five seeds.
`--methods` takes any method of `fab.Calibrator`. `--jobs` is the number of fits at a time.
Each fit uses one thread unless `OMP_NUM_THREADS` says otherwise. The default run makes 270
fits and takes an estimated two hours with one job on a 4-core 2.3 GHz Xeon, from 5 s for a
fit of `"pvalue"`, 15 s for `"quantile"` and 40 to 90 s for `"quantile_conformal"`.

## What it runs

The examples and the evaluation are those of `tests/exact_coverage.py` in the working
tree, for both commits. The first four are smooth: `gaussian`, `heteroscedastic`,
`heteroscedastic_2d` and `counting`. The other five are hard, and each has one property that
the smooth ones lack. In the first four of these, λ = x² with x ~ N(0, s(θ)²) and θ uniform,
so that Λ_θ ~ s(θ)² χ²₁.

| Example | Law of the statistic |
|---|---|
| `scale` | s(θ) = 10^θ on [−1.5, 1.5] |
| `infinite` | s = 1 on [−1, 1], and λ = +inf with probability 0.3 at every θ |
| `step` | s = 1 for θ < 0 and 2 for θ > 0, on [−1, 1] |
| `edge` | s(θ) = 1 + 9 exp(−100 θ) on [0, 1] |
| `nuisance` | the likelihood ratio of `fab.examples.OnOff` with ν fixed at 1 (`"fixed_background"`), whose law moves with ν, calibrated with the maximum over 9 values of ν; coverage is evaluated at each of 11 values of θ with each of those ν |

Coverage is computed from these laws at each point of a grid, so its only randomness is that
of the calibration set and of the fit. The other commit's `src` is extracted into a
temporary folder that is removed at the end. Every fit runs in a new process, and the run
stops if the two commits did not simulate the same data. The rows of an example, method and
size are printed when its fits are done, so an interrupted run keeps the earlier ones. Where
either package refuses a method on an example, such as `"marginal_conformal"` on `nuisance`,
one row names the two and gives the package's message.

## How to read it

Each row gives the mean over the seeds for the commit and for the tree, then the mean of
the paired differences, tree minus commit, with its standard error in parentheses (`nan`
for one seed).

* *Worst coverage* is the smallest coverage over the grid. It should be near the level or
  above it.
* *Mean coverage* is the average over the grid, weighted by the proposal. A value near the
  level can hide a region with no coverage, so read it beside the worst.
* *Fit* is the time to simulate the pairs, evaluate the statistic and fit. It includes the
  import of PyTorch, which the package makes at a learner's first use. *Evaluation* is the
  time to compute the coverage. Times depend on the load of the machine: use `--jobs 1` on
  an idle one to compare them.
* *Peak* is the largest resident memory of the process, imports included, after the fit
  and at the end. The imports of a PyTorch learner are most of it at these sizes, and they are
  the same for both commits, so read the difference.

The pairing removes the variation of the simulated data. It does not remove that of the
learner's own random draws when a commit changes how they are made, and then a difference
within two standard errors is no evidence of a change.
