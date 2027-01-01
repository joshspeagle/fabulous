---
myst:
  html_meta:
    description: Estimate where the 90% credible region of a two-parameter posterior covers below 90%, then calibrate the posterior and compare the coverage.
file_format: mystnb
kernelspec:
  name: python3
---

# Diagnosing a credible region

A posterior can assign 90% probability to a credible region even where repeat experiments include the true parameter less often. Use test simulations to estimate where that happens for a two-parameter posterior. Then calibrate the same posterior and compare the coverage of its confidence sets.

The model is the mean of a two-dimensional Gaussian with unit noise,
X ∣ θ ~ N(θ, I), and the posterior uses the prior θ ~ N(0, 1.5² I).

```{code-cell} python
import warnings

import numpy as np
from scipy import stats

import fabulous as fab

model = fab.examples.GaussianMean(dim=2, sigma=1.0, prior_scale=1.5)
rng = np.random.default_rng(0)

# no training pairs: the posterior is exact here
theta_test = rng.uniform(-4, 4, size=(4_000, 2))
x_test = model.simulate(theta_test, rng=rng)
theta_calibration = rng.uniform(-7, 7, size=(120_000, 2))  # for the last section
x_calibration = model.simulate(theta_calibration, rng=rng)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
```

## Diagnose the credible region

Coverage is a function of θ, so the test pairs draw θ uniformly over the region of
interest, here the square [−4, 4]², rather than from the prior. `fab.hpd_indicators`
says whether each θᵢ lies in the 90% highest-posterior-density region of its xᵢ,
computed on a grid that holds nearly all of the posterior's mass, with a spacing of
0.2, a quarter of the posterior's standard deviation of 0.83.

```{code-cell} python
grid = fab.Grid.regular([[-7, 7], [-7, 7]], 71)

credible = fab.hpd_indicators(model.posterior, theta_test, x_test, grid, 0.9)
```

`fab.coverage` estimates the coverage C(θ) from these indicators. In two dimensions its
plot colors each test θ by the estimate, on a scale centered on the nominal level: orange
below it, indigo above it and gray at it. The scale runs from 0.8, where the region misses
twice as often as it should, to 1. Rings mark the θ whose band excludes the nominal level, on
either side:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the posterior's 90% credible region over the square [−4, 4]², with rings on the θ whose band excludes 0.9.
  image:
    alt: A square of colored points, indigo in the center, gray around it, and orange toward the border, with rings around many of the indigo and the orange points.
---
report = fab.coverage(credible, theta_test, level=0.9, bins=9, rng=rng)
report.plot()
print(report.summary())
```

The region over-covers near θ = 0 and under-covers far from it, where the prior shrinks
the posterior toward zero and away from the true θ. Its coverage averaged over the prior
is 90% ({doc}`../concepts/coverage`), but the square gives more weight to the edges than
the prior does, and the average over the square is {glue:text}`square_mean:.2f`.

The estimate is smoothed by a classifier. Beside it, the report holds the fraction
covered in quantile cells of θ, here `bins=9` cells in a 3 × 3 table, each with an
exact Clopper–Pearson interval for the cell's average, in `report.bins.lower` and
`report.bins.upper`:

```{code-cell} python
report.bins.estimate.reshape(3, 3).round(2)  # rows: θ₁ low to high; columns: θ₂
```

```{code-cell} python
:tags: [remove-cell]
cells = report.bins.estimate.reshape(3, 3)
corners = cells[::2, ::2]
glue("square_mean", float(report.estimate.mean()))
glue("center", float(cells[1, 1]))
glue("corner_low", float(corners.min()))
glue("corner_high", float(corners.max()))
assert cells[1, 1] > 0.9 and corners.max() < 0.85 and report.estimate.mean() < 0.87
```

The center cell covers {glue:text}`center:.2f`, more than 90%, and the corner cells cover from
{glue:text}`corner_low:.2f` to {glue:text}`corner_high:.2f`.

## Diagnose a region built by hand

The indicators can come from any method. This one is a box: in each coordinate, the
posterior mean plus or minus z standard deviations. The posterior's coordinates are
independent, so a box whose sides each hold √0.9 of their coordinate's mass holds 90% of
the posterior's mass.

```{code-cell} python
z = stats.norm.ppf(0.5 + np.sqrt(0.9) / 2)
mean = model.posterior.mean(x_test)
sd = np.sqrt(model.posterior.cov(x_test))  # cov gives the variance of each coordinate
box = np.all(np.abs(theta_test - mean) <= z * sd, axis=1)
print(fab.coverage(box, theta_test, level=0.9, rng=rng).summary())
```

```{code-cell} python
:tags: [remove-cell]
assert np.mean(box) < 0.87
```

It fails in the same way, since it is built from the same posterior.

## Calibrate the posterior

`fab.Calibrator` turns the same posterior into confidence sets, with its negative
log-posterior as the statistic. The calibration pairs are
{doc}`separate from the test pairs <../concepts/data-split>` and cover the whole grid, so that no
critical value is extrapolated; how many pairs a level needs is the subject of
{doc}`../concepts/calibration`. Some sets of observations far from the origin reach the
grid's boundary, but the checks below decide whether a set contains θ at θ itself, so a
set cut off there does not affect them, and the grid's warning about that case is
silenced.

```{code-cell} python
calibrator = fab.Calibrator(
    model.posterior,
    levels=0.9,
    random_state=rng,
)
calibrator.fit(theta_calibration, x_calibration)

warnings.filterwarnings(
    "ignore", message=".*touch the grid's boundary", category=fab.GridWarning
)
sets = calibrator.confidence_sets(grid, x_test, 0.9)
```

The same diagnostic, run on the same test pairs, estimates the coverage of the
calibrated sets:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the calibrated 90% confidence sets from the same posterior, on the same test pairs and the same scale of colors.
  image:
    alt: A square of colored points, mostly gray, the color of the nominal level, with some patches tending to indigo or to orange.
---
calibrated = fab.coverage(sets, theta_test, rng=rng)
calibrated.plot()
print(calibrated.summary())
```

The smoothed estimate has errors of its own, largest at the edges and corners of the
square, where each θ has neighbors on one side only. Since this simulator can be run at
any θ, the coverage can also be counted directly, with 1,000 simulations at each point
of a 3 × 3 lattice over the square, laid out as the table above:

```{code-cell} python
theta_check = fab.Grid.regular([[-4, 4], [-4, 4]], 3).points
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(grid, x, 0.9),
    model.simulate,
    theta_check,
    n_rep=1_000,
    rng=rng,
)
check.estimate.reshape(3, 3).round(3)  # rows: θ₁ = −4, 0, 4; columns: θ₂
```

Each count has a Monte Carlo standard error of √(0.9 · 0.1 / 1000) ≈ 0.01. This model
also gives the exact law of the statistic, so the exact coverage of the calibrated sets
at each test θ is the probability that the statistic stays below the learned
critical value there:

```{code-cell} python
critical = calibrator.critical_values(theta_test, 0.9)
exact = model.law(theta_test, statistic="log_posterior").cdf(critical)
print(f"exact coverage from {exact.min():.3f} to {exact.max():.3f}")
print(f"below 0.87 at {np.mean(exact < 0.87):.1%} of the test θ")
close = np.mean(np.abs(calibrated.estimate - exact) < 0.03)
print(f"smoothed estimate within 0.03 of it at {close:.0%} of the test θ")
```

```{code-cell} python
:tags: [remove-cell]
lowest = calibrated.estimate.argmin()
glue("exact_low", float(exact.min()))
glue("exact_high", float(exact.max()))
glue("close", float(close))
glue("smoothed_low", float(calibrated.estimate[lowest]))
glue("exact_there", float(exact[lowest]))
assert exact.min() > corners.max()
```

The exact coverage of the calibrated sets stays between {glue:text}`exact_low:.2f` and
{glue:text}`exact_high:.2f` at the test θ, where the credible region's fell to
{glue:text}`corner_low:.2f` in a corner cell of the table above. The departures from 90% are
the local error of the learned critical values, which shrinks as the number of calibration
pairs grows ({doc}`../concepts/calibration`). The smoothed estimate has a larger error: it
lies within 0.03 of the exact coverage at {glue:text}`close:.0%` of the test θ, and at the
θ of its lowest value, {glue:text}`smoothed_low:.2f`, the exact coverage is
{glue:text}`exact_there:.2f`. For a model without an exact law,
counts at chosen θ, as in the lattice above, are the check on it.
