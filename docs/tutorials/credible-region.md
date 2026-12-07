---
file_format: mystnb
kernelspec:
  name: python3
---

# Diagnosing a credible region

`fab.coverage` diagnoses any method that produces regions, not only the confidence sets
of fabulous: it needs only whether each region contains its true θ. This tutorial uses
it to find where the 90% credible region of a two-parameter posterior fails to cover,
diagnoses a second region built by hand, and then calibrates the same posterior into
confidence sets and measures how close to 90% they cover.

The model is the mean of a two-dimensional Gaussian with unit noise,
X ∣ θ ~ N(θ, I), and the posterior uses the prior θ ~ N(0, 1.5² I).

```{code-cell} python
import warnings

import numpy as np
from scipy import stats

import fabulous as fab

model = fab.examples.GaussianMean(dim=2, sigma=1.0, prior_scale=1.5)
rng = np.random.default_rng(0)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

## Diagnose the credible region

Coverage is a function of θ, so the held-out pairs draw θ uniformly over the region of
interest, here the square [−4, 4]², rather than from the prior. `fab.hpd_indicators`
says whether each θᵢ lies in the 90% highest-posterior-density region of its xᵢ,
computed on a grid that holds nearly all of the posterior's mass, with a spacing of
0.2, a quarter of the posterior's standard deviation of 0.83.

```{code-cell} python
theta_test = rng.uniform(-4, 4, size=(4_000, 2))
x_test = model.simulate(theta_test, rng=rng)
grid = fab.Grid.regular([[-7, 7], [-7, 7]], 71)

credible = fab.hpd_indicators(model.posterior, theta_test, x_test, grid, 0.9)
```

`fab.coverage` estimates the coverage C(θ) from these indicators. In two dimensions its
plot colors each held-out θ by the estimate, and rings mark the θ whose band lies below
the nominal level:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the posterior's 90% credible region over the square [−4, 4]², with rings on the θ estimated to under-cover.
  image:
    alt: A square of colored points, above 0.9 in the center and paler, down to about 0.3, toward the border, where rings mark most of the points along all four edges.
---
report = fab.coverage(credible, theta_test, level=0.9, bins=9, rng=rng)
report.plot()
print(report.summary())
```

The region over-covers near θ = 0 and under-covers far from it, where the prior shrinks
the posterior toward zero and away from the true θ. Its coverage averaged over the prior
is 90% ({doc}`../concepts/coverage`), but the square gives more weight to the edges than
the prior does, so the average over the square is well below.

The estimate is smoothed by a classifier. Beside it, the report holds the fraction
covered in quantile cells of θ, here `bins=9` cells in a 3 × 3 table, each with an
exact Clopper–Pearson interval for the cell's average, in `report.bins.lower` and
`report.bins.upper`:

```{code-cell} python
report.bins.estimate.reshape(3, 3).round(2)  # rows: θ₁ low to high; columns: θ₂
```

The center cell covers more than 90%, and the corner cells cover about 70%.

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

It fails in the same way, since it is built from the same posterior.

## Calibrate the posterior

`fab.Calibrator` turns the same posterior into confidence sets, with its negative
log-posterior as the statistic. The calibration pairs cover the whole grid, so that no
critical value is extrapolated; how many pairs a level needs is the subject of
{doc}`../concepts/calibration`. Some sets of observations far from the origin reach the
grid's boundary, but the checks below decide whether a set contains θ at θ itself, so a
set cut off there does not affect them, and the grid's warning about that case is
silenced. The 120,000 pairs are fitted with the gradient boosting learner, faster than the
default network, which takes over two minutes for them
({doc}`../how-to/choose-a-calibrator`).

```{code-cell} python
theta_calibration = rng.uniform(-7, 7, size=(120_000, 2))
x_calibration = model.simulate(theta_calibration, rng=rng)
calibrator = fab.Calibrator(
    model.posterior,
    levels=0.9,
    estimator=fab.calibration.backends.boosting_quantile(),
    random_state=rng,
)
calibrator.fit(theta_calibration, x_calibration)

warnings.filterwarnings(
    "ignore", message=".*touch the grid's boundary", category=fab.GridWarning
)
sets = calibrator.confidence_sets(grid, x_test, 0.9)
```

The same diagnostic, run on the same held-out pairs, estimates the coverage of the
calibrated sets:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the calibrated 90% confidence sets from the same posterior, on the same held-out pairs; the color scale is narrower than in the figure above.
  image:
    alt: A square of colored points, between about 0.79 and 0.97 everywhere, with a few rings near the top and bottom edges.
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
at each held-out θ is the probability that the statistic stays below the learned
critical value there:

```{code-cell} python
critical = calibrator.critical_values(theta_test, 0.9)
exact = model.law(theta_test, statistic="log_posterior").cdf(critical)
print(f"exact coverage from {exact.min():.3f} to {exact.max():.3f}")
print(f"below 0.87 at {np.mean(exact < 0.87):.1%} of the held-out θ")
close = np.mean(np.abs(calibrated.estimate - exact) < 0.03)
print(f"smoothed estimate within 0.03 of it at {close:.0%} of the held-out θ")
```

The exact coverage of the calibrated sets stays within a few points of 90% at every
held-out θ, where the credible region's fell to about 70% in the corner cells of the
table above. Their departures from 90% are the local error of the learned critical
values, which shrinks as the number of calibration pairs grows
({doc}`../concepts/calibration`). The smoothed estimate is less precise: it lies within
0.03 of the exact coverage at about three quarters of the held-out θ, and its lowest
point is its own error, below the exact minimum. For a model without an exact law,
counts at chosen θ, as in the lattice above, are the check on it.
