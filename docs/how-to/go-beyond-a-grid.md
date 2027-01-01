---
myst:
  html_meta:
    description: Test single candidate values, refine a coarse grid around a confidence set, or sample candidates from a prior in three or more dimensions.
file_format: mystnb
kernelspec:
  name: python3
---

# Go beyond a grid

A regular grid with $k$ points per axis has $k^p$ points for $p$ parameters. Pick the computation that answers your question.

- Check membership for a specific candidate with `Calibrator.contains`.
- Refine a coarse grid around the set to resolve a boundary.
- Sample candidates from a prior to estimate the prior mass the set contains.

Use a three-dimensional Gaussian mean to compare the computations. The example
uses 200,000 calibration pairs to populate neighborhoods in three dimensions.
See [how to size the calibration budget](size-the-budget.md).

```{code-cell} python
import warnings

import numpy as np

import fabulous as fab

model = fab.examples.GaussianMean(3)
rng = np.random.default_rng(0)
theta_calibration = model.prior.sample(200_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)
statistic = fab.Waldo.from_moments(model.posterior.mean, model.posterior.cov)
calibrator = fab.Calibrator(
    statistic,
    levels=0.9,
    random_state=rng,
)
calibrator.fit(theta_calibration, x_calibration)

x_obs = np.array([[1.0, -0.5, 2.0]])
```

## Test one value of θ

Whether θ is in the 90% set is whether λ(x; θ) is at most the critical value at θ, and
neither needs a grid:

```{code-cell} python
theta = np.array([[1.0, 0.0, 1.5]])
calibrator.contains(theta, x_obs, 0.9)
```

At level 0.90, membership corresponds to a test at significance level 0.10.
If you fit with `"pvalue"`, `"marginal_conformal"`, or `"partition"`, call
`calibrator.pvalues(theta, x_obs)` for the p-value ({doc}`use-p-values`). The split-conformal methods
`"marginal_conformal"` and `"partition"` also support `randomize=True`.
If you already have a `ConfidenceSets` object, use its `contains(theta)` method
to check a candidate on or off the original grid.

## Zoom in on the set

A set in several dimensions occupies a small part of the range a grid must cover, so
most points of a fine grid over that range are spent outside it. A coarse grid finds the
set's bounding box, and a fine grid over that box, widened by one coarse spacing on each
side, resolves it. The coarse grid here has 21 points per axis over [−8, 8], 4 prior
standard deviations on each side. The outer shell of that cube lies far from the
calibration parameters, where the calibrator warns that it extrapolates; the set does
not reach it, so that warning is silenced for the rest of the page.

```{code-cell} python
warnings.filterwarnings(
    "ignore", ".*gap of the calibration parameters", fab.CalibrationWarning
)
coarse = fab.Grid.regular([[-8, 8]] * 3, 21)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", fab.GridWarning)
    coarse_sets = calibrator.confidence_sets(coarse, x_obs, 0.9)
print(caught[0].message)
box = coarse_sets.intervals()[0, 0] + coarse.spacing[:, None] * [-1, 1]
fine = fab.Grid.regular(box, 41)
sets = calibrator.confidence_sets(fine, x_obs, 0.9)
full = np.prod(np.floor(16 / fine.spacing) + 1)  # the fine spacing over all of [-8, 8]³
print(f"{len(coarse) + len(fine):,} points, against {full:,.0f}")
sets.intervals()[0, 0]
```

The coarse grid warns that the set spans fewer than 10 of its spacings along an axis,
which is the signal to refine it. The two grids together hold far fewer points than a
grid with the fine grid's spacing over all of [−8, 8]³, as printed. On the fine grid the
calibrated set agrees with the exact Neyman set at nearly every point:

```{code-cell} python
exact = model.confidence_sets(fine, x_obs, 0.9, statistic="waldo")
print(f"agreement {np.mean(sets.mask == exact.mask):.4f}")
print(f"volume {sets.volume[0, 0]:.1f}, exact {exact.volume[0, 0]:.1f}")
```

```{code-cell} python
:tags: [remove-cell]
assert np.mean(sets.mask == exact.mask) > 0.98
```

The disagreements lie at the set's boundary, where the statistic is close to the
critical value and the calibration's error decides which side a point falls on.

The coarse grid can miss any part of the set narrower than its spacing: a thin tip of
an elongated set, or a whole piece of a set of several pieces, such as that of a
posterior with several modes. The fine grid then cuts the set off at its edge, and
`confidence_sets` warns that a set touches the grid's boundary. When it does, widen the
box, or use a finer coarse grid.

## Sample the grid from a prior

A grid drawn from a distribution, `fab.Grid.sample`, puts its points where that
distribution puts its mass. On such a grid, `volume` is the set's share of the points,
an estimate of the probability the distribution gives the set, not its volume in θ. Here
the grid is 50,000 draws from the model's prior. Its tails also reach past the
calibration parameters, and the filter set above keeps the extrapolation warning silent:

```{code-cell} python
sampled = fab.Grid.sample(model.prior, 50_000, rng=1)
prior_sets = calibrator.confidence_sets(sampled, x_obs, 0.9)
print(f"prior probability of the set: {prior_sets.volume[0, 0]:.3f}")
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

share = prior_sets.volume[0, 0]
glue("share_error", float(np.sqrt(share * (1 - share) / len(sampled))))
```

A share s from m points has a Monte Carlo error of about √(s(1 − s)/m), here
{glue:text}`share_error:.4f`. On a sampled grid, `intervals` gives the range of the set's points with a
`GridWarning`, and `sets.points(i, level)` returns the points themselves.
