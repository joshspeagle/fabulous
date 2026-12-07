---
file_format: mystnb
kernelspec:
  name: python3
---

# Go beyond a grid

`confidence_sets` evaluates the statistic at every point of a grid for every
observation, so its cost grows with the number of points, and a regular grid of k points
per axis in p dimensions has k to the power p of them: 201 points per axis is 8 million
points in three dimensions. This guide answers three questions with fewer points:

- whether one value of θ is in the set, with no grid;
- where the set is in many dimensions, with a coarse grid and then a fine one;
- what share of a prior the set holds, with a grid drawn from the prior.

The model is the mean of a three-dimensional Gaussian, `fab.examples.GaussianMean(3)`,
with unit noise and a prior N(0, 2²) on each coordinate, whose exact sets are known. Its
statistic is Waldo from the exact posterior moments, calibrated on 200,000 pairs, the
budget that {doc}`size-the-budget` gives for three parameters at level 0.9. At that
budget the calibration uses the gradient boosting learner, which fits in seconds where
the default network takes minutes ({doc}`choose-a-calibrator`).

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
    estimator=fab.calibration.backends.boosting_quantile(),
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

This is a test of the hypothesis that the parameters equal θ, at level α = 0.1. Any
calibrator but a `"quantile"` one also gives its p-value,
`calibrator.pvalues(theta, x_obs).values`. `contains` decides membership as the sets that
`confidence_sets` builds do, and takes `randomize=True` too. Sets already built, randomized or
not, answer the same question at any θ, on their grid or off it, with
`sets.contains(theta)`.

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
exact = model.confidence_sets(fine, x_obs, 0.9, statistic="waldo")[0]
print(f"agreement {np.mean(sets.mask[0, 0] == exact):.4f}")
print(f"volume {sets.volume[0, 0]:.1f}, exact {exact.sum() * np.prod(fine.spacing):.1f}")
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

A share s from m points has a Monte Carlo error of about √(s(1 − s)/m), here about
0.002. On a sampled grid, `intervals` gives the range of the set's points with a
`GridWarning`, and `sets.points(i, level)` returns the points themselves.
