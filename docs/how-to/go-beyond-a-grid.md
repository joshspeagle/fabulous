---
file_format: mystnb
kernelspec:
  name: python3
---

# Go beyond a grid

`confidence_sets` evaluates the statistic at every point of a grid for every
observation, so its cost grows with the number of points, and a regular grid of k points
per axis in p dimensions has k to the power p of them: 201 points per axis is 8 million
points in three dimensions. This guide answers three questions with fewer points: whether
one value of θ is in the set, where the set is in many dimensions, and what share of a
prior it holds.

The model is the mean of a three-dimensional Gaussian, `fab.examples.GaussianMean(3)`,
with unit noise and a prior N(0, 2²) on each coordinate, whose exact sets are known. Its
statistic is Waldo from the exact posterior moments, calibrated on 200,000 pairs, the
budget the warning asks for in three dimensions at level 0.9 ({doc}`size-the-budget`).

```{code-cell} python
import warnings

import numpy as np

import fabulous as fab

model = fab.examples.GaussianMean(3)
rng = np.random.default_rng(0)
theta_calibration = model.prior.sample(200_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)
statistic = fab.Waldo.from_moments(model.posterior.mean, model.posterior.cov)
calibrator = fab.Calibrator(statistic, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng)

x_obs = np.array([[1.0, -0.5, 2.0]])
```

## Test one value of θ

Whether θ is in the 90% set is whether λ(x; θ) is at most the critical value at θ, and
neither needs a grid:

```{code-cell} python
theta = np.array([[1.0, 0.0, 1.5]])
statistic.paired(x_obs, theta) <= calibrator.critical_values(theta, 0.9)
```

This is a test of the hypothesis that the parameters equal θ, at level α = 0.1. For a
`"pvalue"` calibrator, `calibrator.pvalues(x, [theta])` gives its p-value. Sets already
built answer the same question at any θ, on the grid or not, with
`sets.contains(theta)`, which evaluates the statistic and the calibrator at θ itself.

## Zoom in on the set

A set in several dimensions occupies a small part of the range a grid must cover, so
most points of a fine grid over that range are spent outside it. A coarse grid finds the
set's bounding box, and a fine grid over that box, widened by one coarse spacing on each
side, resolves it. The coarse grid here has 21 points per axis over [−8, 8], 4 prior
standard deviations on each side. Its corners lie far from the calibration parameters,
where the calibrator warns that it extrapolates; the sets do not reach them, so that
warning is silenced for this grid.

```{code-cell} python
coarse = fab.Grid.regular([[-8, 8]] * 3, 21)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    warnings.filterwarnings("ignore", message=".*gap of the calibration parameters")
    coarse_sets = calibrator.confidence_sets(x_obs, coarse, 0.9)
print(caught[0].message)
spacing = 16 / 20
box = coarse_sets.intervals()[0, 0] + [-spacing, spacing]
fine = fab.Grid.regular(box.tolist(), 41)
sets = calibrator.confidence_sets(x_obs, fine, 0.9)
sets.intervals()[0, 0]
```

The coarse grid warns that the set spans fewer than 10 of its spacings along an axis,
which is the signal to refine it. The two grids hold 21³ + 41³ = 78,182 points, against
about 1.3 million for a grid with the fine grid's spacing, 0.14 to 0.16, over all of
[−8, 8]³. On the fine grid the
calibrated set agrees with the exact Neyman set at nearly every point:

```{code-cell} python
exact = model.confidence_sets(x_obs, fine, 0.9, statistic="waldo")[0]
print(f"agreement {np.mean(sets.mask[0, 0] == exact):.4f}")
cell = np.prod(np.ptp(fine.bounds, axis=1) / 40)  # the volume of one grid cell
print(f"volume {sets.volume[0, 0]:.1f}, exact {exact.sum() * cell:.1f}")
```

The disagreements lie at the set's boundary, where the statistic is within 10% of the
exact critical value and the calibration's error decides which side a point falls on. A part of the set narrower than the
coarse spacing can be missed by the coarse grid, so the zoom suits sets that are one
region; for a set of several pieces, such as that of a posterior with several modes,
zoom on each piece or use a finer coarse grid.

## Sample the grid from a prior

A grid drawn from a distribution, `fab.Grid.sample`, puts its points where that
distribution puts its mass. On such a grid, `volume` is the set's share of the points,
an estimate of the probability the distribution gives the set, not its volume in θ. Here
the grid is 50,000 draws from the model's prior:

```{code-cell} python
sampled = fab.Grid.sample(model.prior, 50_000, rng=1)
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*gap of the calibration parameters")
    prior_sets = calibrator.confidence_sets(x_obs, sampled, 0.9)
print(f"prior probability of the set: {prior_sets.volume[0, 0]:.3f}")
```

That share has a Monte Carlo error of about √(p(1 − p)/m) for m points, here about
0.002. `intervals` on a sampled grid is the inner projection, the range of the set's
points, with a `GridWarning`, since no spacing extends it; `points` returns the points
themselves, for plotting or for any summary of one's own.
