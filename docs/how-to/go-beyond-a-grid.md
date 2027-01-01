---
myst:
  html_meta:
    description: Test single candidate values, refine a coarse grid around a confidence set, sample candidates from a prior, or describe a set by draws without a grid.
file_format: mystnb
kernelspec:
  name: python3
---

# Go beyond a grid

A regular grid with $k$ points per axis has $k^p$ points for $p$ parameters. With 25 points per axis that is 15,625 points for three parameters and 9,765,625 for five. Pick the computation that answers your question.

- [Test one value of θ](#beyond-one) with `Calibrator.contains`, for any number of parameters.
- [Zoom in on the set](#beyond-zoom) with a second grid, for up to three parameters.
- [Sample the grid from a prior](#beyond-prior) to estimate the prior probability of the set.
- [Describe a set of four or more parameters](#beyond-draws) with `Calibrator.sample_sets`, which draws points in the set and gives its volume, its intervals and a corner plot.

The first three sections use a three-dimensional Gaussian mean. The example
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

(beyond-one)=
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

(beyond-zoom)=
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

(beyond-prior)=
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

(beyond-draws)=
## Describe a set of four or more parameters

`Calibrator.sample_sets` needs no grid. It finds an ellipsoid around the set, draws θ uniformly in it, and tests each draw as `contains` does. The share of the draws that the set accepts gives its volume, and the accepted draws show its shape.

Use a grid for one or two parameters. At the resolution of its spacing, it shows whether a set is empty or has several pieces, and it warns when a set reaches its edge. Use either a grid or draws for three. From four parameters on, use the draws.

In the example, five unknown signals are measured by five detectors, and each detector also records 0.4 of the signal of each neighbor. The noise is Gaussian with a standard deviation of 0.6. The posterior under a flat prior is then Gaussian, and it stands in for your trained one. Its density is needed up to a constant.

```{code-cell} python
response = np.eye(5) + 0.4 * (np.eye(5, k=1) + np.eye(5, k=-1))
noise = 0.6


def simulate(theta, rng):
    return rng.normal(theta @ response.T, noise)


class Posterior:
    def log_prob(self, theta, x):
        return -0.5 * np.sum(((x - theta @ response.T) / noise) ** 2, axis=1)

    def sample(self, n, x, *, rng):
        noisy = rng.normal(x[:, None], noise, (len(x), n, 5))
        return noisy @ np.linalg.inv(response).T


theta_calibration = rng.uniform(-10, 10, (100_000, 5))
x_calibration = simulate(theta_calibration, rng)
calibrator = fab.Calibrator(Posterior(), method="marginal_conformal", levels=[0.68, 0.9])
calibrator.fit(theta_calibration, x_calibration)

theta_true = np.array([[6.0, -2.0, 1.0, 3.0, 0.0]])
x_obs = simulate(theta_true, rng)
sets = calibrator.sample_sets(x_obs, [0.68, 0.9], rng=1)
sets
```

The statistic here is half of a χ² variable with five degrees of freedom at every θ. So one critical value serves all θ, and `"marginal_conformal"` estimates it. For a statistic whose law changes with θ, keep the default method, as in the sections above.

The exact set is an ellipsoid, so its volume and its intervals are known. Each of these sets took {glue:text}`calls:,.0f` tests of θ:

```{code-cell} python
from scipy import special, stats

radius = noise * np.sqrt(stats.chi2.ppf(sets.levels, 5))
ball = np.pi**2.5 / special.gamma(3.5)
exact_volume = ball * radius**5 / np.linalg.det(response)
for j, level in enumerate(sets.levels):
    print(
        f"level {level}: volume {sets.volume[0, j]:.0f}, exact {exact_volume[j]:.0f}, "
        f"relative error {sets.volume_error[0, j]:.3f}"
    )

center = np.linalg.solve(response, x_obs[0])
half = radius[1] * np.sqrt(np.diag(np.linalg.inv(response.T @ response)))
print("\n90% intervals     exact")
for (low, high), c, h in zip(sets.intervals()[0, 1], center, half):
    print(f"[{low:5.2f}, {high:5.2f}]    [{c - h:5.2f}, {c + h:5.2f}]")
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
glue("calls", float(sets.calls[0, 0]))
assert sets.calls[0, 0] == sets.calls[0, 1]
# four errors of the draws, and four of the critical value from 100,000 pairs
assert np.all(np.abs(sets.volume[0] / exact_volume - 1) < 4 * sets.volume_error[0] + 0.03)
ends = np.abs(sets.intervals()[0, 1] - np.column_stack([center - half, center + half]))
assert np.all(ends < 0.05 * 2 * half[:, None])
```

`plot` draws up to 3,000 accepted θ of each level. A cross or a line marks the true θ. The bars on the diagonal end at the θ drawn, and `intervals` reaches slightly farther:

```{code-cell} python
---
mystnb:
  figure:
    caption: The accepted θ of the sets at the levels 0.68 and 0.9, for each pair of parameters and, on the diagonal, for each parameter. The smaller set has the stronger color.
  image:
    alt: A corner plot of five parameters. Each panel below the diagonal shows a filled ellipse of points in two shades, the stronger one inside the weaker one. Neighboring parameters have ellipses that slope downward. The panels on the diagonal hold two horizontal bars, the one for the level 0.9 longer.
---
sets.plot(points=theta_true);
```

With `subset`, the plot shows some of the parameters. It is the same projection of the same draws:

```{code-cell} python
---
mystnb:
  figure:
    caption: The same sets, projected onto the first two parameters.
  image:
    alt: One panel with an ellipse of points that slopes downward, in two shades, the stronger one inside the weaker one, and a cross for the true value.
---
sets.plot(subset=[0, 1], points=theta_true);
```

The points are uniform on the set. They are not draws from a posterior, and where they look denser in a panel the set is thicker in the parameters not shown.

To decide whether one θ is in the set, use `sets.contains` or `Calibrator.contains`. They evaluate the calibrated test at that θ, so their answer does not depend on the draws. An interval or a region drawn around the points would accept other θ. For sets of many held-out observations, `fab.coverage` and `fab.power` take the sets themselves. `fab.power` needs every set to have been found.

### Read the error and the warnings

`volume_error` is the standard error of the volume divided by the volume. The draws stop when it is at most `error`, 0.02 by default, or when `max_calls` θ were tested. It covers the draws alone. The error of the critical value adds to it, and so does any part of the set that the search missed ([theory](#theory-sampled-sets)).

`found` is False when the search met too few θ of the set to describe it, fewer than 2p + 1. The volume and the intervals are then NaN. The set can be empty, or lie elsewhere, and the search cannot tell which.

A [`SamplingWarning`](#warnings-sampling) reports each of these conditions, with the number of sets:

- Sets were not found. Pass a `start` that lies where `contains` accepts θ.
- A volume has a larger error than asked for. Raise `max_calls`, or accept the error that `volume_error` gives.
- A set reaches the edge of the ellipsoid or past it, and may be cut off. Pass `support` if θ has bounds. Otherwise draw θ uniformly from a box somewhat wider than `intervals`, and pass those that the set accepts as `start`. The [page of warnings](#warnings-sampling) has the code.

### Choose where to look

The search starts from `start`, by default 2,000 draws of the posterior in the statistic. A statistic without a posterior, such as `BFF`, `ACORE`, `Waldo.from_moments` or a function of your own, needs `start`. Pass one of these:

- a posterior with `log_prob(theta, x)` and `sample(n, x, *, rng)`;
- draws of θ, of shape (s, p) for all observations or (n, s, p) for each of the n observations. Of more than 2,000 draws, 2,000 are chosen at random. At least 2p + 1 of them must be distinct. For a prior, pass its draws, such as `prior.sample(2000, rng=0)`. With four or more parameters, draws much wider than the set often find nothing.

Draws about as wide as the set, or somewhat wider, serve best. The ellipsoid holds every one of the draws that is in the set. `start` affects which parts of the set are found, and never whether a θ is in it, so it needs no calibration.

If θ has bounds, pass them as `support`, one pair for each parameter. No θ outside them is then tested or counted in the volume.

### Check for a missed part

A piece of the set far from `start` is missed without a warning. To show it, let the detectors record the magnitude of the first signal, |θ₁|. The set then has a second piece at negative θ₁, a mirror image of the first. The posterior still holds only positive θ₁, as a network that missed a mode would:

```{code-cell} python
def fold(theta):
    return np.column_stack([np.abs(theta[:, 0]), theta[:, 1:]])


def distance(theta, x):
    return np.sum((x - fold(theta) @ response.T) ** 2, axis=1)


folded = fab.Calibrator(fab.Statistic(distance), method="marginal_conformal", levels=0.9)
folded.fit(theta_calibration, simulate(fold(theta_calibration), rng))
first = folded.sample_sets(x_obs, start=Posterior(), rng=1)
print(f"volume {first.volume[0, 0]:.0f}, exact {2 * exact_volume[1]:.0f}")
```

The volume is half of the exact one, and nothing in the result shows it. The check has two steps. First test many θ from the prior, or from another wide distribution, with `confidence_sets`. Then start the search again from those that are accepted, and compare the volumes:

```{code-cell} python
wide = fab.Grid(rng.uniform(-10, 10, (1_000_000, 5)))


def check(calibrator, sets):
    accepted = calibrator.confidence_sets(wide, x_obs, 0.9).points(0, 0.9)
    again = calibrator.sample_sets(x_obs, 0.9, start=accepted, rng=2)
    before, after = sets.volume[0, 0], again.volume[0, 0]
    print(f"{len(accepted):,} accepted, volume {before:.0f} before and {after:.0f} after")
    return again


unfolded = check(calibrator, sets.at(0.9))
second = check(folded, first)
```

```{code-cell} python
:tags: [remove-cell]
assert abs(unfolded.volume[0, 0] / exact_volume[1] - 1) < 4 * unfolded.volume_error[0, 0] + 0.03
assert abs(first.volume[0, 0] / exact_volume[1] - 1) < 4 * first.volume_error[0, 0] + 0.03
assert abs(second.volume[0, 0] / (2 * exact_volume[1]) - 1) < 4 * second.volume_error[0, 0] + 0.03
direct = folded.sample_sets
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    assert not direct(x_obs, start=wide.points, rng=2).found.any()
assert any(issubclass(each.category, fab.SamplingWarning) for each in caught)
```

The volume of the first set stays the same within its error. That of the second doubles, so the first search missed a part, and `second` is the description to use.

Both steps are needed. The wide draws as `start` alone give no set here, because only 2,000 of them are used and too few of those are in the set. A `start` that is only somewhat wider than the posterior can miss the second piece again.

The check finds a part only if some of the wide draws fall in it. A part that holds a share $q$ of the distribution is missed by all of $m$ draws with probability $(1 - q)^m$, which is 5% for $q = 3/m$. So a million draws are likely to find a part with three millionths of the prior probability or more. The share of wide draws that a set accepts falls quickly as parameters are added. With fewer than 2p + 1 accepted draws, `sample_sets` refuses them as `start`, and the check is not possible.

### Know the limits

- **Missed parts.** A piece far from `start` is missed without a warning. A thin tail that the draws of `start` do not show can be cut off. A `SamplingWarning` reports most of these cuts: in tests on sets of known shape it came for 99% of the sets that lost more than 1% of their volume, and for more than half of those that lost 0.1% to 1%.
- **Intervals.** Their ends are members of the set that a second search found. An interval is never longer than the exact one, and it can be shorter. The ends are close for sets like an ellipsoid. They can be far off for strongly curved sets, and they are less accurate for ten or more parameters. {meth}`~fabulous.SampledSets.intervals` gives the sizes that were measured.
- **Sets that fill little of the ellipsoid.** A curved or thin set that is a share $f$ of the ellipsoid needs about $(1 - f)/(f\,\epsilon^2)$ draws for the relative error $\epsilon$. For $f = 0.005$ and $\epsilon = 0.02$ that is 500,000, four times the default of `max_calls`.
- **Calibration.** The draws describe the calibrated set. They do not show whether it covers. [Check its coverage](check-coverage-in-many-dimensions.md), which needs no volume and no grid.
