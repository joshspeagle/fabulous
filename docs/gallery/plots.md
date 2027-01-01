---
myst:
  html_meta:
    description: "Every plot of fabulous with its code: sets, p-values, critical values, coverage, power and pairwise panels, in a light and a dark style."
file_format: mystnb
kernelspec:
  name: python3
---

# The plots of fabulous

`fab.plot` draws sets, p-values, critical values and diagnostics with matplotlib. Each plot
goes on the axis given as `ax=`, or on a new one, and the function returns that axis. The two
corners of panels, `fab.plot.pairs` and the sets of three or more parameters, take and return
an array of axes. The plots of p-values over a grid and of reports over one parameter take `label=` and
`color=`, so that several go on one axis. Sets, p-values and reports have a `plot` method that
calls their function. [Plots of good and bad calibration](calibration.md) shows how to read the
diagnostics and what to do about each pattern. The colors follow the background behind the axes, and
`fab.plot.style("light")` and `fab.plot.style("dark")` return matplotlib settings for the two.

## A critical value and the pairs it is learned from

The noise of this model jumps from 0.5 to 1.5 at θ = 0. A learner that is linear in θ cannot
follow the jump, and `fit` warns that its critical values are too low at some θ. The
plot marks these ranges.

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.linear_model import QuantileRegressor

import fabulous as fab

rng = np.random.default_rng(0)


def simulate(theta, rng):
    noise = np.where(theta < 0, 0.5, 1.5)
    return theta + noise * rng.standard_normal(theta.shape)


statistic = fab.Statistic(lambda theta, x: np.abs(x - theta)[:, 0])
theta_calibration = rng.uniform(-3, 3, size=(20_000, 1))
x_calibration = simulate(theta_calibration, rng)
theta_test = rng.uniform(-3, 3, size=(4_000, 1))
x_test = simulate(theta_test, rng)
```

```{code-cell} python
:tags: [remove-cell]
import warnings

from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
# the figure shows what these warnings say
warnings.simplefilter("ignore", fab.CalibrationWarning)
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The critical values of the 68% and 90% sets, learned by a quantile regression that is linear in θ on the scale of the normal scores, over the statistics of the test pairs. The shaded ranges are those that `fit` flagged.
  image:
    alt: Pink points of the statistic over θ from −3 to 3, spread more widely to the right of θ = 0, with two rising lines, the critical values of levels 0.68 and 0.9. Orange ranges cover the θ where the lines are too low. Triangles at the top mark the largest statistics.
---
linear = fab.Calibrator(
    statistic,
    levels=[0.68, 0.9],
    estimator=QuantileRegressor(alpha=0, solver="highs"),
    random_state=1,
)
linear.fit(theta_calibration, x_calibration)
fab.plot.critical_values(linear, theta_test, x_test);
```

Where the critical value is right, a tenth of the points lie above the curve of level 0.9 at
every θ. The default learner, a network, comes closer to the jump:

```{code-cell} python
---
mystnb:
  figure:
    caption: The critical values that the default learner fits to the same pairs, in the dark theme.
  image:
    alt: The same points on a dark background. The two critical values are flat on each side of θ = 0 and rise steeply there, where a narrow range is marked.
---
calibrator = fab.Calibrator(statistic, levels=[0.68, 0.9], random_state=1)
calibrator.fit(theta_calibration, x_calibration)
with plt.rc_context(fab.plot.style("dark")):
    fab.plot.critical_values(calibrator, theta_test, x_test)
```

## Local coverage, estimated and counted

A report of `calibrator.coverage`, or of `fab.coverage`, is a smooth estimate with a band. The squares are the fractions
covered in cells of θ, whose intervals are exact for the average over the cell.

```{code-cell} python
---
mystnb:
  figure:
    caption: The estimated coverage of the 90% sets of the two calibrators on the test pairs, on one axis.
  image:
    alt: Two coverage curves with bands around a dashed line at 0.9. The linear calibrator's departs from the dashed line on both sides. The network's stays closer to it.
---
calibrators = {"network": calibrator, "linear": linear}
line = np.linspace(-3, 3, 41)[:, None]
ax = None
for name, each in calibrators.items():
    report = each.coverage(theta_test, x_test, 0.9, grid=line, rng=rng)
    ax = report.plot(ax=ax, label=name)
```

`fab.coverage_exact` counts the coverage in new simulations at each θ, so its estimates are
separate points, each with an exact interval. Those of a second report at the same θ are drawn
beside the first's. At θ = 0 itself, where the noise jumps, both calibrators miss:

```{code-cell} python
---
mystnb:
  figure:
    caption: The coverage of the same sets counted in 2,000 simulations at each of 13 values of θ.
  image:
    alt: Points with vertical intervals at 13 values of θ. The linear calibrator's lie above and below the dashed line at 0.9. The network's lie closer to it, except at θ = 0, where both are well below it.
---
points = np.linspace(-3, 3, 13)[:, None]
ax = None
counted = {}
for name, each in calibrators.items():
    counted[name] = fab.coverage_exact(each, simulate, points, level=0.9, n_rep=2_000, rng=rng)
    ax = counted[name].plot(ax=ax, label=name)
```

```{code-cell} python
:tags: [remove-cell]
network, straight = counted["network"].estimate, counted["linear"].estimate
assert max(network[6], straight[6]) < 0.88  # θ = 0
assert straight.min() < 0.87 and straight.max() > 0.92
assert np.abs(network - 0.9).mean() < np.abs(straight - 0.9).mean()
```

(plots-volume)=
## Coverage and expected volume

A method can cover by returning large sets, so its expected volume belongs beside its
coverage. `fab.plot.power` draws the volume, here on a second axis that shares θ with the
first. The sets come from two posteriors of a Gaussian mean, the exact one and one that is
shifted and half as wide. Calibrated sets from both cover close to 90%. Their mean length over
the eleven θ is {glue:text}`exact_length:.2f` for the exact posterior and
{glue:text}`wrong_length:.2f` for the wrong one:

```{code-cell} python
---
mystnb:
  figure:
    caption: The coverage and the expected volume, in one dimension the length, of 90% sets calibrated from two posteriors, from 2,000 simulations at each of 11 values of θ.
  image:
    alt: Two panels over θ from −5 to 5. Above, the coverage of both kinds of sets lies near the dashed line at 0.9. Below, the volume from the exact posterior is lowest near θ = 0 and rises toward both ends; that from the wrong posterior falls from left to right.
---
model = fab.examples.GaussianMean()
posteriors = {
    "exact posterior": model.posterior,
    "wrong posterior": model.misspecified_posterior(),
}
theta_calibration = rng.uniform(-12, 12, size=(20_000, 1))
x_calibration = model.simulate(theta_calibration, rng=rng)
points = np.linspace(-5, 5, 11)[:, None]
grid = fab.Grid.regular([-12, 12], 1_201)
coverages, volumes = {}, {}
fig, (above, below) = plt.subplots(2, sharex=True, figsize=(6.4, 6.4), layout="constrained")
for name, posterior in posteriors.items():
    fitted = fab.Calibrator(posterior, levels=0.9, random_state=1)
    fitted.fit(theta_calibration, x_calibration)
    options = {"n_rep": 2_000, "rng": rng}
    coverages[name] = fab.coverage_exact(fitted, model.simulate, points, **options)
    coverages[name].plot(ax=above, label=name)
    volumes[name] = fab.power_exact(
        lambda x: fitted.confidence_sets(grid, x), model.simulate, points, **options
    )
    volumes[name].plot(ax=below, label=name)
above.set_ylim(0.8, 1);
```

```{code-cell} python
:tags: [remove-cell]
exact_volume, wrong_volume = (volumes[name].estimate for name in posteriors)
glue("exact_length", float(exact_volume.mean()))
glue("wrong_length", float(wrong_volume.mean()))
assert all(np.abs(each.estimate - 0.9).max() < 0.05 for each in coverages.values())
assert wrong_volume.mean() > exact_volume.mean() and wrong_volume[0] > wrong_volume[-1]
assert exact_volume[5] < min(exact_volume[0], exact_volume[-1])
```

`fab.plot.pairs` puts the coverage and the expected volume over each parameter and each pair of
them in one corner of panels. For one parameter it draws the two panels of a method in one call. The guide to
[coverage in many dimensions](../how-to/check-coverage-in-many-dimensions.md) shows one.

## Expected coverage at several levels

`fab.expected_coverage` averages the coverage over the prior, at each level. The credible
intervals of an exact posterior have the nominal coverage at every level. Each interval in the
figure is exact on its own, so at a given level it lies below the nominal level by chance in at
most 2.5% of figures. By the union bound, a figure of seven levels marks at least one by chance
in at most 7 × 2.5% = 17.5% of figures.

```{code-cell} python
---
mystnb:
  figure:
    caption: The coverage of credible intervals averaged over the prior, against the nominal level, for the exact posterior of a Gaussian mean and for one that is shifted and half as wide.
  image:
    alt: Seven points for each posterior with their intervals. Those of the exact posterior lie along the dashed diagonal; those of the wrong one lie far below it and are marked as below nominal.
---
means = model.prior.sample(10_000, rng=rng)
observed = model.simulate(means, rng=rng)
levels = np.array([0.1, 0.3, 0.5, 0.68, 0.8, 0.9, 0.95])
ax = None
for name, posterior in posteriors.items():
    distance = np.abs(means - posterior.mean(observed)) / np.sqrt(posterior.cov(observed))
    covered = distance <= norm.ppf((1 + levels) / 2)
    ax = fab.expected_coverage(covered, means, levels=levels).plot(ax=ax, label=name)
```

With `difference=True` the plot shows the coverage minus the nominal level, and a 95% band about
zero that holds at all the levels at once. [An example](#calibration-expected) compares three
methods. `fab.plot.pvalues_at` draws the same difference from the p-values at the true θ of the
test pairs, with [a curve for each region of θ](#calibration-regions).

(plots-map)=
## Coverage over two parameters

A map of coverage is gray at the nominal level, orange below it and indigo above it. For 90%
sets the colors run from 0.8, where they miss twice as often as they should, to 1. A ring marks a θ whose interval or
band excludes the nominal level.

```{code-cell} python
---
mystnb:
  figure:
    caption: The coverage of the 90% credible region of a two-parameter Gaussian mean, counted in 1,000 simulations at each point.
  image:
    alt: A nine by nine square of colored points. Those in the middle are indigo, those around them are gray, and those at the corners and along the edges are orange-brown. Rings mark many of the indigo and the orange-brown points.
---
model = fab.examples.GaussianMean(dim=2)
square = fab.Grid.regular([[-3, 3]] * 2, 9, names=["first mean", "second mean"])
cutoff = -2 * np.log(0.1)  # of a Gaussian in two dimensions, for 90%


def region(x):
    mean, variance = model.posterior.mean(x), model.posterior.cov(x)[:, 0]
    return lambda theta: np.sum((theta - mean) ** 2, axis=1) <= cutoff * variance


fab.coverage_exact(region, model.simulate, square, n_rep=1_000, level=0.9, rng=rng).plot();
```

## P-values

The p-value of θ is the largest α at which the set of level 1 − α still holds θ, so the values
of θ above a height α form that set. Here the p-values are exact, of the statistic
|x − θ|. The guide [Use p-values](../how-to/use-p-values.md) gets them from a calibrator:

```{code-cell} python
---
mystnb:
  figure:
    caption: The p-values of each value of a Gaussian mean, for two observations.
  image:
    alt: Two curves over θ from −6 to 6, each with a sharp peak of height 1 at its observation, at −1 and at 2, and both near 0 at a distance of 3 from the peak.
---
line = fab.Grid.regular([-6, 6], 601)
pvalues = fab.PValues(2 * norm.sf(np.abs(np.array([[-1.0], [2.0]]) - line.points.T)), line)
ax = pvalues.plot(0, label="x = −1")
pvalues.plot(1, ax=ax, label="x = 2");
```

## Sets of two and three parameters

`fab.plot.compare` draws the sets of several methods for one observation at one level.
`points=` marks values of the parameters, such as the true ones of a simulation.

```{code-cell} python
---
mystnb:
  figure:
    caption: The exact 90% confidence set and the 90% credible region of two means for one observation, in the dark theme. The cross marks the true value.
  image:
    alt: Two overlapping discs on a dark background, an indigo one for the exact set and a pink one for the credible region. The exact set reaches farther from zero along both means, and a cross marks the true value.
---
truth = np.array([[3.5, 3.0]])
x = model.simulate(truth, rng=rng)
grid = fab.Grid.regular([[-2, 8]] * 2, 201, names=["first mean", "second mean"])
methods = {
    "exact set": model.confidence_sets(grid, x, 0.9, statistic="log_posterior"),
    "credible region": fab.ConfidenceSets(region(x)(grid.points)[None, None], grid, 0.9),
}
with plt.rc_context(fab.plot.style("dark")):
    fab.plot.compare(methods, points=truth)
```

`fab.plot.sets` draws the sets of one observation at all their levels. For three or more
parameters it draws their projections, in panels that share the axis of each parameter. The
axes show the whole grid, and `set_xlim` and `set_ylim` on an axis zoom in.

```{code-cell} python
---
mystnb:
  figure:
    caption: The 68% and 95% confidence sets of three means for one observation, projected onto each parameter and each pair. The lines and crosses mark the true values.
  image:
    alt: A corner of six panels. On the diagonal, two bars for each parameter, the 68% set, in the full color, inside the paler 95% set, with a vertical line at the true value. Below it, three pairs of nested discs with a cross, each lined up with the bars above and beside it.
---
model = fab.examples.GaussianMean(dim=3)
truth = np.array([[1.0, 0.0, -1.0]])
grid = fab.Grid.regular([[-6, 6]] * 3, 61, names=["a", "b", "c"])
sets = model.confidence_sets(
    grid, model.simulate(truth, rng=rng), [0.68, 0.95], statistic="log_posterior"
)
sets.plot(points=truth);
```

`subset=` chooses some of the parameters by name or by index. Each panel shows the same projection
of the sets as in the corner of all the parameters.

```{code-cell} python
---
mystnb:
  figure:
    caption: The projection of the same sets onto two of the three means.
  image:
    alt: Two nested discs, the 68% set inside the paler 95% set, over the parameters a and c, with a cross at the true value.
---
sets.plot(subset=["a", "c"], points=truth);
```
