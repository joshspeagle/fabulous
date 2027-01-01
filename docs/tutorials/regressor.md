---
myst:
  html_meta:
    description: Turn a scikit-learn regressor and a learned variance into confidence sets for the decay rate of a time series, and check their coverage.
file_format: mystnb
kernelspec:
  name: python3
---

# Confidence sets from a regressor

A point predictor gives one estimate of a decay rate for each measured time series. Learn how large its error is for each series, measure the distance from the estimate to a candidate rate in units of that error, and calibrate this statistic to get confidence sets. Check coverage on observations independent of training and calibration.

The simulator is written
here rather than taken from `fab.examples`, and the exact confidence sets of this
statistic are unknown, so coverage is checked by simulation.

The simulator observes an exponential decay, exp(−θt), at 20 times t between 0 and 4,
each with Gaussian noise of standard deviation 0.05. The parameter is the decay rate
θ ∈ [0.1, 3]. A fast decay leaves the curve near zero for most of the times, so large θ
is harder to measure than small θ.

```{code-cell} python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import fabulous as fab

times = np.linspace(0, 4, 20)


def simulate(theta, rng):
    curve = np.exp(-theta * times)  # theta has shape (n, 1), the curve (n, 20)
    return curve + rng.normal(0, 0.05, size=curve.shape)


def proposal(n, rng):
    return rng.uniform(0.1, 3, size=(n, 1))


rng = np.random.default_rng(0)
theta_train = proposal(20_000, rng)
x_train = simulate(theta_train, rng)
theta_calibration = proposal(20_000, rng)
x_calibration = simulate(theta_calibration, rng)
theta_test = proposal(5_000, rng)
x_test = simulate(theta_test, rng)
```

```{code-cell} python
:tags: [remove-cell]
import warnings

import matplotlib.pyplot as plt
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
shown = []


def show(message, category, *_):
    shown.append(message)
    print(f"{category.__name__}: {message}")


warnings.showwarning = show  # without the path of the cell's file
```

## Train a point predictor

Any regressor will do. This one is a gradient-boosted tree ensemble, trained on the 20,000
training pairs.

```{code-cell} python
regressor = HistGradientBoostingRegressor(random_state=int(rng.integers(2**31)))
regressor.fit(x_train, theta_train[:, 0]);  # scikit-learn takes a 1-D target
```

## A first statistic, from the prediction alone

The Waldo statistic measures how far the prediction μ̂(x) lies from θ, in units of a
variance σ̂²(x): λ(x; θ) = (μ̂(x) − θ)² / σ̂²(x). A point predictor gives no variance, so
`from_moments` takes σ̂² = 1 when given the mean alone: the calibration learns, at each
θ, how far the prediction usually lies from θ ({doc}`../concepts/statistics`). The calibration pairs are
separate from the training pairs, because a regressor's errors are too small on the pairs it
was trained on ({doc}`../concepts/data-split`).

```{code-cell} python
first = fab.Calibrator(
    fab.Waldo.from_moments(regressor.predict), levels=0.9, random_state=rng
)
first.fit(theta_calibration, x_calibration);
```

`fit` warns, since its own calibration pairs show critical values that are too low. The
simulator can be run at any θ, so count the coverage at the two ends of the range, with
1,000 new simulations at each:

```{code-cell} python
ends = [[0.1], [3.0]]
first_check = fab.coverage_exact(first, simulate, ends, n_rep=1_000, rng=rng)
first_check.estimate
```

```{code-cell} python
:tags: [remove-cell]
glue("first_low", float(first_check.estimate[0]))
glue("first_high", float(first_check.estimate[1]))
assert shown and first_check.estimate[0] < 0.5

smallest = regressor.predict(x_calibration).min()
near = np.linspace(0.1, 0.2, 11)
near_x = simulate(np.repeat(near, 5_000)[:, None], np.random.default_rng(1))
prediction = regressor.predict(near_x).reshape(11, -1)
cutoff = np.quantile((prediction - near[:, None]) ** 2, 0.9, axis=1)
glue("smallest", float(smallest))
glue("turn", float(near[cutoff.argmin()]))
glue("rise", float(cutoff[0] / cutoff.min()))
assert smallest > 0.11 and np.median(prediction[0]) < smallest + 0.005
assert 0 < cutoff.argmin() < 10 and cutoff[0] > 3 * cutoff.min()
```

The 90% sets contain θ = 0.1 in {glue:text}`first_low:.0%` of the simulations, and θ = 3 in
{glue:text}`first_high:.0%`. Near the ends of the training range, the regressor pulls its
predictions toward the middle, and the smallest one is {glue:text}`smallest:.3f`. At θ = 0.1 most predictions lie within 0.005 of
that smallest one, so their errors are nearly the same. The statistic's exact critical value is
lowest near θ = {glue:text}`turn:.2f`, and rises by a factor of about
{glue:text}`rise:.0f` from there to θ = 0.1. The learned critical value, a
smooth function of θ, does not follow this rise, so the sets miss θ = 0.1 together.

## Learn the variance of the prediction

A second regressor can learn how large the squared error of the first one is for each x. It
needs training pairs of its own, since the errors of the first regressor on `x_train` are too
small. This one predicts the logarithm of the squared error, so that the variance, its
exponential, is positive. The exponential of a mean logarithm is smaller than the mean, but
a factor that is the same for every x changes nothing, since the calibration absorbs it.

```{code-cell} python
theta_train_error = proposal(20_000, rng)
x_train_error = simulate(theta_train_error, rng)
squared_error = (regressor.predict(x_train_error) - theta_train_error[:, 0]) ** 2
error_regressor = HistGradientBoostingRegressor(random_state=int(rng.integers(2**31)))
error_regressor.fit(x_train_error, np.log(squared_error))


def variance(x):
    return np.exp(error_regressor.predict(x))


calibrator = fab.Calibrator(
    fab.Waldo.from_moments(regressor.predict, variance), levels=0.9, random_state=rng
)
calibrator.fit(theta_calibration, x_calibration);
```

The statistic now measures an error in units of the error expected for that x, so its
critical value changes much less with θ, and the same learner on the same calibration pairs
follows it more closely. The cell prints the warnings of this fit too, if it gives any. A fit
without a warning is no proof of coverage, since the check sees only a large excess of the
pairs that the calibrator was fitted on ({ref}`what the check sees <calibration-check>`), so
the coverage is counted on new simulations below.

## Build confidence sets

The grid spans θ's whole range, [0.1, 3], with a spacing of 0.001, fine enough to
resolve the narrowest sets, at small θ. That range is also the grid's `support`.

```{code-cell} python
grid = fab.Grid.regular([0.1, 3], 2901, support=[0.1, 3])

theta_true = np.array([[0.3], [1.5], [2.7]])
x_obs = simulate(theta_true, rng)
sets = calibrator.confidence_sets(grid, x_obs, 0.9)
sets.intervals()[:, 0, 0]  # the span of each set, for observations at θ = 0.3, 1.5 and 2.7
```

```{code-cell} python
:tags: [remove-cell]
assert np.argmin(np.diff(sets.intervals()[:, 0, 0], axis=1)) == 0
```

The set of the smallest θ is the narrowest, since the data hold less information about a
faster decay. `intervals()` gives each
set's span, which may contain gaps where the learned critical value falls as θ grows.

## Diagnose coverage

The test pairs check the coverage as a function of θ:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the 90% sets from the calibrated regressor, with its band, and the fraction covered in ten cells of θ, with exact 95% intervals, against the nominal level.
  image:
    alt: A coverage estimate with a band, over θ from 0.1 to 3, around the dashed nominal line at 0.9. Ten squares with vertical intervals, one for each cell of θ, lie around the same line.
---
report = calibrator.coverage(theta_test, x_test, rng=rng)
report.plot().set_ylim(0.6, 1)
print(report.summary())
```

The estimate is smoothed over θ by a classifier trained on these 5,000 pairs, and has
errors of its own. Because this simulator can be run at any chosen θ, the coverage can
also be counted directly, with 1,000 simulations at each of 30 values that include both
ends of the range:

```{code-cell} python
theta_check = np.linspace(0.1, 3, 30)[:, None]
check = fab.coverage_exact(calibrator, simulate, theta_check, n_rep=1_000, rng=rng)
print(check.summary())
check.estimate.reshape(3, 10).round(2)  # θ = 0.1 to 1, 1.1 to 2 and 2.1 to 3
```

```{code-cell} python
:tags: [remove-cell]
inner = check.estimate[1:-1]
glue("mean", float(check.estimate.mean()))
glue("low_end", float(check.estimate[0]))
glue("high_end", float(check.estimate[-1]))
glue("inner_low", float(inner.min()))
glue("inner_high", float(inner.max()))
assert check.estimate[0] > first_check.estimate[0] + 0.2
assert check.estimate[-1] < first_check.estimate[1] + 0.1

length, first_length = (
    each.confidence_sets(grid, x_test[:2_000], 0.9).volume.mean() for each in (calibrator, first)
)
glue("length", float(length))
glue("first_length", float(first_length))
assert abs(length / first_length - 1) < 0.05
```

With 1,000 simulations, each count has a Monte Carlo standard error of about 0.01, so
departures of a point or two from 90% are noise. The coverage averages {glue:text}`mean:.3f`
over the 30 values, and between the ends it lies from {glue:text}`inner_low:.2f` to
{glue:text}`inner_high:.2f`. The departures beyond the noise are errors of the learned critical
value ({doc}`../concepts/calibration`).

The variance helps at the lower end. At θ = 0.1 the coverage is {glue:text}`low_end:.2f`, where
the first statistic gives {glue:text}`first_low:.2f`. At θ = 3 it brings no such gain: the
coverage is {glue:text}`high_end:.2f`, and the first statistic gives
{glue:text}`first_high:.2f`. The length of the sets stays about the same. Its mean over 2,000 of
the test observations is {glue:text}`length:.2f`, and that of the first statistic's sets is
{glue:text}`first_length:.2f`.

## Move the ends out of the range

```{code-cell} python
:tags: [remove-cell]
def wide_pairs():
    theta = rng.uniform(0.05, 3.3, size=(20_000, 1))
    return theta, simulate(theta, rng)


theta_wide, x_wide = wide_pairs()
wide_mean = HistGradientBoostingRegressor(random_state=1).fit(x_wide, theta_wide[:, 0])
theta_wide, x_wide = wide_pairs()
wide_error = HistGradientBoostingRegressor(random_state=1)
wide_error.fit(x_wide, np.log((wide_mean.predict(x_wide) - theta_wide[:, 0]) ** 2))
theta_wide, x_wide = wide_pairs()
for name, wide_variance in {
    "first": None,
    "second": lambda x: np.exp(wide_error.predict(x)),
}.items():
    wide = fab.Calibrator(
        fab.Waldo.from_moments(wide_mean.predict, wide_variance), levels=0.9, random_state=rng
    ).fit(theta_wide, x_wide)
    places = np.append(near, 3.0)[:, None]
    counts = fab.coverage_exact(wide, simulate, places, n_rep=1_000, rng=rng).estimate
    glue(f"wide_{name}_low", float(counts[0]))
    glue(f"wide_{name}_high", float(counts[-1]))
    assert min(counts[0], counts[-1]) > 0.85
glue("wide_inside", float(counts[1:-1].min()))
```

A learned critical value is least accurate at the ends of the range of its calibration pairs.
Where the simulator also runs beyond the range of interest, draw the training and calibration
pairs from a wider one. With `rng.uniform(0.05, 3.3, size=(n, 1))` in `proposal`, the first
statistic covers {glue:text}`wide_first_low:.2f` at θ = 0.1 and
{glue:text}`wide_first_high:.2f` at θ = 3, and the second {glue:text}`wide_second_low:.2f` and
{glue:text}`wide_second_high:.2f`. The lowest coverage of the second at θ = 0.11, 0.12, …, 0.2
is {glue:text}`wide_inside:.2f`. The smoothed estimate of `fab.coverage` pools neighboring θ, so
count the coverage at chosen θ when the simulator allows it, at the ends of the range and inside
it.
