---
file_format: mystnb
kernelspec:
  name: python3
---

# Confidence sets from a regressor

A point predictor gives one estimate of a decay rate for each measured time series. Use its prediction errors as a test statistic, then calibrate that statistic to get confidence sets. Check coverage on observations independent of training and calibration.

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
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

## Train a point predictor

Any regressor will do. This one is a gradient-boosted tree ensemble, trained on 20,000
simulated pairs.

```{code-cell} python
theta_train = proposal(20_000, rng)
x_train = simulate(theta_train, rng)
regressor = HistGradientBoostingRegressor(random_state=int(rng.integers(2**31)))
regressor.fit(x_train, theta_train[:, 0])  # scikit-learn takes a 1-D target
```

## Calibrate its statistic

The Waldo statistic measures how far the prediction μ̂(x) lies from θ, in units of a
variance σ̂²(x): λ(x; θ) = (μ̂(x) − θ)² / σ̂²(x). A point predictor gives no variance, so
`from_moments` takes σ̂² = 1 when given the mean alone: the calibration learns, at each
θ, how far the prediction usually lies from θ ({doc}`../concepts/statistics`). The calibration pairs must be new simulations,
independent of the training pairs.

```{code-cell} python
import textwrap
import warnings

statistic = fab.Waldo.from_moments(regressor.predict)

theta_calibration = proposal(20_000, rng)
x_calibration = simulate(theta_calibration, rng)
calibrator = fab.Calibrator(statistic, levels=0.9, random_state=rng)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    calibrator.fit(theta_calibration, x_calibration)
for warning in caught:
    print(textwrap.fill(str(warning.message), 88))
```

The regressor never predicts a rate below 0.1, the least it was trained on, so its errors
change sharply over the first 1% of the range, and the default network is too smooth to
follow them. The warning gives the range and the remedies. Here both are needed: 2,000 more
pairs at the lower end, and a learner of trees, which can change its critical value in a
step. With the trees alone the warning disappears, but the sets can still miss θ = 0.1 every
time. The new pairs need not follow the original proposal, since the calibration estimates
the critical value at each θ.

```{code-cell} python
from fabulous.calibration.backends import boosting_quantile

theta_edge = rng.uniform(0.1, 0.13, size=(2_000, 1))
theta_calibration = np.vstack([theta_calibration, theta_edge])
x_calibration = np.vstack([x_calibration, simulate(theta_edge, rng)])

calibrator = fab.Calibrator(
    statistic, levels=0.9, estimator=boosting_quantile(), random_state=rng
)
calibrator.fit(theta_calibration, x_calibration);
```

This fit gives no warning. That is no proof of coverage, since the check sees only a large
excess of the pairs that the calibrator was fitted on, so the last section measures it on
new simulations.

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

The sets widen with θ, as the information in the data falls. `intervals()` gives each
set's span, which may contain gaps where the learned critical value falls as θ grows.

## Diagnose coverage

Held-out simulations check the coverage as a function of θ:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the 90% sets from the calibrated regressor, with its band, and the fraction covered in ten cells of θ, with exact 95% intervals, against the nominal level.
  image:
    alt: A coverage estimate around the dashed nominal line at 0.9 over θ from 0.1 to 3, moving between about 0.84 and 0.94 in steps, with a band around it that dips to 0.76. Ten squares, one for each cell, lie between about 0.84 and 0.93. The one near θ = 0.8 and a few points of the estimate around it are marked as below nominal.
---
theta_test = proposal(5_000, rng)
x_test = simulate(theta_test, rng)
inside = calibrator.contains(theta_test, x_test, 0.9)
report = fab.coverage(inside, theta_test, level=0.9, rng=rng)
report.plot()
print(report.summary())
```

The estimate is smoothed over θ by a classifier trained on these 5,000 pairs, and has
errors of its own. Because this simulator can be run at any chosen θ, the coverage can
also be counted directly, with 1,000 simulations at each of 30 values that include both
ends of the range:

```{code-cell} python
theta_check = np.linspace(0.1, 3, 30)[:, None]
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(grid, x, 0.9),
    simulate,
    theta_check,
    n_rep=1_000,
    rng=rng,
)
print(check.summary())
```

With 1,000 simulations, each count has a Monte Carlo standard error of about 0.01, so
departures of a point or two from 90% are noise. Coverage averages close to 90%, and it is
0.91 at θ = 0.1, where the first fit covers 0.00. The departures beyond the noise are errors
of the learned critical value: they reach six points below 90%, at θ = 0.4, and they
shrink as the number of calibration pairs grows ({doc}`../concepts/calibration`).

A learned critical value is least accurate at the edges of the proposal, and the smoothed
estimate above pools neighboring θ and has errors of its own, so check coverage at the
ends of the range when the simulator allows it.
