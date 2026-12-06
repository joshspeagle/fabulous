---
file_format: mystnb
kernelspec:
  name: python3
---

# Confidence sets from a regressor

This tutorial starts from a point predictor: a scikit-learn regressor trained to predict
θ from simulated data. It turns the regressor's predictions into a test statistic,
calibrates it, and checks the coverage of the resulting sets, on a simulator written
here rather than taken from `fab.examples`, so no exact answer is available.

The simulator observes an exponential decay, exp(−θt), at 20 times t between 0 and 4,
each with Gaussian noise of standard deviation 0.05. The parameter is the decay rate
θ ∈ [0.1, 3]. A fast decay leaves the curve near zero for most of the times, so large θ
is harder to measure than small θ.

```{code-cell} python
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

import fabulous as fab

times = np.linspace(0, 4, 20)


def simulate(theta, rng):
    curve = np.exp(-theta * times)  # theta has shape (n, 1), the curve (n, 20)
    return curve + rng.normal(0, 0.05, size=curve.shape)


def draw(n, rng):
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
theta_train = draw(20_000, rng)
x_train = simulate(theta_train, rng)
regressor = HistGradientBoostingRegressor(random_state=0).fit(x_train, theta_train[:, 0])
```

## Calibrate its statistic

The Waldo statistic measures how far the prediction μ̂(x) lies from θ, in units of a
variance σ̂²(x): λ(x; θ) = (μ̂(x) − θ)² / σ̂²(x). A point predictor gives no variance, so
σ̂² = 1 here. The calibration then learns, at each θ, how far the prediction usually
lies from θ, so the variance changes only the statistic's power, never the validity of
the sets.

The calibration pairs must be new simulations: pairs the regressor was trained on would
make its errors look smaller than they are.

```{code-cell} python
statistic = fab.Waldo.from_moments(regressor.predict, lambda x: np.ones(len(x)))

theta_calibration = draw(20_000, rng)
x_calibration = simulate(theta_calibration, rng)
calibrator = fab.Calibrator(statistic, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng);
```

## Build confidence sets

The grid spans θ's whole range, [0.1, 3], with a spacing of 0.001, fine enough to
resolve the narrowest sets, at small θ. A set that reaches an end of the grid is not
truncated, since no value of θ lies beyond, so the grid's warning about that case is
silenced.

```{code-cell} python
grid = fab.Grid.regular([0.1, 3], 2901)
warnings.filterwarnings("ignore", message=".*touch the grid's boundary", category=fab.GridWarning)

theta_true = np.array([[0.3], [1.5], [2.7]])
x_obs = simulate(theta_true, rng)
sets = calibrator.confidence_sets(x_obs, grid, 0.9)
sets.intervals()[:, 0]  # 90% intervals for observations at θ = 0.3, 1.5 and 2.7
```

The sets widen with θ, as the information in the data falls: the calibration learned
that the regressor's errors grow there.

## Diagnose coverage

A third set of simulations, disjoint from the training and calibration pairs, checks
the coverage as a function of θ:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the 90% sets from the calibrated regressor, with its band, against the nominal level.
  image:
    alt: A coverage estimate that stays close to the dashed nominal line at 0.9 over θ from 0.1 to 3, with a band around it.
---
theta_test = draw(5_000, rng)
x_test = simulate(theta_test, rng)
report = fab.coverage(calibrator.confidence_sets(x_test, grid, 0.9), theta_test, rng=rng)
report.plot()
print(report.summary())
```

Because this simulator can be run at any chosen θ, the coverage can also be counted
directly, with 1,000 simulations at each of 15 values:

```{code-cell} python
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(x, grid, 0.9),
    simulate,
    np.linspace(0.2, 2.9, 15)[:, None],
    n_rep=1_000,
    rng=rng,
)
print(check.summary())
```

Coverage averages 90%, with no model of the regressor's errors: the calibration learns
them from simulations. At single values of θ it departs from 90% by a few points either
way. That is the local error of the learned critical value, which shrinks as the number
of calibration pairs grows ({doc}`../concepts/calibration`); the check above measures it
for the budget used here.
