---
file_format: mystnb
kernelspec:
  name: python3
---

# Confidence sets from a regressor

This tutorial starts from a point predictor: a scikit-learn regressor trained to predict
θ from simulated data. It turns the regressor's predictions into a test statistic,
calibrates it, and checks the coverage of the resulting sets. The simulator is written
here rather than taken from `fab.examples`, and the exact confidence sets of this
statistic are unknown, so coverage is checked by simulation.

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
σ̂² = 1 here: the calibration learns, at each θ, how far the prediction usually lies
from θ ({doc}`../concepts/statistics`). The calibration pairs must be new simulations,
independent of the training pairs.

```{code-cell} python
statistic = fab.Waldo.from_moments(regressor.predict, lambda x: np.ones(len(x)))

theta_calibration = proposal(20_000, rng)
x_calibration = simulate(theta_calibration, rng)
calibrator = fab.Calibrator(statistic, levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration);
```

## Build confidence sets

The grid spans θ's whole range, [0.1, 3], with a spacing of 0.001, fine enough to
resolve the narrowest sets, at small θ. A set that reaches an end of the grid is not
truncated, since no value of θ lies beyond, so the grid's warning about that case is
silenced.

```{code-cell} python
grid = fab.Grid.regular([0.1, 3], 2901)
warnings.filterwarnings(
    "ignore", message=".*touch the grid's boundary", category=fab.GridWarning
)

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
    caption: Estimated local coverage of the 90% sets from the calibrated regressor, with its band, against the nominal level.
  image:
    alt: A coverage estimate around the dashed nominal line at 0.9 over θ from 0.1 to 3, moving between about 0.78 and 0.99, highest at the lower end and lowest at the upper end, with a band around it.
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
departures of a point or two from 90% are noise. Coverage averages close to 90%, and the
departures beyond the noise are errors of the learned critical value: inside the range
they reach about three points below 90%, near θ = 2.2, and they shrink as the number of
calibration pairs grows ({doc}`../concepts/calibration`).

At the ends of the range the errors are larger: the sets over-cover at the lower end,
0.993 at θ = 0.2, and under-cover at the upper end, 0.837 at θ = 3, since a learned
critical value is least accurate at the edges of the proposal. The smoothed estimate
above shows both, but it pools neighboring θ and has errors of its own, so check
coverage at the ends of the range when the simulator allows it.
