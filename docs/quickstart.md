---
file_format: mystnb
kernelspec:
  name: python3
---

# Quickstart

You have one measurement, $x=0.5$, from a Gaussian with known standard deviation and unknown mean. Build a 90% confidence set for the mean, then check its coverage at several fixed means. The example uses an analytical posterior, so you can start with calibration.

## Install

Use Python 3.10 or newer.

```bash
python -m pip install fabulous-sbi
```

The distribution is named `fabulous-sbi` and the import is `fabulous`. The base installation includes PyTorch. For the normalizing flow tutorial, install `"fabulous-sbi[sbi]"`.

## Simulate and calibrate

Draw candidate means uniformly across the range where you will build sets. Simulate one observation per mean. The calibrator uses the negative log posterior as the statistic and learns a threshold for a 90% set.

```{code-cell} python
import numpy as np

import fabulous as fab

model = fab.examples.GaussianMean(sigma=1.0, prior_scale=2.0)
theta_cal = np.random.default_rng(0).uniform(-5, 5, size=(6000, 1))
x_cal = model.simulate(theta_cal, rng=1)

calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
calibrator.fit(theta_cal, x_cal)
```

## Build the set for one observation

Evaluate the test on 401 candidate means from −4 to 4. The set contains the candidates whose tests accept the observation. In one dimension, `intervals()` expresses the accepted grid cells as an outer interval. Its endpoints span all accepted cells.

```{code-cell} python
grid = fab.Grid.regular([-4, 4], 401)
sets = calibrator.confidence_sets(grid, [[0.5]])

lower, upper = sets.intervals()[0, 0, 0]
print(f"[{lower:.2f}, {upper:.2f}]")
```

The output gives the lower and upper endpoints of the set on the grid. Grid resolution and fitted thresholds affect these endpoints. If you get a {class}`~fabulous.GridWarning`, check whether the grid cuts through the set before interpreting its endpoints.

(quickstart-coverage)=
## Check coverage on fresh simulations

At each chosen mean, draw 2,000 independent observations and check whether the calibrated test accepts the true mean. The membership check evaluates the test directly at each mean. It can assess coverage without choosing a grid.

```{code-cell} python
theta_check = np.array([[-2.0], [0.0], [2.0]])
def region(x):
    return lambda theta: calibrator.contains(theta, x)


report = fab.coverage_exact(region, model.simulate, theta_check, n_rep=2000, level=0.9, rng=3)
print(report.summary())
```

The mean in the summary averages the three coverage estimates equally. The `under-covering` count flags means whose binomial confidence interval lies entirely below 0.90. For a wider assessment, simulate at more means or [estimate coverage from a held-out sample](concepts/coverage.md).

## Continue with your model

- [Compare a calibrated set with an exact solution](tutorials/gaussian-mean.md).
- [Connect your trained model to a statistic](how-to/wrap-your-model.md).
- [Check an existing credible region](tutorials/credible-region.md).
