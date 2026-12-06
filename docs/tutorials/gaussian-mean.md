---
file_format: mystnb
kernelspec:
  name: python3
---

# A Gaussian mean, with the exact answer

This tutorial runs the whole workflow on a model whose exact Neyman sets are known, so
every result can be checked:

1. calibrate a posterior's statistic on simulations;
2. build confidence sets;
3. diagnose their coverage.

The model is the mean θ of a Gaussian with unit noise, X ∣ θ ~ N(θ, 1). The posterior
uses the prior θ ~ N(0, 2²). `fab.examples.GaussianMean` provides the simulator, the
exact posterior and the exact answers.

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

import fabulous as fab

plt.rcParams.update(fab.plot.style("light"))
```

```{code-cell} python
import numpy as np

import fabulous as fab

model = fab.examples.GaussianMean(sigma=1.0, prior_scale=2.0)
rng = np.random.default_rng(0)
```

## Calibrate

Calibration needs pairs (θᵢ, xᵢ): each θᵢ is drawn from a proposal, and xᵢ is simulated
at θᵢ. The proposal must cover every θ where sets will be built. It need not be the prior,
so here it is uniform on [−10, 10], which puts as many pairs in the tails as in the center.

The statistic is the negative log-posterior, λ(x; θ) = −log π̂(θ ∣ x). The calibrator
learns the statistic's critical value at the level asked for, as a function of θ.
Naming the level lets it fit a quantile regression, which is more accurate locally than
calibrating every level at once.

```{code-cell} python
theta = rng.uniform(-10, 10, size=(20_000, 1))
x = model.simulate(theta, rng=rng)

calibrator = fab.Calibrator(fab.LogPosterior(model.posterior), levels=0.9)
calibrator.fit(theta, x, rng=rng);
```

## Build confidence sets

A set is every θ of a grid whose test accepts the observation. The grid should reach
past every set and be fine enough to resolve each one.

```{code-cell} python
grid = fab.Grid.regular([-10, 10], 401)
x_obs = np.array([[0.0], [2.0], [5.0]])
sets = calibrator.confidence_sets(x_obs, grid, 0.9)
sets.intervals()[:, 0]  # each observation's 90% interval
```

The exact Neyman sets use the exact critical value at each θ. They agree with these to
within a few grid spacings of 0.05:

```{code-cell} python
exact = fab.ConfidenceSets(model.confidence_sets(x_obs, grid, 0.9)[:, None], grid, 0.9)
exact.intervals()[:, 0]
```

The posterior mean of x = 5 is kx = 4, yet its set reaches past 6. The prior pulls the
posterior toward zero. Calibration widens the set toward the observation, so that it
still contains large values of θ as often as small ones.

```{code-cell} python
fab.plot.compare({"calibrated": sets, "exact": exact}, 2);
```

## Diagnose coverage

Coverage must be checked on simulations that neither trained the model nor calibrated
it. `fab.coverage` estimates C(θ), the probability that the set contains θ, as a
function of θ. It works from whether each held-out set contains its true θ. The
held-out θ are drawn over the range of interest, so the tails are checked as well as the
center.

```{code-cell} python
theta_test = rng.uniform(-5, 5, size=(5_000, 1))
x_test = model.simulate(theta_test, rng=rng)

report = fab.coverage(calibrator.confidence_sets(x_test, grid, 0.9), theta_test, rng=rng)
report.plot()
print(report.summary())
```

This model allows a check that a scientific model does not: simulate many observations
at each θ and count. `fab.coverage_exact` does that, with a Clopper–Pearson interval at
each θ:

```{code-cell} python
def calibrated(x):
    return calibrator.confidence_sets(x, grid, 0.9)


check = fab.coverage_exact(
    calibrated, model.simulate, np.linspace(-5, 5, 21)[:, None], n_rep=1_000, rng=rng
)
print(check.summary())
```

Both estimates show the same picture. Coverage averages 90%, and at each θ it stays
within about five percentage points of 90%. That gap is the local error of a learned
calibration: it shrinks as the number of calibration pairs grows, and the diagnostic
measures it.

A 90% credible region from the same posterior behaves differently. Its coverage
averages near 90% over the prior, but it covers more than 90% near zero and far less in
the tails, where the prior pulls the region away from the true θ:

```{code-cell} python
credible = fab.hpd_indicators(model.posterior, x_test, theta_test, grid, 0.9)
fab.coverage(credible, theta_test, level=0.9, rng=rng).plot();
```

## What to take from it

- **The calibrated sets cover at every θ.** Their coverage stays near 90% everywhere,
  within the local error of a calibration learned from 20,000 simulations. The credible
  region from the same posterior does not.
- **The posterior shaped the sets.** It sets where each one lies and how wide it is,
  while the calibration controls only how often they cover.
- **Coverage was checked on held-out simulations.** This is how to check any model,
  including one whose exact answer is unknown.
