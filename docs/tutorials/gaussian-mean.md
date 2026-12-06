---
file_format: mystnb
kernelspec:
  name: python3
---

# A Gaussian mean, with the exact answer

This tutorial calibrates a posterior's statistic, builds confidence sets and diagnoses
their coverage, on a model whose exact Neyman sets are known, so that every result can
be checked. The model is the mean θ of a Gaussian with unit noise, X ∣ θ ~ N(θ, 1), and
the posterior uses the prior θ ~ N(0, 2²). `fab.examples.GaussianMean` provides the
simulator, the exact posterior and the exact answers.

```{code-cell} python
import numpy as np

import fabulous as fab

model = fab.examples.GaussianMean(sigma=1.0, prior_scale=2.0)
rng = np.random.default_rng(0)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

## Calibrate

Calibration needs pairs (θᵢ, xᵢ): each θᵢ is drawn from a proposal, and xᵢ is simulated
at θᵢ. Here the proposal is uniform on [−10, 10], the range where sets will be built
({ref}`why the proposal need not be the prior <priors-and-proposals>`).

Given a posterior, the calibrator uses the negative log-posterior as its statistic,
λ(x; θ) = −log π̂(θ ∣ x), and learns its 90% critical value as a function of θ. Naming the level selects
the more accurate of the two calibrators that learn one
({ref}`which calibrator <calibration-levels>`).

```{code-cell} python
theta = rng.uniform(-10, 10, size=(20_000, 1))
x = model.simulate(theta, rng=rng)

calibrator = fab.Calibrator(model.posterior, levels=0.9)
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

The exact Neyman sets of the same statistic use its exact critical value at each θ.
They agree with the calibrated sets to within a few grid spacings of 0.05:

```{code-cell} python
exact_mask = model.confidence_sets(x_obs, grid, [0.9], statistic="log_posterior")
exact = fab.ConfidenceSets(exact_mask, grid, 0.9)
exact.intervals()[:, 0]
```

The posterior mean at x = 5 is 4, since the prior variance 4 and the noise variance 1
give the observation a weight of 4/5. The prior shrinks the posterior toward zero, so
the 90% credible interval there is about [2.5, 5.5]. The confidence set instead reaches
past 6: calibration moves and widens it toward the observation, so that it contains
large values of θ as often as small ones.

```{code-cell} python
---
mystnb:
  figure:
    caption: The calibrated and exact 90% confidence sets for x = 5 on the grid.
  image:
    alt: Two horizontal bars, the calibrated and the exact set, both spanning θ from about 2.4 to 6.3, with ends that differ by a few hundredths.
---
fab.plot.compare({"calibrated": sets, "exact": exact}, 2);
```

## Diagnose coverage

Coverage is checked on held-out simulations, here with θ uniform over [−5, 5].
`fab.coverage` estimates C(θ), the probability that the set contains θ, as a function
of θ, with a classifier of whether each held-out set contains its true θ.

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the calibrated 90% sets, with its band, against the nominal level.
  image:
    alt: A coverage estimate that wanders around the dashed nominal line at 0.9 over θ from −5 to 5, with a band around it and its lowest dip near θ = −4.75.
---
theta_test = rng.uniform(-5, 5, size=(5_000, 1))
x_test = model.simulate(theta_test, rng=rng)

sets_test = calibrator.confidence_sets(x_test, grid, 0.9)
report = fab.coverage(sets_test, theta_test, rng=rng)
report.plot()
print(report.summary())
```

This model allows a check that a scientific model does not: simulate many observations
at each θ and count. `fab.coverage_exact` does that, with a Clopper–Pearson interval at
each θ:

```{code-cell} python
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(x, grid, 0.9),
    model.simulate,
    np.linspace(-5, 5, 21)[:, None],
    n_rep=1_000,
    rng=rng,
)
print(check.summary())
```

Both diagnostics put the mean coverage at 90%. The exact check, which needs no
classifier, finds the sets a few points below 90% at a few θ, beyond the Monte Carlo
error. That deficit is the local error of a learned critical value: it shrinks as the
number of calibration pairs grows ({doc}`../concepts/calibration`). The classifier's
estimate errs more near the ends of the test range, where it has fewer neighbors, so its
lowest point there is lower than the exact check's.

A 90% credible region from the same posterior does not cover locally
({doc}`../concepts/coverage`): it over-covers near zero and under-covers in the tails,
where the prior shrinks it away from the true θ.

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the posterior's 90% credible region on the same held-out pairs.
  image:
    alt: A coverage estimate shaped like a hump, above 0.9 near θ = 0 and falling to about 0.75 at θ = ±5.
---
credible = fab.hpd_indicators(model.posterior, x_test, theta_test, grid, 0.9)
fab.coverage(credible, theta_test, level=0.9, rng=rng).plot();
```

The calibrated sets cover close to 90% at each θ checked, within the local error of a
calibration learned from 20,000 simulations, and the credible region from the same
posterior does not.
