---
myst:
  html_meta:
    description: Calibrate the posterior of a Gaussian mean and compare the learned 90% confidence sets and their coverage with the exact Neyman sets.
file_format: mystnb
kernelspec:
  name: python3
---

# A Gaussian mean, with the exact answer

A single observation constrains a Gaussian mean. Build a 90% confidence set from the posterior, then compare the learned endpoints and coverage with the exact Neyman construction.

The simulator draws $X$ from $\mathcal{N}(\theta,1)$ and the posterior uses a $\mathcal{N}(0,2^2)$ prior. `fab.examples.GaussianMean` supplies the simulator, posterior, and exact confidence sets.

```{code-cell} python
import numpy as np

import fabulous as fab

model = fab.examples.GaussianMean(sigma=1.0, prior_scale=2.0)
rng = np.random.default_rng(0)

# no training pairs: the posterior is exact here
theta_calibration = rng.uniform(-10, 10, size=(20_000, 1))
x_calibration = model.simulate(theta_calibration, rng=rng)
theta_test = rng.uniform(-5, 5, size=(5_000, 1))
x_test = model.simulate(theta_test, rng=rng)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
```

## Calibrate

Calibration needs pairs (θᵢ, xᵢ): each θᵢ is drawn from a proposal, and xᵢ is simulated
at θᵢ. Here the proposal is uniform on [−10, 10], the range where sets will be built
({ref}`why the proposal need not be the prior <priors-and-proposals>`). The test pairs are
kept for the end ({doc}`why <../concepts/data-split>`).

Given a posterior, the calibrator uses the negative log-posterior as its statistic,
λ(x; θ) = −log π̂(θ ∣ x), and learns its 90% critical value as a function of θ. Naming the level selects
`"quantile"`, the calibrator that learns one critical value per level
({ref}`which calibrator <calibration-levels>`).

```{code-cell} python
calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration);
```

## Build confidence sets

A set is every θ of a grid whose test accepts the observation. The grid should reach
past every set and be fine enough to resolve each one. A calibrator fitted at one level
builds its sets at that level unless given another.

```{code-cell} python
grid = fab.Grid.regular([-10, 10], 401)
x_obs = np.array([[0.0], [2.0], [5.0]])
sets = calibrator.confidence_sets(grid, x_obs)
sets.intervals()[:, 0]  # each observation's 90% interval
```

The exact Neyman sets of the same statistic use its exact critical value at each θ.
Their endpoints differ from those of the calibrated sets by at most {glue:text}`gap:.2f`, on a
grid with a spacing of 0.05:

```{code-cell} python
exact = model.confidence_sets(grid, x_obs, 0.9, statistic="log_posterior")
exact.intervals()[:, 0]
```

```{code-cell} python
:tags: [remove-cell]
glue("gap", float(np.abs(sets.intervals() - exact.intervals()).max()))
glue("upper", float(sets.intervals()[2, 0, 0, 1]))
assert sets.intervals()[2, 0, 0, 1] > 5.75  # past the credible interval's 5.5
```

The posterior mean at x = 5 is 4, since the prior variance 4 and the noise variance 1
give the observation a weight of 4/5. The prior shrinks the posterior toward zero, so
the 90% credible interval there is about [2.5, 5.5]. The confidence set instead reaches
{glue:text}`upper:.2f`: calibration moves and widens it toward the observation, so that it contains
large values of θ as often as small ones.

```{code-cell} python
---
mystnb:
  figure:
    caption: The calibrated and exact 90% confidence sets for x = 5 on the grid.
  image:
    alt: Two horizontal bars on an axis from −10 to 10, the calibrated and the exact set, which start and end at nearly the same θ.
---
fab.plot.compare({"calibrated": sets, "exact": exact}, 2);
```

## Diagnose coverage

Coverage is checked on the test pairs, whose θ are uniform over [−5, 5].
`calibrator.coverage` estimates C(θ), the probability that the set contains θ, as a function
of θ, with a classifier of whether the set of each test pair contains its true θ.

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the calibrated 90% sets, with its band, and the fraction covered in ten cells of θ, with exact 95% intervals, against the nominal level.
  image:
    alt: A coverage estimate with a band, over θ from −5 to 5, around the dashed nominal line at 0.9. Ten squares with vertical intervals, one for each cell of θ, lie around the same line.
---
report = calibrator.coverage(theta_test, x_test, rng=rng)
report.plot().set_ylim(0.6, 1)
print(report.summary())
```

This model allows a check that a scientific model does not: simulate many observations
at each θ and count. `fab.coverage_exact` does that, with a Clopper–Pearson interval at
each θ:

```{code-cell} python
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(grid, x),
    model.simulate,
    np.linspace(-5, 5, 21)[:, None],
    n_rep=1_000,
    rng=rng,
)
print(check.summary())
```

```{code-cell} python
:tags: [remove-cell]
glue("estimate_mean", float(report.estimate.mean()))
glue("check_mean", float(check.estimate.mean()))
glue("check_low", float(check.estimate.min()))
glue("check_under", len(check.undercovered()))
assert np.abs(check.estimate - 0.9).max() < 0.05
```

The mean coverage is {glue:text}`estimate_mean:.3f` in the estimate and
{glue:text}`check_mean:.3f` in the exact check. The lowest fraction of the exact check,
which needs no classifier, is {glue:text}`check_low:.3f`. It counts {glue:text}`check_under:d` of
its 21 θ as under-covering. Such a θ can come from chance, since each of
the 21 intervals is exact on its own, or from the local error of a learned critical value,
which shrinks as the number of calibration pairs grows ({doc}`../concepts/calibration`). The
p-value of the exact check tests that the coverage is at least 0.9 at each of the 21 simulated
values of θ, and that of the estimate at every θ, in cells. Both correct for the number of
values or of cells. The
classifier's estimate has errors of its own, larger near the ends of the test range, where it
has fewer neighbors.

The calibrated sets cover close to 90% at each θ checked, within the local error of a
calibration learned from 20,000 simulations. A credible region does not, in general,
cover locally ({doc}`../concepts/coverage`); the tutorial on
{doc}`diagnosing a credible region <credible-region>` shows where one fails, on a
two-parameter Gaussian mean.
