---
file_format: mystnb
kernelspec:
  name: python3
---

# Diagnosing a credible region

`fab.coverage` diagnoses any method that produces regions, not only the confidence sets
of fabulous: it needs only whether each region contains its true θ. This tutorial uses
it to find where the 90% credible region of a two-parameter posterior fails to cover,
diagnoses a second region built by hand, and then calibrates the same posterior into
confidence sets that cover.

The model is the mean of a two-dimensional Gaussian with unit noise,
X ∣ θ ~ N(θ, I), and the posterior uses the prior θ ~ N(0, 1.5² I).

```{code-cell} python
import warnings

import numpy as np
from scipy import stats

import fabulous as fab

model = fab.examples.GaussianMean(dim=2, sigma=1.0, prior_scale=1.5)
rng = np.random.default_rng(0)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

## Diagnose the credible region

Coverage is a function of θ, so the held-out pairs draw θ uniformly over the region of
interest, here the square [−4, 4]², rather than from the prior. `fab.hpd_indicators`
says whether each θᵢ lies in the 90% highest-posterior-density region of its xᵢ,
computed on a grid that holds the posterior's mass.

```{code-cell} python
theta_test = rng.uniform(-4, 4, size=(4_000, 2))
x_test = model.simulate(theta_test, rng=rng)
grid = fab.Grid.regular([[-7, 7], [-7, 7]], 71)

credible = fab.hpd_indicators(model.posterior, x_test, theta_test, grid, 0.9)
```

`fab.coverage` estimates the coverage C(θ) from these indicators. In two dimensions its
plot colors each held-out θ by the estimate, and rings mark the θ whose band lies below
the nominal level:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the posterior's 90% credible region over the square [−4, 4]², with rings on the θ estimated to under-cover.
  image:
    alt: A square of colored points, near 0.9 in the center and paler toward the border, where rings mark most of the points along all four edges.
---
report = fab.coverage(credible, theta_test, level=0.9, rng=rng)
report.plot()
print(report.summary())
```

The region over-covers near θ = 0 and under-covers far from it, where the prior pulls
the posterior toward zero and away from the true θ. Averaged over the prior, its
coverage would be 90%; averaged over this square, which gives more weight to the edges
than the prior does, it is well below.

The estimate is smoothed by a classifier. Beside it, the report holds the fraction
covered in quantile cells of θ, here a 3 × 3 table, with exact Clopper–Pearson intervals
for each cell's average:

```{code-cell} python
report.bins.estimate.reshape(3, 3).round(2)  # rows: θ₁ low to high; columns: θ₂
```

## Diagnose a region built by hand

The indicators can come from any method. This one is a box: in each coordinate, the
posterior mean plus or minus z standard deviations, with z chosen so that the box holds
90% of the posterior's mass.

```{code-cell} python
z = stats.norm.ppf(0.5 + np.sqrt(0.9) / 2)
mean, sd = model.posterior.mean(x_test), np.sqrt(model.posterior.cov(x_test))
box = np.all(np.abs(theta_test - mean) <= z * sd, axis=1)
print(fab.coverage(box, theta_test, level=0.9, rng=rng).summary())
```

It fails in the same way, since it is built from the same posterior.

## Calibrate the posterior

`fab.Calibrator` turns the same posterior into confidence sets, with its negative
log-posterior as the statistic. The calibration pairs cover the whole grid, so that no
critical value is extrapolated. The sets of observations far from the origin are wide,
and some reach the grid's boundary; the coverage checks below decide whether a set
contains θ at θ itself, so a set cut off at the boundary does not affect them, and the
grid's warning about that case is silenced.

```{code-cell} python
theta_calibration = rng.uniform(-7, 7, size=(30_000, 2))
x_calibration = model.simulate(theta_calibration, rng=rng)
calibrator = fab.Calibrator(model.posterior, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng)

warnings.filterwarnings(
    "ignore", message=".*touch the grid's boundary", category=fab.GridWarning
)
sets = calibrator.confidence_sets(x_test, grid, 0.9)
```

The same diagnostic, on the same held-out pairs:

```{code-cell} python
---
mystnb:
  figure:
    caption: Estimated local coverage of the calibrated 90% confidence sets from the same posterior, on the same held-out pairs; the color scale is narrower than in the figure above.
  image:
    alt: A square of colored points, between about 0.8 and 0.96 everywhere, with a few rings near the top edge.
---
calibrated = fab.coverage(sets, theta_test, rng=rng)
calibrated.plot()
print(calibrated.summary())
```

The smoothed estimate has errors of its own, largest where held-out pairs are few, at
the edges and corners of the square. Since this simulator can be run at any θ, the
coverage can also be counted directly, with 1,000 simulations at the center, at the
middle of each edge and at each corner:

```{code-cell} python
theta_check = np.array(
    [[0, 0], [4, 0], [-4, 0], [0, 4], [0, -4], [4, 4], [4, -4], [-4, 4], [-4, -4]]
)
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(x, grid, 0.9),
    model.simulate,
    theta_check,
    n_rep=1_000,
    rng=rng,
)
check.estimate.round(3)
```

With 1,000 simulations, each count has a Monte Carlo standard error of about 0.01. The
calibrated sets cover within a few points of 90% at each of these θ, lowest at the
corners; near a corner, the credible region's estimated coverage fell to about a third. Their remaining departures are the
local error of the learned critical values, which shrinks as the number of calibration
pairs grows ({doc}`../concepts/calibration`).
