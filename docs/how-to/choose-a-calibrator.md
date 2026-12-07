---
file_format: mystnb
kernelspec:
  name: python3
---

# Choose a calibrator

Two arguments configure `fab.Calibrator`: the method, which decides what it learns from
the calibration pairs, and the learner that fits it. The defaults suit most uses:

| You want | Use |
|---|---|
| sets at levels known in advance | `fab.Calibrator(statistic, levels=[...])`: the `"quantile"` method |
| p-values, or sets at any level chosen later | `fab.Calibrator(statistic)`: the `"pvalue"` method, whose default network errs less locally than `"quantile"`'s default trees on a continuous statistic and about as much on a discrete one |
| split conformal guarantees within regions of θ, with no learner to choose | `method="partition"` |
| the shape `"quantile"` learns, with a finite-sample guarantee of coverage on average over the proposal | `method="quantile_conformal"`, at five times the cost of `"quantile"` |
| a smooth learned critical value, when the statistic's law changes smoothly with θ | `estimator=NeuralQuantile` |
| a learner of your own | `estimator=` a callable from a level to an unfitted quantile regressor |

{doc}`../concepts/calibration` describes the five methods, including `"marginal_conformal"`, a
baseline that covers only on average over the proposal. This guide measures how closely
each choice reaches the nominal level on two models, and shows how to use another
learner. Every comparison in this guide is at the level 0.9.

## Measure on a model with an exact law

`fab.examples.Heteroscedastic` is a Gaussian whose noise grows with |θ|,
σ(θ) = 0.3 + 0.2|θ|, with λ(x; θ) = (x − θ)² as the statistic, so the law of the
statistic changes smoothly but strongly with θ. The model gives that law exactly, so
the coverage of a calibrated set at θ is the probability that the statistic stays below
the learned critical value there, with no Monte Carlo error. Each calibrator is fitted
on the same 10,000 pairs, the budget of the comparison in
{doc}`../concepts/calibration`, with θ drawn uniformly on [−5, 5], and its coverage is
computed at 201 values of θ, a spacing of 0.05.

```{code-cell} python
import numpy as np

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile

model = fab.examples.Heteroscedastic()
statistic = fab.Statistic(model.evaluate)
rng = np.random.default_rng(0)
theta_calibration = model.prior.sample(10_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)

theta_check = np.linspace(-5, 5, 201)[:, None]
law = model.law(theta_check)


def report(name, calibrator):
    coverage = law.cdf(calibrator.critical_values(theta_check, 0.9))
    error = np.abs(coverage - 0.9).mean()
    print(
        f"{name:26} lowest {coverage.min():.3f}, mean {coverage.mean():.3f}, "
        f"mean error {error:.3f}"
    )
    return coverage


choices = {
    "quantile": fab.Calibrator(statistic, levels=0.9),
    "pvalue": fab.Calibrator(statistic),
    "quantile_conformal": fab.Calibrator(statistic, method="quantile_conformal", levels=0.9),
    "marginal_conformal": fab.Calibrator(statistic, method="marginal_conformal", levels=0.9),
    "partition": fab.Calibrator(statistic, method="partition", levels=0.9),
    "quantile, NeuralQuantile": fab.Calibrator(
        statistic, levels=0.9, estimator=NeuralQuantile
    ),
}
coverage = {}
for name, calibrator in choices.items():
    calibrator.fit(theta_calibration, x_calibration, rng=rng)
    coverage[name] = report(name, calibrator)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

The lowest coverage over θ, the mean, and the mean distance from 90% summarize each
curve. The curves show where the errors sit:

```{code-cell} python
---
mystnb:
  figure:
    caption: Exact coverage of the 90% sets from three calibrators of the same statistic, each fitted on the same 10,000 pairs, against the nominal level. The coverage is exact, so it has no Monte Carlo band.
  image:
    alt: Three coverage curves over θ from −5 to 5 around a dashed line at 0.9. The default quantile curve jumps between about 0.83 and 0.95; the p-value curve is smooth, with a peak of about 0.97 at θ = 0 and its lowest value, about 0.86, at the right edge; the neural quantile curve is smooth, with a peak at θ = 0, and stays within about 0.03 of the line.
---
fig, ax = plt.subplots()
for name in ["quantile", "pvalue", "quantile, NeuralQuantile"]:
    ax.plot(theta_check[:, 0], coverage[name], label=name)
ax.axhline(0.9, color=plt.rcParams["axes.edgecolor"], linestyle="--", label="nominal")
ax.set(xlabel="θ", ylabel="exact coverage")
ax.legend();
```

The default `"quantile"` learner, histogram gradient boosting, fits a critical value
that is a step function of θ, so its coverage moves a few points either side of 90%
from one θ to the next, with its lowest values at isolated θ. `"pvalue"`'s default
learner is a smooth network, so its coverage changes smoothly with θ; it over-covers
near θ = 0 and its lowest value is at the edge of the proposal, but it errs less than
`"quantile"`'s trees, as the five-seed comparison of
{ref}`the calibration page <calibration-levels>` also finds on continuous statistics.
`"partition"` errs about as much as `"quantile"` on this model, and
`"marginal_conformal"`, with one cutoff for every θ, is far from 90% wherever the statistic's
law differs from its average. `NeuralQuantile` fits a smooth function of θ, and its
lowest coverage is the highest here. Its cost is `epochs · n / batch_size` gradient
steps per level, about 15,600 at its defaults on these 10,000 pairs, against seconds
or less for the default trees. `"pvalue"`'s network fits once for all levels, in at
most `epochs · 5n / batch_size` steps on its five cutoffs per training pair, about 1,760
here, each on 1,024 rows.

The other lever is the budget: every learner's local error shrinks as the number of
calibration pairs grows ({doc}`../concepts/calibration`).

## Measure on your own model

A model of your own has no exact law, but its simulator can be run at chosen θ, and
`fab.coverage_exact` counts the coverage there. A function that says whether each set
contains its θ, `calibrator.contains`, is enough: no grid is needed. Using the same seed for every calibrator makes the comparison paired, with
the same simulations for each.

The model below has a step in its law, as a simulator with thresholds or regimes can:
the noise is 0.5 for θ < 0 and 3 for θ ≥ 0. The check concentrates its θ near the step,
with 2,000 simulations at each, so each fraction has a Monte Carlo standard error of
√(0.9 · 0.1 / 2000) ≈ 0.007.

```{code-cell} python
def simulate(theta, rng):
    sigma = np.where(theta < 0, 0.5, 3.0)
    return theta + sigma * rng.standard_normal(theta.shape)


statistic = fab.Statistic(lambda theta, x: ((x - theta) ** 2)[:, 0])
theta_calibration = rng.uniform(-5, 5, size=(10_000, 1))
x_calibration = simulate(theta_calibration, rng)
theta_near_step = np.array([[-2.0], [-0.2], [0.05], [0.15], [0.3], [2.0]])

for name, calibrator in {
    "quantile": fab.Calibrator(statistic, levels=0.9),
    "partition": fab.Calibrator(statistic, method="partition", levels=0.9),
    "quantile, NeuralQuantile": fab.Calibrator(
        statistic, levels=0.9, estimator=NeuralQuantile
    ),
}.items():
    calibrator.fit(theta_calibration, x_calibration, rng=rng)

    def contains(x, calibrator=calibrator):
        return lambda theta: calibrator.contains(theta, x, 0.9)

    check = fab.coverage_exact(
        contains, simulate, theta_near_step, n_rep=2_000, level=0.9, rng=1
    )
    print(f"{name:26}", check.estimate.round(3))
```

Here the ranking reverses. The neural network smooths over the step, so it over-covers
just below θ = 0 and under-covers just above it, by up to 7 points, while the trees
and the partition's cells follow the step. The θ to check are where the statistic's law changes fastest:
at thresholds, regime changes and the ends of the proposal. When the simulator cannot
be run at chosen θ, `fab.coverage` estimates the coverage from held-out pairs instead,
with a smoothing error of its own.

## Use another learner

For `"quantile"`, `estimator=` takes a callable from a level to an unfitted quantile
regressor fitted at that level, with scikit-learn's `fit(X, y)` and `predict(X)`; the
calibrator fits one per level on θ and the standardized statistics (t − m)/s, with m
their median and s their interquartile range, and maps its predictions back by
m + s·ĉ, so a learner's own tolerances need not suit the statistic's scale, and its
targets are negative about half the time. A learner of your own starts from
its own defaults, not from those of the default learner (spec §7.6), so measure it the
same way. Here, scikit-learn's gradient boosting with depth-two trees, on the
heteroscedastic model:

```{code-cell} python
from sklearn.ensemble import GradientBoostingRegressor


def gradient_boosting(level):
    return GradientBoostingRegressor(loss="quantile", alpha=level, max_depth=2)


statistic = fab.Statistic(model.evaluate)
theta_calibration = model.prior.sample(10_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)
calibrator = fab.Calibrator(statistic, levels=0.9, estimator=gradient_boosting)
calibrator.fit(theta_calibration, x_calibration, rng=rng)
report("gradient boosting, depth 2", calibrator);
```

Its mean error is smaller than the default learner's in the first section, but its
lowest coverage is lower too, so compare learners by both.

After the fit, the calibrator checks that each level's learner leaves about α of the
calibration statistics above its fitted values, as a quantile at that level does, and
warns when it is far from that, such as for a learner of the mean or one that ignores
its level. The check catches mainly the wrong loss or level; a poor fit with the right
loss shows only in the coverage, except with few pairs beyond the cutoff.

A learner with a `random_state` parameter is seeded from the `rng` given to `fit`
unless the callable sets it. `functools.partial` sets the options of the level
callables in `fab.calibration.backends`, such as `partial(NeuralQuantile, epochs=50)`.
The default learner is `fab.calibration.backends.boosting_quantile`, so
`partial(boosting_quantile, min_samples_leaf=500)` changes one of its settings and keeps
the rest.
For `"pvalue"`, `estimator=` takes an unfitted classifier instance with `predict_proba` whose
features are the cutoff τ followed by θ, and ν too under `nuisance="max"`, and which
should be non-increasing in τ, as the default, `fab.calibration.backends.NeuralMonotone()`,
`fab.calibration.backends.catboost_monotone()` and
`fab.calibration.backends.boosting_monotone(k)`, for k calibration parameter columns (p,
or p + q under `"max"`), are. fabulous warns when a fitted classifier is not, and
the calibrator's `critical_values` raises when asked at a θ where it is not, since the
sets there are not threshold sets in λ. For a classifier whose `fit` takes `X_val` and
`y_val` and that has a `validation_fraction`, such as `NeuralMonotone` and a
`HistGradientBoostingClassifier` that stops early, the calibrator holds out that share of
whole calibration pairs, not of rows, and passes their rows to `fit` as `X_val` and `y_val`.
