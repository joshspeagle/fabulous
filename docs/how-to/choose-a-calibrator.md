---
myst:
  html_meta:
    description: Compare the calibration methods and learners of fabulous on problems whose coverage is known exactly, and choose one for your use.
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
| p-values, or sets at any level chosen later | `fab.Calibrator(statistic)`: the `"pvalue"` method, which can err more than `"quantile"` {ref}`with two or more parameters <two-or-more-parameters>` |
| split conformal guarantees within regions of θ, with no learner to choose | `method="partition"` |
| the shape `"quantile"` learns, with a finite-sample guarantee of coverage on average over the proposal | `method="quantile_conformal"`, at five times the cost of `"quantile"` |
| a fit in seconds, or a critical value that follows a law that jumps in θ | `estimator=boosting_quantile()`, gradient boosting |
| a little less local error from the default network, at 3 to 4 times its cost | `estimator=NeuralQuantile(folds=5)` |
| a learner of your own | `estimator=` an unfitted quantile regressor |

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
on the same 10,000 pairs, with θ drawn uniformly on [−5, 5]. Coverage is evaluated
at 201 values of θ, spaced 0.05 apart.

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

import fabulous as fab
from fabulous.calibration.backends import boosting_quantile

model = fab.examples.Heteroscedastic()
statistic = model.statistic()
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
    "quantile, boosting": fab.Calibrator(
        statistic, levels=0.9, estimator=boosting_quantile()
    ),
}
coverage = {}
for name, calibrator in choices.items():
    calibrator.set_params(random_state=rng).fit(theta_calibration, x_calibration)
    coverage[name] = report(name, calibrator)
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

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
    alt: Three coverage curves over θ from −5 to 5 around a dashed line at 0.9. The quantile and p-value curves are smooth and lie above the line near θ = 0; the boosting quantile curve jumps between values on either side of it.
---
fig, ax = plt.subplots()
for name in ["quantile", "pvalue", "quantile, boosting"]:
    ax.plot(theta_check[:, 0], coverage[name], label=name)
ax.axhline(0.9, color=plt.rcParams["axes.edgecolor"], linestyle="--", label="nominal")
ax.set(xlabel="θ", ylabel="exact coverage")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
errors = {name: np.abs(each - 0.9).mean() for name, each in coverage.items()}
glue("boosting", float(errors["quantile, boosting"]))
glue("quantile", float(errors["quantile"]))
glue("pvalue", float(errors["pvalue"]))
assert min(coverage["quantile"][100], coverage["pvalue"][100]) > 0.9  # θ = 0
assert max(errors["quantile"], errors["pvalue"]) < errors["quantile, boosting"]
assert max(errors, key=errors.get) == "marginal_conformal"
```

The default learners of `"quantile"` and `"pvalue"` are networks, which fit smooth
functions of θ, so their coverage changes smoothly with θ; both over-cover near θ = 0,
where σ(θ) has its kink, which a smooth function rounds off. Gradient boosting fits a
critical value that is a step function of θ, so its coverage jumps from one θ to the next. It
errs more than the networks here: its mean distance from 90% is {glue:text}`boosting:.3f`,
against {glue:text}`quantile:.3f` for `"quantile"` and {glue:text}`pvalue:.3f` for `"pvalue"`.
`"marginal_conformal"`, with one cutoff for every θ, has the largest error, since it is far from
90% wherever the statistic's law differs from its average. The quantile network's cost is
`epochs · n / batch_size` gradient steps per level, 3,200 at its defaults on these
10,000 pairs, in minibatches of 313, against seconds or less for the trees.
`"pvalue"`'s network fits once for all levels, in at most `epochs · 5n / batch_size`
steps on its five cutoffs per training pair, about 1,760 here, each on 1,024 rows.

The other lever is the budget: every learner's local error shrinks as the number of
calibration pairs grows ({doc}`../concepts/calibration`).

(two-or-more-parameters)=
### With two or more calibration parameters

Give `levels`, if you know them, when the calibration conditions on two or more parameters. On
the two-parameter form of this model, `fab.examples.Heteroscedastic(2)`, with 10,000 pairs, the
lowest coverage of the 90% sets over θ averaged 0.86 with `"quantile"` and 0.82 with `"pvalue"`,
over 20 calibration sets. This budget is half of the 20,000 pairs that {doc}`size-the-budget`
lists for two parameters, and with 20,000 the difference was as large. Most of it is at the
edge of the proposal. At points more than 0.5 inside its range of [−5, 5] in both parameters,
the averages were 0.86 and 0.85 on the same 20 sets.

A nuisance parameter under `nuisance="max"` counts as a calibration parameter. On one of two
examples with a parameter of interest and a nuisance, `"quantile"` again erred less, and on the
other the two methods agreed. More than two parameters were not measured. If you need p-values,
check the coverage at the edges of the proposal, as the next section does near a step.

## Measure on your own model

A model of your own has no exact law, but its simulator can be run at chosen θ, and
`fab.coverage_exact` counts the coverage there. It takes the calibrator and needs no grid,
since `calibrator.contains` decides whether each set contains its θ. Using the same seed for
every calibrator makes the comparison paired, with the same simulations for each.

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

near_step = {}
for name, calibrator in {
    "quantile": fab.Calibrator(statistic, levels=0.9),
    "partition": fab.Calibrator(statistic, method="partition", levels=0.9),
    "quantile, boosting": fab.Calibrator(
        statistic, levels=0.9, estimator=boosting_quantile()
    ),
}.items():
    calibrator.set_params(random_state=rng).fit(theta_calibration, x_calibration)
    check = fab.coverage_exact(calibrator, simulate, theta_near_step, n_rep=2_000, rng=1)
    near_step[name] = check.estimate
    print(f"{name:26}", check.estimate.round(3))
```

```{code-cell} python
:tags: [remove-cell]
worst = {name: np.abs(each - 0.9).max() for name, each in near_step.items()}
glue("below", float(near_step["quantile"][1]))
glue("above", float(near_step["quantile"][2]))
glue("worst_quantile", float(worst["quantile"]))
glue("worst_partition", float(worst["partition"]))
glue("worst_boosting", float(worst["quantile, boosting"]))
assert near_step["quantile"][2] < 0.88
assert max(worst["partition"], worst["quantile, boosting"]) < worst["quantile"]
```

Here the ranking reverses. The default network smooths over the step, so it covers
{glue:text}`below:.2f` just below θ = 0 and {glue:text}`above:.2f` just above it. The largest
distance from 90% over the six θ is {glue:text}`worst_quantile:.3f` for the network,
{glue:text}`worst_partition:.3f` for the partition, whose cells follow the step, and
{glue:text}`worst_boosting:.3f` for the trees. The θ to check are where the statistic's law changes fastest:
at thresholds, regime changes and the ends of the proposal. `fit` warns where the
calibration pairs show a miss, but it finds only the largest ones
({ref}`how often <calibration-check>`). When the simulator cannot be run at chosen θ,
`calibrator.coverage(theta, x)` estimates the coverage from test pairs,
with a smoothing error of its own.

(own-learner)=
## Use another learner

For `"quantile"`, `estimator=` takes an unfitted quantile regressor with
scikit-learn's `get_params`, `fit(X, y)` and `predict(X)`, or a pipeline that holds
one. The calibrator clones it for each level and sets the level where its library keeps
it: the parameter `quantile`, as in `NeuralQuantile`, `QuantileRegressor` and
`HistGradientBoostingRegressor(loss="quantile")`; `alpha` beside `loss="quantile"` or
`objective="quantile"`, as in `GradientBoostingRegressor` and LightGBM; or CatBoost's
`loss_function` or `objective` `"Quantile"`. A learner whose loss, objective or strategy
is another one, such as the default squared loss of `HistGradientBoostingRegressor()`,
is refused, since it would fit the mean at every level. It fits each clone on θ and the
normal scores of the statistics, g(t) = Φ⁻¹(F̂(t)) with F̂ their empirical distribution, and
maps its predictions back by g⁻¹. A learner's own tolerances therefore need not suit the
statistic's scale, and that scale may vary by orders of magnitude over θ. The targets are
negative about half the time and lie mostly between −4 and 4. A critical value that is linear in
θ is a curve on the scale of the scores, so a linear learner needs features of θ that follow
that curve. A learner of your own starts from
its own defaults, not from those of the default learner, so measure it the
same way. Here, scikit-learn's gradient boosting with depth-two trees, on the
heteroscedastic model:

```{code-cell} python
from sklearn.ensemble import GradientBoostingRegressor


gradient_boosting = GradientBoostingRegressor(loss="quantile", max_depth=2)
statistic = model.statistic()
theta_calibration = model.prior.sample(10_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)
calibrator = fab.Calibrator(statistic, levels=0.9, estimator=gradient_boosting, random_state=rng)
calibrator.fit(theta_calibration, x_calibration)
report("gradient boosting, depth 2", calibrator);
```

Compare it with the default and the trees of the first section by both the lowest
coverage and the mean error.

After the fit, the calibrator checks that each level's learner leaves about α of the
calibration statistics above its fitted values, as a quantile at that level does, and
warns when it is far from that, such as for a learner of the mean or one that ignores
its level. The check catches mainly the wrong loss or level; a poor fit with the right
loss shows in the coverage, and gives a {ref}`warning <calibration-check>` where the
critical value is far too low.

A learner with a `random_state` parameter is seeded from the calibrator's
`random_state` unless it sets one. The default learner is `fab.calibration.backends.NeuralQuantile()`,
so `NeuralQuantile(folds=5)` changes one of its settings and keeps the rest, and
`boosting_quantile(min_samples_leaf=500)` does the same for the trees.
{doc}`tune-the-learner` chooses such settings by a search over held-out pairs.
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
