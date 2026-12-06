---
file_format: mystnb
kernelspec:
  name: python3
---

# Choose a calibrator

`fab.Calibrator` has two choices to make: the method, which decides what it learns from
the calibration pairs, and the learner, which fits it. The defaults suit most uses:

| You want | Use |
|---|---|
| sets at levels known in advance | `fab.Calibrator(statistic, levels=[...])`: the `"quantile"` method |
| p-values, or sets at any level chosen later | `fab.Calibrator(statistic)`: the `"pvalue"` method |
| a baseline that covers only on average over the proposal | `method="conformal"` |
| a smoother learned critical value, at a higher cost | `estimator=NeuralQuantile` |
| a learner of your own | `estimator=` a callable from a level to an unfitted quantile regressor |

{doc}`../concepts/calibration` describes the four methods. This guide measures how
closely each choice reaches the nominal level, on a model whose exact coverage is
known, and shows how to plug in another learner.

## Measure on an exact model

`fab.examples.Heteroscedastic` is a Gaussian whose noise grows with |θ|, with
λ(x; θ) = (x − θ)² as the statistic, so the law of the statistic changes strongly with
θ. The model gives that law exactly, so the coverage of a calibrated set at θ is the
probability that the statistic stays below the learned critical value there, with no
Monte Carlo error. Each calibrator below is fitted on the same 10,000 pairs, with θ
drawn uniformly on [−5, 5].

```{code-cell} python
import time

import numpy as np

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile

model = fab.examples.Heteroscedastic(1)
statistic = fab.Statistic(model.evaluate)
rng = np.random.default_rng(0)
theta_calibration = model.prior.sample(10_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)

theta_check = np.linspace(-5, 5, 201)[:, None]
law = model.law(theta_check)


def exact_coverage(calibrator):
    return law.cdf(calibrator.critical_values(theta_check, 0.9))


choices = {
    "quantile": fab.Calibrator(statistic, levels=0.9),
    "pvalue": fab.Calibrator(statistic),
    "conformal": fab.Calibrator(statistic, method="conformal", levels=0.9),
    "partition": fab.Calibrator(statistic, method="partition", levels=0.9),
    "quantile, NeuralQuantile": fab.Calibrator(
        statistic, levels=0.9, estimator=NeuralQuantile
    ),
}
coverage = {}
for name, calibrator in choices.items():
    start = time.perf_counter()
    calibrator.fit(theta_calibration, x_calibration, rng=rng)
    seconds = time.perf_counter() - start
    coverage[name] = exact_coverage(calibrator)
    error = np.abs(coverage[name] - 0.9)
    print(
        f"{name:26} lowest {coverage[name].min():.3f}, "
        f"mean error {error.mean():.3f}, fit {seconds:.1f} s"
    )
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

The lowest coverage over θ and the mean distance from 90% summarize each curve. The
curves themselves show where the errors sit:

```{code-cell} python
---
mystnb:
  figure:
    caption: Exact coverage of the 90% sets from three calibrators of the same statistic, each fitted on 10,000 pairs, against the nominal level.
  image:
    alt: Three coverage curves over θ from −5 to 5 around a dashed line at 0.9. The default quantile and p-value curves jump between about 0.83 and 0.95, the p-value curve further below the line; the neural quantile curve is smooth and stays within about 0.03 of it.
---
fig, ax = plt.subplots()
for name in ["quantile", "pvalue", "quantile, NeuralQuantile"]:
    ax.plot(theta_check[:, 0], coverage[name], label=name)
ax.axhline(0.9, color=fab.plot.THEMES["light"]["nominal"], linestyle="--")
ax.set(xlabel="θ", ylabel="exact coverage")
ax.legend();
```

The default `"quantile"` learner, gradient-boosted trees, is fast, and its coverage
moves a few points either side of 90% from one θ to the next: its learned critical
value is a step function of θ, fitted to noisy pairs, and its lowest values sit at
isolated θ. `"pvalue"` errs more at one level, the price of fitting every level at once
({doc}`../concepts/calibration`). `"partition"` errs about as much as `"quantile"`
here. `"conformal"` uses one cutoff for every θ, so its coverage is far from 90%
wherever the statistic's law differs from its average; it is a baseline, not a method
for local coverage. `NeuralQuantile` fits a smooth function of θ and errs least here,
at many times the cost.

These numbers belong to this model and budget. For your own statistic, the same
comparison runs on held-out simulations with `fab.coverage`, or at chosen θ with
`fab.coverage_exact` when the simulator can be run there.

## Bring your own learner

For `"quantile"`, `estimator=` takes a callable from a level to an unfitted regressor
with scikit-learn's `fit(X, y)` and `predict(X)`, which the calibrator fits once per
level on θ and the statistic. The callable can set the learner's options:

```{code-cell} python
from sklearn.ensemble import GradientBoostingRegressor


def gradient_boosting(level):
    return GradientBoostingRegressor(loss="quantile", alpha=level, max_depth=2)


calibrator = fab.Calibrator(statistic, levels=0.9, estimator=gradient_boosting)
calibrator.fit(theta_calibration, x_calibration, rng=rng)
error = np.abs(exact_coverage(calibrator) - 0.9)
print(f"mean error {error.mean():.3f}")
```

A learner with a `random_state` parameter is seeded from the `rng` given to `fit`
unless the callable sets it. `functools.partial` sets options of the learners in
`fab.calibration.backends`, such as `partial(NeuralQuantile, epochs=50)`. For
`"pvalue"`, `estimator=` takes an unfitted classifier instead, which should be
non-increasing in its first feature, the cutoff.
