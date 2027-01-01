---
myst:
  html_meta:
    description: Choose the options of a calibrator's learner with GridSearchCV and its pinball loss, and read from a learning curve whether more pairs help.
file_format: mystnb
kernelspec:
  name: python3
---

# Tune the calibration learner

`fab.Calibrator` follows scikit-learn's conventions, so `GridSearchCV` can choose the options of its learner. The search compares candidates by `Calibrator.score`, the negative pinball loss of their critical values on pairs held out of the fit.

Fit the default learner first. In the example below it errs less than gradient boosting does after a search.

## Search over learners and their options

The example has a known law, so the coverage error of each candidate can be computed exactly and compared with its score. For a model of your own, only the score is available.

Pass the learner explicitly. `NeuralQuantile()` is what `estimator=None` stands for when `levels` are given, but a search reaches its options only through an instance, as `estimator__<option>`. A list of grids compares learners of different kinds:

```{code-cell} python
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, learning_curve

import fabulous as fab
from fabulous.calibration.backends import NeuralQuantile, boosting_quantile

model = fab.examples.Heteroscedastic()
rng = np.random.default_rng(0)
theta_calibration = model.prior.sample(4_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)

calibrator = fab.Calibrator(
    model.statistic(), levels=0.9, estimator=NeuralQuantile(), random_state=0
)
candidates = [
    {"estimator": [NeuralQuantile()]},
    {
        "estimator": [boosting_quantile()],
        "estimator__min_samples_leaf": [50, 200, 800],
    },
]
# the weak candidates give warnings that their critical values are too low
warnings.filterwarnings("ignore", category=fab.CalibrationWarning)
search = GridSearchCV(calibrator, candidates, cv=3, error_score="raise")
search.fit(theta_calibration, x_calibration)
search.best_params_
```

The observations `x` take the place of scikit-learn's `y`. `search.best_estimator_` is the best candidate, fitted again on all the calibration pairs. With `error_score="raise"`, an error in one candidate stops the search.

The loss depends on the statistic and on the levels, so keep both the same for every candidate. A calibrator without `levels` is scored at 0.95. With a `nuisance_grid`, `score` raises an error, because critical values that are the largest over the nuisance parameters are not quantiles of the statistic.

## Read the scores

All candidates are scored on the same pairs of a fold, whose scatter is common to them. Compare them by the difference in score within each fold. The table gives the mean of this difference to the best candidate over the three folds, and its standard deviation. The last two columns come from the example's exact law. They are the mean distance of the coverage from 90% over θ and the lowest coverage, after a fit to all the pairs.

```{code-cell} python
theta_check = np.linspace(-5, 5, 201)[:, None]
law = model.law(theta_check)


def exact(calibrator):
    coverage = law.cdf(calibrator.critical_values(theta_check, 0.9))
    return np.abs(coverage - 0.9).mean(), coverage.min()


def label(params):
    leaves = params.get("estimator__min_samples_leaf")
    return "network" if leaves is None else f"boosting, leaves of {leaves}"


results = search.cv_results_
names = [label(params) for params in results["params"]]
scores = np.array([results[f"split{fold}_test_score"] for fold in range(3)])
difference = scores - scores[:, [search.best_index_]]
measured = {}
print(f"{'':25}score to best   mean error  lowest")
for i in np.argsort(-difference.mean(axis=0)):
    if i == search.best_index_:
        fitted = search.best_estimator_
    else:
        fitted = clone(calibrator).set_params(**results["params"][i])
        fitted.fit(theta_calibration, x_calibration)
    measured[names[i]] = exact(fitted)
    print(
        f"{names[i]:25}{difference[:, i].mean():.4f} ± {difference[:, i].std(ddof=1):.4f}"
        "{:11.3f}{:9.3f}".format(*measured[names[i]])
    )
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

network, boosting, tuned, _ = (float(measured[name][0]) for name in names)
glue("network", network)
glue("boosting", boosting)
glue("tuned", tuned)
glue("gap", float(-difference[:, 2].mean()))
glue("spread", float(difference[:, 2].std(ddof=1)))
assert names[search.best_index_] == "network"
assert 1.5 * network < tuned < boosting
assert np.argmax(difference[:, 1:].mean(axis=0)) == 1  # leaves of 200 are the best boosting
assert abs(difference[:, 2].mean()) < 0.001
```

The search pays for gradient boosting. Leaves of 200 pairs, in place of the default 50, lower its mean error from {glue:text}`boosting:.3f` to {glue:text}`tuned:.3f`. The default network errs by {glue:text}`network:.3f` with no search.

Small differences in score can hide large differences in coverage. A coverage error enters the loss through its square, and most of the loss would remain with the exact critical values. The best boosting candidate trails the network by {glue:text}`gap:.4f`, with a standard deviation of {glue:text}`spread:.4f` between folds, while its mean error is about twice as large. Where scores agree within this scatter, the search has not told the candidates apart. Prefer the default among them.

The score is an average over θ, so it orders learners poorly by their lowest coverage where few pairs decide that coverage, such as beside a step in the law of the statistic. A θ where that law is narrow compared with the spread of all the statistics hardly counts, even when its coverage is far from the level. For a discrete statistic with few values, the score does not order learners well.

## Size the budget with a learning curve

`learning_curve` fits the calibrator to growing parts of your pairs and scores each fit on the pairs held out. All sizes are scored on the same pairs of a fold, so their differences show what a larger budget gains. `learning_curve` and `HalvingGridSearchCV` also score the pairs of each fit, and so give a `DataReuseWarning`. Here 8,000 more pairs join the first 4,000, and three folds leave at most 8,000 pairs for a fit:

```{code-cell} python
theta_more = model.prior.sample(8_000, rng=rng)
theta_calibration = np.concatenate([theta_calibration, theta_more])
x_calibration = np.concatenate([x_calibration, model.simulate(theta_more, rng=rng)])

# learning_curve also scores the pairs of each fit, and those scores are not used here
warnings.filterwarnings("ignore", category=fab.DataReuseWarning)
sizes, _, scores = learning_curve(
    calibrator,
    theta_calibration,
    x_calibration,
    train_sizes=[1_000, 4_000, 8_000],
    cv=3,
    error_score="raise",
)
to_largest = scores - scores[-1]
for size, difference in zip(sizes, to_largest, strict=True):
    print(f"{size:5,} pairs: {difference.mean():.4f} ± {difference.std(ddof=1):.4f}")
```

```{code-cell} python
:tags: [remove-cell]
error_all = float(exact(calibrator.fit(theta_calibration, x_calibration))[0])
glue("error_all", error_all)
glue("behind_1000", float(-to_largest[0].mean()))
glue("behind_4000", float(-to_largest[1].mean()))
glue("spread_4000", float(to_largest[1].std(ddof=1)))
assert to_largest[0].mean() < to_largest[1].mean()
assert 1 / 3 < (error_all / network) ** 2 < 1  # slower than 1/n over a factor of 3
```

Each line is the difference in score to the fit with 8,000 pairs. The fit with 1,000 pairs trails it by {glue:text}`behind_1000:.4f`, and the fit with 4,000 pairs by {glue:text}`behind_4000:.4f`, with a standard deviation of {glue:text}`spread_4000:.4f` between folds. The loss above that of the exact critical values falls about as the squared coverage error does. If that error fell in proportion to 1/n, the gain of the last doubling would equal what remains to be gained. The error of a learner often falls more slowly, as here, so take the gain of the last doubling as a lower bound. With a squared error proportional to n^−0.6, about twice that gain remains.

A gain within the scatter between folds does not show that the coverage error is small. It shows that the held-out pairs cannot resolve what remains of it. In the example the mean error falls from {glue:text}`network:.3f` with 4,000 pairs to {glue:text}`error_all:.3f` with all 12,000.

[Size the calibration budget](size-the-budget.md) gives the number of pairs that a level needs.

## Check the coverage

The score never says how well the sets cover. After the choice, simulate fresh test pairs and estimate the coverage at each θ with `calibrator.coverage(theta_test, x_test)`, or simulate at chosen θ with `fab.coverage_exact`. [Choose a calibrator](choose-a-calibrator.md) shows the second. The pairs of the search are calibration pairs of the refitted calibrator, so they cannot serve for this check.
