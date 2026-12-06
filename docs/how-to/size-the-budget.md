---
file_format: mystnb
kernelspec:
  name: python3
---

# Size the calibration budget

A calibrated critical value is learned from simulated pairs, so the coverage it gives
at θ differs from the nominal level by an error that shrinks as the number of pairs, the
calibration budget, grows. This guide says how many pairs a level needs, shows what a
larger budget buys on a model whose coverage is known exactly, and how to spend a small
budget well.

## Read the warning

What sets the local error is the number of calibration pairs near θ whose statistic lies
beyond the critical value: the cutoff is the boundary of those rare values, and the
fewer of them, the less precisely it is placed. With a miscoverage rate α = 1 − level,
a neighborhood of m_loc pairs holds about m_loc · α of them, and the coverage error has
a standard deviation of about √(α(1 − α) / m_loc). Relative to α, that is about
1/√(m_loc · α), so 20 pairs beyond the cutoff give an error of about α/4.5.

`fab.Calibrator` warns at `fit` when the budget n gives fewer than 20 such pairs in each
of m neighborhoods, n · α / m < 20, at the highest level it was given, or at 0.95
without levels. For `"quantile"` and `"pvalue"` it counts m = 10ᵖ neighborhoods for p
parameters, so the budget the warning asks for grows tenfold with each parameter and
with each tenfold drop in α:

| Level | 1 parameter | 2 parameters | 3 parameters |
|---|---|---|---|
| 0.90 | 2,000 | 20,000 | 200,000 |
| 0.95 | 4,000 | 40,000 | 400,000 |
| 0.99 | 20,000 | 200,000 | 2,000,000 |

For `"partition"`, m is the number of cells of its tree, and for `"conformal"`, m = 1.
The warning names the budget that would silence it:

```{code-cell} python
import warnings

import numpy as np

import fabulous as fab

model = fab.examples.Heteroscedastic()
statistic = fab.Statistic(model.evaluate)
rng = np.random.default_rng(0)
theta_calibration = model.prior.sample(1_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fab.Calibrator(statistic, levels=0.9).fit(theta_calibration, x_calibration, rng=rng)
print(caught[0].message)
```

The threshold is where the error stops being a small fraction of α, not where validity
begins: a budget above it still leaves an error, and one below it gives sets whose
coverage is further from the level, not sets that are useless.

## Measure what a budget buys

`fab.examples.Heteroscedastic`, a Gaussian whose noise grows with |θ|, gives the exact
law of its statistic, so the coverage of a calibrated set at θ is known with no Monte
Carlo error ({doc}`choose-a-calibrator`). Here the default calibrator is fitted on
budgets from 1,000 to 64,000 pairs at the levels 0.9 and 0.99, and its miscoverage is
computed at 201 values of θ on [−5, 5]. The printed error is the mean distance of the
miscoverage from α, as a fraction of α.

```{code-cell} python
theta_check = np.linspace(-5, 5, 201)[:, None]
law = model.law(theta_check)

warnings.simplefilter("ignore", fab.CalibrationWarning)
for level in [0.9, 0.99]:
    alpha = 1 - level
    for n in [1_000, 4_000, 16_000, 64_000]:
        theta_calibration = model.prior.sample(n, rng=rng)
        x_calibration = model.simulate(theta_calibration, rng=rng)
        calibrator = fab.Calibrator(statistic, levels=level)
        calibrator.fit(theta_calibration, x_calibration, rng=rng)
        miss = law.sf(calibrator.critical_values(theta_check, level))
        print(
            f"level {level}, n = {n:6,}, n·α = {n * alpha:5.0f}: "
            f"mean error {np.abs(miss - alpha).mean() / alpha:.2f} α, "
            f"lowest coverage {1 - miss.max():.3f}"
        )
```

The mean error falls as the budget grows, and slowly at first: it halves only from
16,000 to 64,000 pairs at level 0.9. Relative to α, it follows n · α more than n: level
0.99 at 64,000 pairs errs about as level 0.9 at 4,000, both with n · α of a few hundred,
so a level of 0.99 needs about ten times the pairs of 0.9. On this model the error at
twice the warning's budget is already larger than the α/4.5 of the rule above, so take
the warning's budget as a floor, not a target. The lowest coverage improves more slowly
than the mean. It sits at
isolated values of θ where the default learner's step function jumps, so it reflects
the learner as much as the budget, and a smoother learner can raise it
({doc}`choose-a-calibrator`).

## Spend a small budget well

When simulations are expensive, these choices lower the error at a given budget:

- **Name the levels.** With levels given, `"auto"` picks `"quantile"`, whose local
  error at one level is about half that of `"pvalue"` or less
  ({ref}`the calibration page <calibration-levels>`). Calibrate only the levels you will
  report: the highest sets the budget.
- **Count the parameters the calibration conditions on.** The budget grows tenfold with
  each. A nuisance parameter counts under the default strategy, `nuisance="max"`, which
  calibrates on the parameters of interest and the nuisances together and covers at
  every value of both. `nuisance="average"` calibrates on the parameters of interest
  alone, at the budget of fewer parameters, but covers only on average over the
  nuisances, and can under-cover at a fixed value of them
  ({doc}`../tutorials/on-off`).
- **Cover the region where sets are needed.** The proposal that draws the calibration
  θ need not be the prior; it should put pairs wherever sets will be built, and
  coverage is least reliable where it puts few ({doc}`../concepts/calibration`).
- **Keep the three sets of simulations apart.** Pairs that trained the model must not
  calibrate it: a statistic is smaller on its own training data, so the learned critical
  values come out too small and the sets under-cover, and fabulous cannot detect this.
  Pairs that check the coverage must also be new.

The check costs simulations too. `fab.coverage_exact` with 1,000 simulations at each of
k values of θ spends 1,000 k simulations, and gives each fraction a standard error of
√(0.9 · 0.1 / 1000) ≈ 0.01 at level 0.9; `fab.coverage` estimates the coverage from a
held-out set of pairs instead ({doc}`../concepts/coverage`).
