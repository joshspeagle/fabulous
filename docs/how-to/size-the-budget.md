---
file_format: mystnb
kernelspec:
  name: python3
---

# Size the calibration budget

A high confidence level requires estimating a tail quantile. Before choosing a simulation budget, work out how many calibration pairs will reach that tail near the parameter values you care about. Measure the effect of a larger budget where you can compare coverage with a known reference.

## How many pairs a level needs

The local error depends on how many calibration pairs near θ have a statistic beyond
the critical value, since those pairs place it. With a miscoverage rate α = 1 − level,
a neighborhood of m_loc pairs holds about m_loc · α of them, and the coverage error has
a standard deviation of about √(α(1 − α) / m_loc). Relative to α, that is about
1/√(m_loc · α), so 20 pairs beyond the cutoff give an error of about 0.22 α.

`fab.Calibrator` warns when n · α / m < 20: at `fit`, for the highest level it was
given or for 0.95 without levels, and again for a level asked for later. Here m is the
number of neighborhoods: 10ᵖ for p parameters under `"quantile"`, `"quantile_conformal"`
and `"pvalue"`, the number of cells of the tree under `"partition"`, and 1 under
`"marginal_conformal"`. Under the first three, the budget the warning asks for grows
tenfold with each parameter and with each tenfold drop in α:

| Level | 1 parameter | 2 parameters | 3 parameters |
|---|---|---|---|
| 0.9 | 2,000 | 20,000 | 200,000 |
| 0.95 | 4,000 | 40,000 | 400,000 |
| 0.99 | 20,000 | 200,000 | 2,000,000 |

The warning names the budget that would silence it:

```{code-cell} python
import warnings

import numpy as np

import fabulous as fab

model = fab.examples.Heteroscedastic()
statistic = model.statistic()
rng = np.random.default_rng(0)
theta_calibration = model.prior.sample(1_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fab.Calibrator(statistic, levels=0.9, random_state=rng).fit(theta_calibration, x_calibration)
print(caught[0].message)
```

The threshold does not mark where validity begins: a budget above it still leaves an
error, and a budget below it gives coverage further from the level, not useless sets.

## Measure what a budget buys

On `fab.examples.Heteroscedastic`, whose coverage is known exactly
({doc}`choose-a-calibrator`), the calibrator is fitted on budgets from 1,000 to 64,000
pairs at the levels 0.9 and 0.99, three times each on independent simulations,
and its coverage is computed at 201 values of θ on [−5, 5]. The printed error is the
mean distance of the coverage from the level, as a fraction of α, and the lowest
coverage is that over θ; both are averaged over the three fits.

```{code-cell} python
theta_check = np.linspace(-5, 5, 201)[:, None]
law = model.law(theta_check)

warnings.filterwarnings("ignore", category=fab.CalibrationWarning)
for level in [0.9, 0.99]:
    alpha = 1 - level
    for n in [1_000, 4_000, 16_000, 64_000]:
        errors, lowest = [], []
        for _ in range(3):
            theta_calibration = model.prior.sample(n, rng=rng)
            x_calibration = model.simulate(theta_calibration, rng=rng)
            calibrator = fab.Calibrator(
                statistic,
                levels=level,
                random_state=rng,
            )
            calibrator.fit(theta_calibration, x_calibration)
            coverage = law.cdf(calibrator.critical_values(theta_check, level))
            errors.append(np.abs(coverage - level).mean() / alpha)
            lowest.append(coverage.min())
        print(
            f"level {level}, n = {n:6,}, n·α = {n * alpha:5.0f}: "
            f"mean error {np.mean(errors):.2f} α, lowest coverage {np.mean(lowest):.3f}"
        )
```

The mean error falls by a factor of about 2 with each fourfold budget, the factor that an
error proportional to 1/√n gives, and by more at level 0.99 from 1,000 to 4,000 pairs,
where 1,000 pairs put only one beyond the cutoff in each neighborhood. Relative to α it follows
n · α more than n, but level 0.99 needs more than the tenfold budget that n · α
predicts: at 64,000 pairs it errs about as level 0.9 does at 4,000, sixteen times fewer.
At 4,000 pairs, twice the warning's budget at level 0.9, the mean error is 0.11 α, below
the 0.18 α that the rule's 0.22 α implies: that is a standard deviation, and the mean
distance of a Gaussian error is 0.8 of it; at level 0.99 the warning's budget, 20,000 pairs, falls between 16,000
and 64,000, where the error is 0.19 α to 0.11 α. Take the warning's budget as a floor
that keeps the error near the rule's, not as a target.

The lowest coverage rises with the budget at both levels: the worst θ is still 0.012
below the level at 64,000 pairs for level 0.9, and 0.004 for level 0.99. At level 0.9 it
rises more slowly than the mean error falls, by a factor of 5 from 1,000 to 64,000 pairs
against 8.

## Spend a small budget well

When simulations are expensive, these choices lower the error at a given budget:

- **Name the levels.** With levels given, `"auto"` picks `"quantile"`, which errs about
  as much as `"pvalue"` at a given level with one calibration parameter, less on some
  examples and more on others, and can err {ref}`less with two <two-or-more-parameters>`. It
  covers at the level on average over the proposal
  ({ref}`the calibration page <calibration-levels>`).
  Calibrate only the levels you will report, since the highest sets the budget.
- **Count the parameters the calibration conditions on.** The budget grows tenfold with
  each, nuisances included under the default `nuisance="max"`. `nuisance="average"`
  leaves them out of the count but covers only on average over them
  ({doc}`../concepts/nuisances-power-priors`).
- **Cover the region where sets are needed.** The proposal that draws the calibration
  θ need not be the prior. It should put pairs wherever sets will be built, its edges
  included ({ref}`priors-and-proposals`).

And one that keeps the error from being worse than it looks: do not reuse simulations.
Pairs that trained the model make its critical values too small when they calibrate it,
which no diagnostic detects ({doc}`../concepts/statistics`). Pairs that check the
coverage must also be new; `fab.coverage` warns when the θ it is given were used to
calibrate.

Checking coverage costs simulations too: `fab.coverage_exact` with 1,000 simulations
at each of k values of θ costs 1,000 k, for a standard error of about 0.01 per value at
level 0.9. `fab.coverage` uses a held-out set instead ({doc}`../concepts/coverage`).
