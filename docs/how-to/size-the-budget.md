---
myst:
  html_meta:
    description: Estimate how many calibration simulations a confidence level needs, and measure what a larger budget changes in the coverage.
file_format: mystnb
kernelspec:
  name: python3
---

# Size the calibration budget

A high confidence level requires estimating a tail quantile. Before choosing a simulation budget, work out how many calibration pairs will reach that tail near the parameter values you care about. Measure the effect of a larger budget where you can compare coverage with a known reference.

## How many pairs a level needs

The local error depends on how many calibration pairs near θ have a statistic beyond
the critical value, since those pairs place it. With a miscoverage rate α = 1 − level,
a neighborhood of $k$ pairs holds about $k\alpha$ of them, and the coverage error has a
standard deviation of about $\sqrt{\alpha(1 - \alpha)/k}$. Relative to $\alpha$, that is about
$1/\sqrt{k\alpha}$, so 20 pairs beyond the cutoff give an error of about 0.22 α.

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
error, worst = {}, {}  # each keyed by the level and n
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
        error[level, n], worst[level, n] = np.mean(errors), np.mean(lowest)
        print(
            f"level {level}, n = {n:6,}, n·α = {n * alpha:5.0f}: "
            f"mean error {error[level, n]:.3f} α, lowest coverage {worst[level, n]:.3f}"
        )
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

for level, n in [(0.9, 4_000), (0.9, 16_000), (0.99, 16_000), (0.99, 64_000)]:
    glue(f"error_{level}_{n}", float(error[level, n]))
for level in [0.9, 0.99]:
    glue(f"fall_{level}", float(error[level, 1_000] / error[level, 64_000]))
    glue(f"deficit_{level}", float(level - worst[level, 64_000]))
    assert error[level, 64_000] < error[level, 1_000]
    assert worst[level, 1_000] < worst[level, 64_000] < level
glue("deficit_fall", float((0.9 - worst[0.9, 1_000]) / (0.9 - worst[0.9, 64_000])))
# a mean over three fits scatters by up to about 30% between seeds
assert error[0.9, 16_000] / 1.5 < error[0.99, 64_000] < 1.5 * error[0.9, 4_000]
```

From 1,000 to 64,000 pairs the mean error falls by a factor of {glue:text}`fall_0.9:.0f` at
level 0.9 and {glue:text}`fall_0.99:.0f` at level 0.99, where an error proportional to 1/√n
would fall by a factor of 8. At level 0.99, 1,000 pairs put one beyond the cutoff in each
neighborhood. If the error relative to α depended on n · α alone, the one at level 0.99 with
64,000 pairs, where n · α is 640, would lie between those at level 0.9 with 4,000 and 16,000
pairs, {glue:text}`error_0.9_4000:.3f` α and {glue:text}`error_0.9_16000:.3f` α. It is
{glue:text}`error_0.99_64000:.3f` α, which agrees with this prediction within the scatter of three
fits.

The rule's 0.22 α is a standard deviation, and the mean distance of a Gaussian error is 0.8
of it, which gives 0.18 α at the warning's budget and 0.13 α at twice that budget. At level
0.9, 4,000 pairs are twice the warning's budget, and the mean error is
{glue:text}`error_0.9_4000:.3f` α. At level 0.99 the warning's budget, 20,000 pairs, falls
between 16,000 and 64,000, where the error is {glue:text}`error_0.99_16000:.3f` α and
{glue:text}`error_0.99_64000:.3f` α. Take the warning's budget as a floor.

The worst θ improves with the budget too. At 64,000 pairs the lowest coverage is still
{glue:text}`deficit_0.9:.3f` below the level for level 0.9, and {glue:text}`deficit_0.99:.3f`
for level 0.99. At level 0.9 this distance falls by a factor of
{glue:text}`deficit_fall:.0f` from 1,000 to 64,000 pairs, and the mean error by a factor of
{glue:text}`fall_0.9:.0f`.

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
The pairs that calibrate must be separate from those that trained the model, and the pairs
that check the coverage from both ({doc}`../concepts/data-split`).

Checking coverage costs simulations too: `fab.coverage_exact` with 1,000 simulations
at each of k values of θ costs 1,000 k, for a standard error of about 0.01 per value at
level 0.9. `fab.coverage` uses a set of test pairs instead ({doc}`../concepts/coverage`).
