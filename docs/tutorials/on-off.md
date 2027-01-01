---
myst:
  html_meta:
    description: Build confidence sets for a signal over an unknown background in a counting experiment, and check their coverage at fixed background rates.
file_format: mystnb
kernelspec:
  name: python3
---

# A signal over an unknown background

A detector counts events in a source region and a separate control region. Use the control count to constrain the unknown background while reporting a confidence set for the signal strength. Compare statistics and nuisance treatments by checking coverage at fixed background rates.

The model is an on-off counting experiment, `fab.examples.OnOff`. A count in a signal
region has mean νb + θs, and a count in a control region has mean νb, with signal scale
s = 15 and nominal background b = 70. The parameter of interest is the signal strength
θ ∈ [0, 5], and the nuisance is the background scale ν ∈ [0.6, 1.4].

```{code-cell} python
import numpy as np

import fabulous as fab

model = fab.examples.OnOff()
rng = np.random.default_rng(0)

# no training pairs: the likelihood is known
parameters_calibration = model.prior.sample(20_000, rng=rng)  # columns θ and ν
x_calibration = model.simulate(parameters_calibration, rng=rng)  # columns N_on and N_off
# no test pairs: the coverage is counted in new simulations at chosen (θ, ν)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
```

## Simulate over both parameters

The calibration pairs above draw (θ, ν) together, uniformly over their ranges, and
a calibrator learns that only the first column is of interest from its one-dimensional
`nuisance_grid`, or, without one, from `theta_dim=1` at `fit`.

## A statistic that ignores the nuisance

The first statistic is the likelihood ratio of the signal count alone with ν fixed at 1.
Its distribution depends strongly on ν: a larger background raises the signal count, and
the statistic reads that as signal. The example gives it as a `fab.Statistic`, marked
`discrete` since the counts are integers.

```{code-cell} python
fixed = model.statistic("fixed_background")
```

One calibrator averages the statistic's law over the proposal's ν. The other takes, at
each θ, the largest critical value over a grid of ν, whose ends are the ends of ν's
range, where this statistic's largest critical values lie.

```{code-cell} python
nuisance_grid = fab.Grid.regular(model.nuisance_range, 9)
average = fab.Calibrator(fixed, levels=0.9, nuisance="average", random_state=rng)
average.fit(parameters_calibration, x_calibration, theta_dim=1)
maximum = fab.Calibrator(
    fixed, levels=0.9, nuisance="max", nuisance_grid=nuisance_grid, random_state=rng
)
maximum.fit(parameters_calibration, x_calibration);
```

## Check coverage at each background

A confidence set for θ must cover θ whatever ν is. The check below takes ν at the ends
and the middle of its range and ten values of θ at each. `fab.coverage_exact` simulates 500
observations at each of these 30 points (θ, ν) and counts how often the set contains θ. The
calibrator was fitted on both columns, so it knows that only the first is of interest; for
another method, `theta_dim=1` says so. The table has one row for each ν and one column for
each θ. The sets cover a θ at 90% whatever these three backgrounds are when every number in
its column is at least 0.9, up to a Monte Carlo error of about 0.013. The summary counts the
points whose whole Clopper–Pearson interval lies below 90%.

```{code-cell} python
nu_check, theta_check = [0.6, 1.0, 1.4], np.linspace(0.25, 4.75, 10)
points = np.array([(theta, nu) for nu in nu_check for theta in theta_check])


def check(calibrator):
    report = fab.coverage_exact(calibrator, model.simulate, points, n_rep=500, rng=rng)
    print(report.summary())
    print(report.estimate.reshape(3, 10).round(2))  # rows: ν; columns: θ
    return report


average_check = check(average)
```

Averaging over ν gives sets that over-cover at the nominal background, and under-cover at
{glue:text}`average_under:d` of the 20 points where the background is lower or higher than
nominal. Taking the maximum over the nuisance grid leaves {glue:text}`maximum_under:d` of the
30 points under-covering:

```{code-cell} python
maximum_check = check(maximum)
```

```{code-cell} python
:tags: [remove-cell]
off_nominal = average_check.undercovered()[:, 1] != 1
glue("average_under", int(off_nominal.sum()))
glue("maximum_under", len(maximum_check.undercovered()))
assert average_check.estimate[10:20].min() > 0.9 and off_nominal.sum() >= 15
assert len(maximum_check.undercovered()) < 10 and maximum_check.estimate[10:20].min() > 0.95
```

What remains below 90% is the Monte Carlo error of the counts and the calibration's error. The
model gives the exact critical value of the maximum over the same grid of ν, which shows the
second. The maximum lies at ν = 1.4 for θ = 0.25 and at ν = 0.6 for θ = 2.25, the two ends of
the proposal:

```{code-cell} python
theta_ends = np.array([[0.25], [2.25]])
exact = model.critical_value(
    theta_ends, 0.9, nuisance_grid=nuisance_grid, statistic="fixed_background"
)
print("learned:", maximum.critical_values(theta_ends, 0.9))
print("exact:  ", exact)
```

```{code-cell} python
:tags: [remove-cell]
at_nu = [
    model.critical_value(theta_ends, 0.9, nuisance_grid=[[nu]], statistic="fixed_background")
    for nu in nuisance_grid.points[:, 0]
]
assert np.argmax(at_nu, axis=0).ravel().tolist() == [8, 0]
```

A learned critical value is least accurate at the edges of the proposal
({doc}`../concepts/calibration`), and the maximum over ν picks exactly those values. The
price of the maximum is also visible: at the nominal background its sets over-cover,
because they also accept every θ that some other background would explain.

One remedy for the error at the edges is to draw the calibration ν from a wider range than the
nuisance grid, here [0.52, 1.48] in place of [0.6, 1.4]. It repairs a part of the undercoverage,
a small one with `"quantile"`, the method above. The [guide on nuisances](#nuisance-wider-range)
shows the code and measures the gain.

## A statistic that profiles the nuisance out

The profile likelihood ratio maximizes the likelihood over ν at each θ, using the
control count to estimate the background. Its distribution depends on ν only weakly, so
the maximum over ν changes its critical value little, and its sets cover from
{glue:text}`profiled_low:.2f` to {glue:text}`profiled_high:.2f` at the points checked:

```{code-cell} python
profile = model.statistic()  # the profile likelihood ratio, the default
profiled = fab.Calibrator(
    profile, levels=0.9, nuisance="max", nuisance_grid=nuisance_grid, random_state=rng
)
profiled.fit(parameters_calibration, x_calibration)
profiled_check = check(profiled)
```

```{code-cell} python
:tags: [remove-cell]
glue("profiled_low", float(profiled_check.estimate.min()))
glue("profiled_high", float(profiled_check.estimate.max()))
assert np.abs(profiled_check.estimate - 0.9).max() < 0.08
```

The sets of the two statistics for one observation, 100 counts in the signal region and
70 in the control region, show the difference in size. Their grid has a `support` that
starts at 0, since θ ≥ 0, and stops at θ = 5, where the prior and so the calibration pairs
stop:

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence sets for θ from (N_on, N_off) = (100, 70), both with the maximum over ν, from the fixed-background likelihood ratio and from the profile likelihood ratio.
  image:
    alt: Two horizontal bars over θ from 0 to 5. The bar of the fixed-background set is the longer one.
---
grid = fab.Grid.regular([0, model.theta_max], 201, support=[0, np.inf])
x_obs = np.array([[100.0, 70.0]])
sets = {
    "fixed background": maximum.confidence_sets(grid, x_obs, 0.9),
    "profile likelihood": profiled.confidence_sets(grid, x_obs, 0.9),
}
fab.plot.compare(sets, 0);
```

```{code-cell} python
:tags: [remove-cell]
fixed_length, profiled_length = (each.volume[0, 0] for each in sets.values())
glue("fixed_length", float(fixed_length))
glue("profiled_length", float(profiled_length))
assert profiled_length < 0.8 * fixed_length
```

With the maximum over ν, both statistics give sets that cover at each background up to
the calibration's error. The profile likelihood ratio, which estimates the background
from the control count, gives the smaller set: its length is
{glue:text}`profiled_length:.1f`, against {glue:text}`fixed_length:.1f`.
