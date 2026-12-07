---
file_format: mystnb
kernelspec:
  name: python3
---

# A signal over an unknown background

This tutorial builds confidence sets for a parameter when the simulator has another
parameter that matters to the data but not to the question: a nuisance. It compares the
two nuisance strategies of `fab.Calibrator`, explained in
{doc}`../concepts/nuisances-power-priors`, and two statistics, and checks each
combination's coverage at several values of the nuisance.

The model is an on-off counting experiment, `fab.examples.OnOff`. A count in a signal
region has mean νb + θs, and a count in a control region has mean νb, with signal scale
s = 15 and nominal background b = 70. The parameter of interest is the signal strength
θ ∈ [0, 5], and the nuisance is the background scale ν ∈ [0.6, 1.4].

```{code-cell} python
import functools
import warnings

import numpy as np

import fabulous as fab

model = fab.examples.OnOff()
rng = np.random.default_rng(0)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

## Simulate over both parameters

The calibration pairs draw (θ, ν) together, here uniformly over their ranges, and
a calibrator learns that only the first column is of interest from its one-dimensional
`nuisance_grid`, or, without one, from `theta_dim=1` at `fit`.

```{code-cell} python
parameters = model.prior.sample(20_000, rng=rng)  # columns θ and ν
x = model.simulate(parameters, rng=rng)  # columns N_on and N_off
```

The grid spans θ's whole range, [0, 5], which is therefore its `support`: a set that
reaches either end of the grid, or fills it, is not truncated, since no value of θ lies
beyond, and the grid does not warn about it. The coverage checks below decide whether a
set contains θ at θ itself, not on the grid, so a set narrower than a few grid spacings
does not affect them either, and the grid's warning about that case is silenced:

```{code-cell} python
grid = fab.Grid.regular([0, model.theta_max], 201, support=[0, model.theta_max])
warnings.filterwarnings("ignore", message=".*grid spacings", category=fab.GridWarning)
```

## A statistic that ignores the nuisance

The first statistic is the likelihood ratio of the signal count alone with ν fixed at 1.
Its distribution depends strongly on ν: a larger background raises the signal count, and
the statistic reads that as signal. The counts are integers, so the statistic is marked
`discrete`.

```{code-cell} python
fixed = fab.Statistic(
    functools.partial(model.evaluate, statistic="fixed_background"), discrete=True
)
```

One calibrator averages the statistic's law over the proposal's ν. The other takes, at
each θ, the largest critical value over a grid of ν, whose ends are the ends of ν's
range, where this statistic's largest critical values lie.

```{code-cell} python
nuisance_grid = fab.Grid.regular(model.nuisance_range, 9)
average = fab.Calibrator(fixed, levels=0.9, nuisance="average", random_state=rng)
average.fit(parameters, x, theta_dim=1)
maximum = fab.Calibrator(
    fixed, levels=0.9, nuisance="max", nuisance_grid=nuisance_grid, random_state=rng
)
maximum.fit(parameters, x);
```

## Check coverage at each background

A confidence set for θ must cover θ whatever ν is. The check below fixes ν at the ends
and the middle of its range, simulates 500 observations at each of ten values of θ, and
counts how often the set contains θ, with `fab.coverage_exact`. In each line, the count
of under-covering θ is of those whose whole Clopper–Pearson interval lies below 90%; a
single estimate a point or two below 90% is within the Monte Carlo error of 500
replicates, about 0.013.

```{code-cell} python
theta_check = np.linspace(0.25, 4.75, 10)[:, None]


def check(calibrator):
    for nu in (0.6, 1.0, 1.4):

        def simulate(theta, rng, nu=nu):  # data at θ, with the background scale ν
            return model.simulate(np.hstack([theta, np.full_like(theta, nu)]), rng=rng)

        report = fab.coverage_exact(
            lambda x: calibrator.confidence_sets(grid, x, 0.9),
            simulate,
            theta_check,
            n_rep=500,
            rng=rng,
        )
        print(f"ν = {nu}:", report.summary())


check(average)
```

Averaging over ν gives sets that over-cover at the nominal background and under-cover at
nearly every θ when the background is lower or higher than nominal. Taking the maximum
over the nuisance grid leaves far fewer under-covering θ:

```{code-cell} python
check(maximum)
```

What remains is the calibration's error, not the strategy's. At small θ the largest
critical value over ν lies at ν = 1.4, the upper end of the proposal, and there the
learned critical value falls below the exact one:

```{code-cell} python
theta_small = np.array([[0.25], [1.25]])
at_edge = np.hstack([theta_small, np.full_like(theta_small, 1.4)])
print("learned:", maximum.critical_values(theta_small, 0.9))
print("exact:  ", model.law(at_edge, statistic="fixed_background").ppf(0.9))
```

A learned critical value is least accurate at the edges of the proposal
({doc}`../concepts/calibration`), and the maximum over ν picks exactly those values. The
price of the maximum is also visible: at the nominal background its sets over-cover,
because they also accept every θ that some other background would explain.

## A statistic that profiles the nuisance out

The profile likelihood ratio maximizes the likelihood over ν at each θ, using the
control count to estimate the background. Its distribution depends on ν only weakly, so
the maximum over ν changes its critical value little, and its sets cover near 90% at
every ν checked:

```{code-cell} python
profile = fab.Statistic(model.evaluate, discrete=True)  # the profile likelihood ratio
profiled = fab.Calibrator(
    profile, levels=0.9, nuisance="max", nuisance_grid=nuisance_grid, random_state=rng
)
profiled.fit(parameters, x)
check(profiled)
```

The sets of the two statistics for one observation, 100 counts in the signal region and
70 in the control region, show the difference in size:

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence sets for θ from (N_on, N_off) = (100, 70), both with the maximum over ν, from the fixed-background likelihood ratio and from the profile likelihood ratio.
  image:
    alt: Two horizontal bars over θ from 0 to 5. The fixed-background set spans θ from 0 to about 4.9; the profile likelihood set spans about 0.65 to 3.5.
---
x_obs = np.array([[100.0, 70.0]])
fab.plot.compare(
    {
        "fixed background": maximum.confidence_sets(grid, x_obs, 0.9),
        "profile likelihood": profiled.confidence_sets(grid, x_obs, 0.9),
    },
    0,
);
```

With the maximum over ν, both statistics give sets that cover at each background up to
the calibration's error. The profile likelihood ratio, which estimates the background
from the control count, gives much smaller sets.
