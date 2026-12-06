---
file_format: mystnb
kernelspec:
  name: python3
---

# A signal over an unknown background

This tutorial builds confidence sets for a parameter when the simulator has another
parameter that matters to the data but not to the question: a nuisance. It compares the
two nuisance strategies of `fab.Calibrator` and two statistics, and checks each
combination's coverage at several values of the nuisance
({doc}`../concepts/nuisances-power-priors` explains the strategies).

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
`theta_dim=1` at `fit` tells the calibrator that only the first column is of interest.

```{code-cell} python
parameters = model.prior.sample(20_000, rng=rng)  # columns θ and ν
x = model.simulate(parameters, rng=rng)  # columns N_on and N_off
```

The grid covers θ's whole range. Many sets reach θ = 0, the lower end of the range, so
the grid's warning that sets touch its boundary does not apply here and is silenced:

```{code-cell} python
grid = fab.Grid.regular([0, model.theta_max], 201)
warnings.filterwarnings("ignore", category=fab.GridWarning)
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

With `nuisance="average"`, the calibrator learns the critical value at each θ averaged
over the proposal's ν. With `nuisance="max"`, it learns the critical value at each
(θ, ν) and takes the largest over a grid of ν, so the test accepts θ if some ν makes the
data plausible.

```{code-cell} python
nuisance_grid = fab.Grid.regular(model.nuisance_range, 9)
average = fab.Calibrator(fixed, levels=0.9, nuisance="average")
average.fit(parameters, x, theta_dim=1, rng=rng)
maximum = fab.Calibrator(fixed, levels=0.9, nuisance_grid=nuisance_grid)
maximum.fit(parameters, x, theta_dim=1, rng=rng);
```

## Check coverage at each background

A confidence set for θ must cover θ whatever ν is. The check below fixes ν at the ends
and the middle of its range, simulates 500 observations at each of ten values of θ, and
counts how often the set contains θ, with `fab.coverage_exact`:

```{code-cell} python
theta_check = np.linspace(0.25, 4.75, 10)[:, None]


def check(calibrator):
    lines = []
    for nu in (0.6, 1.0, 1.4):

        def simulate(theta, rng, nu=nu):  # data at θ, with the background scale ν
            return model.simulate(np.column_stack([theta, np.full(len(theta), nu)]), rng=rng)

        report = fab.coverage_exact(
            lambda x: calibrator.confidence_sets(x, grid, 0.9),
            simulate,
            theta_check,
            n_rep=500,
            rng=rng,
        )
        below = len(report.undercovered())  # θ whose whole interval lies below 90%
        lines.append(
            f"ν = {nu}: mean {report.estimate.mean():.3f}, "
            f"lowest {report.estimate.min():.3f}, below 90% at {below} of 10 θ"
        )
    print("\n".join(lines))


check(average)
```

Averaging over ν gives sets that over-cover at the nominal background and under-cover
badly when the background is lower or higher than nominal. The average over ν hides
both. Taking the maximum over the nuisance grid raises coverage to the nominal level or
above at each ν checked, except at a few θ at ν = 1.4:

```{code-cell} python
check(maximum)
```

The deficit left at ν = 1.4 is the calibration's error. The largest critical value over
ν lies at the upper end of ν's range, where the calibration pools the fewest pairs, and
there the learned critical value falls below the exact one at small θ; it shrinks as the
number of calibration pairs grows. The price of the maximum is size: at the nominal
background its sets over-cover, because they also accept every θ that some other
background would explain.

## A statistic that profiles the nuisance out

The profile likelihood ratio maximizes the likelihood over ν at each θ, using the
control count to estimate the background. Its distribution depends on ν only weakly, so
the maximum over ν costs little, and its sets cover near 90% at every ν checked:

```{code-cell} python
profile = fab.Statistic(model.evaluate, discrete=True)  # the profile likelihood ratio
profiled = fab.Calibrator(profile, levels=0.9, nuisance_grid=nuisance_grid)
profiled.fit(parameters, x, theta_dim=1, rng=rng)
check(profiled)
```

The sets of the two statistics for one observation, 100 counts in the signal region and
70 in the control region, show the difference in size:

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence sets for θ from (N_on, N_off) = (100, 70), with the fixed-background statistic and the maximum over ν, and with the profile likelihood ratio.
  image:
    alt: Two horizontal bars over θ from 0 to 5. The fixed-background set is much longer than the profile likelihood set, which spans a narrower interval of θ.
---
x_obs = np.array([[100.0, 70.0]])
fab.plot.compare(
    {
        "fixed background, max": maximum.confidence_sets(x_obs, grid, 0.9),
        "profile likelihood": profiled.confidence_sets(x_obs, grid, 0.9),
    },
    0,
);
```

The nuisance strategy decides whether the sets cover at every ν, and the statistic
decides how small they are. A statistic that uses the data to estimate the nuisance, as
the profile likelihood ratio does, gives small sets, and the maximum over ν, which keeps
them valid, then costs little.
