---
myst:
  html_meta:
    description: Confidence sets for the strength of a gamma-ray source over an unknown background, for a range of counts in the source region.
file_format: mystnb
kernelspec:
  name: python3
---

# A gamma-ray source over an unknown background

A gamma-ray telescope counts events in a region around a candidate source and in a
control region that sees only the background, whose scale is an unknown nuisance. The
[on-off tutorial](../tutorials/on-off.md) builds the sets of this model,
`fab.examples.OnOff`, with the profile likelihood ratio and a calibrator that covers at
every background scale in the model's range; this page sweeps the count in the source
region.

```{code-cell} python
import warnings

import matplotlib.pyplot as plt
import numpy as np

import fabulous as fab

warnings.filterwarnings("ignore", message=".*touch the grid's boundary")  # sets cut at θ = 5
model = fab.examples.OnOff()
rng = np.random.default_rng(0)
parameters_calibration = model.prior.sample(20_000, rng=rng)  # columns θ and ν
x_calibration = model.simulate(parameters_calibration, rng=rng)  # columns N_on and N_off

profile = model.statistic()  # the profile likelihood ratio, discrete
calibrator = fab.Calibrator(
    profile,
    levels=0.9,
    nuisance="max",
    nuisance_grid=fab.Grid.regular(model.nuisance_range, 9),
    random_state=rng,
)
calibrator.fit(parameters_calibration, x_calibration, theta_dim=1)

grid = fab.Grid.regular([0, model.theta_max], 501, support=[0, np.inf])  # θ ≥ 0
n_on = np.arange(60.0, 151.0, 10.0)
observed = np.column_stack([n_on, np.full_like(n_on, 70.0)])  # N_off = 70 throughout
intervals = calibrator.confidence_sets(grid, observed, 0.9).intervals()[:, 0, 0]
```

```{code-cell} python
:tags: [remove-cell]
plt.rcParams.update(fab.plot.style("light"))
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence intervals for the source strength θ as the count in the source region grows, with 70 counts in the control region.
  image:
    alt: Vertical bars over the source-region count from 60 to 150. For the smallest counts the bars start at θ = 0, an upper limit; for larger counts they lift off zero and rise with the count, and for the largest counts their tops stop at θ = 5, the end of the grid.
---
fig, ax = plt.subplots()
ax.vlines(n_on, *intervals.T, linewidth=6)
ax.set(xlabel="count in the source region, N_on", ylabel="source strength θ");
```

```{code-cell} python
:tags: [remove-cell]
assert intervals[0, 0] == 0 and intervals[-1, 0] > 0 and intervals[-1, 1] == 5
```

As on the [particle-physics page](particle-physics.md), the intervals are upper limits
for small counts and two-sided for large ones. For the largest counts the upper end is
the end of the grid at 5, where the prior and so the calibration stop, so those sets
are truncated.
