---
file_format: mystnb
kernelspec:
  name: python3
---

# A gamma-ray source over an unknown background

A gamma-ray telescope counts N_on events in a region around a candidate source and
N_off in a control region that sees only background, whose scale ν is an unknown
nuisance; the [on-off tutorial](../tutorials/on-off.md) describes the model,
`fab.examples.OnOff`. The profile likelihood ratio estimates ν from N_off, and the
calibrator takes the largest critical value over a grid of ν in the model's nuisance
range, so the sets cover at every background scale in that range, up to the resolution
of the grid.

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

import fabulous as fab

plt.rcParams.update(fab.plot.style("light"))
```

```{code-cell} python
import warnings

import numpy as np

import fabulous as fab

warnings.filterwarnings("ignore", category=fab.GridWarning)  # sets that reach θ = 0 or 5
model = fab.examples.OnOff()
rng = np.random.default_rng(0)
parameters = model.prior.sample(20_000, rng=rng)  # columns θ and ν
x = model.simulate(parameters, rng=rng)  # columns N_on and N_off

profile = fab.Statistic(model.evaluate, discrete=True)  # the profile likelihood ratio
calibrator = fab.Calibrator(
    profile, levels=0.9, nuisance="max", nuisance_grid=fab.Grid.regular(model.nuisance_range, 9)
)
calibrator.fit(parameters, x, theta_dim=1, rng=rng)

grid = fab.Grid.regular([0, model.theta_max], 501)
n_on = np.arange(60.0, 151.0, 10.0)
observed = np.column_stack([n_on, np.full_like(n_on, 70.0)])  # N_off = 70 throughout
intervals = calibrator.confidence_sets(observed, grid, 0.9).intervals()[:, 0, 0]
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence intervals for the source strength θ as the count in the source region grows, with 70 counts in the control region.
  image:
    alt: Vertical bars over the source-region count from 60 to 150. For the smallest counts the bars start at θ = 0, an upper limit; for larger counts they lift off zero and rise with the count, and for the largest counts their tops stop at θ = 5, the edge of the parameter range.
---
fig, ax = plt.subplots()
ax.vlines(n_on, *intervals.T, linewidth=6)
ax.set(xlabel="count in the source region, N_on", ylabel="source strength θ");
```

The same construction gives an upper limit when the source region holds few counts more
than the control region, and a two-sided interval when it holds many: the choice between
the two follows from the data, not from the analyst. For the largest counts the upper end
of the interval is the edge of θ's range at 5, where the grid stops, and the set there is
truncated; a wider range would extend it.
