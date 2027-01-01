---
myst:
  html_meta:
    description: The confidence belt for a Poisson signal over a known background, learned from simulations with the ordering of Feldman and Cousins.
file_format: mystnb
kernelspec:
  name: python3
---

# A signal over a known background

A counting experiment observes n events, Poisson with mean θ + b, where θ is the signal
and b = 3 the known background. The confidence belt of the likelihood-ratio statistic
gives, for each n, an upper limit on θ when n is small and a two-sided interval when it
is large; ordering the outcomes by this ratio is the construction of Feldman and Cousins
(1998). `fab.examples.Counting` computes these sets exactly; here a calibrator learns them from 20,000 simulations.

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

import fabulous as fab

model = fab.examples.Counting(signal=1.0, background=3.0, theta_max=15.0)
rng = np.random.default_rng(0)
theta_calibration = model.prior.sample(20_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)

statistic = model.statistic()  # the likelihood ratio, discrete
calibrator = fab.Calibrator(statistic, levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration)

grid = fab.Grid.regular([0, model.theta_max], 1501, support=[0, np.inf])  # θ ≥ 0
counts = np.arange(11.0)[:, None]
learned = calibrator.confidence_sets(grid, counts, 0.9).intervals()[:, 0, 0]
exact = model.confidence_sets(grid, counts, 0.9).intervals()[:, 0, 0]
np.column_stack([counts[:, 0], learned, exact]).round(2)  # n, learned, exact
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence intervals for the signal θ at each observed count n, with a background of 3, learned from simulations and computed exactly.
  image:
    alt: Pairs of vertical bars over the observed count n from 0 to 10, learned and exact, which start and end at similar values of θ. For the smallest counts both bars start at θ = 0; as n grows they lift off zero and rise.
---
fig, ax = plt.subplots()
ax.vlines(counts[:, 0] - 0.12, *learned.T, linewidth=6, color="C0", label="learned")
ax.vlines(counts[:, 0] + 0.12, *exact.T, linewidth=6, color="C1", label="exact")
ax.set(xlabel="observed count n", ylabel="signal θ")
ax.legend(loc="upper left");
```

```{code-cell} python
:tags: [remove-cell]
contained = (learned[:, 0] <= exact[:, 0]) & (learned[:, 1] >= exact[:, 1])
glue("contained", int(contained.sum()))
glue("gap", float(np.abs(learned - exact).max()))
```

The table above lists both intervals. The learned interval contains the exact one at
{glue:text}`contained:d` of the 11 counts, and their endpoints differ by at most
{glue:text}`gap:.2f`. Where it contains the exact one, a learned interval gives up some width
but none of the exact belt's coverage.
At n = 0 the exact upper limit is below the 1.08 of Feldman and Cousins' Table IV, which
lengthens some intervals, as `fab.examples.Counting` explains.
