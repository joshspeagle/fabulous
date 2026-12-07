---
file_format: mystnb
kernelspec:
  name: python3
---

# A signal over a known background

A counting experiment observes n events, Poisson with mean θ + b, where θ is the signal
and b = 3 the known background. The confidence belt of the likelihood-ratio statistic
gives, for each n, an upper limit on θ when n is small and a two-sided interval when it
is large. This is the construction of Feldman and Cousins (1998). `fab.examples.Counting`
computes these sets exactly; here a calibrator learns them from 20,000 simulations.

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

warnings.filterwarnings("ignore", category=fab.GridWarning)  # sets that reach θ = 0
model = fab.examples.Counting(signal=1.0, background=3.0, theta_max=15.0)
rng = np.random.default_rng(0)
theta = model.prior.sample(20_000, rng=rng)
x = model.simulate(theta, rng=rng)

statistic = fab.Statistic(model.evaluate, discrete=True)  # the likelihood ratio
calibrator = fab.Calibrator(statistic, levels=0.9).fit(theta, x, rng=rng)

grid = fab.Grid.regular([0, model.theta_max], 1501)
counts = np.arange(11.0)[:, None]
learned = calibrator.confidence_sets(counts, grid, 0.9).intervals()[:, 0, 0]
exact = np.array(
    [[grid.points[m, 0].min(), grid.points[m, 0].max()] for m in model.confidence_sets(counts, grid, 0.9)]
)
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence intervals for the signal θ at each observed count n, with a background of 3, learned from simulations and computed exactly.
  image:
    alt: Pairs of vertical bars over the observed count n from 0 to 10. Each learned bar reaches at least as far as the exact one beside it at both ends. Both start at θ = 0 up to n = 5 and lift off zero from n = 6.
---
fig, ax = plt.subplots()
ax.vlines(counts[:, 0] - 0.12, *learned.T, linewidth=6, color="C0", label="learned")
ax.vlines(counts[:, 0] + 0.12, *exact.T, linewidth=6, color="C1", label="exact")
ax.set(xlabel="observed count n", ylabel="signal θ")
ax.legend(loc="upper left");
```

At every count the learned interval contains the exact one, so the learned sets keep
the coverage of the exact belt at the price of some width. The gap is largest at n = 0,
where the learned upper limit is 1.9 against the exact 0.95. Both constructions switch
from an upper limit to a two-sided interval at n = 6.
