---
file_format: mystnb
kernelspec:
  name: python3
---

# A two-mode posterior from a normalizing flow

This tutorial trains a neural posterior with `sbi`, calibrates it into confidence sets,
and checks their coverage. The posterior has two modes, so a confidence set can be two
separate intervals. The page needs the `torch` and `sbi` extras:
`pip install "fabulous[torch,sbi]"`.

The simulator observes θ or −θ with equal probability, plus Gaussian noise of unit
variance, with θ uniform on [−5, 5]. An observation x says how large |θ| is but not its
sign, so the posterior has a mode near x and another near −x.

```{code-cell} python
:tags: [remove-stderr]
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

import fabulous as fab


def simulate(theta, rng):
    sign = rng.choice([-1.0, 1.0], size=theta.shape)
    return sign * theta + rng.normal(0, 1, size=theta.shape)


def proposal(n, rng):
    return rng.uniform(-5, 5, size=(n, 1))


rng = np.random.default_rng(0)
torch.manual_seed(0);
```

```{code-cell} python
:tags: [remove-cell]
plt.rcParams.update(fab.plot.style("light"))
```

## Train the posterior

Neural posterior estimation fits a conditional density π̂(θ ∣ x) to simulated pairs.
In one dimension, `sbi`'s default flow can represent only a Gaussian, so this one is a
neural spline flow, small enough to train in seconds on 5,000 pairs.

```{code-cell} python
:tags: [remove-stdout]
theta_train = proposal(5_000, rng)
x_train = simulate(theta_train, rng)

prior = BoxUniform(torch.tensor([-5.0]), torch.tensor([5.0]))
density = posterior_nn("nsf", hidden_features=32, num_transforms=2)
inference = NPE(prior, density_estimator=density, show_progress_bars=False)
inference.append_simulations(
    torch.tensor(theta_train, dtype=torch.float32), torch.tensor(x_train, dtype=torch.float32)
)
posterior = inference.build_posterior(inference.train(show_train_summary=False))
```

## Calibrate it

`fab.Calibrator` takes the `sbi` posterior as it is, with its negative log-density as
the statistic, and learns the 90% critical value at each θ from new simulations:

```{code-cell} python
theta_calibration = proposal(20_000, rng)
x_calibration = simulate(theta_calibration, rng)
calibrator = fab.Calibrator(posterior, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng);
```

## Build confidence sets

The grid spans the prior's support, [−5, 5]. A set that reaches an end of the grid is
not truncated, since no value of θ lies beyond, so the grid's warning about that case is
silenced.

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence sets for θ from the calibrated flow posterior, for x = 0.3 and x = 2.
  image:
    alt: Two rows of bars over θ from −5 to 5. For x = 0.3, one bar spans about −2 to 2; for x = 2, two bars span about −3.5 to −0.8 and 0.6 to 3.3.
---
grid = fab.Grid.regular([-5, 5], 501)
warnings.filterwarnings(
    "ignore", message=".*touch the grid's boundary", category=fab.GridWarning
)
x_obs = np.array([[0.3], [2.0]])
sets = calibrator.confidence_sets(x_obs, grid, 0.9)

fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
for i, ax in enumerate(axes):
    fab.plot.sets(sets, i, ax=ax)
    ax.set_title(f"x = {x_obs[i, 0]}")
axes[-1].set_xlim(-5, 5);
```

Near x = 0 the two modes merge, and the set is one interval around zero. At x = 2 the
set is two intervals, one around each mode, and leaves out the values of θ near zero,
which rarely give an observation that far from zero.


## Diagnose coverage

The simulator can be run at any θ, so the coverage can be counted directly, with 1,000
simulations at each of ten values:

```{code-cell} python
theta_check = np.linspace(-4.5, 4.5, 10)[:, None]
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(x, grid, 0.9),
    simulate,
    theta_check,
    n_rep=1_000,
    rng=rng,
)
print(check.summary())
check.estimate.round(3)
```

Each count has a Monte Carlo standard error of √(0.9 · 0.1 / 1000) ≈ 0.01, and the
counts lie close to 90%, within a few standard errors, although the posterior was trained
on only 5,000 simulations. The calibration does not need the posterior to be accurate:
an inaccurate one gives valid sets that are larger on average
({doc}`../concepts/statistics`).
