---
myst:
  html_meta:
    description: Train a normalizing flow with sbi on a problem with two modes and calibrate it into confidence sets that can have two separate parts.
file_format: mystnb
kernelspec:
  name: python3
---

# A two-mode posterior from a normalizing flow

Train an `sbi` posterior and calibrate it to form confidence sets. In this example, a single observation can support either sign of the parameter, so a set can have two separate components.

Install the optional dependency with `python -m pip install "fabulous-sbi[sbi]"`.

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

low, high = -5.0, 5.0  # the prior's support


def simulate(theta, rng):
    sign = rng.choice([-1.0, 1.0], size=theta.shape)
    return sign * theta + rng.normal(0, 1, size=theta.shape)


def proposal(n, rng):
    return rng.uniform(low, high, size=(n, 1))


rng = np.random.default_rng(0)
theta_train = proposal(5_000, rng)
x_train = simulate(theta_train, rng)
theta_calibration = proposal(20_000, rng)
x_calibration = simulate(theta_calibration, rng)
# no test pairs: the coverage is counted in new simulations at chosen θ
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
```

## Train the posterior

Neural posterior estimation fits a conditional density π̂(θ ∣ x) to simulated pairs.
In one dimension, `sbi`'s default flow can represent only a Gaussian, so this one is a
neural spline flow, with two transforms of 32 hidden units: small enough to train in
seconds on 5,000 pairs. `sbi` draws its randomness from PyTorch's generator, seeded here
from `rng`.

```{code-cell} python
:tags: [remove-stdout]
torch.manual_seed(int(rng.integers(2**31)))

prior = BoxUniform(torch.tensor([low]), torch.tensor([high]))
density = posterior_nn("nsf", hidden_features=32, num_transforms=2)
inference = NPE(prior, density_estimator=density, show_progress_bars=False)
theta_t, x_t = (torch.tensor(a, dtype=torch.float32) for a in (theta_train, x_train))
posterior = inference.build_posterior(inference.append_simulations(theta_t, x_t).train())
```

## Calibrate it

`fab.Calibrator` takes the `sbi` posterior as it is, with its negative log-posterior,
λ(x; θ) = −log π̂(θ ∣ x), as the statistic, and learns the 90% critical value at each θ
from the 20,000 calibration pairs ({doc}`how many a level needs <../concepts/calibration>`),
which are {doc}`separate from the training pairs <../concepts/data-split>`:

```{code-cell} python
calibrator = fab.Calibrator(posterior, levels=0.9, random_state=rng)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    calibrator.fit(theta_calibration, x_calibration)
for warning in caught:
    print(warning.message)
```

A warning names a range of θ where the learned critical value is too low for the calibration
pairs ({ref}`what the check sees <calibration-check>`). For this posterior the coverage is lowest
at an end of the support, so the last section counts it there and gives the cause.

## Build confidence sets

The grid spans the prior's support with a spacing of 0.02, small against the width of
every set. That range is also the grid's `support`, since no value of θ lies beyond.

```{code-cell} python
---
mystnb:
  figure:
    caption: The 90% confidence sets for θ from the calibrated flow posterior, for x = 0.3 and x = 2.
  image:
    alt: Two rows of bars over θ from −5 to 5. For x = 0.3, one bar lies around θ = 0; for x = 2, two bars lie on either side of it.
---
grid = fab.Grid.regular([low, high], 501, support=[low, high])
x_obs = np.array([[0.3], [2.0]])
sets = calibrator.confidence_sets(grid, x_obs, 0.9)

fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
for i, ax in enumerate(axes):
    fab.plot.sets(sets, i, ax=ax)
    ax.set_title(f"x = {x_obs[i, 0]:g}")
axes[-1].set_xlim(low, high);
```

```{code-cell} python
:tags: [remove-cell]
near_zero = np.abs(grid.points[:, 0]) < 0.3
assert sets.mask[0, 0, near_zero].all() and not sets.mask[1, 0, near_zero].any()
```

Near x = 0 the two modes merge, and the set is one interval around zero. At x = 2 the
set is two intervals, one around each mode, and leaves out the values of θ near zero,
which rarely give an observation that far from zero. A set can also have pieces one
grid point wide near its ends. They come from the calibration's Monte Carlo error: near
a set's edge the statistic is close to its learned critical value, so an error in that
value can add or remove a grid point there, and such pieces change with the seed and
the machine.

## Diagnose coverage

The simulator can be run at any θ, so the coverage can be counted directly, with 1,000
simulations at each of eleven values that include both ends of the support:

```{code-cell} python
theta_check = np.linspace(low, high, 11)[:, None]
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(grid, x, 0.9),
    simulate,
    theta_check,
    n_rep=1_000,
    rng=rng,
)
print(check.summary())
check.estimate.round(3)
```

```{code-cell} python
:tags: [remove-cell]
inside = check.estimate[1:-1]
glue("inside_low", float(inside.min()))
glue("inside_high", float(inside.max()))
glue("left_end", float(check.estimate[0]))
glue("right_end", float(check.estimate[-1]))
assert check.estimate.min() < 0.87 and check.estimate.argmin() in (0, 10)
```

Each fraction has a Monte Carlo standard error of √(0.9 · 0.1 / 1000) ≈ 0.01, so a
fraction a standard error or two below 90% is not evidence of under-coverage by itself.
Inside the support the fractions lie between {glue:text}`inside_low:.3f` and
{glue:text}`inside_high:.3f`. At the ends they are {glue:text}`left_end:.3f` at θ = −5 and
{glue:text}`right_end:.3f` at θ = 5. Inside, the
departures beyond the noise are the local error of the learned critical
values, which shrinks as the number of calibration pairs grows
({doc}`../concepts/calibration`). At an end, the flow puts part of its density beyond
the prior's support, so the statistic's law changes quickly with θ there, and a critical
value learned from neighboring pairs, all on one side, is least accurate. Check the ends
of a support whenever the simulator allows it.
