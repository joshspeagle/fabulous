---
file_format: mystnb
kernelspec:
  name: python3
---

# Check marginal calibration

Simulation-based calibration (SBC), TARP and expected coverage are the checks that users
of neural posteriors run. They are marginal: each averages over the prior, and so asks
whether a method covers at its nominal level on average. This guide runs `sbi`'s SBC
and TARP on a neural posterior, the expected coverage of its credible regions and of
fabulous's sets with `fab.expected_coverage`, and then `fab.coverage`, which asks the
local question of whether the method covers at each θ. The page needs the `sbi` extra:
`pip install "fabulous-sbi[sbi]"`.

## A neural posterior

The model is the mean of a Gaussian, X ∣ θ ~ N(θ, 1), under the prior θ ~ N(0, 1). Its
exact posterior is N(x/2, 1/2): it shrinks every estimate toward zero by half, which is
right on average over the prior and wrong for a θ far from zero. `sbi` fits a
normalizing flow to 5,000 simulated pairs.

```{code-cell} python
:tags: [remove-stdout, remove-stderr]
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from sbi.diagnostics import check_sbc, check_tarp, run_sbc, run_tarp
from sbi.inference import NPE

import fabulous as fab

model = fab.examples.GaussianMean(1, sigma=1.0, prior_scale=1.0)
rng = np.random.default_rng(0)
torch.manual_seed(int(rng.integers(2**31)))


def as_tensor(array):
    return torch.tensor(array, dtype=torch.float32)


theta_train = model.prior.sample(5_000, rng=rng)
x_train = model.simulate(theta_train, rng=rng)
prior = torch.distributions.MultivariateNormal(torch.zeros(1), torch.eye(1))
inference = NPE(prior, show_progress_bars=False)
estimator = inference.append_simulations(as_tensor(theta_train), as_tensor(x_train)).train()
posterior = inference.build_posterior(estimator)
```

```{code-cell} python
:tags: [remove-cell]
plt.rcParams.update(fab.plot.style("light"))
```

## SBC and TARP

Both checks draw from the posterior of each of 2,000 held-out pairs. SBC ranks each θᵢ
among its posterior draws: for a calibrated posterior the ranks are uniform, and
`check_sbc` gives a Kolmogorov–Smirnov p-value of that uniformity, and a classifier's
accuracy (C2ST) at telling the ranks from uniform ones, near 0.5 when they are. TARP
compares the distance of θᵢ and of the draws to a random reference point, and gives the
signed area between its coverage curve and the diagonal over levels above 0.5, near 0
for a calibrated posterior and also when deviations cancel. `sbi` runs them as they are; fabulous does not re-implement them.

```{code-cell} python
:tags: [remove-stderr]
theta_test = model.prior.sample(2_000, rng=rng)
x_test = model.simulate(theta_test, rng=rng)
thetas, xs = as_tensor(theta_test), as_tensor(x_test)

ranks, draws = run_sbc(
    thetas, xs, posterior, num_posterior_samples=1_000, show_progress_bar=False
)
sbc = check_sbc(ranks, thetas, draws, num_posterior_samples=1_000)
tarp_coverage, alpha = run_tarp(
    thetas, xs, posterior, num_posterior_samples=1_000, show_progress_bar=False
)
area = check_tarp(tarp_coverage, alpha)[0]  # its p-value's test varies with sbi's version
print(f"SBC: KS p-value {float(sbc['ks_pvals'][0]):.3f}, C2ST {float(sbc['c2st_ranks'][0]):.3f}")
print(f"TARP: area {area:.3f}")
```

TARP's area is near zero and SBC's classifier near 0.5: the flow is close to calibrated
on average. SBC's Kolmogorov–Smirnov p-value is small enough to hint at a small
departure, which the next check places.

## Expected coverage

`fab.expected_coverage` takes the indicators 1{θᵢ ∈ R(xᵢ)} of any region method at
several levels and gives the fraction covered at each, with exact Clopper–Pearson
intervals. Here the regions are the posterior's highest-density regions, from
`fab.hpd_indicators` on a grid that holds the posterior's mass, and fabulous's sets
from the same posterior, calibrated on 20,000 new pairs with the default `"pvalue"`
calibrator, which gives every level at once.

```{code-cell} python
levels = np.array([0.5, 0.68, 0.8, 0.9, 0.95])
grid = fab.Grid.regular([-5, 5], 401)
credible = fab.hpd_indicators(posterior, theta_test, x_test, grid, levels)  # (2000, 5)

theta_calibration = model.prior.sample(20_000, rng=rng)
x_calibration = model.simulate(theta_calibration, rng=rng)
calibrator = fab.Calibrator(posterior, random_state=rng).fit(theta_calibration, x_calibration)
# the grid reaches |θ| = 5, past the calibration pairs (the prior's sd is 1), where the
# critical values are extrapolated: few sets reach there, and the few held-out θ beyond
# the pairs are among the 2,000 that the coverage estimates average over
warnings.simplefilter("ignore", fab.CalibrationWarning)
with warnings.catch_warnings():
    # the few sets that reach |θ| = 5, five prior standard deviations out, are cut there
    warnings.filterwarnings("ignore", ".*touch the grid's boundary", fab.GridWarning)
    sets = calibrator.confidence_sets(grid, x_test, levels)

marginal = {
    "credible regions": fab.expected_coverage(credible, theta_test, levels=levels),
    "fabulous sets": fab.expected_coverage(sets, theta_test, rng=rng),
}
for name, report in marginal.items():
    print(f"{name}: {report.summary()}")
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The expected coverage of the credible regions and of the calibrated sets at five levels, with 95% intervals, against the diagonal.
  image:
    alt: Two square panels of coverage against nominal level from 0 to 1, each with five points and their intervals near the dashed diagonal. The points of both at a level of 0.5, and that of the calibrated sets at 0.68, are marked as below nominal.
---
fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), layout="constrained")
for ax, (name, report) in zip(axes, marginal.items(), strict=True):
    report.plot(ax=ax)
    ax.set_title(name)
```

Both lie close to the diagonal: on average over the prior, each covers at about its
level. The summaries name any level whose interval lies wholly below it, such as a small
departure of the credible regions at a low level, where SBC hinted at one.

## Local coverage

The same indicators, at level 0.9, give the coverage C(θ) at each θ when a classifier is
fitted to them over θ, as `fab.coverage` does, with exact intervals on bins of θ beside
it.

```{code-cell} python
---
mystnb:
  figure:
    caption: The local coverage of the 90% credible regions and of the 90% calibrated sets over θ, with its band and the exact 95% intervals of ten cells of θ, against the nominal level.
  image:
    alt: Two panels of coverage against θ from −3 to 4. The credible regions cover above 0.9 near zero and fall to between 0.4 and 0.6 at the ends, where the cells lie near 0.7, below the nominal level; the calibrated sets stay near 0.9 across θ.
---
local = {
    "credible regions": fab.coverage(credible[:, 3], theta_test, level=0.9, rng=rng),
    "fabulous sets": fab.coverage(sets, theta_test, level=0.9, rng=rng),
}
fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True, layout="constrained")
for ax, (name, report) in zip(axes, local.items(), strict=True):
    report.plot(ax=ax)
    ax.set_title(name)
for name, report in local.items():
    print(f"{name}: {report.summary()}\n  binned: {report.bins.estimate.round(2)}")
```

The credible regions cover more than 0.9 in the inner bins of θ and about 0.7 in the
two outer ones, where the posterior's shrinkage pulls them toward zero, away from the
true θ. Over the prior the excess and the deficit cancel, so TARP and the expected
coverage at 0.9 show nothing, and SBC at most a small departure. The
calibrated sets cover between about 0.84 and 0.94 in the ten bins. Each interval is
exact for its own bin alone: it falls below a true 0.9 with probability at most 0.025,
so at least one of the ten disjoint bins does with probability up to
1 − 0.975¹⁰ ≈ 0.22. The five levels of the expected coverage share their pairs, and by
the union bound at least one falls below with probability at most 5 × 0.025 = 0.125. A marginal check is necessary and not
sufficient for coverage at each θ: run `fab.coverage` as well, and read its binned
intervals, which are exact for the average over each bin.
