---
myst:
  html_meta:
    description: Run simulation-based calibration, TARP and expected coverage on a neural posterior, and compare them with a check of local coverage.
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
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
```

## SBC and TARP

Both checks draw from the posterior of each of the 2,000 test pairs. SBC ranks each θᵢ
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

```{code-cell} python
:tags: [remove-cell]
glue("area", f"{area:.3f}".replace("-", "−"))
glue("c2st", float(sbc["c2st_ranks"][0]))
glue("ks", float(sbc["ks_pvals"][0]))
assert abs(area) < 0.05 and abs(float(sbc["c2st_ranks"][0]) - 0.5) < 0.05
```

TARP's area is {glue:text}`area` and the accuracy of SBC's classifier {glue:text}`c2st:.3f`,
near 0 and 0.5: the flow is close to calibrated on average. SBC's Kolmogorov–Smirnov p-value
is {glue:text}`ks:.3f`. For a calibrated posterior it lies below 0.05 in one run of twenty,
and a small value hints at a departure that the next check can place.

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
# critical values are extrapolated: few sets reach there, and the few test θ beyond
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
    alt: Two square panels of coverage against nominal level from 0 to 1, each with five points and their intervals near the dashed diagonal.
---
def beside(reports, **options):
    # a panel for each report, and one legend below them
    fig, axes = plt.subplots(1, 2, figsize=(7, 4), layout="constrained", **options)
    entries = {}
    for ax, (name, report) in zip(axes, reports.items(), strict=True):
        report.plot(ax=ax).set_title(name)
        handles, labels = ax.get_legend_handles_labels()
        entries |= dict(zip(labels, handles, strict=True))
        ax.get_legend().remove()
    fig.legend(entries.values(), entries.keys(), loc="outside lower center", ncols=3)


beside(marginal)
```

```{code-cell} python
:tags: [remove-cell]
for key, name in {"credible_gap": "credible regions", "sets_gap": "fabulous sets"}.items():
    gap = np.abs(marginal[name].estimate - levels).max()
    glue(key, float(gap))
    assert gap < 0.06
```

Both lie close to the diagonal: on average over the prior, the coverage of the credible
regions is within {glue:text}`credible_gap:.3f` of each level, and that of the calibrated sets
within {glue:text}`sets_gap:.3f`. The summaries name any level whose interval lies wholly
below it.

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
    alt: Two panels of coverage against θ from −3 to 4. The credible regions cover above 0.9 near zero and fall well below it toward both ends; the calibrated sets stay near 0.9 across θ.
---
local = {
    "credible regions": fab.coverage(credible[:, 3], theta_test, level=0.9, rng=rng),
    "fabulous sets": fab.coverage(sets, theta_test, level=0.9, rng=rng),
}
beside(local, sharey=True)
for name, report in local.items():
    print(f"{name}: {report.summary()}\n  binned: {report.bins.estimate.round(2)}")
```

```{code-cell} python
:tags: [remove-cell]
bins = local["credible regions"].bins.estimate
calibrated_bins = local["fabulous sets"].bins.estimate
glue("first_bin", float(bins[0]))
glue("last_bin", float(bins[-1]))
glue("average_90", float(marginal["credible regions"].estimate[3]))
glue("bins_low", float(calibrated_bins.min()))
glue("bins_high", float(calibrated_bins.max()))
assert bins[2:8].mean() > 0.92 and max(bins[0], bins[-1]) < 0.85
assert np.abs(calibrated_bins - 0.9).max() < 0.1
```

The credible regions cover more than 0.9 on average in the six middle bins of θ, and
{glue:text}`first_bin:.2f` and {glue:text}`last_bin:.2f` in the two outer ones, where the
posterior's shrinkage pulls them toward zero, away from the
true θ. Over the prior the excess and the deficit cancel, so the expected coverage at 0.9 is
{glue:text}`average_90:.3f`, and TARP's area and SBC's classifier do not show them. The
calibrated sets cover between {glue:text}`bins_low:.2f` and {glue:text}`bins_high:.2f` in the
ten bins. Each interval is
exact for its own bin alone: it falls below a true 0.9 with probability at most 0.025,
so at least one of the ten disjoint bins does with probability up to
1 − 0.975¹⁰ ≈ 0.22. The p-value in each summary corrects for the number of cells, and tests
that the coverage is at least 0.9 at every θ. It rejects the credible regions.

```{code-cell} python
:tags: [remove-cell]
assert local["credible regions"].pvalue() < 0.001 and local["fabulous sets"].pvalue() > 0.01
```

The five levels of the expected coverage share their
pairs, and by the union bound at least one interval falls below its level with probability at
most 5 × 0.025 = 0.125 when all five are exact. `band` on that report gives a 95% band that
holds at all five levels at once. A method can pass the marginal check and still under-cover at
some θ, so run `fab.coverage` as well, and read its p-value and its binned intervals. A large
p-value does not exclude a shortfall that is shallow or narrow.
