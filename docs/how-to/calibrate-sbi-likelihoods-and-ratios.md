---
myst:
  html_meta:
    description: Give the likelihood and ratio networks of sbi (NLE and NRE) to the statistics BFF and ACORE, and avoid their unnormalized posteriors.
file_format: mystnb
kernelspec:
  name: python3
---

# Calibrate an `sbi` likelihood or ratio network

In `sbi`, neural likelihood estimation (`NLE`) and neural ratio estimation (`NRE`) train a
network whose value at (θ, x) is the log-likelihood of θ up to a term in x alone. Two values
at the same x can be compared, and values at two different x cannot. The statistics
`fab.BFF` and `fab.ACORE` compare values at one x, so they take these networks:

| `sbi` gives you | Its log value | Give the calibrator |
|---|---|---|
| the network of `NLE.train()` or `MNLE.train()` | log p(x ∣ θ) | `fab.BFF` or `fab.ACORE` of the network |
| the network of `NRE.train()`, or of `NRE_A`, `NRE_C` or `BNRE` | log p(x ∣ θ) − log p(x), for `NRE` up to another term in x | `fab.BFF` or `fab.ACORE` of the network |
| a posterior or a potential built from either network | the network's value + log p(θ) | the network inside it |
| draws from such a posterior | none | `fab.Waldo` of the posterior |
| the posterior of `NPE` | log p(θ ∣ x), −∞ outside the prior's support and not renormalized for the mass there | [the posterior itself](../tutorials/flow-posterior.md) |

## Which to use

| Situation | Choice |
|---|---|
| x has few dimensions | `NLE` or `NRE` |
| x is an image, a spectrum or a long series | `NRE` with an embedding network, which needs no density of x |
| an observation is many independent draws at one θ | `NLE` trained on [single draws](repeated-draws) |
| x mixes discrete and continuous values | `MNLE`, or `NRE` |
| small sets on average over a range of θ, or prior knowledge of θ | `BFF`, with the reference spread or weighted accordingly |
| a likelihood-ratio test, with no weights over θ | `ACORE`, with a reference fine enough for the maximum |

Start with `BFF`. It and `ACORE` evaluate the network at every reference point for each
observation, so their cost grows with the reference. `fab.Waldo` needs 1,000 posterior draws
for each pair, which are slow by Markov chain Monte Carlo. For the `NLE` posterior built below,
32 pairs took 38 s and 128 pairs took 125 s, so 5,000 calibration pairs would take over an hour.

## Train both networks

The rest of this guide calibrates both networks on one simulator with a known likelihood, and
compares their sets with those of the exact likelihood. It needs the `sbi` extra:
`python -m pip install "fabulous-sbi[sbi]"`.

The simulator observes θ and θ²/2, each with Gaussian noise of unit variance, for θ in
[−3, 3]. The networks train on the same 5,000 pairs. The 5,000 calibration pairs and the
1,000 test pairs are separate simulations.

```{code-cell} python
:tags: [remove-stdout, remove-stderr]
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from sbi.inference import NLE, NRE
from sbi.utils import BoxUniform
from scipy import stats

import fabulous as fab

low, high = -3.0, 3.0


def mean(theta):
    return np.hstack([theta, theta**2 / 2])


def simulate(theta, rng):
    return mean(theta) + rng.normal(size=(len(theta), 2))


def pairs(n, rng):
    theta = rng.uniform(low, high, size=(n, 1))
    return theta, simulate(theta, rng)


rng = np.random.default_rng(0)
theta_train, x_train = pairs(5_000, rng)
theta_calibration, x_calibration = pairs(5_000, rng)
theta_test, x_test = pairs(1_000, rng)

torch.manual_seed(int(rng.integers(2**31)))
prior = BoxUniform(torch.tensor([low]), torch.tensor([high]))
data = [torch.tensor(a, dtype=torch.float32) for a in (theta_train, x_train)]
likelihood_trainer = NLE(prior, show_progress_bars=False)
likelihood = likelihood_trainer.append_simulations(*data).train()
ratio_trainer = NRE(prior, show_progress_bars=False)
ratio = ratio_trainer.append_simulations(*data).train()
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
```

## Calibrate `BFF` and `ACORE`

`fab.BFF` compares the likelihood at θ with its average over a reference set of θ, and
`fab.ACORE` compares it with its maximum there. The reference must span every θ
that can explain an observation, and be fine against the width of the likelihood in θ. Here it
is a grid with a spacing of 0.1.

A network goes in as it is where θ and x have different shapes, as here. Where the shapes are
the same, a network of `NLE` needs [its adapter](sbi-likelihood).

The exact likelihood is an object with a `log_ratio` method, which is all that the two
statistics ask of a model:

```{code-cell} python
class ExactLikelihood:
    def log_ratio(self, theta, x):
        return stats.norm.logpdf(x, mean(theta)).sum(axis=1)


grid = fab.Grid.regular([low, high], 301, support=[low, high])
reference = fab.Grid.regular([low, high], 61)


def calibrated_sets(statistic):
    calibrator = fab.Calibrator(statistic, levels=0.9, random_state=1)
    calibrator.fit(theta_calibration, x_calibration)
    with warnings.catch_warnings():  # a few of the 1,000 sets span few cells of the grid
        warnings.filterwarnings("ignore", message=".*fewer than 10 grid spacings")
        return calibrator, calibrator.confidence_sets(grid, x_test, 0.9)


models = {"exact": ExactLikelihood(), "NLE": likelihood, "NRE": ratio}
calibrators, sets = {}, {}
print("              length  coverage")
for name, model in models.items():
    for statistic in (fab.BFF, fab.ACORE):
        key = f"{name} {statistic.__name__}"
        calibrators[key], sets[key] = calibrated_sets(statistic(model, reference=reference))
        covered = sets[key].contains(theta_test).mean()
        print(f"{key:12}  {sets[key].volume.mean():6.3f}  {covered:8.3f}")
```

```{code-cell} python
:tags: [remove-cell]
length = {key: float(each.volume.mean()) for key, each in sets.items()}
excess = [
    length[f"{name} {kind}"] / length[f"exact {kind}"] - 1
    for name in ("NLE", "NRE")
    for kind in ("BFF", "ACORE")
]
glue("excess", float(100 * max(np.abs(excess))))
assert max(np.abs(excess)) < 0.06
assert all(abs(each.contains(theta_test).mean() - 0.9) < 0.05 for each in sets.values())
```

The mean lengths of the networks' sets are within {glue:text}`excess:.1f`% of those of the
exact likelihood with the same statistic. Each coverage is an average over the test θ,
with a Monte Carlo standard error of √(0.9 · 0.1 / 1000) ≈ 0.01, so the table cannot rank
statistics whose lengths differ by a percent or two.

With exact critical values, `BFF` has the smallest expected length on average over θ
([why](bff-power)).

## Avoid the density of the posterior built from the network

`build_posterior` returns a posterior whose density is the network's value plus the log prior,
without [the evidence p(x)](sbi-likelihood) that would normalize it over θ. `fab.LogPosterior`,
which `fab.Calibrator` also uses for a posterior given to it directly, compares this density
between observations, and warns:

```{code-cell} python
posterior = likelihood_trainer.build_posterior(likelihood)
statistic = fab.LogPosterior(posterior)
```

```{code-cell} python
calibrators["posterior"], sets["posterior"] = calibrated_sets(statistic)
print(f"length {sets['posterior'].volume.mean():.3f}")
print(f"coverage {sets['posterior'].contains(theta_test).mean():.3f}")
print(f"empty sets {sets['posterior'].empty.mean():.1%}")
```

```{code-cell} python
:tags: [remove-cell]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fab.LogPosterior(posterior)
assert [each.category for each in caught] == [fab.CalibrationWarning]
longer = float(sets["posterior"].volume.mean() / length["NLE BFF"] - 1)
glue("longer", 100 * longer)
assert longer > 0.08
assert abs(sets["posterior"].contains(theta_test).mean() - 0.9) < 0.05
```

The sets still cover, since the calibration accounts for any fixed statistic. They are
{glue:text}`longer:.0f`% longer on average than those of `BFF` with the same network. The tenth
of the sets that miss θ are mostly those of observations with a low likelihood at every θ, which
are short or empty, and the other sets are longer than they need to be.

```{code-cell} python
---
mystnb:
  figure:
    caption: The expected length of the 90% sets over θ, estimated from the 1,000 test pairs, for `BFF` of the exact likelihood and of the likelihood network, and for the density of the posterior built from that network.
  image:
    alt: Three curves over θ from −3 to 3, all highest in the middle and falling toward both ends. Those of the exact likelihood and of the network nearly coincide. That of the posterior density lies above them over most of the range.
---
line = np.linspace(low, high, 41)[:, None]
fig, ax = plt.subplots()
labels = {
    "exact BFF": "exact likelihood, BFF",
    "NLE BFF": "network, BFF",
    "posterior": "posterior density",
}
for key, label in labels.items():
    fab.power(sets[key], theta_test, grid=line, n_boot=0, rng=1).plot(ax=ax, label=label)
ax.set(ylim=(0, None), ylabel="expected length");
```

The posterior that `NRE` builds has the same fault, [without the warning](sbi-likelihood), and
so does a potential, which is the same sum. When you kept only a posterior or a potential, take
the network from it:

```{code-cell} python
network = posterior.potential_fn.likelihood_estimator  # ratio_estimator after NRE
statistic = fab.BFF(network, reference=reference)
```

## Networks trained in rounds

Sequential training (SNLE, SNRE) draws the θ of each round from the posterior of the last one
at the observed x. The network still estimates the likelihood up to a term in x, so `BFF` and
`ACORE` take it. Two things change:

- The network is accurate near the θ that the rounds visited. Calibrated sets cover elsewhere
  too, and can be long there.
- The statistic depends on the observed x. Calibrated sets cover for new observations with the
  statistic fixed, so the coverage is not exact for the observation that chose the rounds.

Prefer one round over the whole range of θ. After a sequential training, draw new calibration
pairs over that whole range.

## Check the coverage at fixed θ

Count the coverage at several θ, here with 1,000 simulations at each of seven values:

```{code-cell} python
check = fab.coverage_exact(
    calibrators["NLE BFF"],
    simulate,
    np.linspace(low, high, 7)[:, None],
    level=0.9,
    n_rep=1_000,
    rng=rng,
)
print(check.summary())
```

```{code-cell} python
:tags: [remove-cell]
glue("lowest", float(check.estimate.min()))
glue("highest", float(check.estimate.max()))
assert check.estimate.min() > 0.8
```

The seven fractions lie between {glue:text}`lowest:.3f` and {glue:text}`highest:.3f`, each
with a Monte Carlo standard error of 0.01. Departures beyond that error come from the learned
critical values, and shrink with more calibration pairs ({doc}`../concepts/calibration`). An
inaccurate network makes the sets longer, and the calibration still sets their coverage.
