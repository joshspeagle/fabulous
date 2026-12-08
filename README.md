<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://joshspeagle.com/fabulous/_static/brand/mark-dark.svg">
    <img src="https://joshspeagle.com/fabulous/_static/brand/mark-light.svg" width="120" alt="The fabulous mark: an error bar's crosshair with a sideways density">
  </picture>
</p>

# fabulous

*Bayesian power, frequentist guarantees.*

[![CI](https://github.com/joshspeagle/fabulous/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/joshspeagle/fabulous/actions/workflows/ci.yml)
[![Docs](https://github.com/joshspeagle/fabulous/actions/workflows/docs.yml/badge.svg?branch=main)](https://joshspeagle.com/fabulous/)
[![Coverage](https://img.shields.io/endpoint?url=https://joshspeagle.com/fabulous/badges/coverage.json)](https://github.com/joshspeagle/fabulous/actions/workflows/docs.yml)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fjoshspeagle%2Ffabulous%2Fmain%2Fpyproject.toml)](https://github.com/joshspeagle/fabulous/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/joshspeagle/fabulous)](https://github.com/joshspeagle/fabulous/blob/main/LICENSE.txt)

<!-- the site's landing page includes the README from here -->

**F**requentist **a**nd **B**ayes: confidence sets with frequentist coverage at every
value of the parameters, from any simulation-based inference model.

> **Status: alpha.** fabulous is a rebuild of
> [`lf2i`](https://github.com/lee-group-cmu/lf2i). Its API may still change in a minor
> release.

## What it does

A neural posterior, a likelihood-ratio classifier or a point predictor gives a test
statistic λ(x; θ). fabulous calibrates its critical values or p-values as functions of
θ on simulated pairs (θᵢ, xᵢ), and inverts the calibrated test into a Neyman confidence
set. With a calibration that depends on θ, the sets cover the true θ at the nominal
level *whatever its value*, up to the calibration's error, not only on average over a
prior. This is the LF2I framework (see Credit).

The idea is close to conformal prediction, which calibrates a model's errors on
held-out data so that its prediction sets cover at a chosen rate. Split conformal
calibrates one cutoff for all the data, so it covers on average over θ and can
under-cover at some values while over-covering at others. fabulous calibrates the cutoff
as a function of θ, so the coverage holds at each θ
([local versus average coverage](https://joshspeagle.com/fabulous/concepts/coverage.html)).

The package currently provides:

- statistics from posteriors and ratio estimators (`LogPosterior`, `PosteriorRatio`,
  `Waldo`, `ACORE`, `BFF`) or from any function (`Statistic`), and adapters for `sbi`,
  for any model with `log_prob` or `log_ratio`, and for scikit-learn classifiers
  (`as_posterior`, `as_ratio`);
- `Calibrator`, which calibrates them by quantile regression, cross-fitted quantile
  regression with a conformal shift, an amortized monotone classifier or partition
  conformal (split conformal, which covers only on average, serves as a baseline),
  handles nuisance parameters by the maximum over a nuisance grid, and inverts them into
  `ConfidenceSets` on a `Grid`;
- diagnostics of coverage for any method that produces regions: local coverage
  estimated from held-out pairs (`coverage`, with `hpd_indicators` for credible
  regions) or simulated at chosen θ (`coverage_exact`), coverage averaged over θ
  (`expected_coverage`), and power (`power`, `power_exact`);
- plots of sets, p-values, coverage and power (`fab.plot`);
- `fab.examples`, models whose exact Neyman sets are known, used by the tests and the
  tutorials.

## Quickstart

The following example calibrates a Gaussian mean's posterior and checks its 90%
confidence sets. Simulations play three parts, each on its own pairs: training the
inference model (here the posterior is exact, so none are needed), calibrating its
statistic, and testing the calibrated sets. Calibrating and testing on the same pairs
would make the coverage look better than it is. Naming the level selects the more
accurate calibrator for it. With your own simulator, pass a trained `sbi` posterior, or
any model with `log_prob(theta, x)`, in place of `model.posterior`; the
[flow posterior tutorial](https://joshspeagle.com/fabulous/tutorials/flow-posterior.html)
trains one with `sbi` and calibrates it.

```python
from sklearn.model_selection import train_test_split

import fabulous as fab

model = fab.examples.GaussianMean()  # a simulator whose exact answers are known
theta = model.prior.sample(6000, rng=0)
x = model.simulate(theta, rng=1)
theta_cal, theta_test, x_cal, x_test = train_test_split(
    theta, x, test_size=1000, random_state=0
)

# calibrates λ(x; θ) = −log π̂(θ | x); pass fab.Waldo(model.posterior) for another statistic
calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2).fit(theta_cal, x_cal)
sets = calibrator.confidence_sets(fab.Grid.regular([-4, 4], 161), [[0.5]])
print(sets.intervals()[0, 0, 0])  # lower and upper end

# whether each held-out θ is in its set, and the local coverage those indicators show
inside = calibrator.contains(theta_test, x_test, 0.9)
print(fab.coverage(inside, theta_test, level=0.9, rng=3).summary())
```

It prints the set's two ends and the coverage estimated from the held-out pairs:

```text
[-0.925  1.875]
nominal 0.900, mean 0.909, minimum 0.784 at θ = [-1.059], under-covering 0 of 1000 (0.0%)
```

## Install

fabulous needs Python 3.10 or newer. Install it from PyPI with

```bash
pip install fabulous-sbi
```

PyTorch is a core dependency. The extras `sbi` and `catboost` add the `sbi` adapters and
the CatBoost calibration learners, as in `pip install "fabulous-sbi[sbi,catboost]"`.

## Design and progress

The vision, roadmap, specification and test plan are in `docs/design/`, decisions in
`notes/DECISIONS.md`, and the current position on the phase's tracking issue among the
[issues](https://github.com/joshspeagle/fabulous/issues).

## Credit

fabulous is a redevelopment of [`lf2i`](https://github.com/lee-group-cmu/lf2i), written
in Ann B. Lee's group at Carnegie Mellon by Luca Masserano, Niccolò Dalmasso, David Zhao,
Rafael Izbicki, James Carzon, Joshua D. Ingram and Ann B. Lee, and maintained by James
Carzon. Its methods are those of these articles:

- Dalmasso, Izbicki and Lee, [Confidence sets and hypothesis testing in a
  likelihood-free inference setting](https://arxiv.org/abs/2002.10399),
  ICML 2020.
- Masserano, Dorigo, Izbicki, Kuusela and Lee, [Simulator-based inference with WALDO:
  confidence regions by leveraging prediction algorithms and posterior estimators for
  inverse problems](https://arxiv.org/abs/2205.15680), AISTATS 2023.
- Dalmasso, Masserano, Zhao, Izbicki and Lee, [Likelihood-free frequentist inference:
  bridging classical statistics and machine learning for reliable simulator-based
  inference](https://arxiv.org/abs/2107.03920), Electron. J. Statist., 2024.
- Carzon et al., [Trustworthy scientific inference with generative
  models](https://arxiv.org/abs/2508.02602), Mach. Learn.: Sci. Technol., 2026.

The name also echoes FAB ("frequentist, assisted by Bayes") inference, by Peter Hoff
and coauthors. Its p-values and confidence intervals use prior information to be smaller
on average while keeping frequentist coverage at every parameter value, exactly in linear
models and asymptotically in generalized linear models (the
[FABInference](https://pdhoff.github.io/FABInference/) R package; Yu and Hoff, [Adaptive
multigroup confidence intervals with constant coverage](https://arxiv.org/abs/1612.08287),
Biometrika, 2018).

## License

MIT (`LICENSE.txt`).
