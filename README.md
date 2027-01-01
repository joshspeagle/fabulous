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


Fabulous builds confidence sets from a simulator and a trained inference model.
It uses simulations to calibrate a test at each candidate parameter value, then
keeps the candidates whose tests accept the observed data. Estimated thresholds can
miss the target coverage, so Fabulous also measures local coverage on fresh simulations.

[Quickstart](https://joshspeagle.com/fabulous/quickstart.html) ·
[User guides](https://joshspeagle.com/fabulous/how-to/index.html) ·
[API reference](https://joshspeagle.com/fabulous/reference/api.html)

Fabulous is an alpha release and a redevelopment of [`lf2i`](https://github.com/lee-group-cmu/lf2i).

## What it does

- statistics from posteriors and ratio estimators (`LogPosterior`, `PosteriorRatio`,
  `Waldo`, `ACORE`, `BFF`) or from any function (`Statistic`), and adapters for `sbi`,
  for any model with `log_prob` or `log_ratio`, and for scikit-learn classifiers
  (`as_posterior`, `as_ratio`);
- `Calibrator`, which calibrates them by quantile regression, cross-fitted quantile
  regression with a conformal shift, an amortized monotone classifier or partition
  conformal (split conformal, which covers only on average, serves as a baseline),
  handles nuisance parameters by the maximum over a nuisance grid, and inverts them into
  `ConfidenceSets` on a `Grid`, or describes the sets by draws without one (`sample_sets`);
- diagnostics of coverage for any method that produces regions: local coverage
  estimated from test pairs (`coverage`, with `hpd_indicators` for credible
  regions) or simulated at chosen θ (`coverage_exact`), coverage averaged over θ
  (`expected_coverage`), power (`power`, `power_exact`), a test that local coverage is at
  least nominal (`CoverageReport.pvalue`), and all of them for a fitted calibrator
  (`diagnose`);
- plots of sets, p-values, coverage and power (`fab.plot`);
- `fab.examples`, models whose exact Neyman sets are known, used by the tests and the
  tutorials.

## Install

fabulous needs Python 3.10 or newer. Install it from PyPI with

```bash
pip install fabulous-sbi
```

PyTorch is a core dependency. On Linux, pip installs a build of it with NVIDIA's GPU
libraries by default. For the smaller CPU build, install PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install fabulous-sbi
```

The extras `sbi` and `catboost` add the `sbi` adapters and the CatBoost calibration
learners, as in `pip install "fabulous-sbi[sbi,catboost]"`.

## Quickstart

The following example calibrates a Gaussian mean's posterior and checks its 90%
confidence sets. Simulations play three parts, each on
[its own pairs](https://joshspeagle.com/fabulous/concepts/data-split.html): training the
inference model, calibrating its statistic, and testing the calibrated sets. Calibrating
and testing on the same pairs would make the coverage look better than it is. Passing
`levels=0.9` selects quantile calibration. With your own simulator, pass a trained `sbi`
posterior, or any model with `log_prob(theta, x)`, in place of `model.posterior`; the
[flow posterior tutorial](https://joshspeagle.com/fabulous/tutorials/flow-posterior.html)
trains one with `sbi` and calibrates it.

```python
from sklearn.model_selection import train_test_split

import fabulous as fab

model = fab.examples.GaussianMean()  # no training pairs: its posterior is exact
theta = model.prior.sample(6000, rng=0)
x = model.simulate(theta, rng=1)
theta_calibration, theta_test, x_calibration, x_test = train_test_split(
    theta, x, test_size=1000, random_state=0
)

# calibrates λ(x; θ) = −log π̂(θ | x); pass fab.Waldo(model.posterior) for another statistic
calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
calibrator.fit(theta_calibration, x_calibration)
sets = calibrator.confidence_sets(fab.Grid.regular([-4, 4], 161), [[0.5]])
print(sets.intervals()[0, 0, 0])  # lower and upper end

# the local coverage of the sets, estimated from the test pairs
print(calibrator.coverage(theta_test, x_test, rng=3).summary())
```

It prints the set's two ends and the coverage estimated from the test pairs. The last
count is the test pairs at whose θ the band of the estimate lies below 90%. A small p is
evidence that the coverage is below 90% at some θ:

```text
[-0.925  1.875]
nominal 0.900, mean 0.909, minimum 0.784 at θ = [-1.059], under-covering 0 of 1000 (0.0%); test of coverage ≥ nominal in 31 cells: p = 1
```

## Design and progress

The vision, roadmap, specification and test plan are in `docs/design/`, decisions in
`notes/DECISIONS.md` and `notes/decisions/`, and the current position on the phase's tracking issue among the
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
