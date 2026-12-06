# fabulous

**F**requentist **a**nd **B**ayes: confidence sets with frequentist coverage at every
value of the parameters, from any simulation-based inference model.

> **Status: under active redevelopment.** fabulous is a rebuild of
> [`lf2i`](https://github.com/lee-group-cmu/lf2i) and is not yet released. The new
> package is in `src/fabulous/`; the inherited `lf2i` code in `src/lf2i/` stays until
> the rebuild replaces it. Interfaces can still change.

## What it does

A neural posterior, a likelihood-ratio classifier or a point predictor gives a test
statistic λ(x; θ). fabulous calibrates its critical values or p-values as functions of
θ on simulated pairs (θᵢ, xᵢ), and inverts the calibrated test into a Neyman confidence
set. The sets then cover the true θ at the nominal level *whatever its value*, up to
the calibration's error, not only on average over a prior. This is the LF2I framework
of Dalmasso, Masserano, Zhao, Izbicki and Lee (references below).

The package currently provides:

- statistics from posteriors and ratio estimators (`LogPosterior`, `PosteriorRatio`,
  `Waldo`, `ACORE`, `BFF`) or from any function (`Statistic`);
- `Calibrator`, which calibrates them by quantile regression, an amortized monotone
  classifier, split conformal or partition conformal, and inverts them into
  `ConfidenceSets` on a `Grid`;
- `fab.examples`, models whose exact Neyman sets are known, used by the tests.

```python
import fabulous as fab

model = fab.examples.GaussianMean()
theta = model.prior.sample(2000, rng=0)
x = model.simulate(theta, rng=1)
calibrator = fab.Calibrator(fab.Waldo(model.posterior), levels=0.9).fit(theta, x, rng=2)
sets = calibrator.confidence_sets([[0.5]], fab.Grid.regular([-4, 4], 161), 0.9)
print(sets.intervals()[0, 0, 0])  # the 90% interval for θ given x = 0.5: [-1.125  1.925]
```

## Install

From a clone, with Python 3.10 or newer:

```bash
pip install -e .
```

The extras `torch`, `sbi` and `catboost` add the PyTorch and `sbi` adapters and the
CatBoost calibration learners. The extra `legacy` installs the inherited `lf2i` package,
whose import name `lf2i` conflicts with the `lf2i` distribution from PyPI.

## Design and progress

The vision, roadmap, specification and test plan are in `docs/design/`, decisions in
`notes/DECISIONS.md`, and the current position on the phase's tracking issue on GitHub.

## Credit

fabulous builds on `lf2i`, by Luca Masserano, James Carzon and their colleagues in Ann B.
Lee's group at Carnegie Mellon, and on these articles:

- Dalmasso, Izbicki and Lee, [Confidence sets and hypothesis testing in a
  likelihood-free inference setting](http://proceedings.mlr.press/v119/dalmasso20a/dalmasso20a.pdf),
  ICML 2020.
- Masserano, Dorigo, Izbicki, Kuusela and Lee, [Simulator-based inference with WALDO:
  confidence regions by leveraging prediction algorithms and posterior estimators for
  inverse problems](https://arxiv.org/abs/2205.15680), AISTATS 2023.
- Dalmasso, Masserano, Zhao, Izbicki and Lee, [Likelihood-free frequentist inference:
  bridging classical statistics and machine learning for reliable simulator-based
  inference](https://doi.org/10.1214/24-EJS2307), Electron. J. Statist., 2024.
- Carzon et al., [Trustworthy scientific inference with generative
  models](https://doi.org/10.1088/2632-2153/ae67cd), Mach. Learn.: Sci. Technol., 2026.

## License

MIT (`LICENSE.txt`).
