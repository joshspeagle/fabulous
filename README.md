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
set. With a calibration that depends on θ, the sets cover the true θ at the nominal
level *whatever its value*, up to the calibration's error, not only on average over a
prior. This is the LF2I framework (see Credit).

The package currently provides:

- statistics from posteriors and ratio estimators (`LogPosterior`, `PosteriorRatio`,
  `Waldo`, `ACORE`, `BFF`) or from any function (`Statistic`);
- `Calibrator`, which calibrates them by quantile regression, an amortized monotone
  classifier or partition conformal (split conformal, which covers only on average,
  serves as a baseline), handles nuisance parameters by the maximum over a nuisance
  grid, and inverts them into `ConfidenceSets` on a `Grid`;
- `fab.examples`, models whose exact Neyman sets are known, used by the tests.

## Quickstart

The following example calibrates the log-posterior statistic of a Gaussian mean's
posterior on 5,000 simulated pairs, with the default calibrator, and prints the 90%
confidence interval for one observation. With your own simulator, pass a trained `sbi`
posterior, or any model with `log_prob(theta, x)`, to `fab.LogPosterior` instead.

```python
import fabulous as fab

model = fab.examples.GaussianMean()  # a simulator whose exact answers are known
theta = model.prior.sample(5000, rng=0)
x = model.simulate(theta, rng=1)

statistic = fab.LogPosterior(model.posterior)  # or fab.Waldo, fab.ACORE, fab.Statistic(fn)
calibrator = fab.Calibrator(statistic).fit(theta, x, rng=2)  # learns F(t | θ), every level
sets = calibrator.confidence_sets([[0.5]], fab.Grid.regular([-4, 4], 161), 0.9)
print(sets.intervals()[0, 0, 0])  # lower and upper end
```

## Install

fabulous needs Python 3.10 or newer. Install it from a clone with

```bash
pip install -e .
```

The extras `torch`, `sbi` and `catboost` add the PyTorch and `sbi` adapters and the
neural and CatBoost calibration learners. Every install also ships the inherited `lf2i`
code, whose import name conflicts with the `lf2i` distribution from PyPI; the extra
`legacy` adds the dependencies it needs.

## Design and progress

The vision, roadmap, specification and test plan are in `docs/design/`, decisions in
`notes/DECISIONS.md`, and the current position on the phase's tracking issue among the
[issues](https://github.com/joshspeagle/fabulous/issues).

## Credit

fabulous builds on `lf2i`, by Luca Masserano, James Carzon and their colleagues in Ann B.
Lee's group at Carnegie Mellon, and on these articles:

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

## License

MIT (`LICENSE.txt`).
