---
myst:
  html_meta:
    description: fabulous turns a simulator and a trained model into confidence sets with a stated coverage at each parameter value, and checks their coverage.
file_format: mystnb
kernelspec:
  name: python3
---

# Confidence sets from simulations

::::{container} fab-intro
:::{container} fab-intro-copy

Build confidence sets from a simulator and a trained model or custom statistic. Fabulous calibrates a test at each candidate parameter value. Use fresh simulations to check how often the resulting sets contain the truth.

[Run the quickstart](quickstart.md) [Browse the API](reference/api.md)

:::

:::{fab-figure} coverage
:alt: Exact coverage is 90% across the parameter range for the Neyman set. The credible interval is above 90% near zero and falls below it farther out.

The credible interval covers above 90% near zero and below 90% farther out. The Neyman set reaches 90% at each mean with exact calibration. For learned calibration, [check local coverage](concepts/coverage.md) on fresh simulations.
:::
::::

## Install and try it

```bash
python -m pip install fabulous-sbi
```

On Linux, the {ref}`CPU build of PyTorch <install-cpu>` makes the installation smaller. This example calibrates the posterior of a Gaussian mean and builds the 90% confidence set for one observation, x = 0.5:

```{code-cell} python
import fabulous as fab

model = fab.examples.GaussianMean()  # no training pairs: its posterior is exact
theta_calibration = model.prior.sample(6000, rng=0)
x_calibration = model.simulate(theta_calibration, rng=1)
calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2).fit(
    theta_calibration, x_calibration
)
print(calibrator.confidence_sets(fab.Grid.regular([-5, 5], 501), [[0.5]]).intervals())
```

The two numbers are the ends of the set. `[[0.5]]` is one observation, given as one row. The grid holds the 501 candidate means that the calibrator tests.

The [quickstart](quickstart.md) trains a model first and checks the coverage of its sets on a third set of simulations.

## Find your starting point

::::{container} fab-paths
:::{container} fab-path
### [Build a confidence set](tutorials/gaussian-mean.md)

Calibrate a Gaussian posterior and compare the learned set with the exact answer.
:::
:::{container} fab-path
### [Use your own model](how-to/wrap-your-model.md)

Choose a test statistic for your posterior, regressor, or ratio estimator.
:::
:::{container} fab-path
### [Check an existing region](tutorials/credible-region.md)

Estimate where a credible region covers below its stated level using independent simulations.
:::
:::{container} fab-path
### [Understand the construction](concepts/neyman.md)

See how tests at individual parameter values become a confidence set for one observation.
:::
::::

## From a simulator to a set

1. **Score each candidate.** A statistic measures how incompatible the observed data are with a candidate parameter value.
2. **Calibrate on simulations.** Use [simulations that did not train the model](concepts/data-split.md) to estimate the score threshold at each parameter value.
3. **Invert the tests.** Keep candidates whose scores fall within their calibrated thresholds.
4. **Check coverage.** Use fresh simulations to estimate how often the sets retain the true parameter.

[See the workflow in scientific examples](gallery/index.md), including event counts and stellar photometry.

```{toctree}
:hidden:

quickstart
tutorials/index
how-to/index
concepts/index
gallery/index
reference/index
```
