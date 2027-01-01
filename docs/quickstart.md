---
myst:
  html_meta:
    description: Install fabulous, train a regressor on simulations, build 90% confidence sets from its predictions and check how often they contain the truth.
file_format: mystnb
kernelspec:
  name: python3
---

# Quickstart

Simulate a measurement many times, train a model to predict the parameter from it, and turn the predictions into 90% confidence sets. Then check how often the sets contain the true value.

## Install

Use Python 3.10 or newer.

```bash
python -m pip install fabulous-sbi
```

The distribution is named `fabulous-sbi` and the import is `fabulous`. For the normalizing flow tutorial, install `"fabulous-sbi[sbi]"`.

(install-cpu)=
### Install without GPU libraries

Fabulous needs PyTorch. On Linux, pip installs PyTorch with NVIDIA's GPU libraries by default, 5.7 GB in all in December 2026. Fabulous's own networks run on the CPU. If your model does too, install the CPU build first:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install fabulous-sbi
```

(quickstart-split)=
## Simulate and split

The parameter θ is the mean of a Gaussian with unit noise, and each simulation gives one measurement of it. Draw 25,000 means uniformly over the range where you will build sets, and simulate a measurement at each. Then split the pairs into three sets, one for each step that reads simulations:

```{code-cell} python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

import fabulous as fab

rng = np.random.default_rng(0)
theta = rng.uniform(-5, 5, size=(25_000, 1))
x = rng.normal(theta, 1)

theta_train, theta_rest, x_train, x_rest = train_test_split(
    theta, x, train_size=1_000, random_state=0
)
theta_calibration, theta_test, x_calibration, x_test = train_test_split(
    theta_rest, x_rest, test_size=4_000, random_state=0
)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
```

The training pairs train the model, the calibration pairs fix how large a statistic a set accepts, and the test pairs check the sets. A step that reuses the pairs of an earlier step gives [sets that are too small or a coverage that looks too high](concepts/data-split.md).

## Train and calibrate

A linear regression learns to predict the mean from the measurement. Its squared distance from a candidate mean, $(\hat\mu(x) - \theta)^2$, is the test statistic: a large distance is evidence against the candidate. At each mean, the calibrator learns the critical value, below which the statistic stays in 90% of simulations.

```{code-cell} python
regressor = LinearRegression().fit(x_train, theta_train[:, 0])
statistic = fab.Waldo.from_moments(regressor.predict)

calibrator = fab.Calibrator(statistic, levels=0.9, random_state=1)
calibrator.fit(theta_calibration, x_calibration);
```

A trained posterior, a ratio estimator or a function of your own can take the place of the regression. The [model guide](how-to/wrap-your-model.md) shows how.

## Build the set for one observation

You measured $x = 0.5$. The calibrator tests each of 501 candidate means between −5 and 5, and the confidence set is the candidates that it accepts:

```{code-cell} python
grid = fab.Grid.regular([-5, 5], 501, names=["θ"])
sets = calibrator.confidence_sets(grid, [[0.5]])

lower, upper = sets.intervals()[0, 0, 0]  # observation 0, level 0, component 0
print(f"[{lower:.2f}, {upper:.2f}]")
```

The two numbers are the ends of the accepted range, to within the grid's spacing of 0.02. For a Gaussian with unit noise, the textbook 90% interval is $0.5 \pm 1.64$, or [−1.14, 2.14]. The set differs from it for two reasons. The regression pulls its predictions toward the middle of the training range, and the critical values are learned from a finite number of pairs.

```{code-cell} python
:tags: [remove-cell]
assert abs(lower + 1.14) < 0.35 and abs(upper - 2.14) < 0.35
```

(quickstart-coverage)=
## Check the coverage on the test pairs

A 90% set should contain the true mean in 90% of repeated measurements, whatever that mean is. For each test pair, `calibrator.coverage` checks whether the set of the measurement contains the true mean. From these answers it estimates the coverage at each mean θ of the grid:

```{code-cell} python
---
mystnb:
  figure:
    caption: The coverage of the 90% sets at each true mean, estimated from the test pairs. The curve is an estimate at each mean, and its band shows how much the curve varies when the test pairs are resampled. The squares are the fractions in ten ranges of the mean, with 95% intervals.
  image:
    alt: An uneven coverage curve with a band over θ from −5 to 5, around the dashed line at 0.9. Ten squares, each with a horizontal bar for its range and a vertical interval, lie near the same line.
---
report = calibrator.coverage(theta_test, x_test, grid=grid, rng=2)
report.plot().set_ylim(0.6, 1);
```

The dashed line is the nominal level, 90%. Where the whole band lies below it, the sets may contain the truth too rarely, and the plot marks the curve in orange. The same report in one line:

```{code-cell} python
print(report.summary())
```

```{code-cell} python
:tags: [remove-cell]
glue("mean", float(report.estimate.mean()))
glue("minimum", float(report.estimate.min()))
glue("where", float(report.worst()[0][0]))
glue("under", len(report.undercovered()))
assert abs(report.estimate.mean() - 0.9) < 0.03
```

- `nominal` is the level you asked for.
- `mean` is the coverage averaged over the grid, here {glue:text}`mean:.3f`.
- `minimum` is the lowest point of the curve, {glue:text}`minimum:.3f` at θ = {glue:text}`where:.2f`. The curve has errors of its own, so read the minimum together with the band.
- `under-covering` counts the means where the whole band lies below 90%, here {glue:text}`under:d` of 501. Such a mean can come from chance or from a critical value that is too low.
- `p` belongs to a test that the coverage is at least 90% at every mean. It counts the covered pairs in the whole range of means and in smaller and smaller parts of it, which the summary calls cells. A small value, below 0.05, is evidence that the coverage is too low somewhere. A large value does not exclude a shortfall that is shallow or confined to a few means.

The count says where to look, and `p` measures the evidence of a shortfall. If `p` is small, look at the squares near the means counted. An interval that also ends below the dashed line is stronger evidence of a low critical value. In that case, simulate more pairs at means in that range and calibrate again. The [calibration page](concepts/calibration.md) gives other remedies. After a new calibration, simulate new test pairs for the final check. If your simulator can be run at any parameter, `fab.coverage_exact` counts the coverage at the values you choose.

## Continue with your model

- [Compare a calibrated set with an exact solution](tutorials/gaussian-mean.md).
- [Connect your trained model to a statistic](how-to/wrap-your-model.md).
- [Check an existing credible region](tutorials/credible-region.md).
- [Describe a set of four or more parameters](#beyond-draws).
- [Read all diagnostics of a calibrator in one figure](gallery/calibration.md).
