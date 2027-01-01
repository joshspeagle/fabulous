---
file_format: mystnb
kernelspec:
  name: python3
myst:
  html_meta:
    description: Test one parameter value, with or without nuisance parameters, read sets at any level from the p-values, and see how small a p-value can be resolved.
---

# Use p-values

The calibrated p-value of θ for an observation x is the estimated probability that a new observation at θ has a statistic at least as large as that of x. A small p-value is evidence against θ. It is not the probability that θ is true.

Three methods give p-values, and they estimate this probability over different ranges of θ:

- `"pvalue"`, the default without `levels`, learns it as a function of θ.
- `"partition"` averages it over the calibration θ in a cell around θ. It is accurate at one θ if the law of the statistic changes little within the cell.
- `"marginal_conformal"` averages it over all the calibration θ. Its p-values are not valid for a test of one θ, since a true θ can have a p-value of at most α with a probability well above α.

The methods `"quantile"` and `"quantile_conformal"` learn critical values at fixed levels, and raise a `TypeError` when asked for p-values. The guide to [choosing a calibrator](choose-a-calibrator.md) compares their accuracy.

## Calibrate without levels

The example is the counting experiment of the {doc}`on-off tutorial <../tutorials/on-off>`. It has a count in a signal region and a count in a control region, the signal strength θ as the parameter of interest, and the background scale ν as a nuisance parameter.

```{code-cell} python
import numpy as np

import fabulous as fab

model = fab.examples.OnOff()
rng = np.random.default_rng(0)
parameters_calibration = model.prior.sample(40_000, rng=rng)  # columns θ and ν
x_calibration = model.simulate(parameters_calibration, rng=rng)

calibrator = fab.Calibrator(
    model.statistic(),  # the profile likelihood ratio
    method="pvalue",
    nuisance_grid=fab.Grid.regular(model.nuisance_range, 9),
    random_state=1,
)
calibrator.fit(parameters_calibration, x_calibration);
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
from myst_nb import glue
from scipy import stats

# text of 12 points stays legible at the width of a phone
plt.rcParams.update(fab.plot.style("light") | {"font.size": 12})
```

## Test one value of θ

The observation has 100 counts in the signal region and 70 in the control region. The hypothesis to test is that there is no signal, θ = 0. `pvalues_at` takes one θ for each observation:

```{code-cell} python
x_obs = np.array([[100.0, 70.0]])
no_signal = calibrator.pvalues_at([[0.0]], x_obs)
print(f"p-value of θ = 0: {no_signal[0]:.4f}")
```

```{code-cell} python
:tags: [remove-cell]
null = np.array([[0.0, nu] for nu in np.linspace(*model.nuisance_range, 9)])
law = model.law(null)
observed = model.statistic().paired([[0.0]], x_obs)[0]
exact = np.where(law.support >= observed * (1 - 1e-9), law.pmf, 0).sum(axis=1).max()
glue("exact", float(exact))
assert no_signal[0] < 0.05
```

The exact p-value, from sums of Poisson probabilities, is {glue:text}`exact:.4f`. [A section below](#pvalue-resolution) explains why a learned p-value this small has a large relative error.

The test and the sets agree. The set of level 1 − α contains θ exactly when the p-value of θ is above α, so a p-value of 0.02 puts θ outside the 90% set and the 95% set, and inside the 99% set. Choose the θ to test before you look at the observation. If its value is also among the calibration θ, `pvalues_at` gives a [`DataReuseWarning`](../reference/warnings.md), which does not concern the test of a new observation.

## Read the p-value when there are nuisance parameters

The hypothesis θ = 0 leaves the background free, so it is a composite hypothesis. At each point ν of the nuisance grid the calibrator has a p-value of (θ, ν), and it returns the largest:

$$
\hat p(x; \theta) = \max_{\nu \in \mathcal{N}} \hat p(x; \theta, \nu).
$$

A small value therefore rejects θ at every background of the grid, up to the error of the calibration. The largest p-value is conservative, since at the true ν the probability that it is at most α can be well below α. The grid must span the values of ν that you consider possible, because a background outside it is not tested. The guide to [nuisance parameters](handle-nuisances.md) shows how to choose the grid.

With `nuisance="average"` the calibrator returns one p-value for the simulator averaged over the proposal of ν. A small value is then evidence against θ together with that proposal, since a background that is rare under the proposal also makes it small.

## Read the sets at any level

`pvalues` evaluates a grid of θ, and its `sets` gives the sets at the levels that you name, without another evaluation of the statistic:

```{code-cell} python
grid = fab.Grid.regular([0, model.theta_max], 201, support=[0, np.inf])
pvalues = calibrator.pvalues(grid, x_obs)
sets = pvalues.sets([0.68, 0.9])
for level, (low, high) in zip(sets.levels, sets.intervals()[0, :, 0]):
    print(f"{level:.0%} set: [{low:.2f}, {high:.2f}]")
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The p-value of each signal strength θ for one observation. The dashed lines are at α = 0.32 and 0.1, and the values of θ whose p-value lies above a line form the set of level 1 − α.
  image:
    alt: A curve over θ from 0 to 5 with one peak near θ = 2 and low values at both ends. Two horizontal dashed lines, labeled with their α, cross it, and the lower line cuts a wider range of θ.
---
ax = pvalues.plot()
for level in sets.levels:
    ax.axhline(1 - level, color=plt.rcParams["axes.edgecolor"], linewidth=1, linestyle="--")
    ax.text(model.theta_max, 1 - level, f"α = {1 - level:.2g}", ha="right", va="bottom")
```

```{code-cell} python
:tags: [remove-cell]
assert abs(grid.points[pvalues.values[0].argmax(), 0] - 2) < 0.3
```

`calibrator.confidence_sets(grid, x, level)` does both steps, and its result keeps the p-values in `sets.pvalues`.

(pvalue-resolution)=
## Check how small a p-value the calibration resolves

A small p-value rests on the few calibration pairs near θ with a statistic that large. The example below calibrates the distance |x − θ| of a Gaussian measurement, whose exact p-values are known, with 20,000 pairs. It compares the learned p-values at θ = 0 with the exact ones:

```{code-cell} python
from scipy.stats import norm

gaussian = fab.examples.GaussianMean()
theta_calibration = rng.uniform(-6, 6, (20_000, 1))
x_calibration = gaussian.simulate(theta_calibration, rng=rng)
distance = fab.Statistic(lambda theta, x: np.abs(x - theta)[:, 0])
tail = fab.Calibrator(distance, random_state=1).fit(theta_calibration, x_calibration)

exact = np.array([0.1, 0.01, 0.001, 0.0001])
learned = tail.pvalues_at(np.zeros((4, 1)), norm.isf(exact / 2)[:, None])
for exact_value, learned_value in zip(exact, learned):
    print(f"exact {exact_value:.4f}, learned {learned_value:.4f}")
```

```{code-cell} python
:tags: [remove-cell]
glue("hundredth", float(learned[1]))
glue("factor", float(learned[3] / exact[3]))
assert abs(learned[0] - 0.1) < 0.03 and learned[1] < 0.009 and learned[3] > 0.0005
```

Near 0.1 the learned p-value is close to the exact one. Smaller ones have errors in both directions. At an exact value of 0.01 the learned one is {glue:text}`hundredth:.4f`, which overstates the evidence against θ, and other calibration pairs can give a value above 0.01. The smallest is too large by a factor of {glue:text}`factor:.0f`, since the network has seen almost no statistics that far in the tail. The [budget guide](size-the-budget.md) gives the number of pairs for a level 1 − α, at which the relative error of a p-value near α is still about 20%. Apply it to p-values as follows:

- To resolve p-values near α, calibrate with the pairs for level 1 − α. For one parameter and α = 0.001, its rule gives 200,000 pairs.
- If a learned p-value is below the smallest α that your pairs support, report that it is below that α. The counting experiment above has two calibration parameters, θ and ν, for which 40,000 pairs support α = 0.05, so its result is p < 0.05.

The p-values of `"marginal_conformal"` are at least 1/(n + 1) with n calibration pairs, and those of `"partition"` at least 1/(n + 1) with the n pairs of the cell. These bounds hold without `randomize`.

## Check the p-values on test pairs

`fab.plot.pvalues_at` compares the p-values at the true θ of held-out pairs with a uniform distribution, in several regions of θ. [Read a calibration plot](#calibration-regions) shows a right and a wrong calibration. What to expect depends on the model:

- **Without nuisance parameters,** exact p-values of a continuous statistic are uniform on (0, 1) at every θ, so the curves should stay within the band.
- **With `nuisance="max"`,** the p-value is the largest over the nuisance grid, so small ones are rarer than under a uniform distribution. Curves above the band are expected. Curves below it show an error of the calibration or a nuisance grid that is too coarse.
- **With a discrete statistic,** ties also put the curves above the band. The methods `"marginal_conformal"` and `"partition"` take `randomize=True` to spread the ties for this check, as [the page on calibration plots](#calibration-discrete) shows.

`calibrator.coverage` tests the sets of one level.
