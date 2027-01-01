---
myst:
  html_meta:
    description: Which simulated pairs training, calibration and the coverage check may read, and what happens to the coverage when two steps share them.
file_format: mystnb
kernelspec:
  name: python3
---

# Training, calibration and test pairs

A regressor predicts the parameters of the simulations it was trained on better than those of new ones. Its errors on the training pairs are too small to tell you how far a prediction usually lies from the truth. The same holds for every step that learns from simulated pairs $(\theta_i, x_i)$. Give each step pairs of its own.

Fabulous calibrates a [statistic](statistics.md), a number $\lambda(x;\theta)$ that grows with the disagreement between $x$ and $\theta$. The [critical value](calibration.md) at $\theta$ is the largest value at which the confidence set keeps $\theta$.

```{fab-figure} data-split
:alt: Four rows. Training pairs go to the step that trains the model, calibration pairs to the step that learns the critical values, test pairs to the coverage check, and your observation to the step that builds the set. The model goes to the calibration, and the critical values go to the check and to the set. Dashed arrows mark three reuses. Training pairs used for calibration give sets that are too small. Training or calibration pairs used for the check give a coverage that looks too high.

Each step reads one set of pairs and the result of the steps before it. The dashed arrows are the three reuses to avoid: training pairs in the calibration, and training or calibration pairs in the coverage check.
```

## What each step may read

| Step | Pairs it reads | Pairs it must not reuse | What it learns or reports |
| --- | --- | --- | --- |
| Train the model | training: `theta_train`, `x_train` | | the posterior, regressor or ratio behind the statistic |
| `Calibrator.fit` | calibration: `theta_calibration`, `x_calibration` | training | the critical value at each $\theta$ |
| `Calibrator.coverage` | test: `theta_test`, `x_test` | training, calibration | how often the sets contain the true parameter |
| `Calibrator.confidence_sets` | your observation | | the set |

The pages of this site use these names for the three sets. The API reference calls the test pairs held-out pairs. A tutorial that needs fewer sets says so in its first code:

- An exact posterior or a known likelihood is not trained, so there are no training pairs.
- {func}`~fabulous.coverage_exact` runs the simulator at values of $\theta$ that you choose. It takes `theta_check` and draws its own new observations in place of test pairs.

## Measure the effect of reuse

Five measurements of $\theta$ have Gaussian noise of unit variance. A gradient-boosted regressor with deep trees learns to predict $\theta$ from 2,000 training pairs. `Waldo.from_moments` turns its predictions into a statistic, the squared distance between the prediction and $\theta$, and `paired` gives the statistic of each pair $(\theta_i, x_i)$.

```{code-cell} python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

import fabulous as fab


def simulate_pairs(n, rng):
    theta = rng.uniform(-5, 5, size=(n, 1))
    return theta, rng.normal(theta, 1, size=(n, 5))


rng = np.random.default_rng(0)
theta_train, x_train = simulate_pairs(2_000, rng)
theta_calibration, x_calibration = simulate_pairs(2_000, rng)
theta_test, x_test = simulate_pairs(2_000, rng)

regressor = GradientBoostingRegressor(max_depth=6, random_state=0)
regressor.fit(x_train, theta_train[:, 0])
statistic = fab.Waldo.from_moments(regressor.predict)

on_training = statistic.paired(theta_train, x_train).mean()
on_new = statistic.paired(theta_calibration, x_calibration).mean()
print(f"mean squared error: {on_training:.3f} on the training pairs, {on_new:.3f} on new pairs")
```

```{code-cell} python
:tags: [remove-cell]
import textwrap
import warnings

import matplotlib.pyplot as plt
from myst_nb import glue

plt.rcParams.update(fab.plot.style("light"))
shown = []


def show(message, category, *_):
    shown.append(category)
    print(textwrap.fill(f"{category.__name__}: {message}", 88))


warnings.showwarning = show  # a long warning wraps on the page
glue("ratio", float(on_new / on_training))
assert on_new > 3 * on_training
```

The statistic of a training pair is on average {glue:text}`ratio:.1f` times smaller than that of a new pair. Now calibrate it twice, once on the calibration pairs and once on the training pairs:

```{code-cell} python
own = fab.Calibrator(statistic, levels=0.9, random_state=1)
own.fit(theta_calibration, x_calibration)
reused = fab.Calibrator(statistic, levels=0.9, random_state=1).fit(theta_train, x_train)
```

```{code-cell} python
:tags: [remove-cell]
assert fab.DataReuseWarning not in shown
```

Neither fit warns, because a calibrator cannot know which pairs trained the model. The coverage on the test pairs shows the difference:

```{code-cell} python
---
mystnb:
  figure:
    caption: The coverage of the 90% sets on the test pairs, for the calibration on its own pairs and the calibration on the training pairs. Each curve estimates the coverage at each θ, and its band shows how much the curve varies when the test pairs are resampled. A square is the fraction covered in one of ten ranges of θ, with its 95% interval. Orange marks the estimates whose band or interval lies below 90%.
  image:
    alt: Two curves with bands and squares over θ from −5 to 5. The curve of the calibration on its own pairs lies near the dashed line at 0.9, with a few orange marks. The curve of the calibration on the training pairs lies far below the line at every θ and is marked orange.
---
calibrators = {"own pairs": own, "training pairs": reused}
ax = None
for name, calibrator in calibrators.items():
    ax = calibrator.coverage(theta_test, x_test, rng=2).plot(ax=ax, label=name)
ax.set_ylim(0, 1);
```

Now repeat the check on the pairs that the earlier steps have read. Each row below is a calibration, and each column gives the fraction of one set of pairs whose true $\theta$ the sets contain:

```{code-cell} python
checks = {
    "test": (theta_test, x_test),
    "calibration": (theta_calibration, x_calibration),
    "training": (theta_train, x_train),
}
covered = {
    name: [calibrator.contains(*pairs).mean() for pairs in checks.values()]
    for name, calibrator in calibrators.items()
}
print(f"{'checked on':14}", *(f"{name:>12}" for name in checks))
for name, fractions in covered.items():
    print(f"{name:14}", *(f"{fraction:12.1%}" for fraction in fractions))
```

```{code-cell} python
:tags: [remove-cell]
own_test, own_calibration, own_training = map(float, covered["own pairs"])
reused_test, _, reused_training = map(float, covered["training pairs"])
glue("own_test", own_test)
glue("own_training", own_training)
glue("reused_test", reused_test)
assert abs(own_test - 0.9) < 0.05 and reused_test < 0.7
assert abs(own_calibration - 0.9) < 0.02 and abs(reused_training - 0.9) < 0.02
assert own_training > 0.98
assert shown.count(fab.DataReuseWarning) == 2
```

- **Test pairs.** The coverage is {glue:text}`own_test:.0%` for the calibration on its own pairs and {glue:text}`reused_test:.0%` for the calibration on the training pairs. The first value still has the error of critical values learned from 2,000 pairs, which shrinks with more of them.
- **The pairs of the calibration itself.** Both calibrations read close to 90%. Critical values for 90% sets are fitted so that 90% of these statistics lie below them. The average coverage on these pairs is therefore close to 90%, whether the sets cover or not. Fabulous compares the $\theta$ of a check with those of the calibration, and gives a {class}`~fabulous.DataReuseWarning` for this reuse.
- **Training pairs, after a calibration on its own pairs.** The fraction is {glue:text}`own_training:.1%`, far above the coverage on test pairs. No warning reveals this reuse.

## Why the training pairs give a wrong coverage

Let $\Lambda = \lambda(X;\theta)$ be the statistic of a new observation at $\theta$. The coverage of the set is

$$
C(\theta) = \Pr\bigl(\Lambda \le \hat c_\alpha(\theta)\bigr),
$$

and the calibration aims at the $\hat c_\alpha(\theta)$ below which a fraction $1-\alpha$ of the new statistics lies. The statistics of training pairs follow another law, with more mass at small values. Critical values learned from them are too low, so fewer than $1-\alpha$ of the new statistics lie below. With critical values learned from new pairs, more than $1-\alpha$ of the training statistics lie below, so a check on training pairs reads too high. Both errors are largest for a model that follows its training pairs closely, such as one with many parameters and few pairs. The [theory page](../theory.md) states the independence that the guarantee assumes.

## Split the pairs you have

Where the simulator is cheap, simulate each set separately, as above. The sets may then have different sizes and ranges of $\theta$. Where you have one fixed set of simulations, divide it at random with scikit-learn's `train_test_split`, as the {ref}`quickstart <quickstart-split>` does. Choose the sizes by what each set decides:

- **Training pairs** decide how small the sets can be. More of them give a better model.
- **Calibration pairs** decide how close the coverage comes to the nominal level at each $\theta$. The [budget guide](../how-to/size-the-budget.md) says how many a level needs.
- **Test pairs** decide how small a shortfall you can see. With 2,000 pairs, the coverage averaged over $\theta$ has a standard error of $\sqrt{0.9 \cdot 0.1 / 2000} \approx 0.007$.

If several observations share one $\theta$, keep them in the same set. scikit-learn's `GroupShuffleSplit` does so. If you change the model or the calibration after you see the coverage on the test pairs, simulate new test pairs for the final check.
