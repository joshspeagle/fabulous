---
file_format: mystnb
kernelspec:
  name: python3
---

# Wrap your model

`fab.Calibrator` calibrates a test statistic λ(x; θ), larger when the observation x
agrees less with the parameter θ. The model you have trained decides which statistic to
use and how to give it to the calibrator:

| You have | Give the calibrator | Statistic |
|---|---|---|
| a posterior with `log_prob(theta, x)`, such as an `sbi` posterior | the posterior itself | `LogPosterior` |
| a conditional distribution, `x -> torch.distributions.Distribution`, such as a `zuko` flow | `fab.LogPosterior(flow)` | `LogPosterior` |
| a posterior that can also `sample(n, x, rng=rng)` | `fab.Waldo(posterior)` | `Waldo` |
| a point predictor of θ, with or without a variance | `fab.Waldo.from_moments(mean, cov)` | `Waldo` |
| a classifier of joint against marginal pairs, or an `sbi` ratio estimator | `fab.ACORE(ratio, reference=...)` or `fab.BFF(ratio, reference=...)` | `ACORE`, `BFF` |
| any function of x and θ | `fab.Statistic(fn)` | `Statistic` |

{doc}`../concepts/statistics` explains what each statistic measures. This guide wraps a
model of each kind on one simulator and calibrates it. The simulator observes θ with
Gaussian noise of unit variance, X ∣ θ ~ N(θ, 1), and both the training and the
calibration pairs draw θ uniformly on [−5, 5]. The training and calibration pairs are
separate simulations, as they must be.

```{code-cell} python
import warnings

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression

import fabulous as fab

low, high = -5.0, 5.0


def simulate(theta, rng):
    return theta + rng.normal(0, 1, size=theta.shape)


def proposal(n, rng):
    return rng.uniform(low, high, size=(n, 1))


rng = np.random.default_rng(0)
theta_train = proposal(20_000, rng)
x_train = simulate(theta_train, rng)
theta_calibration = proposal(20_000, rng)
x_calibration = simulate(theta_calibration, rng)

grid = fab.Grid.regular([low, high], 1001)
x_obs = np.array([[1.0]])
```

Each section ends by building the 90% confidence set for the observation x = 1 on a grid
over [−5, 5]. A set that reaches an end of the grid is not truncated, since no value of
θ lies beyond, so the grid's warning about that case is silenced.

```{code-cell} python
:tags: [remove-cell]
warnings.filterwarnings(
    "ignore", message=".*touch the grid's boundary", category=fab.GridWarning
)
```

## A posterior with a log density

An object with a method `log_prob(theta, x)` is a posterior to fabulous. The method
takes θ of shape (n, p) and x of shape (n, ...), one row per pair, and returns the n
values log π̂(θᵢ ∣ xᵢ). The calibrator takes such a posterior as it is, with
λ(x; θ) = −log π̂(θ ∣ x) as the statistic. An `sbi` posterior works in the same way
({doc}`../tutorials/flow-posterior`).

Here the posterior is exact: with a prior N(0, 2²), the posterior of θ given x is
N(0.8 x, 0.8).

```{code-cell} python
class GaussianPosterior:
    def log_prob(self, theta, x):
        return stats.norm.logpdf(theta[:, 0], 0.8 * x[:, 0], np.sqrt(0.8))

    def sample(self, n, x, *, rng):
        draws = 0.8 * x + np.sqrt(0.8) * rng.standard_normal((len(x), n))
        return draws[:, :, None]  # shape (observations, n, p)


posterior = GaussianPosterior()
calibrator = fab.Calibrator(posterior, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng)
calibrator.confidence_sets(x_obs, grid, 0.9).intervals()[0, 0, 0]  # the set's span
```

`intervals()` gives the span of each set at each level along each axis, of shape
(observations, levels, p, 2). A conditional distribution,
such as a `zuko` flow called on x, is not taken as it is, since a callable could also be
a statistic: give the calibrator `fab.LogPosterior(flow)`.

## A posterior you can sample

A posterior with a method `sample(n, x, *, rng)`, which returns n draws for each
observation, shape (observations, n, p), also gives the Waldo statistic: the squared
distance from θ to the posterior mean, in units of the posterior covariance, both
estimated from the draws. The draws make the statistic random, so the calibration and
the sets must use the same `Waldo` object, and `confidence_sets` takes an `rng` for its
draws, as `fit` does.

```{code-cell} python
statistic = fab.Waldo(posterior, n_samples=200)
calibrator = fab.Calibrator(statistic, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng)
calibrator.confidence_sets(x_obs, grid, 0.9, rng=rng).intervals()[0, 0, 0]
```

## A point predictor

A regressor that predicts θ from x gives the Waldo statistic through its predictions.
`Waldo.from_moments` takes a function for the mean and one for the variance; a regressor
without a variance takes a variance of one, and the calibration learns how far the
prediction usually lies from θ ({doc}`../tutorials/regressor`).

```{code-cell} python
regressor = LinearRegression().fit(x_train, theta_train[:, 0])
statistic = fab.Waldo.from_moments(regressor.predict, lambda x: np.ones(len(x)))
calibrator = fab.Calibrator(statistic, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng)
calibrator.confidence_sets(x_obs, grid, 0.9).intervals()[0, 0, 0]
```

## A classifier or a ratio estimator

A classifier trained to tell pairs (θ, x) of the simulator from pairs whose x was
shuffled, in equal numbers, estimates the likelihood-to-evidence ratio
r(x; θ) = p(x ∣ θ) / p(x) through its odds. fabulous reads the ratio from any fitted
scikit-learn classifier with `predict_proba`, trained on the features
`hstack([theta, x])` with label 1 for the simulator's pairs, and from an `sbi` ratio
estimator, the network that `NRE.train()` returns.

A ratio gives two statistics. `ACORE` compares the ratio at θ with its maximum over a
reference set of θ, a likelihood-ratio test; `BFF` compares it with its average over the
reference, a Bayes factor. The reference here is a grid of 101 points over the support.

```{code-cell} python
joint = np.hstack([theta_train, x_train])
shuffled = np.hstack([theta_train, rng.permutation(x_train)])
classifier = HistGradientBoostingClassifier(random_state=int(rng.integers(2**31)))
classifier.fit(np.vstack([joint, shuffled]), np.repeat([1, 0], len(joint)))

reference = fab.Grid.regular([low, high], 101)
statistic = fab.ACORE(classifier, reference=reference)
calibrator = fab.Calibrator(statistic, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng)
calibrator.confidence_sets(x_obs, grid, 0.9).intervals()[0, 0, 0]
```

`fab.BFF(classifier, reference=reference)` is used in the same way. Each statistic
evaluates the classifier at every reference point for every observation, so its cost
grows with the size of the reference.

## Any function

`fab.Statistic` wraps a function `fn(x, theta)` that returns one value per pair. When a
larger value means better agreement, as for a log-likelihood, say so with
`larger_means="agreement"`, and the statistic is −fn. Here the function is the exact
log-likelihood of the simulator:

```{code-cell} python
def log_likelihood(x, theta):
    return stats.norm.logpdf(x[:, 0], theta[:, 0])


statistic = fab.Statistic(log_likelihood, larger_means="agreement")
calibrator = fab.Calibrator(statistic, levels=0.9)
calibrator.fit(theta_calibration, x_calibration, rng=rng)
calibrator.confidence_sets(x_obs, grid, 0.9).intervals()[0, 0, 0]
```

A statistic that takes only a few values at each θ, such as a function of counts, also
takes `discrete=True`, so that the calibration accounts for its atoms
({doc}`../tutorials/on-off`).

## Which to choose

Every statistic above gives sets that cover θ with probability 90% at each θ, up to the
error of the learned critical values, so the choice between them is a choice of power:
of how small the sets are. The statistic sets the power and the calibration sets the
validity ({doc}`../concepts/nuisances-power-priors`), and `fab.power` compares the
expected size of the sets of several calibrated statistics at each θ. To check a calibrated statistic, count its
coverage with `fab.coverage_exact` when the simulator can be run at chosen θ, as in
{doc}`../tutorials/gaussian-mean`, and estimate it with `fab.coverage` from held-out
pairs otherwise.
