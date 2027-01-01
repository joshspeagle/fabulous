---
myst:
  html_meta:
    description: Which statistic to give the calibrator for an sbi posterior, a normalizing flow, posterior samples, a regressor or a likelihood ratio.
file_format: mystnb
kernelspec:
  name: python3
---

# Wrap your model

`fab.Calibrator` calibrates a test statistic λ(x; θ), larger when the observation x
agrees less with the parameter θ. The model you have trained decides which statistic to
use and how to give it to the calibrator:

| You have | Give the calibrator |
|---|---|
| a posterior with `log_prob(theta, x)`, such as an `sbi` neural posterior | the posterior itself, which it wraps in `fab.LogPosterior` |
| a conditional distribution, `x -> torch.distributions.Distribution`, such as a `zuko` flow | `fab.LogPosterior(flow)` |
| a posterior that can also `sample(n, x, *, rng)`, or any of the above | `fab.Waldo(posterior)` |
| a point predictor of θ, with or without a variance | `fab.Waldo.from_moments(mean, cov=None)` |
| a classifier of joint against marginal pairs, or an `sbi` ratio estimator | `fab.ACORE(ratio, reference=...)` or `fab.BFF(ratio, reference=...)` |
| an `sbi` likelihood network, from `NLE` or `MNLE` | `fab.BFF(network, reference=...)` or `fab.ACORE(network, reference=...)`, with `network` in `fab.adapters.SbiLikelihood` |
| any function of x and θ | `fab.Statistic(fn)` |

{doc}`../concepts/statistics` explains what each statistic measures. This guide wraps a
model of each kind on one simulator and calibrates it. The simulator observes θ with
Gaussian noise of unit variance, X ∣ θ ~ N(θ, 1), and both the training and the
calibration pairs draw θ uniformly on [−5, 5]. The two sets are
{doc}`separate simulations <../concepts/data-split>`, and the coverage at the end is counted
in new ones.

```{code-cell} python
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPClassifier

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

grid = fab.Grid.regular([low, high], 1001, support=[low, high])  # θ lies in it
x_obs = np.array([[1.0]])  # observations are rows: shape (n, d)
```

Each of the next five sections ends by building the 90% confidence set for the
observation x = 1, on a grid over [−5, 5] with a spacing of 0.01, small against the sets'
width of about 3. For this simulator the exact Neyman set
is x ± 1.645 = [−0.645, 2.645], a reference for the sets below; a single observation
does not compare the statistics' power, which is a property of their sets on average.

## A posterior with a log density

An object with a method `log_prob(theta, x)` is a posterior to fabulous. The method
takes θ of shape (n, p) and x of shape (n, ...), one row per pair, and returns the n
values log π̂(θᵢ ∣ xᵢ). The section on [any function](#wrap-any-function) gives the types in
which θ and x arrive. The calibrator takes such a posterior as it is, with
λ(x; θ) = −log π̂(θ ∣ x) as the statistic. An `sbi` neural posterior works in the same way
({doc}`../tutorials/flow-posterior`). A posterior that `sbi` builds from a likelihood or a
ratio network does not: use [the network itself](sbi-likelihood).

The posterior here is exact under a prior N(0, 2²), which gives N(0.8 x, 0.8). That is
not the uniform proposal the simulations draw θ from: the prior shapes the statistic,
and the calibration makes the sets valid whatever prior the posterior assumed
({ref}`priors-and-proposals`). Its `sample` method is used in the next section.

```{code-cell} python
class GaussianPosterior:
    def log_prob(self, theta, x):
        return stats.norm.logpdf(theta[:, 0], 0.8 * x[:, 0], np.sqrt(0.8))

    def sample(self, n, x, *, rng):
        draws = 0.8 * x + np.sqrt(0.8) * rng.standard_normal((len(x), n))
        return draws[:, :, None]  # shape (observations, n, p)


posterior = GaussianPosterior()
calibrator = fab.Calibrator(posterior, levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration)
calibrator.confidence_sets(grid, x_obs, 0.9).intervals()[0, 0, 0]  # the set's span
```

`intervals()[0, 0, 0]` is the span of the first observation's set, at the first level,
along the first axis of θ.

A conditional distribution, such as a `zuko` flow called on x, is not taken as it is,
since a callable could also be a statistic, so wrap it as `fab.LogPosterior(flow)`. The
distribution it returns for n observations must have batch shape (n,) and event shape
(p,); wrap a distribution with batch shape (n, p), such as a `Normal`, in
`torch.distributions.Independent(distribution, 1)`.

## A posterior you can sample

A posterior that returns n draws for each observation, with
`sample(n, x, *, rng)` of shape (observations, n, p), also gives the Waldo statistic:
the squared distance from θ to the posterior mean, in units of the posterior
covariance, both estimated from the draws. An `sbi` posterior and a conditional
distribution can be sampled in the same way. Each pair costs `n_samples` draws, 1,000
by default, so with `sbi`'s rejection sampling, calibration on many pairs can take
minutes.

The draws make the statistic random, so `confidence_sets` takes an `rng`, as the
calibrator takes a `random_state` for its fit; without them, the sets change from one
run to the next.

```{code-cell} python
calibrator = fab.Calibrator(fab.Waldo(posterior), levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration)
calibrator.confidence_sets(grid, x_obs, 0.9, rng=rng).intervals()[0, 0, 0]
```

## A point predictor

A regressor that predicts θ from x gives the Waldo statistic through its predictions.
`Waldo.from_moments` takes a function for the mean and, optionally, one for the
variance, each called on a NumPy array of observations and returning a NumPy array; a
PyTorch network needs a function that converts both ways. Without a variance, give the
mean alone; the calibration learns how far the prediction usually lies from θ
({doc}`../tutorials/regressor`). With several parameters on different scales, give a
`cov` that matches them: the mean alone measures every coordinate in the same units.

```{code-cell} python
regressor = LinearRegression().fit(x_train, theta_train[:, 0])
statistic = fab.Waldo.from_moments(regressor.predict)
calibrator = fab.Calibrator(statistic, levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration)
calibrator.confidence_sets(grid, x_obs, 0.9).intervals()[0, 0, 0]
```

## A classifier or a ratio estimator

A classifier trained to tell pairs (θ, x) of the simulator from pairs whose x was
shuffled, in equal numbers, estimates the likelihood-to-evidence ratio
r(x; θ) = p(x ∣ θ) / p(x) through its odds. fabulous reads the ratio from a fitted
scikit-learn classifier with `predict_proba` whose features are θ followed by x
flattened, `hstack([theta, x])`, with label 1 for the simulator's pairs. The order is
not checked: a classifier trained on x followed by θ gives valid sets, but wider ones.
An `sbi` ratio estimator, the network that `NRE.train()` returns, is read as it is, and
any other model can be given as an object with `log_ratio(theta, x)` returning
log r̂(xᵢ; θᵢ) for each pair.

A ratio gives two statistics. `ACORE` compares the ratio at θ with its maximum over a
reference set of θ, a likelihood-ratio test; `BFF` compares it with its average over the
reference, a Bayes factor. The reference here is a grid with a spacing of 0.1, the
resolution at which ACORE's maximum is taken; each statistic evaluates the classifier at
every reference point for every observation, so its cost grows with the reference.

```{code-cell} python
joint = np.hstack([theta_train, x_train])
shuffled = np.hstack([theta_train, rng.permutation(x_train)])
classifier = MLPClassifier((64, 64), random_state=int(rng.integers(2**31)))
classifier.fit(np.vstack([joint, shuffled]), np.repeat([1, 0], len(joint)))

reference = fab.Grid.regular([low, high], 101)
statistic = fab.ACORE(classifier, reference=reference)
calibrator = fab.Calibrator(statistic, levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration)
calibrator.confidence_sets(grid, x_obs, 0.9).intervals()[0, 0, 0]
```

`fab.BFF(classifier, reference=reference)` is used in the same way. The classifier is a
neural network because its ratio is smooth in θ. A tree ensemble's ratio is piecewise
constant in θ, so the law of its statistic jumps from one θ to the next, and critical
values learned across θ can miss the nominal level by several points near the jumps.

Whatever the model, count the coverage of the calibrated sets when the simulator can be
run at chosen θ, here with 1,000 simulations at each of seven values.

```{code-cell} python
check = fab.coverage_exact(
    lambda x: calibrator.confidence_sets(grid, x, 0.9),
    simulate,
    np.linspace(-4.5, 4.5, 7)[:, None],
    n_rep=1_000,
    rng=rng,
)
print(check.summary())
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

glue("lowest", float(check.estimate.min()))
glue("highest", float(check.estimate.max()))
```

Each fraction has a Monte Carlo standard error of √(0.9 · 0.1 / 1000) ≈ 0.01, and here
the seven lie between {glue:text}`lowest:.3f` and {glue:text}`highest:.3f`. With 20,000
calibration pairs the learned critical values have errors of their own, which can move
the coverage further from 90% on another model or at other θ, and shrink as the number
of pairs grows ({doc}`../concepts/calibration`).

(sbi-likelihood)=
### An `sbi` likelihood network

`NLE.train()` and `MNLE.train()` return a network of the likelihood p(x ∣ θ).
`fab.adapters.SbiLikelihood` gives its log density to `ACORE` and `BFF`, which compare the
likelihoods of one observation at different θ:

```python
network = trainer.append_simulations(theta_train, x_train).train()  # an sbi NLE trainer
likelihood = fab.adapters.SbiLikelihood(network)
statistic = fab.BFF(likelihood, reference=reference)
calibrator = fab.Calibrator(statistic, levels=0.9).fit(theta_calibration, x_calibration)
```

{doc}`calibrate-sbi-likelihoods-and-ratios` runs both kinds of `sbi` network on one simulator
and compares their sets with the exact ones.

(repeated-draws)=
When an observation is T independent draws at the same θ, train the network on single
draws, of shape (N, d), and give the calibrator x of shape (n, T, d). The adapter adds the
log densities of the T draws. The errors of the network add over the draws too, so a large T
needs a more accurate network. Calibrate with the T of the observed data.

`BFF` and `ACORE` also take the network without the adapter where θ and x have different
shapes. Where the shapes are the same, a network of p(θ ∣ x) looks no different, so the
adapter is required.

Use the network, and avoid the posterior that `NLE.build_posterior()` returns. Its density
leaves out the evidence p(x), so its log density varies from one observation to the next
whatever θ is. The sets of `LogPosterior` then cover but are longer than they need to be, and
a `CalibrationWarning` says so. `ACORE` and `BFF` subtract two values at the same
observation, where p(x) cancels. With 20 draws of N(θ, 1) in each observation, the mean
length at level 0.9 was 1.17 for the posterior and 0.69 for `BFF`, and the exact posterior
gives 0.68.

The posterior of `NRE_B`, the class that `sbi` calls `NRE`, leaves out a factor that depends on
x too, with no warning, since fabulous cannot tell it from the posteriors of `NRE_A` and
`NRE_C`. Give the ratio network that `train()` returns to `ACORE` or `BFF`. `Waldo` uses only
draws from a posterior, which do not depend on the factor.

(wrap-any-function)=
## Any function

`fab.Statistic` wraps a function `fn(theta, x)` that returns one value per pair; it
takes θ first, as `log_prob(theta, x)` does. When a larger value means better agreement,
as for a log-likelihood, say so with `larger_means="agreement"`, and the statistic is
−fn. Here the function is the exact log-likelihood of the simulator:

```{code-cell} python
def log_likelihood(theta, x):
    return stats.norm.logpdf(x[:, 0], theta[:, 0])


statistic = fab.Statistic(log_likelihood, larger_means="agreement")
calibrator = fab.Calibrator(statistic, levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration)
calibrator.confidence_sets(grid, x_obs, 0.9).intervals()[0, 0, 0]
```

Compute each value from its own row of θ and x.

θ arrives as a NumPy array in float64, also when you pass a data frame or a PyTorch tensor.
An x that is a PyTorch tensor arrives as you passed it, with its type and device. Any other x
arrives as a NumPy array in float64, so integer counts become floats. A function that computes
in PyTorch converts θ itself, for example with
`torch.as_tensor(theta, dtype=torch.float32, device=x.device)`. The methods `log_prob`,
`sample` and `log_ratio` of your own model get the same types.

A statistic that takes only a few values at each θ, such as a function of counts, also
takes `discrete=True`. The calibration then accounts for its atoms
({doc}`../tutorials/on-off`), which [costs more evaluations](#discrete-cost) with some methods.

## Observations of several draws, and named parameters

One observation can hold several draws: x of shape (n, 10, 2) is n observations of ten draws
of two numbers. The calibration estimates the law of λ(X; θ) for observations of ten
draws, and with three draws the statistic has another law, so the calibrator raises when x
at inference has another shape than at `fit`. A single observation keeps its first axis:
pass `x[None]`.

When the number of draws varies between observations, give every x one shape, either by padding
it to the longest or by reducing it to a summary of fixed length that includes the number of
draws. Simulate the calibration pairs with numbers of draws that vary as in the data. The
coverage then holds on average over those numbers. It holds at each number alone when the
statistic's law does not depend on it, as for m(x̄ − θ)²/σ² with the mean x̄ of m normal draws;
otherwise fit one calibrator for each number. `fit_statistics` takes the values of the
statistic, so it records no shape, and the comparison is then yours.

When θ or x is a data frame at `fit`, its column names are compared with those of a data frame
at inference, and other names or another order raise. A `fab.Grid` whose `names` include one of
the calibration's parameters must have them all in the order of `fit`; a grid with other names,
such as labels for a plot, and input without names are taken to be in that order. A
`nuisance_grid` that has the name of any column of θ must have the names of the nuisance columns
in their order.

## PyTorch models

fabulous evaluates a model's networks in evaluation mode and gives each module its own mode
again afterwards. In training mode, batch normalization would mix the observations of a batch,
and dropout would change the statistic from one call to the next. The networks are found in the
model's attributes, lists and dictionaries, and in the closures and globals that its functions
name. Call `eval()` yourself on a network held elsewhere, such as in an imported module, a
scikit-learn `Pipeline` or an object with `__slots__`. A function that needs random dropout can
call `torch.nn.functional.dropout(x, p, training=True)`. A layer that caches values in
evaluation mode, such as those of `nflows` with `using_cache=True`, needs a call of `train()`
before its weights change.

Where a `torch.distributions` prior or posterior declares a support, θ outside it has density
zero, so the statistic there is infinite for every observation. No set contains such a θ when the
calibration θ lie in the support. Where calibration pairs are simulated at such θ, every method
learns that the critical value is infinite, and the sets contain those θ. The learned critical
value can then be infinite inside the support too. With `"marginal_conformal"`, which has one
critical value for all θ, this happens once more than a fraction α of the pairs lie outside.
Draw the calibration θ from the support alone. A distribution that declares no support decides
itself what its `log_prob` returns there.

Fits and inference in several threads give the results of the same calls in sequence. Two
uses of PyTorch in other threads can still interfere. Code that draws from PyTorch's
global random state while fabulous samples a posterior or a prior changes both streams, and
a network that is trained while fabulous evaluates it is in evaluation mode meanwhile.

## Which to choose

Every calibrated statistic gives valid sets, up to the error of its critical values; the
statistics differ in power, how small their sets are
({doc}`../concepts/nuisances-power-priors`). `fab.power_exact` counts the expected size
of a calibrated statistic's sets at chosen θ, and `fab.power` estimates it from test
pairs. {doc}`compare-power` shows a fair comparison of two methods.
