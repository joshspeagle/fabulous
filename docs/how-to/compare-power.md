---
file_format: mystnb
kernelspec:
  name: python3
myst:
  html_meta:
    description: Compare the expected volume of two methods' confidence sets at equal coverage, with a paired difference and its standard error.
---

# Compare the power of two methods

Two calibrated methods can have the same coverage and return sets of different sizes. The method with the smaller expected volume rejects false values of θ more often, so it has more power ([why](../concepts/nuisances-power-priors.md)). A fair comparison meets these conditions:

- Both methods are calibrated at the same level, and the coverage of both is checked. A method that covers too rarely also has smaller sets.
- Both methods build sets for the same test pairs on the same grid.
- The difference in volume is taken for each test pair, and its mean is reported with a standard error.
- The range of θ is stated, since one method can have smaller sets at some θ and larger sets at others.

## Calibrate both methods on the same pairs

Each observation here is a measurement of θ and the standard deviation σ of its noise, which varies between observations. The first method measures the distance of θ from the posterior mean under a Gaussian prior of mean 0 and standard deviation 2, in units of the posterior standard deviation. The second measures the distance of θ from the measurement, in units of σ. The calibration θ span the whole grid on which the sets are built.

```{code-cell} python
import numpy as np

import fabulous as fab

rng = np.random.default_rng(0)
prior_variance = 2.0**2


def simulate(theta, rng):  # columns: the measurement and the standard deviation of its noise
    sigma = rng.uniform(0.5, 2, theta.shape)
    return np.column_stack([rng.normal(theta, sigma), sigma])


def draw_pairs(half_range, n):
    theta = rng.uniform(-half_range, half_range, (n, 1))
    return theta, simulate(theta, rng)


def posterior_mean(x):
    return x[:, 0] * prior_variance / (prior_variance + x[:, 1] ** 2)


def posterior_variance(x):
    return prior_variance * x[:, 1] ** 2 / (prior_variance + x[:, 1] ** 2)


statistics = {
    "posterior": fab.Waldo.from_moments(posterior_mean, posterior_variance),
    "measurement": fab.Waldo.from_moments(lambda x: x[:, 0], lambda x: x[:, 1] ** 2),
}


def calibrate():  # no training pairs: both statistics are formulas
    theta_calibration, x_calibration = draw_pairs(20, 20_000)
    return {
        name: fab.Calibrator(statistic, levels=0.9, random_state=rng).fit(
            theta_calibration, x_calibration
        )
        for name, statistic in statistics.items()
    }


calibrators = calibrate()
theta_test, x_test = draw_pairs(5, 2_000)
grid = fab.Grid.regular([-20, 20], 1_601)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
from myst_nb import glue
from scipy.stats import norm

# text of 12 points stays legible at the width of a phone
plt.rcParams.update(fab.plot.style("light") | {"font.size": 12})
```

## Check the coverage of both

`fab.diagnose` with a `grid` estimates the coverage and the expected volume on the test pairs. The first line of its summary says whether the coverage is below nominal somewhere, and the last gives the average coverage and the mean volume.

```{code-cell} python
diagnoses = {
    name: fab.diagnose(calibrator, theta_test, x_test, grid=grid, n_boot=39, rng=1)
    for name, calibrator in calibrators.items()
}
for name, diagnosis in diagnoses.items():
    finding, *_, average = diagnosis.summary().splitlines()
    print(f"{name}\n  {finding}\n  {average}")
```

Judge the coverage by the p-value, which tests all the cells of θ together. The lowest estimate alone is no evidence of a shortfall, since the lowest of many estimates is low by chance.

A p-value below 0.05 can also arise by chance. Of two methods with exact coverage, at least one has such a p-value in up to 10% of samples. Before you act on one, simulate new observations at the θ of the shortfall, which `undercovered()` of the coverage report lists, and count the coverage there with {func}`~fabulous.coverage_exact`. This cell does so at the θ of the lowest estimate of each method:

```{code-cell} python
recheck = {}
for name, diagnosis in diagnoses.items():
    theta_low, estimate = diagnosis.coverage[0.9].worst()
    exact = fab.coverage_exact(calibrators[name], simulate, [theta_low], n_rep=10_000, rng=2)
    recheck[name] = exact.estimate[0]
    print(f"{name}, θ = {theta_low[0]:.2f}: estimate {estimate:.3f}, recheck {recheck[name]:.3f}")
```

```{code-cell} python
:tags: [remove-cell]
glue("recheck", float(100 * max(0, 0.9 - min(recheck.values()))))
assert min(recheck.values()) > 0.885
```

The new observations put both coverages at most {glue:text}`recheck:.1f` percentage points below nominal, so the low estimates came from the few test pairs near these θ. Learned critical values have errors of this size. If a recheck finds a coverage several percentage points below nominal, [improve the calibration](../concepts/calibration.md) before you compare volumes. With pairs alone and no simulator, repeat the test on pairs that you have not used.

A difference of one percentage point in coverage changes the volume little. A Gaussian interval with coverage 0.90 has a half-length of 1.645σ, and one with coverage 0.91 a half-length of 1.695σ, which is 3% longer.

`diagnosis.power[0.9].plot()` draws the expected volume of one method over θ. For one parameter, `fab.plot.pairs([diagnosis.coverage[0.9], diagnosis.power[0.9]])` draws the coverage above the volume.

## Take the difference for each test pair

`confidence_sets(grid, x).volume` gives the volume of the set of each observation, which is its length for one parameter. Subtract the volumes of the two methods before averaging:

```{code-cell} python
def lengths(calibrators):
    return [
        calibrator.confidence_sets(grid, x_test).volume[:, 0]
        for calibrator in calibrators.values()
    ]


def mean_and_error(values):
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


posterior, measurement = lengths(calibrators)
difference = posterior - measurement
mean, error = mean_and_error(difference)
unpaired = np.hypot(mean_and_error(posterior)[1], mean_and_error(measurement)[1])
print(f"mean difference {mean:.3f}, standard error {error:.3f}, without pairing {unpaired:.3f}")
```

```{code-cell} python
:tags: [remove-cell]
glue("error", float(error))
glue("ratio", float(unpaired / error))
glue("percent", float(100 * abs(mean) / measurement.mean()))
covered = [diagnosis.expected_coverage.estimate[0] for diagnosis in diagnoses.values()]
half_length = norm.ppf((1 + np.array(covered)) / 2)
glue("first", float(covered[0]))
glue("second", float(covered[1]))
glue("explained", float(100 * abs(half_length[0] / half_length[1] - 1)))
assert mean < -10 * error and unpaired > 2 * error
assert np.abs(np.array(covered) - 0.9).max() < 0.03
```

The sets of the posterior are shorter by {glue:text}`percent:.0f`% on average over the test θ. The average coverages, {glue:text}`first:.3f` and {glue:text}`second:.3f`, would explain a difference of about {glue:text}`explained:.0f`% between Gaussian intervals.

A pair with a large σ has a long set in both methods, and the difference removes this common variation. Without pairing, the standard error is {glue:text}`ratio:.1f` times as large.

Every set must lie inside the grid. A set that the grid cuts off has a volume that is too small, and a [`GridWarning`](../reference/warnings.md) reports it.

## Find the θ where each method has the smaller sets

An average over θ can hide a change of sign. Average the differences in ranges of θ:

```{code-cell} python
---
mystnb:
  figure:
    caption: The length of the posterior's 90% set minus that of the measurement's, averaged over the test pairs in each range of θ, with 95% intervals. Below the dashed line the posterior has the shorter sets.
  image:
    alt: Ten points with short vertical intervals over θ from −5 to 5. They form a valley, lowest around θ = 0 and rising on both sides, to above the dashed line at zero at the two ends.
---
edges = np.linspace(-5, 5, 11)
which = np.digitize(theta_test[:, 0], edges) - 1
means, errors = np.array([mean_and_error(difference[which == i]) for i in range(10)]).T

fig, ax = plt.subplots()
centers = (edges[:-1] + edges[1:]) / 2
ax.errorbar(centers, means, 1.96 * errors, fmt="o")
ax.axhline(0, color=plt.rcParams["axes.edgecolor"], linewidth=1, linestyle="--")
ax.set(xlabel="θ", ylabel="difference in length");
```

```{code-cell} python
:tags: [remove-cell]
assert max(means[3:7]) < -0.4 and min(means[0], means[-1]) > 0.1
```

The posterior has the shorter sets near θ = 0, where its prior puts most of its mass, and the longer ones at the ends of the range. The test pairs are uniform over [−5, 5], so the mean difference above is an average over that range. Over a wider range the sign of the mean could change. To average over another distribution of θ, weight the pairs, here by the prior:

```{code-cell} python
weights = np.exp(-theta_test[:, 0] ** 2 / (2 * prior_variance))
print(f"mean difference over the prior {np.average(difference, weights=weights):.3f}")
```

Choose the range or the weights from the question that you ask, before you look at the differences.

## Repeat the calibration

The standard error describes the test pairs for these two fitted calibrators. Other calibration pairs give other critical values, and so other volumes. Fit both methods again on new pairs to see how much the difference changes:

```{code-cell} python
posterior_again, measurement_again = lengths(calibrate())
again = np.mean(posterior_again - measurement_again)
print(f"mean difference {mean:.3f} with the first calibration, {again:.3f} with the second")
```

```{code-cell} python
:tags: [remove-cell]
glue("change", float(abs(again - mean)))
assert again < -10 * error
```

The two results differ by {glue:text}`change:.3f`, and the standard error from the test pairs was {glue:text}`error:.3f`. If the difference between two methods is small, repeat the calibration several times and report the mean of the results with their spread.

## Other comparisons

- **At chosen values of θ.** {func}`~fabulous.power_exact` simulates new observations at each θ and gives the expected volume with an interval. With the same integer for `rng`, two methods get the same observations from a simulator that draws from `rng` alone.
- **Against one false value θ′.** `1 - calibrator.contains(np.full_like(theta_test, value), x_test).mean()` is the fraction of the test pairs whose set excludes θ′ = `value`. It estimates the probability of rejecting θ′, averaged over the test θ.
- **Over several parameters.** Give `axes` to {func}`~fabulous.power` or {func}`~fabulous.diagnose`. The guide to [coverage in many dimensions](check-coverage-in-many-dimensions.md) draws the coverage and the volume over each pair of parameters.
- **In other units.** Volume depends on the parameterization. Sets of a rate and sets of its logarithm can order two methods differently, so compare in the parameter that you report.

The theory page says which statistic has [the smallest expected volume on average](#bff-power) when the calibration is exact.
