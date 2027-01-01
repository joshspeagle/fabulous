---
myst:
  html_meta:
    description: Calibrate over nuisance parameters, choose a grid for them and check the coverage of the sets at fixed values of the nuisances.
file_format: mystnb
kernelspec:
  name: python3
---

# Handle nuisance parameters

Pass nuisance parameters in the same simulation array as the parameters of interest. To target coverage at each parameter combination, choose a nuisance grid and check the fitted procedure at fixed nuisance values. The [on-off tutorial](../tutorials/on-off.md) compares this procedure with averaging over a nuisance proposal.

## Lay out the parameters

The calibration pairs draw θ and ν together, as the columns of one array with the
parameters of interest first. With the default `nuisance="max"`, the calibrator takes
at each θ the largest critical value over the values of ν in `nuisance_grid`, whose
dimension says how many of the last columns are nuisances, and the grid of
`confidence_sets` spans θ alone. With `nuisance="average"`, which takes no grid,
`fit(..., theta_dim=p)` says how many columns are of interest. The statistic receives the
parameters of interest alone, the first p columns.

The model below observes θ with Gaussian noise whose scale depends on ν ∈ [−1, 1],
σ(ν) = 1 + 0.5 cos(π(ν − 0.3)), largest at ν = 0.3 and smallest at ν = −0.7. The
statistic λ(x; θ) = (x − θ)² ignores ν, so its law at θ depends on ν, and its 90%
critical value, 2.706 σ(ν)², is largest at ν = 0.3. The calibration conditions on both
parameters, and the budget warning asks for 20,000 pairs for two parameters at level 0.9
({doc}`size-the-budget`); these are 40,000.

```{code-cell} python
import numpy as np

import fabulous as fab


def sigma(nu):
    return 1 + 0.5 * np.cos(np.pi * (nu - 0.3))


def simulate(parameters, rng):  # columns θ and ν
    theta, nu = parameters[:, :1], parameters[:, 1:]
    return theta + sigma(nu) * rng.standard_normal(theta.shape)


rng = np.random.default_rng(0)
parameters_calibration = np.column_stack(
    [rng.uniform(-5, 5, 40_000), rng.uniform(-1, 1, 40_000)]
)
x_calibration = simulate(parameters_calibration, rng)
statistic = fab.Statistic(lambda theta, x: ((x - theta[:, :1]) ** 2)[:, 0])

calibrator = fab.Calibrator(
    statistic,
    levels=0.9,
    nuisance_grid=fab.Grid.regular([-1, 1], 9),
    random_state=rng,
)
calibrator.fit(parameters_calibration, x_calibration)
grid = fab.Grid.regular([-5, 5], 201)
calibrator.confidence_sets(grid, [[0.0]], 0.9).intervals()[0, 0, 0]
```

The output is the span of the 90% set for x = 0, built to cover θ whatever ν is, up
to the calibration's error and the nuisance grid's resolution, which the next section
checks.

The diagnostics take the parameters of interest alone. For test pairs simulated at
`parameters_test`, with the columns θ and ν, pass the first p columns, here `[:, :1]`:

```{code-cell} python
test_rng = np.random.default_rng(1)
parameters_test = np.column_stack(
    [test_rng.uniform(-4, 4, 2_000), test_rng.uniform(-1, 1, 2_000)]
)
x_test = simulate(parameters_test, test_rng)
diagnosis = fab.diagnose(calibrator, parameters_test[:, :1], x_test, n_boot=0, rng=0)
print(diagnosis.summary())
```

This coverage is an average over the ν of the test pairs. The next section counts it at
fixed ν.

## Choose and check the nuisance grid

The maximum over the grid is the maximum over ν only if a grid point lies near the
largest critical value in ν at every θ. A coarse grid can miss it, which gives critical
values that are too low and sets that under-cover at that ν. Refine the grid until the
largest critical value at the θ of interest stops changing. A peak narrower than the
spacing can still be missed. When the critical value is largest at an end of ν's range
at every θ, the two ends suffice. To see where it lies, calibrate on (θ, ν) without a
nuisance grid, leaving every column of interest, and read the critical value along ν at
a few values of θ. The statistic reads only the first column, so it also accepts the (θ,
ν) rows of this calibration.

```{code-cell} python
joint = fab.Calibrator(statistic, levels=0.9, random_state=rng)
joint.fit(parameters_calibration, x_calibration)
nu = np.linspace(-1, 1, 9)
print("ν:       ", *(f"{value:5.2f}" for value in nu))
for theta in [-3.0, 0.0, 3.0]:
    rows = np.column_stack([np.full(9, theta), nu])
    print(f"θ = {theta:4}:", *(f"{value:5.2f}" for value in joint.critical_values(rows, 0.9)))
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

along_nu = joint.critical_values(
    np.column_stack([np.repeat([-3.0, 0.0, 3.0], 9), np.tile(nu, 3)]), 0.9
).reshape(3, 9)
glue("peak_low", float(along_nu[:, 5].min()))
glue("peak_high", float(along_nu[:, 5].max()))
assert np.all(along_nu.argmax(1) == 5)  # ν = 0.25
```

At every θ the critical value peaks inside the range, near ν = 0.25, where the exact
value is 2.706 σ(0.25)² = 6.04, so a grid of the range's ends alone misses the peak. The
check below fits grids of 2 to 17 points and estimates their coverage at ν = 0.3, the
peak, and at ν = 1, an end of the range, with 1,000 simulations at each of nine values
of θ. The mean over the nine then has a Monte Carlo standard error of about
√(0.9 · 0.1 / 9000) ≈ 0.003. `fab.coverage_exact` simulates at each (θ, ν) and asks the
calibrator whether its set contains θ, which needs no grid of θ. For a method other than a
calibrator, `theta_dim` says how many columns are of interest.

```{code-cell} python
def coverage_at(calibrator, nu):
    points = np.column_stack([np.linspace(-4, 4, 9), np.full(9, nu)])
    check = fab.coverage_exact(calibrator, simulate, points, n_rep=1_000, rng=1)
    return check.estimate.mean()


coverage = {}
for points in [2, 3, 9, 17]:
    calibrator = fab.Calibrator(
        statistic,
        levels=0.9,
        nuisance_grid=fab.Grid.regular([-1, 1], points),
        random_state=rng,
    )
    calibrator.fit(parameters_calibration, x_calibration)
    peak, end = coverage_at(calibrator, 0.3), coverage_at(calibrator, 1.0)
    coverage[points] = peak, end
    print(f"{points:2} grid points: coverage {peak:.3f} at ν = 0.3, {end:.3f} at ν = 1")
```

```{code-cell} python
:tags: [remove-cell]
glue("peak_2", float(coverage[2][0]))
glue("end_2", float(coverage[2][1]))
assert coverage[2][0] < 0.7 and coverage[2][0] < coverage[3][0]
assert coverage[3][0] < min(coverage[9][0], coverage[17][0])
assert min(coverage[points][1] for points in [3, 9, 17]) > 0.95
```

With the ends alone, the sets at ν = 0.3 cover {glue:text}`peak_2:.1%`. The coverage there
rises with three points, and further with nine and 17, which have a point near the peak. What
remains is the calibration's error: the learned critical values at ν = 0.25, printed above, lie between
{glue:text}`peak_low:.2f` and {glue:text}`peak_high:.2f`, against the exact 6.04. At ν = 1,
the grids with a point inside the range over-cover, because the maximum accepts θ
whenever some ν explains the data. The exact critical
values at the two ends of the range are equal, so with the ends alone the exact maximum would
give 90% at ν = 1. The learned one gives {glue:text}`end_2:.1%`, and the difference is its error
at the edges of the proposal.

Check the coverage at the ν where the critical value peaks, the ν where the sets are
least likely to cover.

(nuisance-wider-range)=
## Draw ν from a wider range than the grid

A learned critical value is least accurate at the edges of the proposal. When the largest
critical value lies at an end of ν's range, the maximum takes it from an edge. If your
simulator runs beyond that range, draw the calibration ν from a range about 10% wider at each
end, and keep the nuisance grid as it is:

```python
low, high = 0.6, 1.4  # the range of ν, which the nuisance grid spans
margin = 0.1 * (high - low)
nu_calibration = rng.uniform(low - margin, high + margin, 20_000)
```

This reduces the undercoverage and does not remove it. The table gives the worst coverage of
90% sets in the counting experiment of the {doc}`on-off tutorial <../tutorials/on-off>`, with
the likelihood ratio at a fixed background and 20,000 calibration pairs. Each number is a mean
over 30 calibration sets, and exact critical values give 0.912.

| ν drawn from | `"quantile"` | `"pvalue"` |
| --- | --- | --- |
| [0.6, 1.4], the range of the grid | 0.882 | 0.850 |
| [0.52, 1.48], 10% wider at each end | 0.889 | 0.882 |
| [0.4, 1.6], 25% wider at each end | 0.887 | 0.871 |

With `"quantile"` the gain is small: with the range that is 10% wider, the worst coverage rose in
15 of the 30 sets, fell in 10 and did not change in 5. A much wider range leaves fewer pairs near
the grid. With each of these ranges the worst coverage lay at an end of the grid, so check the
coverage there.

## Count the cost

`critical_values`, `pvalues` and `confidence_sets` evaluate the calibration's learner at
every point of the nuisance grid for each θ, so that part of their cost grows g times
for a grid of g points. With q nuisances on a regular grid of k points per axis, g is k to
the power q. The calibration budget also grows tenfold with each nuisance ({doc}`size-the-budget`).

(discrete-cost)=
The nuisance grid adds no evaluations of the statistic, which is evaluated once per pair of x
and θ. A statistic with `discrete=True` costs more with `"quantile"`, `"quantile_conformal"`
and `"pvalue"`. These methods place the critical value among the values that the statistic can
take at θ, so they also evaluate it at every distinct calibration observation for each θ. With
75 distinct observations, a set on 101 values of θ takes 101 evaluations for its own
observation and 75 · 101 = 7,575 more. The methods `"marginal_conformal"` and `"partition"`
need the 101 alone.

Two alternatives change what the calibration has to do with ν:

- **A statistic that depends on ν less.** The profile likelihood ratio, which maximizes
  over ν at each θ, has a law that changes little with ν, so the maximum over ν raises
  its critical value little, and its sets are smaller ({doc}`../tutorials/on-off`). For
  a ratio estimator r̂(x; θ, ν), `fab.ACORE(ratio, reference=..., nuisance_reference=...)`
  profiles the ratio over a grid of ν, with a reference of (θ′, ν′) points, at the cost
  of one ratio evaluation per point of that grid for each pair.
- **`nuisance="average"`.** It calibrates on θ alone, takes no grid, and costs as much
  as a model without a nuisance. Its sets cover at every ν when the statistic's law at
  θ does not depend on ν, and otherwise only on average over the proposal's ν given θ
  ({doc}`../concepts/nuisances-power-priors`).
