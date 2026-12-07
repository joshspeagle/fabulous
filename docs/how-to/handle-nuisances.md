---
file_format: mystnb
kernelspec:
  name: python3
---

# Handle nuisance parameters

This guide sets up a calibration whose simulator has a nuisance parameter ν, chooses the
grid of ν, checks the coverage, and counts the cost.
{doc}`../concepts/nuisances-power-priors` explains the two strategies of
`fab.Calibrator` for a nuisance, and {doc}`../tutorials/on-off` compares them on a
counting experiment.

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
({doc}`size-the-budget`); these are 40,000. The calibrations below use the gradient
boosting learner, which fits them faster than the default network, which takes most of
a minute for each ({doc}`choose-a-calibrator`).

```{code-cell} python
import numpy as np

import fabulous as fab


def sigma(nu):
    return 1 + 0.5 * np.cos(np.pi * (nu - 0.3))


def simulate(parameters, rng):  # columns θ and ν
    theta, nu = parameters[:, :1], parameters[:, 1:]
    return theta + sigma(nu) * rng.standard_normal(theta.shape)


rng = np.random.default_rng(0)
parameters = np.column_stack([rng.uniform(-5, 5, 40_000), rng.uniform(-1, 1, 40_000)])
x = simulate(parameters, rng)
statistic = fab.Statistic(lambda theta, x: ((x - theta[:, :1]) ** 2)[:, 0])

learner = fab.calibration.backends.boosting_quantile()
calibrator = fab.Calibrator(
    statistic,
    levels=0.9,
    nuisance_grid=fab.Grid.regular([-1, 1], 9),
    estimator=learner,
    random_state=rng,
)
calibrator.fit(parameters, x)
grid = fab.Grid.regular([-5, 5], 201)
calibrator.confidence_sets(grid, [[0.0]], 0.9).intervals()[0, 0, 0]
```

The output is the span of the 90% set for x = 0, built to cover θ whatever ν is, up
to the calibration's error and the nuisance grid's resolution, which the next section
checks.

## Choose and check the nuisance grid

The maximum over the grid is the maximum over ν only if a grid point lies near the
largest critical value in ν at every θ. A grid on which the critical value changes
little between neighboring points finds it wherever it lies; when the critical value is
largest at an end of ν's range at every θ, the two ends suffice. To see where it lies,
calibrate on (θ, ν) without a nuisance grid, leaving every column of interest, and read the
critical value along ν at a few values of θ. The statistic reads only the first column,
so it also accepts the (θ, ν) rows of this calibration.

```{code-cell} python
joint = fab.Calibrator(statistic, levels=0.9, estimator=learner, random_state=rng)
joint.fit(parameters, x)
nu = np.linspace(-1, 1, 9)
print("ν:          ", nu.round(2))
for theta in [-3.0, 0.0, 3.0]:
    rows = np.column_stack([np.full(9, theta), nu])
    print(f"θ = {theta:4}:  ", joint.critical_values(rows, 0.9).round(2))
```

At every θ the critical value peaks inside the range, near ν = 0.25, where the exact
value is 2.706 σ(0.25)² = 6.04, so a grid of the range's ends alone misses the peak. The
check below fits grids of 2 to 17 points and estimates their coverage at ν = 0.3, the
peak, and at ν = 1, an end of the range, with 1,000 simulations at each of nine values
of θ. The mean over the nine then has a Monte Carlo standard error of about
√(0.9 · 0.1 / 9000) ≈ 0.003. `fab.coverage_exact` takes a function that says whether a
set contains θ, so no grid of θ is needed ({doc}`choose-a-calibrator`).

```{code-cell} python
theta_check = np.linspace(-4, 4, 9)[:, None]


def coverage_at(calibrator, nu):
    def simulate_at(theta, rng):
        return simulate(np.hstack([theta, np.full_like(theta, nu)]), rng)

    def contains(x):
        return lambda theta: calibrator.contains(theta, x, 0.9)

    check = fab.coverage_exact(
        contains, simulate_at, theta_check, n_rep=1_000, level=0.9, rng=1
    )
    return check.estimate.mean()


for points in [2, 3, 9, 17]:
    calibrator = fab.Calibrator(
        statistic,
        levels=0.9,
        nuisance_grid=fab.Grid.regular([-1, 1], points),
        estimator=learner,
        random_state=rng,
    )
    calibrator.fit(parameters, x)
    print(
        f"{points:2} grid points: coverage {coverage_at(calibrator, 0.3):.3f} at ν = 0.3, "
        f"{coverage_at(calibrator, 1.0):.3f} at ν = 1"
    )
```

With the ends alone, the sets at ν = 0.3 cover far below 90%. The coverage there rises
as the grid gets finer and comes within about a percentage point of 90% once a grid
point lies near the peak. What remains is the calibration's error, not the grid's: the
learned critical value at the peak, printed above, is below the exact 6.04. At ν = 1,
the grids with a point inside the range over-cover, because the maximum accepts θ
whenever some ν explains the data. The grid of the ends alone over-covers there too,
for another reason: its maximum is the critical value at ν = 1 itself, which would give
90% exactly, but the learned one is too large at the edge of the proposal.

Check the coverage at the ν where the critical value peaks, the ν where the sets are
least likely to cover.

## Count the cost

`critical_values`, `pvalues` and `confidence_sets` evaluate the calibration's learner at
every point of the nuisance grid for each θ, so that part of their cost grows g times
for a grid of g points; the statistic is still evaluated once per pair of x and θ. With
q nuisances on a regular grid of k points per axis, g is k to the power q. The
calibration budget also grows tenfold with each nuisance ({doc}`size-the-budget`).

Two alternatives change what the calibration has to do:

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
