---
file_format: mystnb
kernelspec:
  name: python3
---

# Handle nuisance parameters

A nuisance parameter ν matters to the data but not to the question, and a confidence
set for the parameters of interest θ must cover θ whatever ν is.
{doc}`../concepts/nuisances-power-priors` explains the two strategies of
`fab.Calibrator`, and {doc}`../tutorials/on-off` compares them, with a statistic that
profiles ν out. This guide sets up a calibration with a nuisance, chooses the nuisance
grid, and checks the result.

## Lay out the parameters

The calibration pairs draw θ and ν together, as the columns of one array with the
parameters of interest first, and `fit(..., theta_dim=p)` says how many columns are of
interest. With the default `nuisance="max"`, `nuisance_grid` holds the values of ν over
which the calibrator takes, at each θ, the largest critical value. The grid of
`confidence_sets` then spans θ alone.

The model below observes θ with Gaussian noise whose scale depends on ν ∈ [−1, 1],
σ(ν) = 1 + 0.5 cos(π(ν − 0.3)), largest at ν = 0.3 and smallest at ν = −0.7. The
statistic λ(x; θ) = (x − θ)² ignores ν, so its law at θ depends on ν, and its critical
value is largest where the noise is.

```{code-cell} python
import warnings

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
statistic = fab.Statistic(lambda x, theta: ((x - theta[:, :1]) ** 2)[:, 0])

calibrator = fab.Calibrator(
    statistic, levels=0.9, nuisance_grid=fab.Grid.regular([-1, 1], 9)
)
calibrator.fit(parameters, x, theta_dim=1, rng=rng)
grid = fab.Grid.regular([-5, 5], 201)
calibrator.confidence_sets(np.array([[0.0]]), grid, 0.9).intervals()[0, 0, 0]
```

The statistic receives the parameters of interest alone, the first `theta_dim` columns.
This one reads only the first column, so it also works on the (θ, ν) rows of the next
section's calibration, which keeps every column. The calibration conditions on both parameters, so its budget is that of two
({doc}`size-the-budget`): 40,000 pairs here.

## Choose the nuisance grid

The maximum over the grid is the maximum over ν only if the grid holds the values of ν
where the critical value is largest. To see where those are, calibrate on (θ, ν)
without a nuisance, leaving `theta_dim` at every column, and read the critical value
along ν at a fixed θ:

```{code-cell} python
joint = fab.Calibrator(statistic, levels=0.9).fit(parameters, x, rng=rng)
nu = np.linspace(-1, 1, 9)
print("ν:              ", nu.round(2))
at_zero = np.column_stack([np.zeros(9), nu])  # θ = 0 with each ν
print("critical value: ", joint.critical_values(at_zero, 0.9).round(2))
```

The critical value peaks inside the range, so a grid of the range's ends alone misses
the peak. The check below counts the coverage of the sets from grids of 2 to 17 points,
with 1,000 simulations at each of nine values of θ, at ν = 0.3, where the noise peaks,
and at ν = 1, an end of the range. A function that says whether each set contains its θ
is enough for `fab.coverage_exact`, with no grid of θ ({doc}`choose-a-calibrator`).

```{code-cell} python
theta_check = np.linspace(-4, 4, 9)[:, None]


def coverage_at(calibrator, nu):
    def simulate_at(theta, rng):
        return simulate(np.hstack([theta, np.full_like(theta, nu)]), rng)

    def contains(x):
        return lambda theta: statistic.paired(x, theta) <= calibrator.critical_values(
            theta, 0.9
        )

    check = fab.coverage_exact(
        contains, simulate_at, theta_check, n_rep=1_000, level=0.9, rng=1
    )
    return check.estimate.mean()


for points in [2, 3, 9, 17]:
    calibrator = fab.Calibrator(
        statistic, levels=0.9, nuisance_grid=fab.Grid.regular([-1, 1], points)
    )
    calibrator.fit(parameters, x, theta_dim=1, rng=rng)
    print(
        f"{points:2} grid points: coverage {coverage_at(calibrator, 0.3):.3f} at ν = 0.3, "
        f"{coverage_at(calibrator, 1.0):.3f} at ν = 1"
    )
```

With the ends alone, the sets at ν = 0.3 cover far below 90%. The coverage there rises
as the grid gets finer and comes within about a point of 90% once a grid point lies near
the peak; what remains is the calibration's error, not the grid's. At ν = 1, where the
noise is small, every grid over-covers: the price of the maximum, which accepts θ
whenever some ν explains the data.

A grid fine enough that the critical value changes little between neighboring points is
safe wherever the peak lies; where the critical value is largest at an end of the range,
as in {doc}`../tutorials/on-off`, the ends suffice. Check the coverage at the ν where
the critical value peaks, and between grid points near it.

## Count the cost

Each θ is evaluated at every point of the nuisance grid, so `critical_values`,
`pvalues` and `confidence_sets` cost g times what they would without a nuisance, for a
grid of g points. With q nuisances on a regular grid of g points per axis, that is gᵠ,
and the calibration budget grows tenfold with each nuisance
({doc}`size-the-budget`).

Two choices lower the cost:

- **A statistic that depends on ν less.** A profile likelihood ratio, which maximizes
  over ν at each θ, has a law that changes little with ν, so a coarse grid finds its
  maximum and its sets are smaller ({doc}`../tutorials/on-off`). For a ratio estimator
  of r(x; θ, ν), `fab.ACORE(ratio, reference=..., nuisance_reference=...)` profiles the
  ratio over a grid of ν, and `fab.BFF` averages it.
- **`nuisance="average"`.** It calibrates on θ alone, takes no grid, and costs as a
  model without a nuisance, but it covers only on average over the proposal's ν. That
  suffices when ν is itself random in the data, drawn from the distribution the proposal
  uses, and not otherwise ({doc}`../concepts/nuisances-power-priors`).
