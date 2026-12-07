---
file_format: mystnb
kernelspec:
  name: python3
---

# Check coverage in many dimensions

The coverage C(θ) of a method with three or more parameters cannot be drawn whole. This
guide estimates it over one or two parameters at a time, averaging over the others, and
draws those estimates as a corner of panels with the expected volume of the sets beside
them, so that a method that covers by drawing large sets shows as such.

## A model with three parameters

Each parameter is observed with Gaussian noise whose scale grows with its size, so the
law of the statistic ‖x − θ‖² changes across the parameter space, and a calibrator has
to learn where. The calibration budget is small for three parameters (`fit` warns), which
leaves local errors to find.

```{code-cell} python
import warnings

import numpy as np

import fabulous as fab

rng = np.random.default_rng(0)


def simulate(theta, rng):  # noise that grows with |θ| on each axis
    return theta + (0.3 + 0.2 * np.abs(theta)) * rng.standard_normal(theta.shape)


statistic = fab.Statistic(lambda x, theta: np.sum((x - theta) ** 2, axis=1))
theta = rng.uniform(-5, 5, size=(20_000, 3))
calibrator = fab.Calibrator(statistic, levels=0.9).fit(theta, simulate(theta, rng), rng=rng)
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

## Indicators and volumes on held-out pairs

Coverage needs only whether each held-out θᵢ is in the set of its xᵢ, which
`Calibrator.contains` decides without a grid. The volumes need the sets themselves, on a
grid that holds nearly all of them whole, so they are computed for fewer pairs. The grid
reaches past the calibration range, where the critical values are extrapolated, as
`confidence_sets` warns, and a few sets still touch its edge: the volumes of sets near
the edge of the range are the least reliable.

```{code-cell} python
held_out = rng.uniform(-5, 5, size=(5_000, 3))
x = simulate(held_out, rng)
covered = calibrator.contains(x, held_out, 0.9)

grid = fab.Grid.regular([[-9, 9]] * 3, 73)
with warnings.catch_warnings():  # the smallest sets span 6 cells: their volumes are rough
    warnings.filterwarnings("ignore", message=".*fewer than 10 grid spacings")
    sets = calibrator.confidence_sets(x[:300], grid, 0.9)
```

## Coverage and volume over each pair of parameters

`fab.coverage` and `fab.power` with `axes` fit on those columns of θ alone, so each
report is the coverage, or the volume, averaged over the other parameters. The diagonal
takes coverage over one parameter, and each pair takes coverage below the diagonal and
volume above it. Twenty bootstrap refits keep the build quick; the default is 100.

```{code-cell} python
line = np.linspace(-4.5, 4.5, 19)[:, None]
square = fab.Grid.regular([[-4.5, 4.5]] * 2, 13)
pairs = [(0, 1), (0, 2), (1, 2)]
options = {"level": 0.9, "n_boot": 20, "rng": 1}
coverage = [fab.coverage(covered, held_out, grid=line, axes=[i], **options) for i in range(3)]
coverage += [fab.coverage(covered, held_out, grid=square, axes=a, **options) for a in pairs]
power = [fab.power(sets, held_out[:300], grid=square, axes=a, n_boot=20, rng=1) for a in pairs]
```

```{code-cell} python
---
mystnb:
  figure:
    caption: Coverage of the 90% sets over each parameter (diagonal) and each pair (below it), and their expected volume over each pair (above it), each averaged over the parameters not shown.
  image:
    alt: A three by three corner of panels. On the diagonal, coverage curves with bands around the dashed nominal line at 0.9. Below the diagonal, grids of points in shades of indigo with a few orange rings where coverage falls below nominal. Above the diagonal, grids of points in shades of green, lighter near the center, where the noise and so the sets are smallest.
---
fab.plot.pairs(coverage, power);
```

An averaged estimate can hide a local deficit along the parameters it averages over: a
dip confined to one corner of the full space is diluted in every view of fewer
parameters. The panels say where to look; `undercovered` on a report over all the
parameters, at the points of interest, says whether the deficit is there.
