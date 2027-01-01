---
myst:
  html_meta:
    description: Check the coverage and the expected volume of confidence sets for three or more parameters with pairwise plots over one or two at a time.
file_format: mystnb
kernelspec:
  name: python3
---

# Check coverage in many dimensions

When a model has more than two parameters, inspect coverage over one or two coordinates at a time. Each panel averages over the omitted coordinates in the diagnostic sample. Compare coverage with expected set volume to see where a method produces large regions.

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


statistic = fab.Statistic(lambda theta, x: np.sum((x - theta) ** 2, axis=1))
theta_calibration = rng.uniform(-5, 5, size=(20_000, 3))
x_calibration = simulate(theta_calibration, rng)
calibrator = fab.Calibrator(statistic, levels=0.9, random_state=rng)
calibrator.fit(theta_calibration, x_calibration);
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

## Indicators and volumes on test pairs

Coverage needs only whether each test θᵢ is in the set of its xᵢ, which
`Calibrator.contains` decides without a grid. The volumes need the sets themselves. Here they
are on a grid that holds nearly all of them whole, so they are computed for fewer pairs. The grid
reaches past the calibration range, where the critical values are extrapolated, as
`confidence_sets` warns, and a few sets still touch its edge: the volumes of sets near
the edge of the range are the least reliable. For four or more parameters, take the volumes
from [draws in the sets](#beyond-draws).

```{code-cell} python
theta_test = rng.uniform(-5, 5, size=(5_000, 3))
x_test = simulate(theta_test, rng)
covered = calibrator.contains(theta_test, x_test, 0.9)

grid = fab.Grid.regular([[-9, 9]] * 3, 49)
with warnings.catch_warnings():  # the smallest sets span few cells: their volumes are rough
    warnings.filterwarnings("ignore", message=".*fewer than 10 grid spacings")
    sets = calibrator.confidence_sets(grid, x_test[:300], 0.9)
```

## Coverage and volume over each parameter and each pair

`fab.coverage` and `fab.power` with `axes` estimate each over the parameters named,
averaged over the others, and `fab.plot.pairs` places each report in its panel. The colors of
the coverage are centered on the nominal level, and a ring marks a point whose band excludes
it. The bands of the coverage come from 100 bootstrap refits by default, and a 95% band needs
at least 39. The panels draw no band for the volumes, so `n_boot=0` leaves out their refits.

```{code-cell} python
line = np.linspace(-4.5, 4.5, 19)[:, None]
square = fab.Grid.regular([[-4.5, 4.5]] * 2, 13)
pairs = [(0, 1), (0, 2), (1, 2)]
options = {"level": 0.9, "rng": 1}
reports = [fab.coverage(covered, theta_test, grid=line, axes=[i], **options) for i in range(3)]
reports += [fab.coverage(covered, theta_test, grid=square, axes=a, **options) for a in pairs]
volume = {"n_boot": 0, "rng": 1}
reports += [fab.power(sets, theta_test[:300], grid=line, axes=[i], **volume) for i in range(3)]
reports += [fab.power(sets, theta_test[:300], grid=square, axes=a, **volume) for a in pairs]
```

```{code-cell} python
---
mystnb:
  figure:
    caption: Coverage of the 90% sets over each parameter (diagonal) and each pair (below it), and their expected volume over each pair (above it) and each parameter (bottom row), each averaged over the parameters not shown.
  image:
    alt: Four rows of three panels. On the diagonal, coverage curves with bands, and the intervals of ten cells, around the dashed nominal line at 0.9. Below the diagonal, grids of points, mostly gray, the color of the nominal level, some tending to orange, for lower coverage, or to indigo, for higher. Above the diagonal, grids of points in shades of green, fainter near the center, where the noise and so the sets are smallest. In the bottom row, a green curve of the volume over each parameter, lowest near zero.
---
fab.plot.pairs(reports);
```

A dip confined to one corner of the full space is diluted in every view of fewer
parameters. A report over all the parameters keeps it: `pvalue` tests that the coverage is at
least nominal at every θ, in cells of each parameter and of all three together, and
`undercovered` lists the test θ whose band lies below the nominal level. A small p-value is
evidence of a deficit, and the list and the panels show where to look for it. A large p-value
does not exclude a deficit, above all one in a small corner of the space.

```{code-cell} python
report = fab.coverage(covered, theta_test, **options)
print(report.summary())
```

`fab.diagnose(calibrator, theta_test, x_test)` gives this report together with the expected
coverage and the critical values. With `axes=[0, 1]` its local coverage is estimated and drawn
over those two parameters. Its first line and its p-value are of all three for any `axes`.
