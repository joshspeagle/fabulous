---
myst:
  html_meta:
    description: Write confidence sets, p-values and reports to a file, read them back without the calibrator, and turn them into pandas or xarray tables.
file_format: mystnb
kernelspec:
  name: python3
---

# Save results and make tables of them

Confidence sets, p-values and reports have three methods for use outside Fabulous:

- `save` writes a file that `fab.load` reads.
- `to_frame` gives a pandas data frame.
- `to_xarray` gives an xarray array with named dimensions, for sets and p-values on a grid.

pandas and xarray are optional. Install the ones you need:

```bash
python -m pip install pandas xarray
```

The example measures the position of a source, east and north of a reference point, with unit noise. It calibrates p-values and builds sets at two levels for two observations:

```{code-cell} python
import numpy as np

import fabulous as fab

model = fab.examples.GaussianMean(2)  # no training pairs: its posterior is exact
theta_calibration = model.prior.sample(10_000, rng=0)
x_calibration = model.simulate(theta_calibration, rng=1)
calibrator = fab.Calibrator(model.posterior, method="partition", levels=0.95, random_state=2)
calibrator.fit(theta_calibration, x_calibration)

grid = fab.Grid.regular([[-6, 6], [-5, 5]], [121, 101], names=["east", "north"])
pvalues = calibrator.pvalues(grid, [[0.5, 1.0], [-1.0, 0.0]])
sets = pvalues.sets([0.68, 0.95])
sets
```

At the end of a notebook cell, a result shows a small table. For sets it has the volume of each set and its range in each parameter. The table stops after ten rows.

## Save and load

```{code-cell} python
sets.save("sets.npz")
loaded = fab.load("sets.npz")
loaded
```

`fab.load` returns the class that was saved. The file holds the masks, the levels and the grid, with its names, weights and support. If the sets came from p-values, it holds these too, so `loaded.pvalues.sets(level)` gives sets at another level. The file of a `SampledSets` holds the members, volumes and intervals in place of masks and a grid.

The file does not hold the calibrator or the observations. Loaded sets therefore refuse `contains`, which evaluates the calibrator at θ:

```{code-cell} python
try:
    loaded.contains([[0.5, 1.03], [-1.0, 0.02]])
except TypeError as error:
    print(error)
```

To test values of θ later, keep the fitted calibrator with `pickle`, and call `Calibrator.contains`. A pickle can run code when it is opened, so open only pickles that you trust. A file of `save` holds plain NumPy arrays, and `fab.load` runs no code from it.

To save a `Diagnosis` of `fab.diagnose`, save its reports, which are in `coverage`, `power` and `expected_coverage`. Keep the text of `diagnosis.summary()` and the number `diagnosis.pvalue()` too. The mean volume of the sets is in the summary and in no report. The p-value of the `Diagnosis` differs from those of its reports in two cases. With several levels, it is the smallest p-value over the levels times their number. With `axes`, it tests all the parameters, and a report tests its own parameters alone.

## Work in pandas

The data frame of a `ConfidenceSets` has one row for each grid point in each set. Its columns have the parameter names of the grid. A grid without names takes the column names of the θ that the calibrator was fitted on, if that was a data frame. A point in both the 68% and the 95% set has two rows:

```{code-cell} python
frame = sets.to_frame()
frame.head(3)
```

Group the rows by observation and level to summarize each set. Here are the lowest and highest grid point on the east axis:

```{code-cell} python
frame.groupby(["observation", "level"])["east"].agg(["min", "max"])
```

These are grid points. `sets.intervals()` adds half a grid spacing at each end, up to the bounds of the grid. An empty set has no row, and `sets.empty` finds it.

The data frame of a `PValues` has one row for each observation and grid point. That of a coverage or power report has one row for each θ, with the estimate and its band, and that of an `ExpectedCoverageReport` has one for each level. That of a `SampledSets` has one row for each sampled member. This is the table of a coverage report:

```{code-cell} python
theta_test = model.prior.sample(2_000, rng=3)
x_test = model.simulate(theta_test, rng=4)
east = fab.Grid.regular([-3, 3], 25, names=["east"])
report = calibrator.coverage(theta_test, x_test, 0.95, axes=[0], grid=east, rng=5)
report.to_frame().head(3)
```

Every row holds its level, so `pandas.concat` joins the tables of several reports.

## Work in xarray

On a regular grid, the array of a `ConfidenceSets` has a dimension for each parameter:

```{code-cell} python
masks = sets.to_xarray()
dict(masks.sizes)
```

Select by value, and reduce by name. The levels and the parameters are floating-point numbers, so `method="nearest"` finds a value that differs in its last digit. This is the range of the first 95% set on the east axis, over all values of north:

```{code-cell} python
first = masks.sel(observation=0, level=0.95, method="nearest").any("north")
print(first["east"].values[first][[0, -1]])
```

On any other grid, the parameters are coordinates of one dimension, `point`. The array shares the memory of the sets and is read-only, so copy it before you change it.

## Work in parts

`to_xarray` holds every grid point in one byte per set. `to_frame` needs 8 bytes for each column of each row. For many observations on a large grid, make the data frames of parts and join their summaries.

In a table or an array, `observation` counts from 0 within the object that made it. Add the start of each part before you join them:

```{code-cell} python
import pandas as pd

summaries = []
for start in range(0, len(sets), 100):
    part = sets[start : start + 100].to_frame()
    part["observation"] += start
    summaries.append(part.groupby(["observation", "level"])["east"].agg(["min", "max"]))
pd.concat(summaries)
```
