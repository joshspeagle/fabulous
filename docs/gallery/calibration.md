---
myst:
  html_meta:
    description: What good and bad calibration look like in the diagnostic plots of fabulous, what each pattern says about the sets, and what to do about it.
file_format: mystnb
kernelspec:
  name: python3
---

# Plots of good and bad calibration

`fab.diagnose` draws the diagnostics of a calibrator in one figure. This page starts with the figure
of a good calibration. Each section after it shows one pattern in a calibration plot, what the
pattern says about the sets and what to do about it.
[The plots of fabulous](plots.md) shows every plot of the package.

(calibration-diagnosis)=
## Start with the diagnosis

The noise of this model grows with the distance of θ from zero. The test statistic is the distance
|x − θ|, whose law therefore depends on θ. The calibrator learns the critical value of the 90% sets
as a function of θ, like that of the [quickstart](../quickstart.md). The test pairs calibrated none
of the methods on this page.

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

import fabulous as fab

rng = np.random.default_rng(0)


def simulate(theta, rng):
    return theta + (0.3 + 0.3 * np.abs(theta)) * rng.standard_normal(theta.shape)


statistic = fab.Statistic(lambda theta, x: np.abs(x - theta)[:, 0])
theta_calibration = rng.uniform(-3, 3, size=(20_000, 1))
x_calibration = simulate(theta_calibration, rng)
theta_test = rng.uniform(-3, 3, size=(3_000, 1))
x_test = simulate(theta_test, rng)
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

# text of 12 points stays legible at the width of a phone
plt.rcParams.update(fab.plot.style("light") | {"font.size": 12})
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The diagnosis of 90% sets whose critical value is learned as a function of θ.
  image:
    alt: Three panels under a line of text. In the first, the coverage over θ and its band stay near the dashed line at 0.9. In the second, the expected coverage is one point on the diagonal. In the third, the critical value is a V-shaped curve along the upper edge of the pink points of the statistic.
---
calibrator = fab.Calibrator(statistic, levels=0.9, random_state=1)
calibrator.fit(theta_calibration, x_calibration)
diagnosis = fab.diagnose(calibrator, theta_test, x_test, rng=1)
diagnosis.plot();
```

```{code-cell} python
:tags: [remove-cell]
assert diagnosis.pvalue() > 0.05
```

The first panel shows the coverage at each θ, the second the coverage averaged over the test pairs,
and the third the critical value over the statistics. In every figure of this page, orange marks
an estimate whose interval or band lies below the nominal level. A few such marks appear for many
valid methods, so read the p-value above the panels first. It tests whether the coverage is below
nominal at any θ.

| What you see | What it means | What to do |
| --- | --- | --- |
| [Everything within the band or near nominal](#calibration-diagnosis) | The test pairs show no shortfall. | Use the sets. More test pairs can show a smaller shortfall. |
| [Expected coverage below the band](#calibration-expected) | The sets are too small on average. | Calibrate them. |
| [P-values whose curves differ by region](#calibration-regions) | The coverage depends on θ. | Learn the critical value as a function of θ. |
| [Local coverage that crosses the nominal line](#calibration-local) | The sets are too large at some θ and too small at others. | Look at the critical values there. |
| [Points split unevenly by the critical value](#calibration-critical) | The critical value does not follow the statistic. | Add pairs or change the learner. |
| [Coverage that falls at the ends of the range](#calibration-range) | The calibration pairs do not cover those θ. | Calibrate on a wider range. |
| [P-values with jagged curves above the band](#calibration-discrete) | The statistic is discrete. | Counts need no change. |
| [Orange points with rings on a map](#plots-map) | Coverage is below nominal in that part of two parameters. | Calibrate, or add pairs there. |
| [Nominal coverage beside a large volume](#plots-volume) | The method is valid and has little power. | Improve the model or the statistic. |

(calibration-expected)=
## Expected coverage away from zero

`fab.expected_coverage` gives the fraction of the test pairs covered at each level. With
`difference=True` its plot shows that fraction minus the nominal level, and several methods go on
one axis. Two of the three methods here assume a constant noise in place of a calibration. One value
is lower than the noise at most θ, and the other is higher.

The curves need sets at many levels, which come from p-values. The methods `"pvalue"`,
`"marginal_conformal"` and `"partition"` of `fab.Calibrator` give them, and `"pvalue"` is the default
without `levels`. A calibrator with `levels=0.9`, as above, learns the critical value at that level
alone.

```{code-cell} python
---
mystnb:
  figure:
    caption: The expected coverage minus the nominal level of three methods. The solid lines are the 95% band of a method of nominal coverage.
  image:
    alt: Three curves over the nominal level. The calibrated one stays within a narrow oval band about zero. The one of the noise set too low lies far below it, with orange marks. The one of the noise set too high rises above it.
---
every_level = fab.Calibrator(statistic, random_state=1).fit(theta_calibration, x_calibration)
distance = np.abs(x_test - theta_test)[:, 0]
levels = np.arange(1, 20) / 20
pvalues = {
    "calibrated": every_level.pvalues_at(theta_test, x_test),
    "noise too high": 2 * norm.sf(distance / 1.5),
    "noise too low": 2 * norm.sf(distance / 0.4),
}
ax = None
for name, each in pvalues.items():
    covered = each[:, None] > 1 - levels  # the set of level 1 − α holds θ when p > α
    report = fab.expected_coverage(covered, theta_test, levels=levels)
    ax = report.plot(difference=True, ax=ax, label=name)
```

**What it shows.** Below the band, the sets hold the true θ less often than they claim. Above it,
they are larger than they need to be. The band allows for all the levels at once, so a
method of nominal coverage has a point outside it in at most 5% of samples.

**What to do.** Calibrate the sets with `fab.Calibrator`, on pairs that did not train the model. If
sets that are already calibrated lie below the band, check that the test pairs come from the same
simulator and that their θ lie within the calibration range. A curve within the band is no evidence
that each θ is covered, since the shortfall at one θ can cancel the excess at another.

(calibration-regions)=
## P-values that differ between regions of θ

`Calibrator.pvalues_at` gives the p-value of the true θ for each test pair. If the calibration is
right, these p-values are uniform on (0, 1) in every region of θ. `fab.plot.pvalues_at` compares
them with the uniform law, one curve for each region. It needs one of the three methods that give
p-values. The method `"marginal_conformal"` uses one cutoff for every θ, which is a mistake for this
model.

```{code-cell} python
---
mystnb:
  figure:
    caption: The coverage minus the nominal level, from the p-values at the true θ, for the pairs in three ranges of θ. Left, critical values learned at each θ. Right, one cutoff for every θ.
  image:
    alt: Two panels of one scale. On the left, three curves stay within an oval band about zero. On the right, only the curve of the central range rises far above the band, and those of the two outer ranges fall below it, with orange marks.
---
one_cutoff = fab.Calibrator(statistic, method="marginal_conformal")
one_cutoff.fit(theta_calibration, x_calibration)
calibrators = {"learned at each θ": every_level, "one cutoff": one_cutoff}


def share_legend(fig, axes):
    # the legend of the last panel, for all of them and outside the data
    legend = axes[-1].get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    fig.legend(legend.legend_handles, labels, loc="outside lower center", ncols=2)
    for ax in axes:
        ax.get_legend().remove()
        ax.label_outer()


fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.8), sharex=True, sharey=True, layout="constrained")
axes[0].set_xticks([0, 0.5, 1])
for ax, (name, each) in zip(axes, calibrators.items(), strict=True):
    fab.plot.pvalues_at(each.pvalues_at(theta_test, x_test), theta_test, ax=ax).set_title(name)
share_legend(fig, axes)
```

**What it shows.** One cutoff covers too often where the noise is low and too rarely where it is
high. Averaged over all θ, its coverage is close to nominal: {glue:text}`average:.3f` at level 0.9.

**What to do.** Use a method that learns the critical value as a function of θ: `"pvalue"`, or
`"quantile"` with `levels`. If the curves of `"pvalue"` differ between regions, add calibration pairs
in the regions that leave the band, or choose a statistic whose law changes less with θ, such as the
distance divided by an estimate of the noise. For `"quantile"`, which gives no p-values, compare the
regions by the local coverage of the next section.

```{code-cell} python
:tags: [remove-cell]
single = one_cutoff.contains(theta_test, x_test, 0.9)
glue("average", float(single.mean()))
assert abs(single.mean() - 0.9) < 0.025
```

(calibration-local)=
## Local coverage that crosses the nominal level

`Calibrator.coverage` estimates the coverage at each θ, at one level. The squares are the fractions
covered in cells of θ, with exact intervals.

```{code-cell} python
---
mystnb:
  figure:
    caption: The local coverage of the 90% sets of the two calibrators.
  image:
    alt: Two curves with bands over θ around a dashed line at 0.9. The curve of the learned critical values stays near the line. The curve of the single cutoff is near 1 in the middle and falls far below the line at both ends, with orange marks.
---
line = np.linspace(-3, 3, 41)[:, None]
ax, tests = None, {}
for (name, each), color in zip(calibrators.items(), ["frequentist", "other"], strict=True):
    report = each.coverage(theta_test, x_test, 0.9, grid=line, rng=1)
    tests[name] = report.pvalue()
    ax = report.plot(ax=ax, label=name, color=color)
for name, p in tests.items():
    print(f"{name}: p = {p:.2g}")
```

**What it shows.** The curve locates the shortfall, and the p-value of `report.pvalue()`, printed
above, tests whether there is one at any θ.

**What to do.** With a small p-value, look at the critical values where the curve is low, as in the
next section. With a large one, the test found no shortfall. It can miss one that is shallow or narrow,
and more test pairs make it more sensitive.

```{code-cell} python
:tags: [remove-cell]
assert tests["one cutoff"] < 1e-3 and tests["learned at each θ"] > 0.01
```

(calibration-critical)=
## A critical value that does not follow the statistics

`fab.plot.critical_values` draws the critical value over the statistics of the test pairs. At level
0.9, a tenth of the points should lie above the curve at every θ.

```{code-cell} python
---
mystnb:
  figure:
    caption: The critical values of the 90% sets over the statistics of the test pairs.
  image:
    alt: Two panels of pink points whose spread is lowest at θ = 0 and grows toward both ends. On the left, the critical value is a V-shaped curve that follows the upper edge of the points. On the right it is a flat line, above nearly all the points in the middle and below many at the ends.
---
fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.2), sharey=True, layout="constrained")
for ax, (name, each) in zip(axes, calibrators.items(), strict=True):
    fab.plot.critical_values(each, theta_test, x_test, level=0.9, ax=ax).set_title(name)
share_legend(fig, axes)
```

**What it shows.** The flat line has no points above it near θ = 0 and many at the ends, which causes
the coverage in the previous figure.

**What to do.** Look for the θ where the share of points above the curve departs from α. A smooth
learner is wrong near a jump in the noise. There, simulate more calibration pairs or use a learner
that follows sharper changes. One is `fab.calibration.backends.boosting_quantile()`, given as
`estimator=`, which needs a calibrator with `levels=`.

(calibration-range)=
## Coverage that falls outside the calibration range

This calibrator learns from pairs with θ between −2 and 2 alone, and the test pairs reach from −3 to
3.

```{code-cell} python
---
mystnb:
  figure:
    caption: The local coverage of 90% sets calibrated on θ between −2 and 2. The dotted lines mark the ends of that range.
  image:
    alt: A curve with a band over θ from −3 to 3. Between two dotted lines at −2 and 2 it is near the dashed line at 0.9. Beyond them it falls below, with orange marks.
---
inside = np.abs(theta_calibration[:, 0]) < 2
narrow = fab.Calibrator(statistic, random_state=1)
narrow.fit(theta_calibration[inside], x_calibration[inside])
report = narrow.coverage(theta_test, x_test, 0.9, grid=line, rng=1)
ax = report.plot()
ax.set_ylim(0.4, 1)
for end in (-2, 2):
    ax.axvline(end, linestyle=":", color=plt.rcParams["axes.edgecolor"])
```

```{code-cell} python
:tags: [remove-cell]
beyond = np.abs(line[:, 0]) > 2
assert report.pvalue() < 1e-3
assert report.estimate[beyond].mean() < 0.85 < report.estimate[~beyond].mean()
```

**What it shows.** Beyond the calibration pairs the critical value is an extrapolation, and here the
noise goes on growing. `fabulous` warns with a `CalibrationWarning` when it is asked for sets there.

**What to do.** Draw the calibration θ from a range that is wider than every θ for which you want a
set. Pairs near the ends of a range have neighbors on one side only, so leave a margin.

(calibration-discrete)=
## P-values above the band

The observation of this model is a count, so the statistic takes few values. The p-values are
exact, from the model's law, and the test is valid at every θ. No cutoff gives exactly the
nominal coverage, so the sets cover more often than nominal. The randomized p-value is drawn
uniformly between the p-value of the observed statistic and that of the next larger value.

```{code-cell} python
---
mystnb:
  figure:
    caption: The exact p-values at the true signal θ of a counting experiment, for three ranges of θ. Left, as they are. Right, randomized.
  image:
    alt: Two panels of one scale. On the left, three jagged curves lie above zero, in large part above the oval band, and none falls below it. On the right, the curves stay near zero, within the band.
---
counting = fab.examples.Counting(signal=1.0, background=0.5)
signal = counting.prior.sample(3_000, rng=rng)
t = counting.evaluate(signal, counting.simulate(signal, rng=rng))
law = counting.law(signal)
exact = law.sf(t)  # P(Λ ≥ t) at the true signal
atom = exact + law.cdf(t) - 1  # P(Λ = t)
randomized = exact - rng.uniform(size=len(t)) * atom

fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.6), sharex=True, sharey=True, layout="constrained")
axes[0].set_xticks([0, 0.5, 1])
titles = {"as they are": exact, "randomized": randomized}
for ax, (name, each) in zip(axes, titles.items(), strict=True):
    fab.plot.pvalues_at(np.clip(each, 0, 1), signal, ax=ax).set_title(name)
share_legend(fig, axes)
```

**What it shows.** Curves above the band mean sets that cover more often than nominal. For a
discrete statistic this is expected, and it is no fault of the calibration.

**What to do.** Counts need no change. To check the calibration itself, draw randomized p-values too.
`Calibrator.pvalues_at` gives them with `randomize=True` for the methods `"marginal_conformal"` and
`"partition"`. For a continuous statistic, curves above the band mean that the sets are larger than
needed. A cutoff that is too high is one cause, and `nuisance="max"`, which is conservative by
design, is another.
