# Nuisance parameters without a grid (#110)

With `nuisance="max"`, the critical value at θ is ĉ(θ) = max over ν of ĉ(θ, ν), and the p-value is p̂(x; θ) = max over ν
of p̂(x; θ, ν). The maximum is taken over a regular grid of ν with k points per axis, so k^q points for q nuisances. A
missed maximum lowers coverage. Does a search find the maximum with fewer evaluations of the learned function?

## Protocol
Written on 2026-12-31 before any run on the seeds of the experiment. Pilot runs on seeds 900 and 901 of the Gaussian
cases served to find errors, to measure times and to choose the local step, the starts and the budgets. They suggested
that a search misses less than a grid at q = 3, that the misses are smaller for `"pvalue"`, and that a search fails when
all its starts lie at the lower of two maxima. An alternative local step, uniform proposals in shrinking boxes, was
dropped after the pilot.

**Two errors.** The *search error* is the difference between the maximum that a method finds and the maximum of the same
learned function. The *learning error* is the difference between the learned function and the exact critical value. The
criterion concerns the search error. The learning error is reported beside it.

**Cases** (`cases.py`), at level 0.9 with 10,000 calibration pairs and ν uniform on [−1, 1]^q, q = 2 and 3. The model is
x = θ + σ(θ, ν) ε with ε ~ N(0, 1), and the statistic (x − θ)² ignores ν. Its exact critical value is 2.706 σ(θ, ν)².
- `inside`: σ has one maximum of 1.5 inside the box, at a point that moves with θ.
- `edge`: σ is largest at the end of the first nuisance's range, and inside the range of the others.
- `two`: σ has two maxima in opposite parts of the box, of nearly equal height. Which one is larger changes along θ.
- `flat`: σ = 1.5 everywhere. All variation of ĉ in ν is learning error. This control is outside the criterion.
- `onoff`: the package's `OnOff` with the likelihood ratio at a fixed background, q = 1, outside the criterion as assigned.
- `edge-wider`: `edge` calibrated on a range of ν 10% wider at each end, as the guide advises. Outside the criterion.

The package asks for 200,000 and 2,000,000 pairs at q = 2 and 3, so the learned functions are poor here on purpose.

**Methods** (`search.py`), each with at most 625 evaluations of the learned function per θ, a 25 × 25 grid.
- *grid*: 25 points per axis at q = 2 and 8 at q = 3 (512 points), with the ends of the range.
- *points*: 625 scrambled Sobol points. *points, clipped*: the same for a box 10% wider at each end, clipped to the box,
  so that some points lie on its faces.
- *refine 1*: a grid of 11 or 6 points per axis, then the local step from its best point. *refine 4*: from its best four.
- *search*: 128 clipped Sobol points, then the local step from the best four.
- The local step tries ±h along q random orthogonal directions. A start moves to its best trial if that is larger, and
  otherwise halves h. h begins at 0.2 of the range in *search*, and at the grid's spacing in *refine*.

Smaller budgets (225, and 100 in the test of gradients) use the largest power of 2 up to a quarter of the budget for the
Sobol points. At q = 1 the budget is 25. Grids of 9 and 15 per axis are run whatever they cost.

**Functions.** `"quantile"`: ĉ(θ, ν), which does not depend on x. `"pvalue"`, cutoffs: ĉ(θ, ν) by bisection of the learned
survival function, also free of x. Since p̂ decreases in the statistic, max p̂ > α exactly where the statistic is below
max ĉ. `"pvalue"`, at x: max of p̂(x; θ, ν) searched anew for each pair of x and θ.

**Reference.** The largest of three results: a regular grid of 201² or 61³ points, and two independent searches with
8,192 points and 64 starts of 60 steps each. If any method finds more, its value replaces the reference at that θ. The
difference between the two searches is reported as the floor of what can be measured.

**Measures**, at 21 values of θ in the inner 90% of the range. Coverage is exact, at the ν with the largest exact critical
value. The loss at θ is the coverage with the reference less the coverage with the method. For p-values at x it is the
probability that the reference accepts θ and the method rejects it, from 40 values of the statistic below the reference's
cutoff, with a resolution of 0.0005 up to a loss of 0.015. The *worst loss* of a fit is the largest over θ, averaged over
4 repeats of the random methods (2 for p-values at x). `onoff` uses the least exact coverage over 41 values of ν.

**Criterion 1**, assigned. For a method, in every case of `inside`, `edge` and `two` at q = 2 and 3 and for each of the
three functions, the one-sided 95% upper limit of the mean worst loss (t with 4 degrees of freedom, five fits) is below
0.005. The guarantee is local in θ, so the worst θ counts. The size 0.005 is a third to a half of the spread of the worst
coverage between calibration sets (0.009 to 0.016 in the experiment of 2026-12-30 on `OnOff`), so a smaller loss is not
seen in use.
**Criterion 2.** A search is worth its code if it passes criterion 1 where the grid of equal cost fails in at least one
case, and if its mean worst loss for `"quantile"` at q = 3 is lower than that of *points, clipped* by more than two
standard errors of the paired difference.
**Criterion 3.** A better maximum enlarges the sets. The mean length of the sets with the method, relative to a grid of 9
per axis, is at most 1.05 in every case. Statistics are preferred for differences of 5% to 10%.

**Decision.** Offer a search if one meets all three. Of several, take the one with the lowest mean worst loss for
`"quantile"` at q = 3. Otherwise keep the grid alone.

**Gradients (#111).** On `two` at q = 3, *climb* starts from the same Sobol points and moves the best eight along the
gradient, with the same halving of h. A value with its gradient counts as three evaluations, and also as one, to bound
the gain. Compared with *search* at 100, 225 and 625 evaluations.

**Seeds and stopping.** The calibration seed is (110, case, q, seed) with seeds 0 to 4, shared by `edge` and `edge-wider`.
The methods' seed is (110, seed, repeat). Every fit is run once and none is added. If the CPU time reaches three hours,
`edge-wider` is cut first, then `flat`. **Cut to fit the time**: levels other than 0.9, other numbers of pairs, q above 3
and more than one parameter of interest.

## Results
Commit c479be6, 110 fits, none failed, 50 minutes of CPU after 20 of pilots, no departure from the protocol. Python 3.13.18,
NumPy 2.6.0, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.16.0. The reference's two searches differ by at most 0.00004 in
coverage. Tables are in `analyze.out`, checks in `check.out`. Errors are standard errors over five fits.

**Criterion 1.** Cases passed of six, with the largest upper limit in parentheses. The limit has to be below 0.005.

| Method, at most 625 evaluations | `"quantile"` | `"pvalue"`, cutoffs | `"pvalue"`, at x | Verdict |
|---|---|---|---|---|
| grid | 2 (0.0178) | 6 (0.0038) | 6 (0.0038) | **fail** |
| points | 1 (0.0488) | 4 (0.0090) | 4 (0.0097) | **fail** |
| points, clipped | 2 (0.0181) | 5 (0.0051) | 6 (0.0045) | **fail** |
| refine 1 | 4 (0.0078) | 5 (0.0078) | 5 (0.0079) | **fail** |
| refine 4 | 6 (0.0030) | 6 (0.0020) | 6 (0.0019) | pass |
| search | 4 (0.0137) | 6 (0.0005) | 6 (0.0000) | **fail** |

Mean worst loss for `"quantile"`. The last two grids cost 81 and 225 evaluations at q = 2, and 729 and 3,375 at q = 3.

| Case | grid | points, clipped | refine 1 | refine 4 | search | 9 per axis | 15 per axis |
|---|---|---|---|---|---|---|---|
| inside, q = 2 | 0.0036 ± 0.0002 | 0.0044 ± 0.0001 | 0.0010 ± 0.0003 | 0.0001 ± 0.0000 | 0.0001 ± 0.0000 | 0.0125 ± 0.0016 | 0.0058 ± 0.0006 |
| edge, q = 2 | 0.0017 ± 0.0003 | 0.0020 ± 0.0003 | 0.0002 ± 0.0001 | 0.0000 ± 0.0000 | 0.0001 ± 0.0000 | 0.0066 ± 0.0007 | 0.0043 ± 0.0011 |
| two, q = 2 | 0.0028 ± 0.0015 | 0.0034 ± 0.0018 | 0.0006 ± 0.0005 | 0.0002 ± 0.0002 | 0.0002 ± 0.0001 | 0.0076 ± 0.0036 | 0.0043 ± 0.0021 |
| inside, q = 3 | 0.0112 ± 0.0031 | 0.0146 ± 0.0016 | 0.0041 ± 0.0017 | 0.0013 ± 0.0008 | 0.0048 ± 0.0042 | 0.0093 ± 0.0024 | 0.0053 ± 0.0017 |
| edge, q = 3 | 0.0076 ± 0.0012 | 0.0102 ± 0.0013 | 0.0025 ± 0.0010 | 0.0008 ± 0.0005 | 0.0055 ± 0.0030 | 0.0064 ± 0.0011 | 0.0045 ± 0.0005 |
| two, q = 3 | 0.0098 ± 0.0036 | 0.0103 ± 0.0029 | 0.0029 ± 0.0015 | 0.0008 ± 0.0004 | 0.0004 ± 0.0002 | 0.0094 ± 0.0034 | 0.0053 ± 0.0015 |

- **The grids of the docs.** By the same limit, 9 and 15 per axis fail for `"quantile"` in all six cases. For `"pvalue"`
  only 9 fails, in `two` at q = 3 (0.0041 ± 0.0012). On `onoff` 9 points lose nothing: every maximum lies at an end.
- **Several starts matter.** From one start `"pvalue"` loses 0.0040 ± 0.0018 in `two` at q = 3, from four 0.0006 ± 0.0006.
- ***Search* misses maxima on faces.** In one fit of `inside` at q = 3 every learned maximum lies on a face. *Search* ended
  on one at 52% of the θ and lost up to 0.031. A coarse grid has the faces and corners.

**Criteria 2 and 3.** *Refine 4* passes both. For `"quantile"` at q = 3 its mean worst loss is 0.0010 ± 0.0003, lower than
that of *points, clipped* by 0.0107 ± 0.0013. The sets are 0.2% to 1.6% longer than with 9 per axis.

**Learning error.** Exact coverage at the least favorable ν and the worst θ, for nominal 90% sets. "At the peak" reads the
learned cutoff at the ν where the exact one is largest. "Maximum" is the reference. Standard errors are 0.003 to 0.015.

| Function | inside, q = 2 | edge, q = 2 | two, q = 2 | inside, q = 3 | edge, q = 3 | two, q = 3 |
|---|---|---|---|---|---|---|
| `"quantile"`, at the peak | 0.869 | 0.854 | 0.835 | 0.837 | 0.823 | 0.812 |
| `"quantile"`, 9 per axis | 0.877 | 0.872 | 0.875 | 0.867 | 0.853 | 0.888 |
| `"quantile"`, maximum | 0.883 | 0.873 | 0.879 | 0.874 | 0.856 | 0.891 |
| `"pvalue"`, maximum | 0.846 | 0.854 | 0.856 | 0.804 | 0.808 | 0.831 |

- **A perfect maximum leaves undercoverage**, of 0.01 to 0.04 for `"quantile"` and of 0.04 to 0.10 for `"pvalue"`.
- **The maximum of a noisy function is too large, which hides a part of the learning error.** It raises the worst coverage
  by 0.01 to 0.08 over the value at the peak. On `flat` it is the only effect. For `"quantile"` the mean coverage there is
  0.928 ± 0.001 at q = 2 and 0.961 ± 0.007 at q = 3, with sets 10% and 28% too long, already with 9 per axis.
- **Edges.** For `"quantile"` in `edge` at q = 3, 57% to 100% of the maxima lie on a face, by fit. The wider range of ν gave
  a worst coverage of 0.845 ± 0.005, against 0.856 ± 0.005 without it.

**Time**, one thread, 101 values of θ, `two` at q = 3. By *search* and with 15 per axis, cutoffs take 0.05 s and 0.19 s for
`"quantile"`, and 0.7 s and 4.5 s for `"pvalue"`. P-values of 100 observations take 7.1 s and 4.7 s, and 1.1 s with 9 per axis,
since a grid evaluates the network once for all observations.

**Gradients, for #111**, on `two` at q = 3. For `"quantile"`, with a gradient counted as three evaluations, *climb* loses
0.0118 ± 0.0031, 0.0033 ± 0.0011 and 0.0012 ± 0.0005 at 100, 225 and 625 evaluations. *Search* loses 0.0162 ± 0.0026, 0.0030
± 0.0010 and 0.0004 ± 0.0002, so gradients save nothing on this network with kinks. For the smooth network of `"pvalue"` a
value with its gradient took only 1.3 times as long as a value. There *climb* loses 0.0002 ± 0.0002 at 100 evaluations with a
gradient counted as one, and *search* needs 625 for that. The gain is a part of 7 ms per θ, and a given estimator has no
gradient. This use alone does not justify gradients in the package.

## Later tests
Added on 2026-12-31 after an independent check, outside the protocol (`later.py`, `later.out`). Mean worst loss, ± standard error
over five fits or [range over 20 repeats]. *Refine 4* fails on trees, which are constant in pieces, and on a narrow ridge.

| `"quantile"`, q = 3 | 9 per axis | 25 per axis | 41 per axis | refine 4 |
|---|---|---|---|---|
| boosted trees: inside, two | 0.0316 ± 0.0060, 0.0239 ± 0.0053 | 0.0137 ± 0.0048, 0.0158 ± 0.0050 | 0.0080 ± 0.0042, 0.0112 ± 0.0058 | 0.0206 ± 0.0028, 0.0221 ± 0.0092 |
| exact oblique ridge: width 0.12, 0.06 | 0.0350, 0.0756 | 0.0046, 0.0113 | 0.0018, 0.0035 | 0.0008 [0.0001, 0.0025], 0.0170 [0.0060, 0.0308] |

- **Networks, q = 3.** 25 per axis meets the limit in all three cases. It takes 7.4 s for 1,000 θ, and *refine 4* takes 0.3 s.
- **200,000 pairs**, q = 2, three fits. In `inside` and `two`, 9 per axis loses 0.0103 ± 0.0010 and 0.0114 ± 0.0043, 25 (equal
  cost) 0.0024 ± 0.0003 and 0.0036 ± 0.0014, and *refine 4* 0.0000 and 0.0002.
- **q = 4.** *Refine 4* loses 0.0025 and 0.0022 (± 0.0008) with networks, and 0.018 on an exact ridge of width 0.12.
- **q = 1**, maxima inside the range. Nine points lose 0.0077 ± 0.0013 and 0.0071 ± 0.0019, and 25 up to 0.0027 ± 0.0007.
- In `two`, q = 3, maxima lie near coarse nodes. With them moved the exact loss stays 0.0000. Steps shared by all θ lose as much.

## Recommendation
Keep the grid, and refine it until the largest critical value stops changing. The protocol selects *refine 4*, and the later tests
limit it to `"quantile"` with networks at q = 2 and 3. Offer it there for thousands of θ, and refuse or warn for others. A finer
grid suffices for a few hundred. **Interface:** bounds for ν need a new class `Bounds(low, high)`. All θ share the steps, from a
fixed seed. The extrapolation warning and the misfit check read nuisance points, here the coarse grid. **P-values keep the grid:**
`"pvalue"` passes with 15 per axis, and a search per x costs more. Its sets serve any level, and `randomize=True` (`"partition"`)
draws U per x, so cutoffs cannot replace p-values. **Not tested:** other levels, `"partition"`, `"quantile_conformal"`, other
smooth learners, vector θ, discrete statistics at q ≥ 2, and `"pvalue"` with trees. No claim holds above q = 3.
