# Confidence sets without a grid (#106)

A regular grid of k points per axis has k^p points. Membership of any θ is one call of the statistic and one of the
critical value, and `Calibrator.contains` gives it exactly. What is missing beyond p = 3 is a description of the set:
its volume, its marginal intervals and points for a corner plot. Which description, built from calls of the membership
alone, is good enough for the package?

## Protocol
Written on 2026-12-31 before any replicate of the experiment was run. Pilot runs on other seeds (999 and replicates from
90,000) served to find errors, to choose the step rule of the search below and to measure times. They suggested that
draws and rays would pass at p = 5, that the tree would not work at p = 10, and that rays fail on rings.

**Common start.** 2,000 posterior draws give a center and a shape. An ellipsoid 1.5 times as large as the draws need is
sampled uniformly. It grows while members lie in its outer 5%, and is then fitted to the members with a margin of 10%.
Every method gets the same ellipsoid, and its calls are counted.

**Methods** (`sets.py`). Each sees membership and the posterior draws, and nothing else.
- *Draws*: uniform draws in the ellipsoid, kept when in the set. They are the posterior's draws, widened, with equal
  importance weights. The volume is the kept share of the ellipsoid's volume.
- *Rays*: 12 bisections along random rays from a member near the mean. The volume is that of the radii. Six more points
  on each ray test whether the set is star-shaped along it.
- *Tree*: a coarse grid whose cells split where a neighbor's membership differs.
- *Grid*: one regular grid in the ellipsoid's box with the same number of calls, the baseline.

**Marginal intervals.** Each method has its own: the range of its members, or of its cells. A common search (12 rounds,
480p² calls) then moves members outward on each side. Both are reported. **Calls.** At most 125,000 for each observation
at p ≥ 3, a grid of 50³, and 20,000 at p ≤ 2, with the start and the search included.

**Cases**, at level 0.9. x ~ N(θ, I) with the Waldo statistic and exact critical values. The exact volume and intervals
come from one-dimensional integrals (`cases.py`, checked in `check.py`).
- `matched`: the package's `GaussianMean`, p = 1, 2, 3, 4, 5, 10.
- p = 5: `correlated` (scales from 0.2 to 2, rotated), `wrong` (the posterior shifted by one standard deviation and half
  as wide), `strong-prior` (prior scale 1, true θ with scale 2).
- `fitted`: `matched` at p = 5 with ĉ from `Calibrator`, 5 fits of 50,000 pairs. The set to describe is the learned one.
  For 16 observations of each fit, 500,000 draws and a longer search replace the exact volume and intervals.
- p = 2, not star-shaped: `ring` (x ~ N(‖θ‖, 1): a ring, a disc or an empty set), `pieces` (two discs) and
  `hidden-piece` (two discs, one of them absent from the posterior draws and up to 30 away).

**Measures.** On each replicate θ is drawn from the prior and x from the model.
- Coverage loss: the share of replicates whose exact set holds θ, less the share whose represented set does. It is read
  in two ways. *Stored* uses what was stored, without a call: the nearest draw, the radius interpolated between rays, or
  the cell. *Reach* may call the membership again: whether θ is in the ellipsoid (or the box) and in the set, or below
  the radius of its own ray.
- Box loss: the share of replicates whose exact set holds θ while a marginal interval misses it.
- The relative error of the volume, and the error of the interval ends in units of the exact length.

**Criteria** at p = 5, for each method, in every one of the four exact cases.
1. The 95% interval of the coverage loss ends below 0.01. This is the assigned criterion. The verdict is given for both
   readings. A loss of 0.01 is the size of error that a user sees in a learned 90% set anyway.
2. The root mean square error of the volume is at most 5%. This is 1% in length, and less than the differences of 5% to
   10% for which one statistic is preferred to another.
3. The mean error of an interval end is at most 2% of the length, half a spacing of a grid that puts 25 points across
   the set, and the 95% interval of the box loss ends below 0.01. The better of the two kinds of interval counts.

**Decision.** A method is recommended if it meets 1 by reach, 2 and 3, and if it raises a flag on at least 95% of the
observations of `ring` and `pieces` on which it is wrong. Wrong means a volume off by more than 10% or a reach that
differs from the exact membership of θ. Its flags may be raised on at most 1% of the observations of the four cases at p
= 5. If several qualify, the one with the smaller error on sets that are not star-shaped is preferred. If only the
stored reading fails, the package keeps `contains` for membership and the draws are not to be used for it. Flags: a
member in the outer 1% of the ellipsoid or an outermost cell (*edge*), fewer than 100 members (*few*), a ray that
contradicts star shape (*star*). **Where the tree ends** is the largest p of 2, 3, 4, 5, 10 at which it meets the
criteria. **Intervals.** Agresti and Min's interval for a paired difference. With no disagreement in 2,000 replicates it
ends at 0.001.

**Replicates and seeds.** 2,000 for p = 3, 4 and each case at p = 5, so that the stored reading with 3% of random
disagreements still has a half-width of 0.008. 500 for p = 1, 2, 10 and the three cases at p = 2, 80 for each fit, and
500 for `matched-5` with a quarter of the calls. The seed of a replicate is (106, case, replicate). All replicates are
run once and none is added. If the CPU time reaches three hours, the runs at p = 4 are cut first, then the quarter
budget. **Cut to fit the time.** Levels other than 0.9, other statistics, p = 7, a tuned number of rays, and the grid in
the fitted stage.

## Results
Commit d5a0a1d, 14,500 observations with exact sets and 400 with learned ones, about 1.5 hours of CPU. Python 3.13.18,
NumPy 2.6.0, SciPy 1.18.1, PyTorch 2.16.0. The checks passed: no membership of 400,000 differs from the package. Every
table is in `analyze.out`. Errors are standard errors between observations.

**Departures.** The run with a quarter of the calls stopped with an error, since the start alone can use 20,000 calls.
It was run again with at least 2,000 calls for the description, so it reaches 34,000 at most. Rays exceed the limit by
one call in some observations, and two empty rings used 26,000. The distances below were tabulated after the run.

**Verdicts at p = 5.** Only rays meet the assigned criterion in both readings. The table gives the coverage loss of the
stored reading over the four cases, each with a standard error of 0.004 (rays 0.001), and the range of the upper ends of
the 95% intervals. "Pass" and "fail" hold for all four cases.

| Method | Loss, stored | Upper end | 1, stored | 1, reach | 2 | 3 | False flags, at most 1% |
|---|---|---|---|---|---|---|---|
| draws | 0.005 to 0.009 | 0.0125 to 0.0168 | **fail** | pass | pass | pass | 0%, pass |
| rays | −0.001 to 0.002 | 0.0009 to 0.0035 | pass | pass | pass | pass | 0%, pass |
| tree | 0.007 to 0.018 | 0.0148 to 0.0252 | **fail** | pass | pass | pass | 2% to 6%, **fail** |
| grid | 0.014 to 0.015 | 0.0221 to 0.0231 | **fail** | pass | pass | **fail** | 24% to 41%, **fail** |

Reach is an easy reading for draws, tree and grid, which ask the membership itself. It says that the ellipsoid cut off
no true θ in 8,000 observations. The stored loss of draws is real: the nearest draw misses 148 true θ and adds 85.

**Volume, intervals and cost.** Root mean square error of the volume, and mean error of an interval end in lengths,
before and after the search. Errors of the ends are below 0.0013. "Learned" is the fitted stage.

| Case | Method | Volume | Ends | Ends, searched | Calls | Seconds |
|---|---|---|---|---|---|---|
| matched, p = 5 | draws | 0.0031 ± 0.0001 | 0.011 | 0.0003 | 125,000 | 0.066 |
| | rays | 0.0017 ± 0.0000 | 0.007 | 0.0002 | 124,980 | 0.034 |
| | tree | 0.0065 ± 0.0001 | 0.013 | 0.0265 | 124,978 | 0.120 |
| same, a quarter | draws | 0.0109 ± 0.0004 | 0.026 | 0.0007 | 31,257 | 0.015 |
| learned, p = 5 | draws | 0.0037 ± 0.0003 | 0.012 | 0.0004 | 125,000 | 1.23 |
| matched, p = 10 | draws | 0.0080 ± 0.0003 | 0.063 | 0.0072 | 125,000 | 0.090 |
| | rays | 0.0038 ± 0.0001 | 0.062 | 0.0069 | 124,988 | 0.070 |

- **Learned critical values change little.** No description missed a true θ by reach in 400 observations.
- **The search matters.** The range of the draws is short by 1% of the length on each side at p = 5 and by 6% at p = 10.
  The search costs 12,000 and 48,000 calls and leaves 0.03% and 0.7%.
- **The tree ends at p = 4** in the stored reading. At p = 5 it meets the criteria by reach only. At p = 10 its first
  grid has two cells per axis and finds no member.

**Sets that are not star-shaped, p = 2**, 500 observations each:

| Case | Method | Volume error | Wrong | Wrong and flagged |
|---|---|---|---|---|
| ring | draws | 0.0079 ± 0.0003 | 0 | |
| | rays | 0.2195 ± 0.0078 | 237 | 237 |
| pieces | draws | 0.0168 ± 0.0005 | 0 | |
| | rays | 0.0517 ± 0.0018 | 45 | 45 |
| hidden-piece | draws | 0.4730 ± 0.0036 | 449 | 2 |

- **Rays fail on rings and pieces and notice it**, through the extra points on each ray. The tree is never wrong there.
- **No method notices a piece that the posterior missed.** With centers 4 to 8 apart, the draws hold both discs in 47 of
  52 observations. From 8 to 12 it is 2 of 82, and beyond 12 none of 362. Rays are wrong in 454 and notice 7.
- Both empty sets were reported as not found, and no other set was.

## Later tests, 2026-12-31
An independent check led to these tests after the protocol, without thresholds (`later.py`, commit 41b5c13, 150
observations a case). It noted that the criterion on noticing was met without a test: draws were wrong on 0 of 1,000
observations of `ring` and `pieces`. In `hidden-piece`, the one case where they were wrong, they flagged 2 of 449.
**Curved sets.** A banana adds b times the square of one coordinate to the next: b = 0.5 (mild), 1.5 (medium), 4
(strong). Thin is medium with the next one scaled by 0.2. The rule *to 2%* draws until the relative standard error of
the volume is 2% or the calls reach 125,000, with one redraw after an edge flag. "Kept" is the share of the ellipsoid.

| Case | Kept | Volume, 20,000 draws | Off by > 10%, flagged | Volume, to 2% | Error returned | Calls | Rays, mean error |
|---|---|---|---|---|---|---|---|
| mild, p = 5 | 0.06 | 0.028 ± 0.002 | 0 | 0.019 ± 0.001 | 0.019 | 68,347 | 0.001 ± 0.002 |
| thin, p = 3 | 0.01 | 0.064 ± 0.004 | 15, 0 | 0.032 ± 0.002 | 0.031 | 125,000 | −0.175 ± 0.005 |
| medium, p = 5 | 0.005 | 0.100 ± 0.006 | 45, 21 | 0.050 ± 0.005 | 0.049 | 125,000 | −0.049 ± 0.005 |
| strong, p = 5 | 0.0007 | 0.302 ± 0.021 | 109, 109 | 0.147 ± 0.009 | 0.138 | 125,000 | −0.242 ± 0.011 |

- The returned error is honest: in 13 cases, 1% to 7% of the volumes were off by more than twice it. The ends of the
  search are short by 0.5% of the length for medium, p = 5 (at worst 20%), and by 5% for strong (at worst 53%).
- False edge flags on 2,000 mild sets at p = 5 fall from 7.9% ± 0.6% to 0.05% ± 0.05% after one redraw, 10% larger.
- Bounds: for x ~ N(θ, I), θ ≥ 0, x = (0.3, 0.3, 3), learned sets have volume 67.9 ± 1.6 without the bounds and 22.7 ±
  0.2 with them (exact: 22.7). No flag was raised. `CalibrationWarning` came in all 10 fits, with the bounds too.
- From a start 10 standard deviations away at p = 5, 99 of 150 sets were not found, and none is empty. Of 383 sets found
  from four starts 6 to 10 away, 6 were cut and their volume off by more than 10%, all with the edge flag.
- On `matched-5`, 20,000 proposals cost 42,360 calls with the start and the search. The rule to 2% takes 27,547.

## Recommendation
Add draws, with a target error and the search for the intervals. By the protocol draws and rays both qualify. Draws
describe rings and pieces, and show no bias on curved sets, where rays were on average up to 39% too small. On sets that
fill less than about 2% of the ellipsoid, 125,000 calls do not reach 2%, and the returned error says so. Membership
stays with `contains`. **Interface.** `calibrator.sample_sets(x, level, error=0.02, max_calls=125_000, support=None,
start=None, rng=None)`, where `start` says where to look, by default the statistic's posterior. `support` is that of
`Grid`, applied to membership. `volume`, `empty`, `intervals()`, `contains(theta)` and `points(i, level)` match
`ConfidenceSets`. `volume_error` warns above the target. It covers sampling only, without what the ellipsoid cuts off.
`found` is False, with a warning, where no member was found, and `empty` is not set there. A member at the edge enlarges
the ellipsoid and redraws once before a warning. The documentation says that interval ends are inner bounds and that a
piece far from `start` is missed silently. **For #110** the search can be reused over ν, once the error of its ends is
measured. **Not tested.** Several levels, other statistics, pieces at p ≥ 3, discrete statistics, `"pvalue"`, better
proposals, prior draws as `start`.
