# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-26 (2026-12-07, #107): should `"auto"` with levels choose `"quantile_conformal"`?

DECISIONS #70 holds that finite-sample guarantees are the point of the package. Of the
methods that take levels, only `"quantile_conformal"` (#144) has one: its coverage
averaged over the proposal is at least 1 − 2α − √(2/n) for any n. `"quantile"` and
`"pvalue"` have none; their mean coverage is close to nominal only up to their learners'
error. No learned method, CV+ included, guarantees coverage at each θ in finite samples:
local coverage is approximate for all of them and is what the diagnostics measure.

The cost is five fits instead of one. With `NeuralQuantile` as the default learner
(DECISIONS #69), at about 10 s per level at 10,000 pairs (Q-12's measurement, one
thread, before weight averaging), that is about 50 s per level against about 10 s.

The options are: (a) `"auto"` with levels chooses `"quantile_conformal"`; (b) it keeps
`"quantile"`, and the docs recommend `"quantile_conformal"` when a guarantee is wanted;
(c) decide after the averaged quantile network is measured (DECISIONS #69), since
averaging may narrow the gap between the two.

**Default: (c).** `"auto"` keeps `"quantile"` until both measurements exist. **The
recommendation is (a)** if the averaged network's measurements leave CV+'s worst
deficits at least as low, because it then costs time and nothing else.
