# The limits of the diagnostics

2026-12-29, issue #207, on the commit c93ccef with the change of the issue. Python 3.13,
NumPy 2.5, one BLAS thread. The decisions that rest on it are in `notes/decisions/207.md`.

**False flags of `fabulous.coverage`** (`python false_flags.py 200 30 60 100 500`, 200 seeds
for each number of pairs, two processes; it took about 19 minutes in all on a shared
machine). The table gives the mean share of θ that `undercovered` flags. Every flag is false
in the first three columns, where the true coverage is constant. In the last, the true
coverage is 0.99 on one side and 0.5 on the other at level 0.9, and the two numbers are the
shares flagged on each.

| Pairs | C = 0.9, level 0.9 | C = 0.95, level 0.9 | C = 0.68, level 0.68 | C = 0.99 | C = 0.5 |
|---|---|---|---|---|---|
| 30 | 0.006 | 0.000 | 0.020 | 0.010 | 0.595 |
| 60 | 0.008 | 0.000 | 0.041 | 0.000 | 0.802 |
| 100 | 0.016 | 0.000 | 0.036 | 0.000 | 0.879 |
| 500 | 0.013 | 0.000 | 0.029 | 0.000 | 0.994 |

**The error of `fabulous.hpd_indicators` against the spacing** (`python hpd_spacing.py`, 50 s,
in `hpd_spacing.out`). The spacing is in posterior standard deviations. At level 0.9 the
coverage is wrong by +0.016, −0.054 and −0.271 at spacings 1, 2 and 4 in one dimension, and
by +0.006, −0.030 and −0.211 in two. The warning counts every region at spacing 1 in one
dimension and none in two, and 83% to 100% of them at spacings 2 and 4.

**The limit on the mass of a region's last point** (`python last_point.py`, 25 s, in
`last_point.out`). On these grids of equal weights, the last point exceeds a limit when the
points above the limit hold the level, which is what `hpd_indicators` computes. Where no more
than 1% of the regions exceed the limit, the largest error of the average coverage is 0.007,
0.012, 0.016 and 0.059 for limits of 0.02, 0.03, 0.05 and 0.1. The second table is for a
region thin along one parameter.
