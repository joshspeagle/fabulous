# A test of local coverage

2026-12-31, issue #232, on the commit d5a0a1d with the change of the issue. Python 3.13, one
BLAS thread. The decisions that rest on it are in `notes/decisions/232.md`.

θ is uniform on the unit cube. A dip lowers the coverage from its level, 1 − α, to 1 − 2α or
1 − 3α on a share of 2% to 50% of θ. It lies at the end or in the middle of the first
parameter, at the end of the last one, in a corner of all of them or in their center.

**Which cells** (`python cells.py 1 200`, `2 200` and `5 100`, in `cells-*.out`). The files
give the mean power at level 0.05 over the dips that some candidate finds and not every one
always does. The candidates are the binned estimate of a report (at most 10 cells), one
partition by halving all parameters in turn, and the cells of that halving at every scale
("together"). The last four also have the cells of each parameter alone at every scale, and
differ in the smallest cell: one that finds a miss rate of 2α or 3α with probability 0.8 or 0.5.
Over the 18 settings of parameters, level and pairs, the means of the seven are 0.62, 0.38, 0.60,
0.67, 0.68, 0.70 and 0.70.

In five parameters the 10 bins are one cell, which tests average coverage. It finds a dip in the
center of all five parameters more often than the chosen cells, which divide it.

**Each parameter alone** (`python corner.py 400`, in `corner.out`). At level 0.9 and coverage 0.7
in a corner of 2 or 5 parameters that holds 2% to 10% of θ, from 1,000 to 5,000 pairs, the cells
of each parameter alone find the dip with mean probability 0.46, and with those of all the
parameters together 0.68.

**Validity** (`python validity.py valid 1000`, in `validity.out`). For exact coverage at the
levels 0.68 and 0.95, in 1, 2 and 5 parameters and with 200 to 10,000 pairs, the test at level
0.05 rejects 0.8% to 3.9% of 1,000 seeds, with a standard error of at most 0.7%.

**Power for a dip on a tenth of one parameter's range** (`python validity.py power 1000`, in
`power.out`). At level 0.9 and coverage 0.8 in the dip, at a random place, the test finds it with
probability 0.39, 0.70 and 0.99 from 1,000, 2,000 and 5,000 pairs in one parameter, and 0.24,
0.56 and 0.96 in five.

**Bands for the expected coverage** (`python band.py`, in `band.out`). At 1,000 pairs, the band
of Dvoretzky, Kiefer and Wolfowitz has half width 0.043 at every level. The Bonferroni band of 10
levels has 0.045 at coverage 0.5, 0.027 at 0.9 and 0.020 at 0.95. For independent sets at 20
levels between 0.4 and 0.6, the first misses some level in 12% of reports and the second in 4.7%.
