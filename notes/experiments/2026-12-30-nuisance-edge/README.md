# A wider proposal for the nuisance parameter (#80)

2026-12-30, issue #223, on the commit 4f026ec. 4-core 2.3 GHz Xeon, three processes with one
thread each. Python 3.13.18, NumPy 2.6.0, SciPy 1.18.1, scikit-learn 1.10.0, PyTorch 2.16.0.

**Question.** With `nuisance="max"` the critical value at θ is the largest over a grid of ν. On
`OnOff` with the likelihood ratio at ν = 1 the largest one lies at an end of the grid, where the
learned critical value is least accurate if the proposal ends there too. How much of the
undercoverage is repaired when the calibration ν are drawn from a range wider than the grid?

**Setup.** The case `nuisance` of `tests/exact_coverage.py`: 90% sets, a maximum over 9 values of
ν on [0.6, 1.4], θ uniform on [0, 5] and 20,000 pairs. ν is uniform on the grid's range, on that
range with 10% of its width added at each end, and with 25% added. The number for each fit is the
worst coverage over 11 values of θ and the 9 of ν, summed over the exact law of the counts. The
three ranges share the seed. Ten seeds were planned. The difference for `"quantile"` was then
within its standard error, so 20 more seeds were run for every setting.

```bash
export OMP_NUM_THREADS=1 PYTHONPATH=src:.
python notes/experiments/2026-12-30-nuisance-edge/run.py  # 180 fits
python notes/experiments/2026-12-30-nuisance-edge/run.py --table
```

**Results.** Worst coverage, mean over 30 seeds with the standard deviation in parentheses, and the
paired gain over the range of the grid with its standard error. The exact critical values, maximized
over the same grid of ν, have a worst coverage of 0.912.

| Method | ν drawn from | Worst coverage | Gain, 30 seeds | Seeds 0 to 9 | Seeds 10 to 29 |
|---|---|---|---|---|---|
| `"quantile"` | [0.6, 1.4] | 0.882 (0.016) | | | |
| | [0.52, 1.48] | 0.889 (0.009) | +0.007 ± 0.003 | +0.003 ± 0.004 | +0.010 ± 0.004 |
| | [0.4, 1.6] | 0.887 (0.013) | +0.005 ± 0.004 | +0.004 ± 0.005 | +0.006 ± 0.005 |
| `"pvalue"` | [0.6, 1.4] | 0.850 (0.022) | | | |
| | [0.52, 1.48] | 0.882 (0.014) | +0.032 ± 0.004 | +0.026 ± 0.005 | +0.035 ± 0.005 |
| | [0.4, 1.6] | 0.871 (0.016) | +0.021 ± 0.005 | +0.019 ± 0.007 | +0.021 ± 0.006 |

- **The wider range repairs a part.** With 10% added at each end, the shortfall against the exact
  critical values falls by half for `"pvalue"`, from 0.062 to 0.030, and by a quarter for
  `"quantile"`, from 0.030 to 0.023. The mean worst coverage stays below 0.90 for both.
- **For `"quantile"` the evidence is weak.** The gain is 2.5 standard errors with 10% added and 1.4
  with 25%. It is positive in 15 and 18 of the 30 seeds.
- **25% at each end is not better than 10%.** It spreads the same pairs over a wider range.
- The worst coverage lies at an end of the grid of ν in all 180 fits, also with the wider ranges.

**Not settled.** One example with one nuisance parameter and 20,000 pairs was measured. The statistic
is discrete, and its worst coverage falls in steps of about 0.02, the probability of one atom.
