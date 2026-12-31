# A randomized p-value for discrete statistics with `"pvalue"` (#35)

2026-12-31, issue #35, on the commit d5a0a1d. 4-core Xeon shared with other work, at most two
processes with one thread each.

**Question.** `"pvalue"` learns Ĝ(τ ∣ θ) for G(τ ∣ θ) = P(Λ ≥ τ ∣ θ). The sets of a discrete
statistic cover more than 1 − α even with exact p-values. The randomized p-value
p = P(Λ > t) + U · P(Λ = t), with U uniform on (0, 1), covers exactly 1 − α with exact
probabilities. Does it also do so with the learned Ĝ, without coverage below nominal?

## Protocol

Written on 2026-12-31 before any fit of the experiment.

**Known before.** The first attempt read Ĝ at the next atom, where G jumps, and rejected 0.128 at
α = 0.10 (DECISIONS #26). Since #124, P(Λ ≥ t) is read at the midpoint of t and the next lower atom.
A pilot on `Counting` (10,000 pairs, seeds 0 to 4, 41 values of θ) lowered the worst coverage of
all 15 pairs of fit and level, by 0.001 to 0.056. This experiment uses other seeds.

**Examples.** `Counting` with the likelihood ratio, on 200 values of θ in [0, 5]. `OnOff` with the
statistic `"fixed_background"` and `nuisance="max"` over 9 values of ν on [0.6, 1.4], on 101 values
of θ in [0, 5] and those 9 values of ν. Its calibration ν are uniform on [0.52, 1.48], as the guides
advise. The other statistic of `OnOff` is left out: it has thousands of atoms at each θ, and
discreteness costs it almost nothing.

**Fits.** The default learner, with 2,000, 10,000 and 50,000 pairs. Seeds 10 to 14 decide the
criteria. Seeds 15 to 29 are run for precision. The estimates from all 20 are reported beside
the verdicts and do not change them.

**Three kinds of sets**, all from the same fit where a fit is used:
- *Plain*: the package's sets, p̂ = Ĝ at the midpoint below t.
- *Randomized*: P(Λ > t) is Ĝ at the midpoint of t and the next higher atom, and 0 where no
  calibration observation gives a higher one. With a nuisance grid, one U is shared by all ν, and
  the p-value is the largest over ν.
- *Exact*: plain and randomized sets with probabilities from the model's law.

**Measures.** The p-value is affine in U at each ν, so the probability over U that a set holds θ is
known in closed form. Coverage is summed over the law of the counts, without Monte Carlo error.
For `OnOff`, C(θ) is the lowest coverage over the 9 values of ν, since the maximum over ν promises
the level there. The expected volume is the expected length of the set on [0, 5], averaged over the
grid of θ (and ν).

**Criteria**, for each example, level (0.68, 0.90, 0.95) and number of pairs, with standard errors
between the five fits:
1. The mean of C(θ) over θ, averaged over fits, is within three standard errors of nominal.
   With four degrees of freedom an exact method fails this in 4% of cells.
2. Let D be the worst C(θ) of the plain sets less that of the randomized sets of the same fit. The
   mean of D exceeds the D of the exact sets by at most two standard errors. An exact method fails
   this in about 6% of cells.

For `OnOff`, the largest p-value over ν need not give coverage 1 − α even with exact
probabilities. So the mean of the exact randomized sets is reported beside criterion 1, and the
verdict is given against nominal, as assigned.

**Decision.** The randomized p-value is recommended if both criteria hold in all 18 cells, up to the
one or two failures expected by chance. It is not recommended if criterion 2 fails at 50,000 pairs,
since more pairs then do not repair it. Anything between is reported as undecided.

**Also reported.** The probability of a t above the largest atom at θ that the calibration saw, p̂
there, and the change in coverage if such t are not randomized.

**Checks before the fits are read.** The exact randomized coverage of `Counting` is nominal at every θ
to 1e-9. The plain sets agree with `Calibrator.contains` at every count and θ.

**Stop** after these 120 fits, or at three hours of CPU. If time runs out, the seeds 15 to 29 at
50,000 pairs are cut first.

## Review, 2026-12-31

An independent review of the results found two flaws in the criteria. The protocol stays as written.
The recommendation now rests on the sizes at 50,000 pairs over 20 seeds.

- **Criterion 2 mostly measures precision.** A randomized set lies inside the plain set of the same
  fit, so D is never negative, and the exact D is at most 0.0045. An imperfect Ĝ tends to have a
  larger D, and enough fits then detect it: 11 of 18 cells fail with 5 seeds and 18 of 18 with 20.
  "An exact method fails this in about 6% of cells" is wrong. It has the exact D in every fit and
  never fails.
- **Criterion 1 has the same weakness.** On `Counting` at 0.68 it passes a mean of 0.670 ± 0.009 at
  2,000 pairs and fails one of 0.685 ± 0.001 at 50,000.

## Results

All 120 fits ran, in 32 minutes of CPU, with Python 3.13.18, NumPy 2.6.0, SciPy 1.18.1,
scikit-learn 1.10.0 and PyTorch 2.16.0. Both checks passed. The exact randomized coverage of
`Counting` is nominal to 5e-15, and the plain sets equal `Calibrator.contains` at all 41,400 and
87,567 entries. A time limit stopped the runs twice, and the tables were read before the last 20
fits, which then ran unchanged. The commands are in `run.py`. `analyze.py` writes `analyze.out`.

**The criteria.** Criterion 1 fails in 5 of 18 cells and criterion 2 in 11 of 18. The verdicts
use the five deciding seeds. Errors are standard errors between fits.

| Example | Pairs | Level | Mean coverage | 1 | D | D exact | 2 | Mean, 20 seeds | D, 20 seeds |
|---|---|---|---|---|---|---|---|---|---|
| `Counting` | 2,000 | 0.68 | 0.670 ± 0.009 | pass | 0.0534 ± 0.0096 | 0.0045 | **fail** | 0.668 ± 0.005 | 0.0371 ± 0.0044 |
| `Counting` | 2,000 | 0.90 | 0.901 ± 0.006 | pass | 0.0124 ± 0.0073 | 0.0001 | pass | 0.897 ± 0.005 | 0.0138 ± 0.0029 |
| `Counting` | 2,000 | 0.95 | 0.954 ± 0.006 | pass | 0.0103 ± 0.0050 | 0.0003 | **fail** | 0.951 ± 0.003 | 0.0075 ± 0.0018 |
| `Counting` | 10,000 | 0.68 | 0.683 ± 0.003 | pass | 0.0176 ± 0.0044 | 0.0045 | **fail** | 0.679 ± 0.001 | 0.0189 ± 0.0032 |
| `Counting` | 10,000 | 0.90 | 0.902 ± 0.001 | pass | 0.0090 ± 0.0045 | 0.0001 | pass | 0.903 ± 0.001 | 0.0117 ± 0.0016 |
| `Counting` | 10,000 | 0.95 | 0.948 ± 0.001 | pass | 0.0026 ± 0.0009 | 0.0003 | **fail** | 0.952 ± 0.001 | 0.0042 ± 0.0009 |
| `Counting` | 50,000 | 0.68 | 0.685 ± 0.001 | **fail** | 0.0252 ± 0.0100 | 0.0045 | **fail** | 0.685 ± 0.001 | 0.0306 ± 0.0045 |
| `Counting` | 50,000 | 0.90 | 0.905 ± 0.001 | **fail** | 0.0104 ± 0.0013 | 0.0001 | **fail** | 0.903 ± 0.001 | 0.0082 ± 0.0008 |
| `Counting` | 50,000 | 0.95 | 0.954 ± 0.001 | **fail** | 0.0052 ± 0.0033 | 0.0003 | pass | 0.953 ± 0.001 | 0.0076 ± 0.0012 |
| `OnOff` | 2,000 | 0.68 | 0.686 ± 0.010 | pass | 0.0159 ± 0.0067 | 0.0001 | **fail** | 0.700 ± 0.005 | 0.0085 ± 0.0024 |
| `OnOff` | 2,000 | 0.90 | 0.888 ± 0.006 | pass | 0.0150 ± 0.0039 | 0.0001 | **fail** | 0.897 ± 0.004 | 0.0059 ± 0.0017 |
| `OnOff` | 2,000 | 0.95 | 0.946 ± 0.008 | pass | 0.0056 ± 0.0020 | 0.0000 | **fail** | 0.951 ± 0.004 | 0.0031 ± 0.0010 |
| `OnOff` | 10,000 | 0.68 | 0.702 ± 0.005 | **fail** | 0.0055 ± 0.0038 | 0.0001 | pass | 0.691 ± 0.004 | 0.0092 ± 0.0026 |
| `OnOff` | 10,000 | 0.90 | 0.901 ± 0.003 | pass | 0.0001 ± 0.0001 | 0.0001 | pass | 0.898 ± 0.002 | 0.0060 ± 0.0017 |
| `OnOff` | 10,000 | 0.95 | 0.949 ± 0.002 | pass | 0.0002 ± 0.0002 | 0.0000 | pass | 0.949 ± 0.001 | 0.0026 ± 0.0011 |
| `OnOff` | 50,000 | 0.68 | 0.688 ± 0.002 | **fail** | 0.0063 ± 0.0017 | 0.0001 | **fail** | 0.687 ± 0.001 | 0.0030 ± 0.0009 |
| `OnOff` | 50,000 | 0.90 | 0.899 ± 0.001 | pass | 0.0028 ± 0.0010 | 0.0001 | **fail** | 0.899 ± 0.001 | 0.0018 ± 0.0005 |
| `OnOff` | 50,000 | 0.95 | 0.950 ± 0.001 | pass | 0.0010 ± 0.0008 | 0.0000 | pass | 0.950 ± 0.001 | 0.0008 ± 0.0002 |

**What the sets gain and lose** at 50,000 pairs, over 20 seeds. The error is the mean over θ of
|C(θ) − level|. The volume ratio is that of the randomized sets to the plain ones. The smaller sizes
are in `analyze.out`.

| Example | Level | Plain mean | Plain worst | Randomized worst | Plain error | Randomized error | Volume ratio |
|---|---|---|---|---|---|---|---|
| `Counting` | 0.68 | 0.727 ± 0.001 | 0.666 ± 0.005 | 0.635 ± 0.004 | 0.048 | 0.011 | 0.9273 ± 0.0008 |
| `Counting` | 0.90 | 0.919 ± 0.000 | 0.883 ± 0.002 | 0.875 ± 0.002 | 0.020 | 0.007 | 0.9624 ± 0.0005 |
| `Counting` | 0.95 | 0.962 ± 0.001 | 0.936 ± 0.002 | 0.928 ± 0.002 | 0.013 | 0.005 | 0.9673 ± 0.0005 |
| `OnOff` | 0.68 | 0.696 ± 0.001 | 0.648 ± 0.004 | 0.646 ± 0.004 | 0.021 | 0.015 | 0.9943 ± 0.0001 |
| `OnOff` | 0.90 | 0.903 ± 0.001 | 0.880 ± 0.002 | 0.879 ± 0.002 | 0.009 | 0.008 | 0.9958 ± 0.0001 |
| `OnOff` | 0.95 | 0.953 ± 0.001 | 0.938 ± 0.001 | 0.937 ± 0.001 | 0.006 | 0.006 | 0.9964 ± 0.0001 |

- **`Counting`.** The sets are 3% to 7% smaller, against 4% to 7% with exact p-values, and their
  coverage is closer to nominal on average over θ. At the worst θ the shortfall below the level
  grows from 0.014, 0.017 and 0.014 to 0.045, 0.025 and 0.022.
- **`OnOff`.** The sets are 0.4% to 0.6% smaller, and the worst coverage is at most 0.003 lower.
- **More pairs do not remove the fall on `Counting`.** By size, D at 0.68 is 0.037, 0.019, 0.031.
- **The mean is above nominal in four of six cells**, by 0.003 to 0.005 on `Counting` (5 to 6
  standard errors) and by 0.007 on `OnOff` at 0.68 (6.4). The cause was not studied.
- **The reason for the fall.** The extra coverage of a discrete statistic offsets part of the error
  of Ĝ in the plain sets, and randomization removes it.
- **Values above the largest atom seen do not matter here.** Their probability is at most 1.1e-5.

**Not tested:** a given classifier, infinite statistics, more than one parameter of interest, a
statistic with very few values, float32 rounding, and `"quantile"`.

## Recommendation

The rule of the protocol gives **not recommended**, but it rests on criterion 2. The sizes show a
trade-off. The sets are smaller with coverage closer to nominal on average, and the worst coverage
is lower. The question was whether randomized sets cover at least nominally, and they do not. The
plain sets miss too, by less. I would keep the refusal of `randomize=True`. An opt-in is defensible,
and the maintainer rules on it.

The interface would be `randomize=True` on the methods that already take it. `Atoms.around` would
also return the next higher value, `PValue` would read Ĝ at a second point, and the nuisance grid
would share one U. The documentation would state the lower coverage at the worst θ.
