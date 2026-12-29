# Reading an infinite critical value from the learners (#203)

Where P(Λ_θ = ∞) > α the exact critical value is infinite, and elsewhere it is finite. The
learners fit finite numbers, so a rule must say which fits stand for infinity. Which rule reads it
correctly on both targets of `"quantile"`, and for `"pvalue"`?

`laws.py` defines statistics that are infinite with probability q(θ) and otherwise z², with z
standard normal, standard Cauchy, normal of scale 10^θ, or an atom: 0, 1 or 2 with probabilities
0.42, 0.32 and 0.26, so that the largest finite value has probability above α. `rules.py` compares
the rules of `"quantile"`, `run.py` runs the package's calibrators, and `rounding.py` measures the
rounding of float32 networks for the tolerance of DECISIONS #203 (g). Each fit has 10,000 pairs, θ
uniform on [−1, 1], the default networks and the levels 0.68, 0.90 and 0.95. Coverage is exact, on
200 values of θ. The tables give means over seeds 0 to 1 (rules) and 0 to 2 (package; two seeds
for `"quantile"` on atoms and for normal scores on Cauchy and scaled values, one for
`"quantile_conformal"`), on CPU with one thread. The runs preceded the commit of the change, with
its code. Later the standardized target left the package (#202), so `run.py` and
`rules.py` need the commit f47e75f.

## Rules for `"quantile"`

The share of θ at level 0.90 whose cutoff is infinite where q(θ) ≤ α, or finite where q(θ) > α:

| Target | Finite values | q | top | unit | double | indicator |
| --- | --- | --- | --- | --- | --- | --- |
| standardized | normal | 0.12 | 0 | 0 | 0 | 0 |
| standardized | normal | 0.3 at θ > 0 | 0.013 | 0.015 | 0.003 | 0.005 |
| standardized | normal | ramp | 0.072 | 0.083 | 0.04 | 0.022 |
| standardized | Cauchy | 0.12 | 0.835 | 0.835 | 0 | 0 |
| standardized | Cauchy | 0.3 | 0.343 | 0.343 | 0 | 0 |
| standardized | Cauchy | 0.3 at θ > 0 | 0.33 | 0.33 | 0.5 | 0.005 |
| standardized | Cauchy | ramp | 0.463 | 0.463 | 0.25 | 0.03 |
| standardized | atoms | 0.05 | 0.8 | 0 | 0 | 0 |
| normal scores | Cauchy | 0.3 at θ > 0 | 0.003 | 0.007 | 0.003 | 0.005 |
| normal scores | Cauchy | ramp | 0.035 | 0.043 | 0.033 | 0.03 |
| normal scores | Cauchy | bump | 0.03 | 0.05 | 0.025 | 0.01 |
| normal scores | atoms | 0.05 | 0.798 | 0 | 0 | 0 |

The rule top reads a fit at the largest finite value as infinite, and so accepts infinity where
that value alone has probability above α. The rules unit and double miss the infinite cutoffs
above a long tail or accept too many. At level 0.68 the indicator misses the narrow bump, whose q
peaks at 0.5, more often than unit does with normal scores. The package takes a cutoff as infinite
where unit or indicator does.

## The package

The worst deficit of the coverage over θ, at 0.68, 0.90 and 0.95. A negative value is an excess.

| Method | Finite values | 0.05 | 0.09 | 0.12 | 0.2 | 0.3 |
| --- | --- | --- | --- | --- | --- | --- |
| `"quantile"` | normal | 0.017, 0.008, 0.004 | 0.015, 0.005, −0.050 | 0.014, −0.100, −0.050 | 0.024, −0.100, −0.050 | 0.021, −0.100, −0.050 |
| the same, normal scores | normal | 0.018, 0.010, 0.004 | 0.016, 0.006, −0.050 | 0.016, −0.100, −0.050 | 0.025, −0.100, −0.050 | 0.026, −0.100, −0.050 |
| `"pvalue"` | normal | 0.041, 0.019, 0.009 | 0.033, 0.017, −0.050 | 0.026, −0.100, −0.050 | 0.027, −0.100, −0.050 | 0.031, −0.100, −0.050 |

At 0.90 no cutoff was infinite for q = 0.05, and for q = 0.09 none of `"quantile"` and 7.5%
of those of `"pvalue"`.

| Method | Finite values | 0.12 at θ > 0 | 0.3 at θ > 0 | ramp | bump |
| --- | --- | --- | --- | --- | --- |
| `"quantile"` | normal | 0.050, 0.031, 0.006 | 0.096, 0.013, 0.018 | 0.014, 0.074, 0.023 | 0.064, 0.099, 0.084 |
| `"quantile"` | Cauchy |  | 0.064, −0.099, −0.050 | 0.077, −0.009, −0.002 | 0.349, 0.181, −0.004 |
| the same, normal scores | normal | 0.050, 0.031, 0.010 | 0.102, 0.014, 0.014 | 0.013, 0.060, 0.015 | 0.048, 0.030, 0.033 |
| the same, normal scores | Cauchy |  | 0.090, 0.012, 0.017 | 0.025, 0.054, 0.050 |  |
| the same, normal scores | scaled |  | 0.112, 0.031, 0.049 | 0.020, 0.141, 0.090 |  |
| `"pvalue"` | normal | 0.058, 0.059, 0.006 | 0.105, 0.023, 0.010 | 0.041, 0.011, −0.036 | 0.031, 0.032, 0.010 |
| `"pvalue"` | Cauchy |  | 0.095, 0.016, −0.002 | 0.031, 0.001, −0.041 |  |
| `"pvalue"` | scaled |  | 0.097, 0.003, −0.014 | 0.029, 0.037, 0.051 |  |
| `"quantile_conformal"` | normal | 0.043, 0.032, 0.006 | 0.094, 0.011, 0.021 | 0.014, 0.084, −0.003 | 0.070, 0.032, 0.082 |

The largest deficits lie where q(θ) passes through α, or where q jumps and the finite quantile
with it. Near α the exact critical value rises to the end of the finite tail over a short range
of θ, which the networks smooth. The deficits of the present target on Cauchy values are those
of one scale for every θ (#202).

With atoms, the share of θ at level 0.90 whose cutoff is infinite where q(θ) ≤ α, or finite where
q(θ) > α:

| Method | 0.05 | 0.09 | 0.12 | 0.3 | 0.12 at θ > 0 | 0.3 at θ > 0 | ramp | bump |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `"quantile"` | 0 | 0 | 0 | 0 |  |  |  |  |
| the same, normal scores | 0 | 0 | 0 | 0 |  |  |  |  |
| `"pvalue"` | 0 | 0 | 0.032 | 0 | 0.162 | 0.068 | 0.053 | 0.01 |
| `"quantile_conformal"` | 0 |  | 0 |  |  |  |  |  |

## Infinite cutoffs for `"pvalue"`

Where q(θ) = 0 no infinite statistic is drawn as a cutoff, so Ĝ is not fitted at infinity there.
With atoms it can stay above α between the largest finite value and infinity: at level 0.95,
infinity was accepted at half of the θ for q = 0.3 at θ > 0, and at 65% for the bump. These
sets hold θ that an infinite statistic rules out, and coverage does not change, since such
statistics do not occur there. A sixth cutoff at infinity for every pair removes them (at most 0.017 of θ in
both cases) and lowers the coverage where q changes. With normal values and 3 seeds, the worst
deficit at 0.90 was 0.060 for q = 0.3 at θ > 0, 0.047 on the ramp and 0.056 for the bump, against
0.023, 0.011 and 0.032 above.

With the p-value of infinity read at the largest finite statistic but no infinite cutoff drawn,
the worst deficit at 0.90 with normal values was 0.035 for q = 0.12, 0.101 for 0.2, 0.210 for 0.3
at θ > 0 and 0.097 on the ramp, for 3 seeds.
