# Gradients through the statistic and the critical value (#111)

Results are NumPy arrays, and nothing can be differentiated through them. Should the package offer the gradient in θ of
the statistic λ(x; θ) and of the critical value ĉ(θ)?

## Protocol of the prototype
Written on 2026-12-31 before the run. Pilot runs on five other observations of each case (replicates 900 to 904) served
to find errors, to choose the settings and to measure times. They suggested that finite differences come within a factor of
two of PyTorch's gradients, and that the exact slope of ĉ slows a search down.

**Question.** At equal accuracy, what do gradients of f(θ) = λ(x; θ) − ĉ(θ) save in calls and time when the ends of a set
{θ : f(θ) ≤ 0} are traced?
**Cases**, at level 0.9 with ĉ from `NeuralQuantile` fitted to 50,000 pairs. `gaussian-2` and `gaussian-5`: x ~ N(θ, I) with the
exact Waldo statistic. `noisy-2`: `Heteroscedastic(2)`, whose noise grows with |θ|. `flow-5`: `gaussian-5` with the log posterior
of a normalizing flow trained on 50,000 pairs. 20 observations each, seeds (111, 10 + case, replicate) with replicates 0 to 19.
**Methods for the ends.** All start from the same 2,000 posterior draws and those of them in the set, whose calls are left out.
- *Search*: the derivative-free search of the experiment on sets, `extremes`, which sees membership only.
- *Differences*: for each end, SLSQP maximizes ±θⱼ under f ≤ 0, with ∇f from p more calls of the public methods.
- *PyTorch, exact* and *PyTorch, smooth*: the same with ∇f by automatic differentiation. ĉ passes through the map from
  normal scores to statistics, linear between neighboring calibration statistics. *Smooth* averages its slope over 500 of them.
- *Grid*: `confidence_sets` on a regular grid, p = 2 only.

**Radii.** The crossings of f = 0 along 64 rays from a member, by bisection, by secants (values of f) and by Newton steps.
**Measures.** The error of an end in units of the interval's length, against the farthest member that any method found, a
search with 240,000 calls at p = 5 included. A call is one value of f. A value with its gradient counts as many calls as it
takes values in time, measured on 256 rows.
**Equal accuracy.** Each method has a ladder of settings, and its cheapest one counts whose mean error is at most 0.001 with
at most 1% of the ends off by more than 0.01. This is a tenth of the 1% in length that the experiment on sets asked for.
For radii: the steps until 99% of the rays are within 0.1%.

**Criterion 1.** In `gaussian-5` and in `flow-5`, the better PyTorch variant needs at most a third of the calls of the best
method without PyTorch. A tensor path repeats most functions of the table below, and p = 5 is where a grid ends.
**Criterion 2.** In the same cases it saves more time on 100 observations than one fit of the calibrator takes. A smaller
saving is not felt, since the fit comes first.
**Decision.** Gradients become work for 0.9.0 if both hold. **Stopping.** One run, no observation added. **Limits set by the
time.** One level, one fit for each case, no nuisance parameters, no `"pvalue"`.

## Results of the prototype
Commit 9d105bb, 80 observations, 14 minutes of CPU after 11 of pilots, one process and one thread. Python 3.13.18, NumPy 2.6.0,
SciPy 1.18.1, PyTorch 2.16.0, zuko 1.6.0. Every setting is in `trace.out`. The pilots used the same fitted calibrators. In
`noisy-2`, which has no posterior, the starting draws are x plus the noise at x.

**Both criteria fail by the protocol.** A later test below changes the reason for the second. The table has the cheapest setting
of each method that reaches equal accuracy at p = 5, with the mean error in lengths ± the standard error between observations. A
value with its gradient costs 3.7 values in `gaussian-5` and 2.6 in `flow-5`. The cases with p = 2 are in `trace.out`.

| Method | Error, gaussian-5 | Calls | with a gradient | Error, flow-5 | Calls | with a gradient |
|---|---|---|---|---|---|---|
| search | 0.00006 ± 0.00001 | 24,000 | | 0.00005 ± 0.00000 | 24,000 | |
| differences | 0.00089 ± 0.00008 | 335 | | 0.00059 ± 0.00006 | 407 | |
| PyTorch, exact | 0.00078 ± 0.00014 | 414 | 87 points | 0.00077 ± 0.00010 | 318 | 86 points |
| PyTorch, smooth | 0.00037 ± 0.00003 | 218 | 50 points | 0.00050 ± 0.00005 | 162 | 50 points |

**Corrections after an independent check.** `trace.out` adds the cost of a value with its gradient to the value already counted at
the same point. The table counts it once. Its times are left out, since *differences* called the public methods with their checks
and the PyTorch variants took values through a shortcut without them. With the shortcut for both, *differences* is faster than
*PyTorch, smooth*. The protocol calls 0.001 a tenth of the error allowed on sets. That was 2% for an end, so it is a twentieth.

- **Criterion 1 fails.** *Differences* needs 1.5 and 2.5 times the calls of *PyTorch, smooth* in `gaussian-5` and `flow-5`, and
  the limit was 3. With a gradient counted as one call beside its value the factors are 2.5 and 3.04, so `flow-5` would pass.
- **Criterion 2 fails for these solvers.** Over the search, *PyTorch, smooth* saves 6.9 s and 1.1 s on 100 observations, and one
  fit takes 10.5 s and 10.7 s. These times are from the run in `trace.out`. The solver takes one end after the other.
- **Most of the saving in calls comes from reading values of f.** From membership to values it is a factor of at most 72 and 59 at
  p = 5, and 11 with the 2,000 calls of the start.
- **The exact slope of ĉ is a poor gradient.** Between neighboring statistics the slope of the normal-score map has a standard
  deviation as large as its mean. ∇ĉ is only 5% of ∇f here, and the exact slope still doubles the iterations at p = 5.
- **Three candidates were too few in `noisy-2`.** `trace.py` checks the membership of the three farthest candidates of an end
  (`keep` now sets the number). That left 1 of 80 ends off by more than 1% for *differences* from 5 iterations on, and for
  *PyTorch, smooth* from 8 on. With all candidates checked neither has such an end there. *Differences* then reach equal accuracy
  at 5 iterations (0.00073 ± 0.00011) with 141 calls, against 114 for *PyTorch, smooth*. *PyTorch, exact* never reaches it.
- **Radii** within 0.1% take 10 or 11 bisections, 5 or 6 secants, or 3 or 4 Newton steps (*smooth*), which cost more.
- **Code:** 32 lines for the search, 41 for the solver and 18 for ĉ on tensors, for one level and one learner.

## Later test, 2026-12-31: all ends in one batch
This test came after the results and is outside the protocol (`batched.py`, `batched.out`, commit 9d105bb). A quasi-Newton solver
moves all ends of the 20 observations together, and its settings come from the pilot seeds. Each round fits a quadratic to f and
moves to its tip. The machine was shared, so no times were taken. The cheapest setting at equal accuracy:

| Gradient | Error, gaussian-5 | Calls | Rounds | Error, flow-5 | Calls | Rounds |
|---|---|---|---|---|---|---|
| differences | 0.00071 ± 0.00006 | 206 | 3 | 0.00083 ± 0.00009 | 207 | 3 |
| PyTorch, smooth | 0.00081 ± 0.00008 | 100 | 2 | 0.00031 ± 0.00004 | 103 | 3 |

- **Batching gives the gain in time, with or without gradients.** The search took 14.2 s and 23.2 s for 100 observations in
  `trace.out`. At its time per call the batched values take 0.2 s at most, without the solver's own algebra (an estimate from
  counts). Both variants save about 14 s and 23 s, more than one fit, so criterion 2 passes. Gradients add under 0.5 s.
- **Criterion 1 still fails**, with factors of 2.1 and 2.0. If a value with its gradient cost one call, they would be 4.4 and 3.7.
  In `gaussian-2` and `noisy-2` differences need 34 and 58 calls and *PyTorch, smooth* 36 and 51.

## Which functions would need a tensor path
"Lines" counts today's code that would have a second version, without comments and docstrings. Each row also needs tests of its
values and gradients against today's path. JAX would need the two networks written again.

| Function | What it needs | Differentiable in θ? | Lines |
|---|---|---|---|
| `Statistic.paired`, `grid` | checks and batches on tensors; a θ tensor now comes back as an array, without a gradient | if `fn` is | 28 |
| `LogPosterior`, `PosteriorRatio` | the density and the prior on tensors; SciPy priors have no gradient | yes, inside the support | 26 |
| `Waldo` | nothing learned: ∇λ = −2 Σ̂⁻¹(μ̂ − θ) in closed form, at fixed draws | yes | 74 |
| `ACORE`, `BFF` | the ratio on tensors; the reference term has no θ | yes; with nuisances `ACORE` has kinks | 30 |
| Adapters for `sbi` and PyTorch | leave out `no_grad` and the conversion | yes, with kinks for ReLU | 52 |
| `ClassifierRatio`; boosted trees as `estimator` | not possible through scikit-learn | trees are constant in pieces | |
| Normal scores | a smoothed slope | linear in pieces with noisy slopes; steps of 10⁻⁶ from rounding | 10 |
| `NeuralQuantile`, `critical_values` | the network, the scaling, the sort over levels | kinks of ReLU, where levels cross, and at the range's edge | 28 |
| `NeuralMonotone`, `pvalues` | the logit on tensors, the cutoff's map | almost everywhere; constant in τ in the extreme tails | 35 |
| `critical_values` of `"pvalue"` | ∇ĉ = −∂θĜ/∂τĜ at the end of the bisection | where Ĝ falls strictly | 18 |
| `"quantile_conformal"` | the slope of the fold that holds the order statistic | in pieces, jumps of slope | 34 |
| `"marginal_conformal"`, `"partition"` | nothing useful: the gradient is 0 or undefined | constant in pieces, with or without `randomize` | 60 |
| Discrete projection | the gradient of the chosen value of λ | jumps between values | 45 |
| Maximum over the nuisance grid | the gradient at the largest point | kinks where the point changes | 44 |

The table has 484 lines. The smallest pair, `LogPosterior` with `"quantile"`, has 144 (`paired`, `LogPosterior`, the adapters,
normal scores, `NeuralQuantile`), and 188 with the nuisance grid. Of the learners only the networks have a useful gradient.

## What users would gain
- **Sets without a grid** (#106, `2026-12-31-sets-without-a-grid`). Its interval search costs 12,000 calls at p = 5 and 48,000 at
  p = 10, and leaves 0.03% and 0.7% of the length. Here it leaves 0.19% at 12,000, since it starts from fewer members. The batched
  solver on values of f takes about 200 calls at p = 5. The volume comes from draws, which use membership alone.
- **Nuisances without a grid** (#110, `2026-12-31-nuisances-without-a-grid`), with gradients of ĉ in ν at q = 3. For `"quantile"`
  at 625 evaluations, a gradient counted as three, climbing loses 0.0012 ± 0.0005 of coverage and the search 0.0004 ± 0.0002. For
  `"pvalue"` climbing loses 0.0002 ± 0.0002 at 100 evaluations, a gradient counted as one. The search needs 625, part of 7 ms.
- **Training against a coverage-aware loss** needs gradients in the model's weights and is out of the issue's scope.

## What works today
- `sbi` 0.28.1 keeps its potentials in PyTorch. `posterior.potential(theta, x, track_gradients=True)` has a gradient.
- Also public and differentiable: `Statistic(fn).fn`, `LogPosterior(flow).posterior.model(x).log_prob(theta)`,
  `BFF(...).ratio.estimator` and, for an `sbi` posterior p, `LogPosterior(p).posterior.posterior.potential(...)`.
- A `NeuralQuantile` fitted alone has `scaler_` and `networks_`, which its docstring does not name. They give its prediction and
  the gradient. After `Calibrator.fit` no public attribute leads to the fitted networks or to the normal-score map.
- Differences of `paired` and `critical_values` work with steps of 0.01 standard deviations. At 10⁻⁶ errors reach 2.6.

## Recommendation
Close #111 without work for 0.9.0. A tensor path is a second version of 144 to 484 lines, and at p = 5 it saves about a factor of
2 in calls over differences and almost no time. **For #106**, the gain to look at is a batched solver that reads values of f. It
needs a test on curved sets and from several starts. **If gradients are wanted**, the smallest interface is
`calibrator.critical_values(theta, level, gradient=True)`. It returns ĉ and ∇ĉ as arrays, for `"quantile"` with `NeuralQuantile`
only, with a smoothed slope and an error elsewhere. Users add ∇λ of their own model.
**What would change this.** A need at p ≥ 10, where one gradient replaces 11 values at the cost of 2.6 to 3.7 (an extrapolation),
sets that fill too little of their ellipsoid for draws, or a statistic that takes seconds per call.
**Not tested.** p above 5, other levels and learners, `"pvalue"`, nuisances, sets in pieces, a critical value that dominates ∇f,
more than one fit, a GPU and JAX.
