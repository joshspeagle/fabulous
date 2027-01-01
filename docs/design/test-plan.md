# fabulous: test plan (v1)

How the requirement of [`spec.md`](spec.md) is tested. The rules of `CLAUDE.md` (Tests)
apply throughout: a test exists only when it catches a plausible bug no other test
catches; statistical tests are seeded with tolerances from the Monte Carlo error; a
failing test is fixed at its cause, never by loosening a tolerance, skipping it or
changing its seed.

## 1. Layout and running

* `tests/test_<module>.py`, one file per public module, plus `tests/test_coverage.py`
  for the end-to-end coverage tests and `tests/golden/` for the comparison with
  `lf2i` 0.4.2.
* Fast tests (the default) finish in under 2 minutes in total on one core. Tests that
  need many replicates, or take more than 5 s, are marked `slow`; CI runs them on pushes
  to `main`, on request, and on pull requests with the label `slow-tests`.
* Optional dependencies: tests that need `sbi` or CatBoost are skipped by
  `pytest.importorskip` when the extra is missing, and CI has one job with all extras
  and one with none, so both paths run. PyTorch is a core dependency (DECISIONS #60), so
  its tests always run.
* Coverage floor: 90% of lines in `src/fabulous/`, measured on the fast tests with all
  extras (the floor of Josh's recent packages).

## 2. Models with exact answers (`fab.examples`)

Each example is public, documented, and gives its exact quantities, so tests and
tutorials share one implementation. Every example exposes `simulate(theta, *, rng)`,
`prior` (with `log_prob` and `sample`), and the exact functions below.

Monte Carlo tolerances use Clopper–Pearson intervals. A test that asserts at each of m
grid points uses confidence level 0.999^(1/m) per point (Šidák), so the whole test fails
by chance with probability at most 0.001. "5 se" below is the Clopper–Pearson
interval at 5σ, for a one-sided assertion that a method under-covers.

| Model | Definition | Exact quantities |
|---|---|---|
| `GaussianMean(dim, sigma, prior_scale)` | X ~ N(θ, σ²I), prior θ ~ N(0, τ²I) | the conjugate posterior (`posterior`, a `PosteriorModel`); the law of the Waldo and log-posterior statistics under θ, a scaled noncentral χ² with p degrees of freedom, hence exact c_α(θ), G(t ∣ θ) and Neyman sets |
| `Heteroscedastic(dim)` | X ~ N(θ, diag(σ(θ)²)), σ(θ) = 0.3 + 0.2∣θ∣ | the law of ‖X − θ‖² (a weighted χ² mixture, by numerical inversion with stated error): exact c_α(θ) that varies strongly with θ |
| `Counting(s, b)` | X ~ Poisson(b + sθ), θ ≥ 0 | the exact distribution of the likelihood-ratio statistic by finite Poisson sums: exact c_α(θ) for a discrete statistic; Feldman–Cousins sets as a reference |
| `OnOff(s, b, tau)` | the on-off counting model of Dalmasso et al. 2024, signal θ, nuisance ν | the exact law of a statistic at each (θ, ν) by finite Poisson sums over the two counts, and the exact critical value of the maximum over a grid of ν; the nuisance tests of §4 |
| `GaussianMixture()` | the two-component location mixture of the inherited tutorials | none closed-form; tutorials and Waldo-versus-posterior comparisons |

The exact functions are themselves tested against Monte Carlo at large sample sizes
(slow), once.

## 3. Unit and property tests

Per module, the contracts of the spec:

* **Inputs (spec §4).** Shape promotion of θ (scalar, 1-D, 2-D) and rejection of wrong
  shapes with the argument named; mismatched leading lengths raise; NumPy and PyTorch
  inputs give identical float64 NumPy outputs; inputs are not modified (checked by
  comparing copies, for every public function, in one parametrized test); the same seed
  gives the same result and different seeds different results for every function that
  draws; results do not depend on `batch_size` (parametrized over 1, 7 and the
  default). Inputs of inference that differ from the calibration pairs in shape or in names
  raise with the fix, and scikit-learn's `check_estimator` passes but for the name of the
  argument `x` and one-dimensional θ.
* **Adapters (spec §5).** Each adapter on a minimal fake object and, with the extra
  installed, on a real `sbi` posterior and ratio estimator trained in seconds on
  `GaussianMean(1)`, and a likelihood network; `ClassifierRatio` clipping warns past 1%;
  unknown objects raise with the accepted kinds listed.
* **Statistics (spec §6).** Each built-in matches its formula on `GaussianMean` with
  the exact posterior to 1e-10; `grid` equals `paired` on the Cartesian product (the base
  implementation and every override); orientation (S1): the statistic is minimal near the
  posterior mode; `PosteriorRatio` stays finite for log densities near −700, where the
  inherited quotient of exponentials fails (regression for D-20); Waldo's batched
  Cholesky path agrees with explicit inversion and raises on a non-positive-definite
  covariance with the observation's index; ACORE and BFF on a reference of one point
  reduce to the log ratio; `Statistic(fn, larger_means="agreement")` negates.
* **Calibrators (spec §7).** Quantile rearrangement removes crossings and warns with the
  fraction repaired; asking for an unfitted level raises with the fitted levels listed;
  `pvalues` on `"quantile"` raises `TypeError`; split conformal's cutoff index and p-value
  formula against a hand-computed example, including ties, and ĉ = ∞ when
  α < 1/(n + 1); `"pvalue"` never draws tᵢ as a cutoff for pair i; partition conformal uses disjoint halves for the tree and the
  quantiles and no cell's conformal half is below `min_cell_size`; the budget warning fires exactly at the
  threshold of S9, including for a level first requested after fitting; extrapolation warns
  once per call, also for a θ inside the bounding box but in a hole of the calibration
  θ; a calibrator refuses inference with a statistic other than the one it was fitted
  with; a fitted calibrator round-trips
  through pickle with identical predictions.
* **Inversion and results (spec §8).** Sets equal the brute-force comparison
  `λ ≤ ĉ` and `p̂ > α` on random inputs; several levels from one call equal separate calls
  and are nested; `volume`, `empty`, `full` on hand-built masks; `intervals` is the outer
  projection; `contains` at an off-grid θ agrees with evaluating p̂ at θ, and differs
  from the nearest grid point's answer in a case built to make them differ;
  each `GridWarning` fires on its case and not otherwise.
* **Diagnostics (spec §10).** `coverage` on synthetic indicators with a known coverage
  function recovers it within its bands (slow); Clopper–Pearson intervals against a hand-computed
  case; `DataReuseWarning` fires when diagnostic θ share any row with the calibration θ,
  including a subset, and not otherwise; indicators are taken at the true θ, not
  snapped to the grid. The test of local coverage rejects a valid method at most as often as its
  level and finds a shortfall in a part of θ. `diagnose` gives the numbers of the separate calls
  from one evaluation of the statistic at the pairs.
* **Sampled sets (spec §8.6).** Volumes and intervals agree with exact sets of known shape within the
  returned error; members are in the set; each `SamplingWarning` fires on its case; sets not found
  are marked and refused where a volume is needed.
* **Files and tables (spec §8.5).** Every result is equal after `save` and `load`; damaged and foreign files
  raise; files of the format written by a release still load; the columns and the order of the rows
  of each table.
* **Score (spec §7.1).** `Calibrator.score` equals the pinball loss computed by hand, orders learners
  by their exact coverage error and serves a search of scikit-learn. It warns on reused pairs and not
  on the folds of a design that repeats its θ.
* **Warnings (spec §11).** Calls in several threads leave the filters and later warnings of the process as they
  were, and the warnings of a user's statistic reach the user.

## 4. Coverage tests (the guarantees of spec §2)

These are the tests that justify the package. Each is seeded, and its tolerance is
derived, not tuned.

* **Exact coverage of a calibrated cutoff.** On `GaussianMean`, `Heteroscedastic` and
  `Counting`, the local coverage of a fitted calibrator at each θ of an evaluation grid is
  computed exactly from the true law: C(θ) = F_θ(ĉ_α(θ)) for `"quantile"`, and the
  analogous integral for `"pvalue"`. No Monte Carlo error enters the evaluation. The
  assertions follow spec §2.2, which says what a learned calibrator should do, rather
  than a fixed worst-case target it is not expected to meet:
  * with the true c_α or G plugged in, coverage is 1 − α at every θ to 1e-10 (at least
    1 − α for `Counting`): this isolates inversion from estimation;
  * for `"quantile"`, coverage averaged over the proposal r(θ) is within
    3√(α(1 − α)/n) of 1 − α at n = 50,000 in each seed (at least 1 − α within it for
    `Counting`): the pinball loss's first-order condition puts a fraction 1 − α of the
    calibration statistics below the fit, so the errors cancel on average up to that
    fraction's sampling error and an overfitting bias of lower order in n. A classifier
    has no such property at a fixed level, so for `"pvalue"` the average is recorded,
    not asserted (DECISIONS #23);
  * for `"quantile_conformal"`, coverage averaged over r(θ), in the five seeds' mean, is
    at least CV+'s bound 1 − 2α − √(2/n) within three standard errors of that mean, at
    every size (spec §7.2.1); its cutoffs equal the CV+ order statistic computed by
    sorting the n values, never lower, and higher by at most the bound of spec §7.2.1;
  * the worst deficit over the grid, in the five seeds' mean, is smaller at n = 50,000
    than at 2,000 (consistency: the local error's standard deviation falls fivefold),
    on the continuous examples; on `Counting` the worst deficit is the mass of one atom
    left outside the set, which need not fall with n (DECISIONS #87);
  * the worst deficit at n = 10,000 does not exceed this implementation's recorded value
    by more than three seed standard deviations: a regression guard, not a property of
    the method, recorded in `notes/experiments/2026-12-05-calibrators/e3`, which agrees
    with the benchmarks of issue #4 on the models they share, and lowered when a change
    lowers the measured deficits;
  * on five hard cases with an exact law (a scale that varies by a factor 10³ over the
    proposal, a share 0.3 of infinite statistics, a step in the law, a law that changes
    within 1% of the range at an edge, and the maximum over ν on `OnOff` with the
    likelihood ratio at ν = 1, whose law moves with ν), the worst deficit at n = 10,000, in
    the five seeds' mean, is within the same bound for the method on `Heteroscedastic`,
    whose scale is smooth. A level that a method fails on a case is a strict expected
    failure that names its cause and the plan, in the method's file of
    `tests/recorded_coverage/`. A level whose mean is within two standard errors of its
    bound is listed there with its numbers and not tested.
  Levels 0.68, 0.90 and 0.95.
* **End to end.** On `GaussianMean(1)` and `GaussianMean(2)`, with the default
  calibrator fitted on 10,000 pairs: for `LogPosterior`, `PosteriorRatio` and
  `Waldo.from_moments` with the exact posterior, at every θ of a 20-point grid (25 points
  in 2-D), the empirical coverage of 2,000 replicates, by `ConfidenceSets.contains` (and
  by `fab.coverage_exact` once milestone 4.1 adds it), agrees with the exact coverage of
  the same fitted calibrator, computed as above, within Šidák-adjusted Clopper–Pearson
  intervals (slow): the pipeline delivers what the calibrator implies. The sampled
  `Waldo`, `ACORE` and `BFF`, without a closed-form law, cover on average over the prior
  with the quantile calibrator (DECISIONS #30).
* **Statistic does not matter for validity** (spec §2.1). A deliberately bad posterior
  (the exact one shifted by one standard deviation and twice too narrow) gives sets that
  are larger but still cover to the same tolerance: the pipeline agrees with their exact
  coverage, and their worst local deficit is within that recorded for the exact
  posterior's statistic. Its credible regions do not (asserted to under-cover at some θ
  by more than 5 se, which documents why the package exists).
* **Conformal guarantees** (spec §2.3). Over 200 independent calibration draws, the
  mean marginal coverage of split conformal is at least 1 − α within its Monte Carlo
  interval, and at most 1 − α + 1/(n + 1) within it; partition
  conformal reaches it within every cell (slow). Split conformal under-covers locally on
  `Heteroscedastic`, asserted, so the baseline stays honest.
* **Discrete statistics.** On `Counting`, with the exact cutoffs coverage is at least
  nominal at every θ; with `randomize=True`, `"marginal_conformal"` and `"partition"` cover
  exactly the nominal level on average over the prior within their Monte Carlo interval,
  with the count as the statistic, while their non-randomized sets over-cover; the projection of spec §7.2 never lowers coverage relative to the
  unprojected estimate; the inequality conventions of spec §1 are exercised at ties.
* **Nuisances** (spec §9). On `OnOff`, with the fixed-background statistic whose law
  moves with ν: the cutoffs and p-values of `"max"` equal the maximum over the nuisance
  grid of those of the joint calibration on (θ, ν) (a regression test for the minimum);
  `"max"` and `"average"` cover on average over the proposal, while the minimum
  under-covers by more than ten standard deviations; the worst local deficit of `"max"`
  over a (θ, ν) grid does not regress from its recorded value; and the worst deficit of
  `"average"`, at the largest ν, is recorded (without asserting), so the documentation's
  claim is backed by a number.
* **Diagnostics find failure.** `fab.coverage` applied to credible regions of the
  deliberately bad posterior flags the under-covering θ (its upper band below nominal)
  on held-out data (slow).

## 5. Golden comparison with `lf2i` 0.4.2

Phase 2 merges upstream 0.4.2 (DECISIONS #8) and, before any refactor, records its
outputs on fixed inputs into `tests/golden/` with a manifest: the inputs' seeds, each
output's SHA-256, and its tolerance.

* Deterministic computations shared by both packages are compared to 1e-12: Waldo from
  given moments, the posterior statistics from a given model (up to the orientation sign
  of S1), Neyman inversion given p-values, split conformal. Inversion given critical
  values is recorded but not compared: fabulous inverts only the cutoffs of a fitted
  `Calibrator`, λ ≤ ĉ(θ), which the end-to-end tests check against `contains` and the
  exact laws (DECISIONS #31).
* Computations whose design changed (ACORE's optimizer, CatBoost calibrators, the
  power regression) are not compared numerically; each difference is listed in the
  manifest with the decision that made it (S5, S6, DECISIONS #7).
* A difference found later in a compared computation is either fixed or recorded as a
  decision, with a test that shows the old and new values and a changelog fragment.

## 6. Requirement map

| Spec section | Tests |
|---|---|
| §1, §2 | §4 all |
| §3 | packaging job in CI: wheel builds, `import fabulous` imports neither PyTorch nor an extra (checked through `sys.modules`) |
| §4 | §3 Inputs |
| §5 | §3 Adapters |
| §6 | §3 Statistics; §4 end to end; §5 |
| §7 | §3 Calibrators; §4 exact coverage, conformal, discrete |
| §8 | §3 Inversion and results |
| §9 | §4 Nuisances |
| §10 | §3 Diagnostics; §4 diagnostics find failure |
| §11 | each warning's case in §3; no function prints (captured stdout is empty across the suite, checked by a fixture) |
| §12 | smoke tests: each plot function draws on the Agg backend and returns its axis; figures are checked visually through the documentation build, not by image comparison |
| §13, §14 | none (out of scope, removals) |
