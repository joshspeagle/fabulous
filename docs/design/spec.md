# fabulous: specification (v1)

This is the requirement. Every change in Phases 2 to 6 implements part of it, and every
review checks the code against it. A change that departs from it edits it in the same
commit and records the departure in `notes/DECISIONS.md`. Decisions taken while writing
it are in §15, numbered S1, S2, and so on. Section numbers are stable; cite them as
"spec §5.3".

Inputs: `docs/design/vision.md`, `notes/inventory.md` (items `D-nn`),
`research_notes/literature.md`, `notes/DECISIONS.md` #1 to #14, and the calibrator
benchmarks of issue #4 (`notes/experiments/`).

## 1. Notation

| Symbol | Meaning |
|---|---|
| θ ∈ Θ ⊂ ℝᵖ | the parameters of interest, `p = theta_dim` |
| ν ∈ N ⊂ ℝ^q | nuisance parameters, when present (§9) |
| x | one observation: an array of any shape `event_shape`, which may itself hold a batch of n i.i.d. draws; fabulous never looks inside it |
| F_θ | the law of x under θ, available only through a simulator |
| λ(x; θ) | a test statistic, oriented so that **larger values mean x agrees less with θ** (S1) |
| Λ_θ | the random variable λ(X; θ) with X ~ F_θ |
| G(t ∣ θ) | the survival function P(Λ_θ ≥ t) |
| c_α(θ) | the critical value: the (1 − α) quantile of Λ_θ |
| p(x; θ) | the p-value G(λ(x; θ) ∣ θ) |
| α, 1 − α | the significance level and the confidence level (`level`) |
| R_α(x) | the confidence set {θ : p(x; θ) > α}, equivalently {θ : λ(x; θ) ≤ c_α(θ)} |
| r(θ) | the proposal from which calibration parameters are drawn |
| π(θ) | a prior, when a statistic uses one |
| π̂(θ ∣ x) | an estimated posterior density |

Coverage of a method that maps x to a region R(x) is the function
C(θ) = P_{X ~ F_θ}(θ ∈ R(X)). A method is **locally valid** at level 1 − α when
C(θ) ≥ 1 − α for every θ, and **marginally valid** under a prior π when
∫ C(θ) π(θ) dθ ≥ 1 − α. fabulous targets local validity; Bayesian credible regions
and split conformal sets are marginally valid at best.

## 2. Guarantees

fabulous makes, and its documentation states, exactly these claims:

1. **Neyman.** If the calibrator returned the true c_α or G, then R_α has coverage
   exactly 1 − α at every θ for a continuous statistic, and at least 1 − α for a
   discrete one, under any prior and for any observation size. This holds for *any*
   statistic: a poor model lowers power (larger sets), not validity.
2. **Estimated calibration.** With an estimated ĉ_α, the coverage at θ is
   P(Λ_θ ≤ ĉ_α(θ)), so the local coverage error equals the calibration error of the
   (1 − α) quantile at θ. fabulous reports this error where it can estimate it (§10) and
   never claims exact validity for a regression calibrator.
3. **Conformal calibrators** (§7.4, §7.5) carry finite-sample guarantees: split
   conformal is valid marginally over r(θ); partition conformal is valid marginally over
   r(θ) restricted to each cell of its partition. Both statements are exact in finite
   samples and are stated as such, not as local validity.
4. **Nuisance parameters** (§9): the `"max"` strategy keeps local validity in (θ, ν) to
   the accuracy of the calibrator; the `"average"` strategy is valid at θ on average over
   the nuisance proposal, which the documentation says plainly.
5. **The proposal r(θ)** affects the accuracy of calibration where it puts few points,
   never the definition of validity. The prior π, if a statistic uses one, affects power
   only.

## 3. Package shape

* Distribution `fabulous-sbi`, import `fabulous`, conventionally `import fabulous as fab`
  (DECISIONS #6). Python 3.10 to 3.13.
* Core dependencies: NumPy ≥ 1.26, SciPy ≥ 1.11, scikit-learn ≥ 1.5, matplotlib ≥ 3.8
  (DECISIONS #7). Extras: `torch` (PyTorch models and tensors, neural calibrators),
  `sbi` (adapters for `sbi` objects), `docs`, and dependency groups `dev`, `docs`.
  Importing `fabulous` imports none of the extras; an adapter that needs one raises
  `ImportError` naming the extra to install.
* One flat public namespace. Everything a user needs is `fab.<name>`; submodules exist for
  organization and for `fab.examples`, `fab.plot` and `fab.adapters`, which are public.
* The package does not train models (DECISIONS #5) and has no command-line interface.

### 3.1 Public names (v1)

| Group | Names |
|---|---|
| Parameter space | `Grid` |
| Statistics | `Statistic`, `LogPosterior`, `PosteriorRatio`, `Waldo`, `ACORE`, `BFF` |
| Calibration | `Calibrator` |
| Results | `ConfidenceSets`, `PValues`, `CoverageReport`, `PowerReport` |
| Diagnostics | `coverage`, `coverage_exact`, `power`, `power_exact` |
| Models | `as_posterior`, `as_ratio`, `PosteriorModel`, `RatioModel` (protocols) |
| Warnings | `FabulousWarning`, `CalibrationWarning`, `GridWarning`, `DataReuseWarning` |
| Submodules | `fab.examples`, `fab.plot`, `fab.adapters` |
| Metadata | `__version__` |

`fab.examples` holds the models with exact answers that the tests and tutorials share;
their list and exact quantities are in `test-plan.md` §2.

Anything not listed is private (leading underscore in its module) and may change without
notice.

## 4. Arrays, dtypes, devices and randomness

* **Parameters** are arrays of shape `(n, p)`. A 1-D array of length n is accepted when
  p = 1 and promoted to `(n, 1)`; a scalar is promoted to `(1, 1)`. Anything else raises
  `ValueError` naming the argument and the expected shape.
* **Observations** are arrays of shape `(n, *event_shape)`. The leading axis always
  indexes observations; a single observation must keep its leading axis of length 1. A
  function that receives observations and parameters checks that their leading lengths
  agree where they must be paired.
* **Accepted types**: NumPy arrays, anything `numpy.asarray` accepts, and PyTorch
  tensors. Tensors are passed to PyTorch models unconverted, on the model's device;
  everything fabulous computes itself is NumPy float64. **Outputs** are NumPy float64
  (or bool for masks), on the CPU (fixes D-14's mixed returns).
* Public functions never modify their inputs.
* **Randomness**: every function that draws takes `rng`, keyword-only, accepting a
  `numpy.random.Generator`, an integer seed or `None` (a fresh unseeded generator). The
  same `rng` gives the same result. Where PyTorch draws (posterior sampling for Waldo),
  a `torch.Generator` is seeded from the NumPy generator.
* **Validation**: public inputs are validated on entry with `ValueError` or `TypeError`
  whose message names the argument and what was expected; never `assert` (D-15). A NaN
  statistic raises `ValueError` with the index of the offending pair; `+inf` is allowed
  (a θ the model rules out).
* **Batching**: every function that evaluates a model over many pairs takes
  `batch_size` (keyword-only, default chosen per model, §5) so memory stays bounded;
  results do not depend on it.

## 5. Models

fabulous consumes trained models through two protocols and adapters (DECISIONS #5).

### 5.1 Protocols

```python
class PosteriorModel(Protocol):
    def log_prob(self, theta: Array, x: Array) -> Array: ...
        # paired: theta (n, p), x (n, *event_shape) -> (n,), log π̂(θᵢ | xᵢ)
    def sample(self, n: int, x: Array, *, rng) -> Array: ...   # optional, for Waldo
        # x (m, *event_shape) -> (m, n, p)

class RatioModel(Protocol):
    def log_ratio(self, theta: Array, x: Array) -> Array: ...
        # paired: -> (n,), log r̂(x; θ) = log p(x | θ) − log p(x), up to a constant in θ
```

Both are paired and batched. fabulous builds grid evaluations (every observation
against every grid point) from paired calls in chunks of `batch_size`, so a model author
writes one vectorized method.

### 5.2 Adapters

* `fab.as_posterior(obj)` returns a `PosteriorModel` for: an object already satisfying
  the protocol (returned unchanged); an `sbi` posterior (`fab.adapters.SbiPosterior`,
  which batches over observations with `sbi`'s batched methods where they exist);
  any callable `x -> torch.distributions.Distribution` (covers `zuko` flows and
  conditional `nflows`; `fab.adapters.DistributionPosterior`).
* `fab.as_ratio(obj)` returns a `RatioModel` for: an object satisfying the protocol; an
  `sbi` ratio estimator (`fab.adapters.SbiRatio`); a fitted scikit-learn classifier with
  `predict_proba` trained to separate (θ, x) pairs from the joint (label 1) and from the
  product of marginals (label 0), on the input `hstack(θ, x.reshape(n, -1))`
  (`fab.adapters.ClassifierRatio`, log odds as the log ratio, with probabilities clipped
  to [1e-12, 1 − 1e-12] and a `CalibrationWarning` when clipping happens on more than 1%
  of pairs).
* Statistics call `as_posterior` or `as_ratio` on what they are given, so users rarely
  call them. An object that fits no adapter raises `TypeError` listing what is accepted.

## 6. Statistics

### 6.1 The `Statistic` contract

```python
class Statistic:
    theta_dim: int
    def paired(self, x, theta, *, batch_size=None, rng=None) -> np.ndarray:   # (n,)
    def grid(self, x, grid, *, batch_size=None, rng=None) -> np.ndarray:      # (n_obs, n_grid)
```

* Oriented by S1: larger means less agreement.
* `paired` evaluates λ(xᵢ; θᵢ); `grid` evaluates λ(xᵢ; θⱼ) for every observation and
  every grid point. The base class implements `grid` from `paired` by chunked
  broadcasting; a subclass overrides it only for speed.
* A statistic is stateless apart from the model it wraps and its options, and is
  picklable when its model is.
* `fab.Statistic(fn, *, theta_dim, larger_means="disagreement")` wraps a user callable
  `fn(x, theta) -> (n,)` evaluated paired; `larger_means="agreement"` negates it.

### 6.2 Built-in statistics

Each is a `Statistic` subclass whose constructor takes the model first and options
keyword-only.

| Name | λ(x; θ) | Model | Source |
|---|---|---|---|
| `LogPosterior(posterior)` | −log π̂(θ ∣ x) | `PosteriorModel` | FreB, Carzon et al. 2026 |
| `PosteriorRatio(posterior, prior)` | −[log π̂(θ ∣ x) − log π(θ)] | `PosteriorModel`, prior with `log_prob` | inherited, fixes D-20, D-31 |
| `Waldo(posterior, *, n_samples=1000)` | (μ̂(x) − θ)ᵀ Σ̂(x)⁻¹ (μ̂(x) − θ), with μ̂, Σ̂ the mean and covariance of `n_samples` posterior draws | `PosteriorModel` with `sample` | Masserano et al. 2023 |
| `Waldo.from_moments(mean, cov)` | the same, with μ̂ = `mean(x)` of shape (n, p) and Σ̂ = `cov(x)` of shape (n, p, p) or (n, p) for diagonal | two callables | Masserano et al. 2023 |
| `ACORE(ratio, *, reference)` | max_{θ′ ∈ reference} log r̂(x; θ′) − log r̂(x; θ) | `RatioModel` | Dalmasso et al. 2020 |
| `BFF(ratio, *, reference)` | log mean_{θ′ ∈ reference} r̂(x; θ′) − log r̂(x; θ), the mean taken in log space (`logsumexp`) | `RatioModel` | Dalmasso et al. 2024 |

* `reference` for ACORE and BFF is a `Grid` or an array of points over which the
  maximum or the average is taken. For BFF, reference points are draws from the prior
  that defines the Bayes factor (or a grid with weights; `Grid.weights`, §8.1). The
  maximum is over the reference only; there is no continuous optimizer in v1 (S5).
* Waldo from a point predictor and a variance model is `Waldo.from_moments` with the
  fitted predictor's `predict` methods; fabulous fits neither (DECISIONS #5). For
  p = 1, `cov` may return variances of shape (n,).
* Covariances are inverted by Cholesky solves, batched over observations (D-30); a
  covariance that is not positive definite raises with the observation's index.
* Waldo draws posterior samples once per observation per call and caches nothing
  between calls.

## 7. Calibration

### 7.1 The `Calibrator`

```python
cal = fab.Calibrator(statistic, *, method="auto", levels=None, estimator=None)
cal.fit(theta, x, *, rng=None, batch_size=None)          # evaluates λ(xᵢ; θᵢ), then fits
cal.fit_statistics(theta, t, *, rng=None)                # when λ was computed elsewhere
cal.critical_values(theta, level) -> np.ndarray          # (n,) or (n, k) for k levels
cal.pvalues(x, grid, *, batch_size=None) -> fab.PValues
cal.confidence_sets(x, grid, level, *, batch_size=None) -> fab.ConfidenceSets
```

* `method` is one of `"pvalue"` (amortized survival function, all levels at once),
  `"quantile"` (critical values at the levels given in `levels`), `"conformal"`
  (split conformal), `"partition"` (partition conformal), or `"auto"`, which means
  `"pvalue"` (S6; set by the benchmarks of issue #4, §7.6).
* `estimator` overrides the default learner of `"pvalue"` or `"quantile"`: for
  `"pvalue"`, a scikit-learn-compatible classifier with `predict_proba`, which must be
  monotone in τ for the guarantee of §7.3 (a `CalibrationWarning` reports the fraction
  of evaluated (τ, θ) where it is not); for `"quantile"`, a callable `level -> regressor`
  that returns an unfitted scikit-learn-compatible quantile regressor for that level.
  `None` takes the default of §7.6.
* `levels` is required for `"quantile"` (a float or a sequence), ignored with a warning
  otherwise. Asking `critical_values` or `confidence_sets` for a level a `"quantile"`
  calibrator was not fitted at raises `ValueError` listing the fitted levels (fixes
  D-11, D-12).
* `pvalues` is available for `"pvalue"`, `"conformal"` and `"partition"`; on a
  `"quantile"` calibrator it raises `TypeError` explaining that quantile calibration
  yields critical values at fixed levels.
* `fit` and `fit_statistics` return `self`. A calibrator records the number of
  calibration pairs, the parameter bounds they span, and a fingerprint of the
  calibration data (§11.3).
* Predictions at parameters outside the bounds spanned by the calibration θ emit a
  `CalibrationWarning` (extrapolation) once per call.
* A fitted calibrator is picklable. There is no other persistence format in v1.

### 7.2 Quantile calibration (`"quantile"`)

Estimates ĉ_α(θ) for each requested level by quantile regression of tᵢ = λ(xᵢ; θᵢ) on
θᵢ with the pinball loss. With several levels, the predictions are made monotone in the
level at each θ by sorting (a rearrangement, Chernozhukov, Fernández-Val & Galichon
2010), and a `CalibrationWarning` reports the fraction of θ where crossing was repaired
(fixes D-25).

### 7.3 Amortized p-values (`"pvalue"`)

Estimates the survival function Ĝ(t ∣ θ) for all t at once.

1. Augment: for each calibration pair, draw `n_cutoffs` cutoffs τ (default 5, S7) from
   the empirical distribution of the calibration statistics, conditionally on θ when
   p ≤ 3 (by resampling within quantile bins of θ holding at least 50 pairs each) and
   marginally otherwise; label each (τ, θᵢ) with 1{tᵢ ≥ τ}.
2. Fit a probabilistic classifier of the label on (τ, θ) that is monotone
   non-increasing in τ.
3. p̂(x; θ) = Ĝ(λ(x; θ) ∣ θ).

Ties: the label uses ≥, so for a discrete statistic Ĝ estimates P(Λ ≥ t), and the
resulting test is conservative, as the Neyman construction requires.

### 7.4 Split conformal (`"conformal"`)

ĉ_α is the ⌈(n + 1)(1 − α)⌉-th smallest calibration statistic, independent of θ; the
p-value is (1 + #{i : tᵢ ≥ λ(x; θ)}) / (n + 1). It is the baseline the documentation
compares against: valid marginally over r(θ), not locally.

### 7.5 Partition conformal (`"partition"`)

Partition Θ into cells, then apply split conformal within each cell (Mondrian conformal,
in the spirit of TRUST, Cabezas et al. 2024). The partition is the leaves of a
regression tree of tᵢ on θᵢ (or of the ranks of tᵢ), fitted on one half of the
calibration set with a minimum leaf size of `min_cell_size` (S8); the conformal
quantiles use the other half. Valid marginally over r restricted to each cell.

### 7.6 Defaults

The default learners for `"pvalue"` and `"quantile"` are chosen from the measured
evidence of issue #4 and recorded in S6 with the numbers that carry them. They must
come from scikit-learn (DECISIONS #7). Each default is fixed: no hyperparameter search
at fit time unless `estimator` asks for one.

### 7.7 Budget warnings

`fit` emits a `CalibrationWarning` when the calibration set is too small for a level to
be estimated locally: when n · α / m < 20, where m is the number of effective
neighborhoods (for `"quantile"` and `"pvalue"`, m = 10ᵖ; for `"partition"`, the number of
cells), for the smallest α requested or, for `"pvalue"`, α = 0.05. The warning names the
level, n, and the n that would remove it. (S9 records the threshold and its source.)

## 8. Inversion and results

### 8.1 `Grid`

```python
fab.Grid(points, *, names=None, weights=None)                 # arbitrary points (m, p)
fab.Grid.regular(bounds, n, *, names=None)                    # Cartesian product, n per axis or a sequence
fab.Grid.sample(dist_or_callable, m, *, rng=None, names=None) # points drawn from a prior
```

A `Grid` holds `points` (m, p) float64, optional parameter `names`, `bounds` (p, 2),
optional `weights` (m,) summing to one (used by BFF and by `volume`), and, for regular
grids, `shape` and `spacing`. It is immutable and cheap to pass around.

### 8.2 Construction

`cal.confidence_sets(x, grid, level)` evaluates `statistic.grid(x, grid)` once and
compares it with ĉ_α on the grid (or p̂ with α) for each level. `level` may be a
sequence; sets at several levels share the one evaluation.

### 8.3 `ConfidenceSets`

Holds `mask` (n_obs, n_levels, m) bool, `grid`, `levels`, and, when available,
`pvalues` (a `PValues`).

* Indexing: `sets[i]` is the sets of observation i (keeps the levels axis);
  `sets.at(level)` keeps one level. Length is n_obs.
* `points(i, level)`: the grid points in the set.
* `contains(theta)`: membership of arbitrary parameter values, by the nearest grid point
  (regular grids) or nearest neighbor; returns (n_obs, n_levels) for one θ per
  observation.
* `volume`: (n_obs, n_levels), the set's share of the grid's weight (uniform when the
  grid has none), times the volume of `bounds` for a regular grid.
* `intervals()`: per observation, level and coordinate, the projection [min, max] of the
  set on that axis.
* `empty`, `full`: bool (n_obs, n_levels).
* `plot(i=0, **kwargs)`: `fab.plot.sets` for one observation.

Construction emits a `GridWarning` when a set touches the grid's boundary (it may be
truncated) or covers the whole grid, and when a set holds fewer than 5 grid points
(the grid is too coarse to represent it), each once per call with counts.

### 8.4 `PValues`

Holds `values` (n_obs, m) float64 in [0, 1] and `grid`; `.sets(level)` returns
`ConfidenceSets`; `.plot(i=0)`.

## 9. Nuisance parameters

When the simulator has nuisance parameters ν, calibration pairs carry the full
parameter (θ, ν) and the statistic is a function of x and θ only (for example a
posterior marginalized over ν, or ACORE with a reference over (θ, ν) and the maximum
taken over ν). The `Calibrator` takes `nuisance=` with one of:

* `"average"` (default): calibrate on θ alone, so ĉ_α(θ) is the quantile of Λ under
  θ and ν drawn from its calibration proposal. Valid at θ on average over that proposal.
* `"max"`: fit on (θ, ν), then ĉ_α(θ) = max over a nuisance `Grid` (`nuisance_grid=`)
  of ĉ_α(θ, ν), and p̂(x; θ) = min over the grid of p̂(x; θ, ν). Locally valid in
  (θ, ν) up to calibration error and the grid's resolution; conservative.

The calibration data then pass `theta` of shape (n, p + q) with `theta_dim=p` naming the
split: the first p columns are θ. The hybrid (profile) construction of LF2I is research
track (§13, S10).

## 10. Diagnostics

### 10.1 Coverage

```python
fab.coverage(sets_or_indicators, theta, *, grid=None, level=None, rng=None) -> fab.CoverageReport
fab.coverage_exact(method, simulator, theta, *, n_rep, rng=None) -> fab.CoverageReport
```

* `fab.coverage` takes either `ConfidenceSets` built on held-out pairs (θᵢ, xᵢ), with
  `theta` the true θᵢ, or a bool array of indicators 1{θᵢ ∈ R(xᵢ)} from *any* method
  (credible regions, conformal sets). It estimates C(θ) by a probabilistic classifier of the
  indicator on θ (the same learner family as §7.6) and returns bands
  from a nonparametric bootstrap of that fit (`n_boot`, default 100), plus binned
  binomial (Wilson) intervals on a partition of θ for an estimate that does not depend
  on the learner (S11, fixes D-24).
* `fab.coverage_exact` simulates `n_rep` observations at each θ of `theta` with
  `simulator(theta, rng=rng)` (shape (n, *event_shape)), applies `method(x)` (anything
  that returns `ConfidenceSets` or a bool membership function), and reports the
  empirical coverage with Wilson intervals. It is the reference the tests use.
* Region methods that are not fabulous sets plug in through indicators; helpers in
  `fab.adapters` compute indicators for highest-posterior-density regions of a
  `PosteriorModel` on a grid.

### 10.2 `CoverageReport`

Holds `theta` (k, p), `estimate`, `lower`, `upper` (k,), `level` (nominal), and for the
binned estimate `bins`. Methods: `undercovered(tol=0)` (the θ whose upper band is below
the nominal level minus `tol`), `worst()` (θ and its estimate), `summary()` (a short
text table: nominal, mean, minimum, fraction under-covering), `plot(**kwargs)`.

### 10.3 Power

`fab.power(sets, theta)` and `fab.power_exact(method, simulator, theta, *, n_rep)`
report the expected set volume as a function of θ, with bootstrap or Monte Carlo
intervals, as a `PowerReport` with the same shape and methods as `CoverageReport`.

## 11. Warnings, errors and data hygiene

### 11.1 Classes

`FabulousWarning` (base, a `UserWarning`); `CalibrationWarning` (budget, extrapolation,
crossing, clipping); `GridWarning` (boundary, full, coarse); `DataReuseWarning`.

### 11.2 Emission

Each warning is emitted at most once per public call, with counts, and names the action
that removes it. No function prints; progress is reported only when `progress=True` is
passed, through `tqdm` if installed.

### 11.3 Data reuse

A calibrator stores a 64-bit fingerprint of its calibration θ and statistics. `coverage`
and `power` given `ConfidenceSets` from a calibrator compare the fingerprint of the
diagnostic θ with it and emit a `DataReuseWarning` on a match; they cannot detect reuse
of training data, which the documentation warns about instead.

## 12. Plotting (`fab.plot`)

Functions that draw on a given or new matplotlib axis and return it: `sets` (1-D
intervals, 2-D filled regions, corner plots for p > 2, several levels nested),
`pvalues` (a p-value map), `coverage` (estimate, bands, nominal level), `power`, and
`compare` (several region methods for one observation). Styling comes from the identity
(Phase 5); until then, matplotlib defaults. `seaborn`, `alphashape` and `descartes` are
not used (D-03).

## 13. Out of scope for v1 (research track)

Each enters only through `notes/experiments/` and Josh's review of its evidence:

* Grid-free inversion for p > 3 (sampling or level-set surrogates).
* The hybrid (profile) nuisance construction (S10).
* Uncertainty on calibration (bands on ĉ_α; the calibration budget a level needs,
  Cabezas et al. 2026) beyond the warnings of §7.7.
* Calibration under prior shift and selection effects.
* Active or sequential calibration designs.
* Discrete θ and model comparison as hypothesis sets.
* A continuous optimizer for ACORE's maximum.
* Training conveniences for `sbi` models (DECISIONS #5).

## 14. Removed from the inherited code

* Model training inside statistics (`estimate`), the `ESTIMATORS` string registry and
  XGBoost (D-13).
* The `Simulator` base class and its `simulate_for_*` methods: a simulator is any
  callable `simulator(theta, *, rng)`.
* `LF2I` and its `inference`, `coverage`, `power`, `diagnostics`, `mc_diagnostics`
  methods (D-10, D-16); `PriorPosteriorRatio` (S1 makes it redundant).
* The per-module `utils/*_inputs.py` preprocessing (D-32), the CLI, the animation and
  alpha-shape plotting, the deprecation shims (D-33).
* CatBoost and PyTorch as core dependencies (DECISIONS #7). The inherited neural CDF and
  quantile regressors survive only if issue #4 shows they are worth an extra (S6).

## 15. Decision table

| # | Decision | Reason | Alternatives |
|---|---|---|---|
| S1 | One orientation for every statistic: larger means less agreement | removes `acceptance_region` and the duplicated posterior-ratio classes (D-31); p-values and critical values then have one definition | an `acceptance_region` flag per statistic, as in `lf2i` |
| S2 | Paired and batched model protocols; fabulous builds grids from paired calls | a model author writes one method; batching and memory live in one place | separate grid methods per model; per-observation loops (D-30) |
| S3 | A single `Calibrator` class with a `method` string, rather than one class per method | the methods share inputs, outputs and diagnostics; one name to learn | `QuantileCalibrator`, `PValueCalibrator`, ...; the cost is one string option, validated against a closed list |
| S4 | Results are objects (`ConfidenceSets`, `PValues`, reports) with a stable array layout | fixes the shape-dependent returns of D-14; makes plotting and diagnostics one call | lists of arrays |
| S5 | ACORE and BFF take their maximum or average over a reference set of points | exact at the reference's resolution, vectorized, no optimizer to tune | coordinate descent or Nelder-Mead per observation, as in `lf2i` |
| S6 | Default calibrator: `"pvalue"`, with the learner set by issue #4 | amortized over levels, used by FreB, the flagship statistic; the learner is an empirical question | `"quantile"` as default |
| S7 | `n_cutoffs = 5` cutoffs per calibration pair for `"pvalue"` | the inherited default; issue #4 may revise it | 1 (the inherited function's own default), 10 |
| S8 | `min_cell_size` for `"partition"`: max(100, ⌈20/α_min⌉) pairs | gives each cell enough points for its smallest conformal quantile to be informative | a fixed number of cells |
| S9 | Budget warning when n · α / m < 20 | twenty points beyond the cutoff per neighborhood is a conventional floor for a tail quantile; revised by measurement | no warning; a learned diagnostic |
| S10 | Nuisance strategies `"average"` (default) and `"max"`; hybrid deferred | both are simple to state and test; the hybrid needs a profile fit per observation | include the hybrid in v1 |
| S11 | Coverage bands from a bootstrap of the learner plus binned Wilson intervals | the learner gives a smooth estimate, the binned intervals an estimate that does not depend on it | the learner alone (D-24); GAM smoothing in R, as `lf2i` once did |
