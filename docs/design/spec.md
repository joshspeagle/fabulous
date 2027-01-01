# fabulous: specification (v1)

This is the requirement. Every change in Phases 2 to 6 implements part of it, and every
review checks the code against it. A change that departs from it edits it in the same
commit and records the departure in `notes/decisions/`. Decisions taken while writing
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
| x | one observation: an array of any shape `event_shape`, which may itself hold a batch of n i.i.d. draws; fabulous reads its shape and never its content (DECISIONS #206) |
| F_θ | the law of x under θ, available only through a simulator |
| λ(x; θ) | a test statistic, oriented so that **larger values mean x agrees less with θ** (S1) |
| Λ_θ | the random variable λ(X; θ) with X ~ F_θ |
| G(t ∣ θ) | the survival function P(Λ_θ ≥ t) |
| c_α(θ) | the critical value inf{t : P(Λ_θ ≤ t) ≥ 1 − α} |
| p(x; θ) | the p-value G(λ(x; θ) ∣ θ) |
| α, 1 − α | the significance level and the confidence level (`level`) |
| R_α(x) | the confidence set {θ : p(x; θ) > α}; it equals {θ : λ(x; θ) ≤ c_α(θ)}, up to a null event for a continuous statistic and exactly for a discrete one with isolated values (both cover at ≥ 1 − α) |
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
   statistic, including a randomized one (Waldo from posterior samples) provided the
   same statistic, with the same settings, is used at calibration and at inference: a
   poor model lowers power (larger sets), not validity.
2. **Estimated calibration.** Conditionally on the calibration set, and provided the
   calibration pairs are independent of the data that trained the model and of the
   observation, the coverage at θ is F_θ(ĉ_α(θ)) = P(Λ_θ ≤ ĉ_α(θ)) for `"quantile"` and
   P(Ĝ(Λ_θ ∣ θ) > α) for `"pvalue"`. The local coverage error is the difference from
   1 − α, on the probability scale. fabulous never claims exact validity for a learned
   calibrator; what theory says about the error, and therefore what the package
   promises, is this. To first order the error at θ is f_θ(c_α)·(ĉ_α(θ) − c_α(θ)), so it
   is the calibrator's estimation error mapped to the probability scale. A learner that
   estimates the quantile at θ from about m(θ) effective calibration points (the points
   its smoothing pools at θ, roughly n · r(θ) times the volume of its neighborhood) has
   a coverage error with standard deviation about √(α(1 − α)/m(θ)), plus a bias that
   grows with the neighborhood's size and with how fast c_α(θ) changes inside it. The
   error is therefore largest where r(θ) is thin, at the edges of its support, and
   where the law of Λ changes quickly with θ; it shrinks as n grows, at a rate set by
   the smoothness of c_α(θ) and the dimension p; and the worst point of a grid of G
   roughly independent neighborhoods is about √(2 log G) standard deviations below the
   typical one. Averaged over r(θ) the errors nearly cancel. These are statements about
   the method, not targets: the package does not promise a worst-case error, it
   estimates the local error with the diagnostics of §10, which is their purpose, and
   warns when the budget makes it large (§7.7). The benchmarks of issue #4 behave
   qualitatively as this predicts: mean coverage within 0.02 of nominal, worst points
   that shrink as n grows and that sit at the edges where a learner smooths least well
   (`notes/experiments/2026-12-05-calibrators`). Calibration pairs
   reused from training make ĉ_α too small (anti-conservative); this condition is
   stated in the documentation because it cannot be detected (§11.3).
3. **Conformal calibrators** (§7.4, §7.5) carry finite-sample guarantees when the
   calibration pairs are i.i.d. draws of (θ, x) from r(θ) F_θ and the test pair is drawn
   from the same law: split conformal covers at ≥ 1 − α marginally over r(θ), and at
   ≤ 1 − α + 1/(n + 1) for a continuous statistic; partition conformal does the same
   over r(θ) restricted to each cell, with n the cell's count. These are marginal
   statements and are never described as local validity. A designed calibration set
   (several x per θ on a grid) breaks exchangeability and voids them.
4. **Nuisance parameters** (§9): the default `"max"` strategy keeps local validity in
   (θ, ν) to the accuracy of the calibrator and the resolution of the nuisance grid, except
   with `"partition"`, whose guarantee is an average over each cell of (θ, ν); the
   `"average"` strategy is valid at θ only on average over r(ν ∣ θ), and its coverage at a
   fixed ν can be far below 1 − α, which the documentation says plainly.
5. **The proposal r(θ)** affects the accuracy of calibration where it puts few points,
   never the definition of validity, provided r(θ) > 0 everywhere sets are built. The
   prior π, if a statistic uses one, affects power only.
6. **Grids.** fabulous evaluates R_α(x) on the points of a grid, so these statements
   hold at grid points. Every summary that reaches between grid points (§8.3) is built
   to contain the set, not to approximate it from inside, and every coverage indicator
   is computed at the true θ itself, never at a nearby grid point (§10.1).

## 3. Package shape

* Distribution `fabulous-sbi`, import `fabulous`, conventionally `import fabulous as fab`
  (DECISIONS #6). Python 3.10 to 3.14 (DECISIONS #28).
* Core dependencies: NumPy ≥ 1.26, SciPy ≥ 1.11, scikit-learn ≥ 1.7, matplotlib ≥ 3.8
  and PyTorch ≥ 2.1 (DECISIONS #7, #58, #60). Extras: `sbi` (adapters for `sbi`
  objects), `catboost` (the CatBoost calibration learner, §7.6), and dependency groups
  `dev`, `docs` (Phase 5). pandas and xarray are optional and have no extra (DECISIONS #231).
  Importing `fabulous` imports neither PyTorch nor an extra:
  PyTorch is imported on first use (DECISIONS #61), and an adapter that needs an extra
  raises `ImportError` naming the extra to install.
* One flat public namespace. Everything a user needs is `fab.<name>`; submodules exist for
  organization and for `fab.examples`, `fab.plot` and `fab.adapters`, which are public.
* The package does not train models (DECISIONS #5) and has no command-line interface.

### 3.1 Public names (v1)

| Group | Names |
|---|---|
| Parameter space | `Grid` |
| Statistics | `Statistic`, `LogPosterior`, `PosteriorRatio`, `Waldo`, `ACORE`, `BFF` |
| Calibration | `Calibrator`, with the diagnostics of its own sets as methods (§7.1); its learners in `fab.calibration.backends` (§7.6) |
| Results | `ConfidenceSets`, `SampledSets`, `PValues`, `CoverageReport`, `ExpectedCoverageReport`, `PowerReport`, `CoverageBins`, `Diagnosis`; `load` for a saved one (§8.5) |
| Diagnostics | `diagnose`, `coverage`, `coverage_exact`, `expected_coverage`, `hpd_indicators`, `power`, `power_exact` |
| Models | `as_posterior`, `as_ratio`, `PosteriorModel`, `RatioModel` (protocols) |
| Warnings | `FabulousWarning`, `CalibrationWarning`, `GridWarning`, `SamplingWarning`, `DiagnosticWarning`, `DataReuseWarning` |
| Submodules | `fab.examples`, `fab.plot`, `fab.adapters`, `fab.calibration.backends` |
| Metadata | `__version__` |

`fab.examples` holds the models with exact answers that the tests and tutorials share;
their list and exact quantities are in `test-plan.md` §2. Each gives its statistics,
by name, as `fab.Statistic` objects through `statistic(name)`, discrete for the models
of counts (DECISIONS #85).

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
* **The form of the calibration pairs** is recorded at `fit` and compared at inference: the
  number of parameters of interest, the column names of θ and of x when they are data
  frames, and `event_shape`. A difference raises `ValueError` that says what to pass, since
  the calibration holds for the law of the statistic of such pairs. A `Grid` whose names
  include none of the calibration's passes, since they may be labels for a plot. A grid without
  names takes those of the calibration, if they are distinct, in `pvalues`, `confidence_sets`
  and the functions that build on them (DECISIONS #247). `fit`
  compares the names of `nuisance_grid` with those of θ's last q columns by the rule for a
  `Grid` (DECISIONS #223).
  `event_shape` `()` and `(1,)` are the same, and x takes the form of the fit. Unnamed input
  passes without a warning (DECISIONS #206).
* **Accepted types**: NumPy arrays, anything `numpy.asarray` accepts, and PyTorch
  tensors. Tensors are passed to PyTorch models unconverted, on the model's device;
  everything fabulous computes itself is NumPy float64. **Outputs** are NumPy float64
  (or bool for masks), on the CPU (fixes D-14's mixed returns).
* Public functions never modify their inputs.
* **Randomness**: every function that draws takes `rng`, keyword-only, accepting a
  `numpy.random.Generator`, an integer seed or `None` (a fresh unseeded generator). The
  same `rng` gives the same result. An estimator's fit is seeded instead by its
  constructor's `random_state`, which takes the same values, so that `clone` and
  scikit-learn's model selection carry the seed (#73). The default networks draw from a
  `torch.Generator` of their own. Where a PyTorch sampler draws (posterior sampling for
  Waldo, PyTorch priors), PyTorch's global random state is forked and seeded from the
  NumPy generator for the draw and restored afterwards, because `torch.distributions` and
  `sbi`'s samplers take no `torch.Generator`. A lock keeps fabulous's own draws apart in
  threads (DECISIONS #195).
* **PyTorch's state**: results do not depend on the caller's gradient mode, default device
  or default dtype where fabulous trains or evaluates its default networks, nor on the
  training mode of the modules that a model holds or that its functions refer to, which are
  evaluated in evaluation mode. The caller's settings, random state and module modes are
  unchanged afterwards (DECISIONS #195).
* **Validation**: public inputs are validated on entry with `ValueError` or `TypeError`
  whose message names the argument and what was expected; never `assert` (D-15). A NaN
  or −inf statistic raises `ValueError` with the index of the offending pair; `+inf` is
  allowed.
* **Infinite statistics** (DECISIONS #203): +inf is the largest value of the statistic.
  Where P(Λ_θ = ∞) > α, the exact critical value is +∞, and the set that covers holds θ
  also when λ(x; θ) = +∞. Where P(Λ_θ = ∞) ≤ α, the critical value is finite and an
  infinite statistic excludes θ. Every method calibrates with the infinite tᵢ (§7.2 to
  §7.4), since dropping them would be anti-conservative. The calibration pairs show how
  often the statistic is infinite in their own range of θ. Where every pair of θ with the
  nuisance grid extrapolates by the rule of §7.1, outside the calibration θ or in a gap
  between them, an infinite statistic excludes θ, as a prior without mass there does: its
  p-value is 0, and an infinite critical value accepts every finite value alone.
* **Batching**: every function that evaluates a model over many pairs takes
  `batch_size` (keyword-only, default chosen per model, §5) so memory stays bounded;
  results, including random draws, do not depend on it.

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
  which batches over observations with `sbi`'s batched methods where they exist and
  otherwise evaluates the posterior's `potential` once per distinct observation: `sbi`'s
  unnormalized density, −∞ outside the prior's support, DECISIONS #21);
  any callable `x -> torch.distributions.Distribution` (covers conditional `zuko`
  flows; `fab.adapters.DistributionPosterior`). Observations given as NumPy arrays reach
  a PyTorch model as tensors of the dtype and device of its parameters; tensors are
  passed as they are. The density of a returned distribution is −∞ outside its support
  (DECISIONS #195). `LogPosterior` of an `sbi` posterior built from a likelihood network
  warns, since that density leaves out p(x) (DECISIONS #205).
* `fab.as_ratio(obj)` returns a `RatioModel` for: an object satisfying the protocol; an
  `sbi` ratio estimator (`fab.adapters.SbiRatio`); an `sbi` network of p(x ∣ θ) whose θ and
  x differ in shape (`fab.adapters.SbiLikelihood`, which adds the log densities of T draws
  for x of shape (n, T, *event_shape), and is given explicitly where the shapes agree,
  DECISIONS #205); a fitted scikit-learn classifier with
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
    def paired(self, theta, x, *, batch_size=None, rng=None) -> np.ndarray:   # (n,)
    def grid(self, grid, x, *, batch_size=None, rng=None) -> np.ndarray:      # (n_obs, n_grid)
```

* Oriented by S1: larger means less agreement.
* `paired` evaluates λ(xᵢ; θᵢ); `grid` evaluates λ(xᵢ; θⱼ) for every observation and
  every grid point. The base class implements `grid` from `paired` by chunked
  broadcasting; a subclass overrides it for speed, or, for a randomized statistic, so
  that its draws are made once per observation whatever the chunking.
* A statistic is stateless apart from the model it wraps and its options, and is
  picklable when its model is. Its attributes cannot be rebound or deleted once it is
  constructed: doing so raises `AttributeError`, since calibrators and their clones
  share it, so a change would alter every calibration fitted with it (DECISIONS #77). A
  subclass sets its attributes in `__init__`, or as class attributes. The freeze is
  shallow: the model a statistic wraps is shared, and changing that model in place
  changes the statistic.
* `fab.Statistic(fn, *, larger_means="disagreement", discrete=False)` wraps a user
  callable `fn(theta, x) -> (n,)` evaluated paired (DECISIONS #62); `larger_means="agreement"` negates
  it, and `discrete=True` declares a discrete law (§7.2).
* Every statistic has the attributes `discrete`, whether it takes values in a discrete
  set (False for every built-in; read by §7.2), and `randomized`, whether it draws
  random numbers (True for `Waldo` from a posterior) (DECISIONS #22).

### 6.2 Built-in statistics

Each is a `Statistic` subclass whose constructor takes the model first and options
keyword-only.

| Name | λ(x; θ) | Model | Source |
|---|---|---|---|
| `LogPosterior(posterior)` | −log π̂(θ ∣ x) | `PosteriorModel` | FreB, Carzon et al. 2026 |
| `PosteriorRatio(posterior, prior)` | −[log π̂(θ ∣ x) − log π(θ)] | `PosteriorModel`, prior with `log_prob` (also PyTorch, evaluated in float64) or SciPy's `logpdf`; for p = 1 a univariate prior of shape (n, 1) | inherited, fixes D-20, D-31 |
| `Waldo(posterior, *, n_samples=1000)` | (μ̂(x) − θ)ᵀ Σ̂(x)⁻¹ (μ̂(x) − θ), with μ̂, Σ̂ the mean and covariance of `n_samples` posterior draws | `PosteriorModel` with `sample` | Masserano et al. 2023 |
| `Waldo.from_moments(mean, cov=None)` | the same, with μ̂ = `mean(x)` of shape (n, p) and Σ̂ = `cov(x)` of shape (n, p, p) or (n, p) for diagonal, or I when `cov` is None (DECISIONS #83) | one or two callables | Masserano et al. 2023 |
| `ACORE(ratio, *, reference, nuisance_reference=None)` | max_{θ′ ∈ reference} log r̂(x; θ′) − log r̂(x; θ); with nuisances, max over (θ′, ν′) in `reference` minus max over ν in `nuisance_reference` of log r̂(x; θ, ν) | `RatioModel` | Dalmasso et al. 2020 |
| `BFF(ratio, *, reference, nuisance_reference=None)` | log mean_{θ′ ∈ reference} r̂(x; θ′) − log r̂(x; θ), means taken in log space (`logsumexp`); with nuisances, the second term averages over ν in `nuisance_reference` | `RatioModel` | Dalmasso et al. 2024 |

* `reference` for ACORE and BFF is a `Grid` or an array of points over which the
  maximum or the average is taken. For BFF, reference points are draws from the prior
  that defines the Bayes factor (or a grid with weights; `Grid.weights`, §8.1). The
  maximum is over the reference only; there is no continuous optimizer in v1 (S5).
* Waldo from a point predictor and a variance model is `Waldo.from_moments` with the
  fitted predictor's `predict` methods; fabulous fits neither (DECISIONS #5). For
  p = 1, `cov` may return variances of shape (n,). Without `cov`, Σ̂ = I: a constant
  variance σ²I only rescales λ, and the calibration learns its critical values on that
  scale; for p > 1, parameters on different scales need `cov`, since Σ̂ = I sets the
  shape of the sets (valid, but larger).
* Covariances are inverted by Cholesky solves, batched over observations (D-30); a
  covariance that is not positive definite raises with the observation's index. From a
  posterior, Σ̂ is the sample covariance with divisor `n_samples − 1`, and `n_samples`
  must exceed p.
* Where log π(θ) = −inf, `PosteriorRatio` is +inf: θ is outside the prior's support. A
  PyTorch prior has log π(θ) = −inf outside the support it declares (DECISIONS #195).
* Without `batch_size`, a batch gathers about 2²³ observation entries (64 MB in float64),
  whatever the size of one observation (DECISIONS #22).
* Waldo from a posterior is a randomized statistic. It overrides `grid` to draw
  `n_samples` posterior samples once per observation per call, whatever `batch_size`, and
  caches nothing between calls. Calibration and inference must use the same `Waldo`
  object (§2.1); the calibrator takes the statistic only as its parameter, and inference
  uses the one it was fitted with (§7.1).

## 7. Calibration

### 7.1 The `Calibrator`

```python
cal = fab.Calibrator(statistic=None, *, method="auto", levels=None, estimator=None,
                     nuisance="max", nuisance_grid=None, random_state=None)
cal.fit(theta, x, *, theta_dim=None, batch_size=None)    # evaluates λ(xᵢ; θᵢ), then fits
cal.fit_statistics(theta, t, *, theta_dim=None)          # when λ was computed elsewhere
cal.critical_values(theta, level=None) -> np.ndarray     # (n,) or (n, k) for k levels
cal.pvalues(grid, x, *, randomize=False, rng=None, batch_size=None) -> fab.PValues
cal.confidence_sets(grid, x, level=None, *, randomize=False, rng=None,
                    batch_size=None) -> fab.ConfidenceSets
cal.sample_sets(x, level=None, *, error=0.02, max_calls=125_000, support=None, start=None,
                rng=None, batch_size=None) -> fab.SampledSets    # without a grid (§8.6)
cal.contains(theta, x, level=None, *, randomize=False, rng=None,
             batch_size=None) -> np.ndarray              # (n,) for a scalar level, (n, k) for k levels
cal.pvalues_at(theta, x, *, randomize=False, rng=None, batch_size=None) -> np.ndarray  # (n,)
cal.coverage(theta, x, level=None, *, grid=None, n_boot=100, bins=10, axes=None,
             randomize=False, rng=None, batch_size=None) -> fab.CoverageReport
cal.power(grid, theta, x, level=None, *, report_grid=None, n_boot=100, axes=None,
          randomize=False, rng=None, batch_size=None) -> fab.PowerReport
cal.score(theta, x, *, rng=None, batch_size=None) -> float   # to compare learners
```

* `contains` decides 1{θᵢ ∈ R_α(xᵢ)} for paired (θᵢ, xᵢ) at θᵢ itself, as
  `confidence_sets` decides at a grid point, with n evaluations of the statistic and no
  grid: the indicators that `fab.coverage` takes for held-out pairs (§10.1, #77).
* `pvalues_at` gives p̂(xᵢ; θᵢ) for the same pairs, where `pvalues` is available. `coverage`
  and `power` are `fab.coverage` of `contains` and `fab.power` of `confidence_sets` at one
  level, on held-out pairs (§10, DECISIONS #108).
* `score` is the negative mean over held-out pairs and fitted levels of the pinball loss
  ρ_{1−α}(g(tᵢ) − g(ĉ_α(θᵢ))), with g the normal scores (§7.6) of the held-out tᵢ, and an
  infinite value taken as the largest finite score plus one. scikit-learn's model selection
  uses it. To second order in the error, a candidate's excess loss over the exact critical
  values is E_r[(C(θ) − (1 − α))² / (2 f_θ)], with f_θ the density of g(Λ_θ) at its 1 − α
  quantile, so it orders the learners of one statistic by a weighted mean square of their
  coverage error. A randomized statistic draws from a seed derived from `random_state` unless
  `rng` is given. Without levels it is taken at 0.95, as the budget warning is (§7.7). With a
  nuisance grid it raises, since a maximum over ν is no quantile of Λ_θ (DECISIONS #234).

* `method` is one of `"pvalue"` (amortized survival function, all levels at once),
  `"quantile"` (critical values at the levels given in `levels`),
  `"quantile_conformal"` (`"quantile"` cross-fitted and conformalized, §7.2.1),
  `"marginal_conformal"` (split conformal), `"partition"` (partition conformal), or
  `"auto"`, which means
  `"quantile"` when `levels` is given and `"pvalue"` otherwise (S6, §7.6).
* `estimator` overrides the default learner of `"pvalue"`, `"quantile"` or `"quantile_conformal"`: for
  `"pvalue"`, a scikit-learn-compatible classifier with `predict_proba`, which should
  be monotone non-increasing in τ so that sets are nested across levels and each is a
  threshold set in λ (§2.2); a `CalibrationWarning` reports the fraction of evaluated
  (τ, θ) where it is not, checked at fit on the augmented (τ, θ) of §7.3, and `critical_values` raises
  `ValueError` at θ where it is not (§7.3); for `"quantile"` and `"quantile_conformal"`, an unfitted
  scikit-learn-compatible quantile regressor, or a meta-estimator such as a pipeline that
  holds exactly one, cloned for each level with the level set where its library keeps
  it: CatBoost's `loss_function` or `objective` `"Quantile"`; the parameter `quantile`;
  or `alpha` beside `loss="quantile"` or `objective="quantile"`. A learner whose `loss`,
  `objective` or `strategy` is not the quantile one is refused, as is any other, at
  `fit` before the statistic runs (DECISIONS #78).
  `None` takes the default of §7.6.
* `levels` is required for `"quantile"` and `"quantile_conformal"` (a float or a sequence). For the other methods
  it is optional and sets the level of the budget warning (§7.7) and, for
  `"partition"`, α_min (S8) (DECISIONS #23). Asking `critical_values` or `confidence_sets` for a level a `"quantile"` or
  `"quantile_conformal"` calibrator was not fitted at raises `ValueError` listing the fitted levels (fixes
  D-11, D-12). `level=None` in `critical_values`, `confidence_sets`, `contains`, `coverage`
  and `power` takes the calibrator's level when `levels` was one level, and otherwise raises
  `ValueError` naming the fitted levels (#77, DECISIONS #84). A level within 1e-12 of a
  fitted one is that level, and a level within 1e-12 of 0 or 1 is refused (DECISIONS #206).
* `pvalues` is available for `"pvalue"`, `"marginal_conformal"` and `"partition"`; on a
  `"quantile"` or `"quantile_conformal"` calibrator it raises `TypeError` explaining that quantile calibration
  yields critical values at fixed levels.
* A calibrator is evaluated once at each grid point, whatever the number of observations,
  except a classifier given as `estimator`, which takes one row of features for each pair.
  The evaluation runs in blocks of 2¹⁶ pairs, or of one grid point where the observations
  are more, so that p-values and sets add to the statistic's peak memory their own size and
  about 10 MB. For a discrete statistic they also add its evaluation at the calibration
  observations, one block at a time (DECISIONS #194).
* `fit` and `fit_statistics` return `self`. A calibrator records `n_features_in_`,
  `feature_names_in_` and `event_shape_`, the form of the pairs (§4), the number of
  calibration pairs and the statistic it was fitted with, `statistic_`, which comes from
  its `statistic` parameter, so that `get_params` and `clone` carry it (DECISIONS #44): the
  parameter itself, or `LogPosterior` of a posterior given in its place, an `sbi`
  posterior or an object with `log_prob(theta, x)` (DECISIONS #46); from milestone 4.1 it also
  records the distinct rows of the calibration θ (§11.3). Fitting needs at least two
  distinct calibration θ, and a fit that raises leaves a fitted calibrator unchanged. `pvalues` and `confidence_sets` evaluate the recorded statistic,
  so calibration and inference cannot use different ones.
* Predictions at parameters far from the calibration θ emit a `CalibrationWarning`
  (extrapolation) once per call: farther from their nearest calibration θ, in units
  standardized per coordinate, than 2 · d₉₉ · (ln 10⁹ / ln 100)^(1/p), with d₉₉ the 99th
  percentile of nearest-neighbor distances among the distinct calibration θ. Where the
  calibration θ are locally uniform, a point's nearest-neighbor distance has the same
  law as a calibration point's, so d₉₉ alone would flag 1% of points inside r(θ); the
  stretch makes that probability 10⁻⁹, and the factor 2 keeps it at a vertex of a
  box-shaped r(θ), where only 2⁻ᵖ of a ball around θ lies inside (DECISIONS #23). This catches holes in r(θ)
  inside the bounding box (§2.5), not only points outside it.
* A fitted calibrator is picklable, which is its only persistence format in v1. The results
  have a file format of their own (§8.5).

### 7.2 Quantile calibration (`"quantile"`)

Estimates ĉ_α(θ) for each requested level by quantile regression of tᵢ = λ(xᵢ; θᵢ) on
θᵢ with the pinball loss. With several levels, the predictions are made monotone in the
level at each θ by sorting (a rearrangement, Chernozhukov, Fernández-Val & Galichon
2010), and a `CalibrationWarning` reports the fraction of θ where crossing was repaired
(fixes D-25).

**Discrete statistics.** When the observation is discrete (counts), Λ_θ has atoms and
no non-randomized test has size exactly α. The population cutoff c_α(θ) is then an atom,
and accepting λ ≤ c_α includes the whole atom, so coverage is at least 1 − α; this is the
conservative convention of Clopper–Pearson intervals and of Feldman & Cousins (1998),
and fabulous follows it by default. An estimated ĉ_α(θ) is smooth in θ while the atoms
move with θ, so it can land just below the atom it should include and lose its whole
probability. When the statistic declares a discrete law (`Statistic.discrete`), each
ĉ_α(θ) is therefore replaced by the smallest value of λ(xᵢ; θ) at least ĉ_α(θ) over the
distinct calibration observations xᵢ: the projection of the estimate onto the cutoffs a
non-randomized test can use. The critical value is that value plus the tolerance below.
Any estimate between two consecutive atoms maps to the upper one, so only errors larger than
an atom's gap remain (S15). A finite estimate above every finite value stays. It costs one
evaluation of the statistic per distinct calibration observation and θ. `fit_statistics`
has no observations to project onto, so with a discrete statistic it warns that the
cutoffs are not projected.

A model rounds the same value differently when it evaluates other pairs beside it, so
equality to the last bit does not identify a value (DECISIONS #203). The size of a value v
is |v|, or the typical size of the statistic if that is larger: the median of the distinct
finite nonzero |tᵢ|. A t above v counts as v up to 64 units of roundoff of float32 (2⁻¹⁷)
times that size, or up to half the gap to the next value if that is less. Values closer than
16 units of roundoff of float64 (2⁻⁴⁸) times their size are copies of one, and no others are
merged. The conformal methods count the ties of the calibration statistics by the same rule.

`"pvalue"` meets the same atoms in another form. G(· ∣ θ) is a step function that jumps
at each value of λ(x; θ), and a cutoff τ drawn from a neighbor's statistic, at another θ,
almost never lands on a value at θᵢ, so the training labels never identify G at a jump
and a learner averages across it; read at t itself, it gives about the mid-p-value
P(Λ > t) + ½P(Λ = t), which under-covers by up to half an atom at every budget. With a
discrete statistic, `"pvalue"` therefore reads Ĝ halfway between t and the largest value
of λ(xᵢ; θ) below t over the distinct calibration observations, where G is constant and
equal to P(Λ ≥ t), and gives p = 1 where no value is below t. Its critical value is the
largest t whose point lies below the bisection's cutoff, so that critical values and
p-values accept the same values, those the calibration observations take and those they
do not. Like the projection, it costs one evaluation of the statistic per distinct
calibration observation and distinct θ, and a sorted search, O(N log N) in the number of
values compared (issue #124, DECISIONS #57).

Exact coverage needs a randomized test, which accepts the boundary atom with the
probability that brings the size to α; for p-values this is p = P(Λ > t) + U · P(Λ = t)
with U uniform, the same device as smoothed conformal p-values with ties. It is exact
but makes the set depend on a draw that is not part of the data, so two analyses of the
same data can disagree. fabulous offers it as `randomize=True` (with `rng`) for
`"marginal_conformal"` and `"partition"`, whose p-values count the ties of the calibration
statistics (the smoothed conformal p-value, exact marginally or within each cell), and
does not use it by default (S15; DECISIONS #15: a starting point, to be revisited). One
U is drawn per observation and shared by its grid points and levels, and the sets keep
it, so that `contains` agrees with the mask. `"pvalue"` does not offer it: its
P̂(Λ > t ∣ θ) would be an estimate, and taken at the next calibration atom it lowered
coverage below the nominal level (DECISIONS #26); randomized
p-values from the learned Ĝ cover less than the plain sets at the worst θ (#35).

**Infinite statistics.** The learners of `"quantile"` fit an infinite tᵢ as the largest
finite normal score (§7.6) plus one, and a fitted value at least halfway from the one to the
other is an infinite critical value. A fit at the largest finite score is a finite one, since
a value there can have probability above α. Where P(Λ_θ = ∞) passes through α, the fit can
cross from the finite scores to the infinite one too late, so with infinite tᵢ a copy of each
level's learner is also fitted to 1{tᵢ = ∞}, whose 1 − α quantile is 1 where P(Λ_θ = ∞) > α
and 0 where it is less. Where its fit is at least ½, the critical value is infinite too. This
doubles the time of such a fit (DECISIONS #203).

#### 7.2.1 Cross-fitted conformalized quantiles (`"quantile_conformal"`)

CV+ (Barber, Candès, Ramdas & Tibshirani 2021, "Predictive inference with the
jackknife+", Eq. 11) on the one-sided score of conformalized quantile regression (Romano,
Patterson & Candès 2019). The n pairs are permuted at random; the first K⌊n/K⌋ form
K = 5 folds of equal size, as the theorem assumes (their §3), and the n mod K left over
join every fold's training set and are never scored, which keeps the scored pairs and a
new pair exchangeable given them, so n below stands for K⌊n/K⌋. `"quantile"` fitted
without fold k, with the same learner and levels, gives the map g₋ₖ to normal scores and the
learner's fit f₋ₖ on them (§7.6); each pair's score is sᵢ = g₋ₖ₍ᵢ₎(tᵢ) − f₋ₖ₍ᵢ₎(θᵢ), from the
fit that did not see it; and ĉ_α(θ) is the ⌈(1 − α)(n + 1)⌉-th smallest of
g₋ₖ₍ᵢ₎⁻¹(f₋ₖ₍ᵢ₎(θ) + sᵢ) over the n pairs, +∞ past n. A pair whose f₋ₖ₍ᵢ₎(θ) + sᵢ is below
every score of g₋ₖ₍ᵢ₎ counts as below every cutoff, and no cutoff is below the smallest value
of the maps (DECISIONS #202). Their
Theorem 4, with the asymmetric form of their Appendix A, bounds the coverage averaged
over r(θ) below by 1 − 2α − √(2/n) under §2.3, for a learner that treats its training
pairs symmetrically, as the ranks behind g₋ₖ do, and for any score sᵢ that does not decrease
with tᵢ; it is not a local guarantee, and the coverage at each θ follows the
shape of the five fits. It costs five fits on 80% of the pairs, and the cutoffs at
m θ cost five predictions and O(m · log n) per step of a 60-step bisection, which finds
the order statistic without sorting the n values at each θ and errs only upward, by about
16 units of roundoff of the scores' scale and 2⁻⁶⁰ of the range of the n values. The
cutoffs are made monotone in the level by a running maximum over the fitted levels, ĉ_α(θ)
← max over levels 1 − α' ≤ 1 − α of ĉ_α'(θ), which only raises a cutoff, so each level
keeps its own guarantee; sorting across levels, as `"quantile"` does, could lower one. An
infinite tᵢ is scored as its fold's learners fit it: g₋ₖ₍ᵢ₎(tᵢ) is replaced by the least
of itself and the largest finite score of g₋ₖ₍ᵢ₎ plus one, when an infinite statistic is
among the pairs of that fit. A cutoff at least halfway from the one to the other, on the
scores of some fold, is infinite. The score is non-decreasing in t and the reading only
raises cutoffs, so the theorem applies. For a discrete statistic they are projected as
`"quantile"`'s are (§7.2). The
evidence for K = 5 and for this form is
`notes/experiments/2026-12-07-crossfit-cqr` (DECISIONS #67).

### 7.3 Amortized p-values (`"pvalue"`)

Estimates the survival function Ĝ(t ∣ θ) for all t at once.

1. Augment: for each calibration pair i, draw five cutoffs τ (S7)
   from the statistics of the 50 calibration pairs whose θ are nearest θᵢ (standardized
   per coordinate), excluding pair i itself (S13), so cutoffs follow the law of Λ near
   θᵢ in any dimension; label each (τ, θᵢ) with 1{tᵢ ≥ τ}. Because τ is then independent
   of tᵢ given θᵢ, the label's conditional mean is exactly G(τ ∣ θ) for any cutoff
   distribution; including tᵢ itself would bias the target up by about 1/K for
   neighborhoods of K pairs and forbid rejection at α ≤ 1/K. (The inherited binned
   resampling is in effect marginal, D-27.) An infinite tᵢ counts as a value t_∞ of its
   own, beyond the largest finite tᵢ by the range of the finite ones, as a cutoff too, so
   that Ĝ(t_∞ ∣ θ) is fitted to the share of infinite statistics near θ (DECISIONS #203).
2. Fit a probabilistic classifier of the label on (τ, θ) that is monotone
   non-increasing in τ.
3. p̂(x; θ) = Ĝ(min(λ(x; θ), t_top) ∣ θ), where t_top is t_∞, or the largest tᵢ when all
   are finite. The p-value of +∞ is Ĝ(t_∞ ∣ θ), and 0 when all are finite. Where infinite
   statistics occur at other θ alone, or are very rare, Ĝ(t_∞ ∣ θ) can exceed α although
   P(Λ_θ = ∞) does not, and the sets are then larger than they need to be.

The critical value at level 1 − α is ĉ_α(θ) = inf{t : Ĝ(t ∣ θ) ≤ α}, found by bisection
from the smallest calibration statistic to t_top, and +inf where Ĝ(t_top ∣ θ) > α. With a
`NeuralMonotone` learner the bisection evaluates its θ layers once at each row of (θ, level)
and only its terms in z at each step (DECISIONS #75). When all tᵢ are finite, an infinite
critical value accepts every finite value alone. The bisection takes 60 steps, or more where
one large tᵢ makes the range about 2³⁰ times the typical |tᵢ| or wider. It describes the
sets only where Ĝ is non-increasing in τ. For an estimator other than the default, which is
monotone by its constraint, `critical_values` evaluates Ĝ at each requested θ on 60
quantiles of the calibration statistics, with t_∞ for the infinite ones, and raises
`ValueError` if Ĝ increases between any two of them; the p-values and sets are unchanged.
The check is necessary, not sufficient: an increase confined between two of the points goes
unseen (DECISIONS #48).

Ties: the label uses ≥, so for a discrete statistic Ĝ estimates P(Λ ≥ t), and the
resulting test is conservative, as the Neyman construction requires.

### 7.4 Split conformal (`"marginal_conformal"`)

ĉ_α is the ⌈(n + 1)(1 − α)⌉-th smallest calibration statistic, independent of θ, and
+∞ when that index exceeds n (α < 1/(n + 1): the set is the whole grid, with a
`CalibrationWarning`) or falls on an infinite statistic; the p-value is
(1 + #{i : tᵢ ≥ λ(x; θ)}) / (n + 1), which gives the same sets. It is the baseline the
documentation compares against: valid marginally over r(θ) under the conditions of §2.3, not locally.

### 7.5 Partition conformal (`"partition"`)

Partition Θ into cells, then apply split conformal within each cell (Mondrian conformal,
in the spirit of TRUST, Cabezas et al. 2024). The partition is the leaves of a
regression tree of the ranks of tᵢ on θᵢ (finite where tᵢ is infinite) with at least
`min_cell_size` pairs per leaf, fitted on one half of the calibration set; the conformal
quantiles use the other half. A node of the tree is split into its two children only
when both hold at least `min_cell_size` (S8) pairs of the conformal half, so a small
leaf merges with its sibling. Valid marginally over r restricted to each cell, under §2.3. For S8, α_min
is the smallest level requested, or 0.05 when only p-values are requested.

### 7.6 Calibration learners

Two learned objects meet in fabulous, and only one of them is fabulous's to fit. The
inference model behind the statistic (a posterior, a ratio, a regressor) is trained
elsewhere and wrapped (§5); fabulous never trains it. The calibration learner, a
regression of tᵢ on θᵢ (quantiles for `"quantile"`, a monotone classifier for
`"pvalue"`), *is* the calibration step, so fabulous fits it, and it is pluggable.
`"quantile"` fits its learners to the normal scores g(tᵢ) of the finite statistics,
g(t) = Φ⁻¹(F̂(t)), and maps the fitted cutoffs back by c = g⁻¹(ĉ), because quantiles are
equivariant under increasing maps. Tied statistics share their middle rank,
F̂(a) = (#{tᵢ < a} + ½ #{tᵢ = a})/n, and g is linear between the distinct values. Above the
largest statistic g and g⁻¹ continue along the line from the median, whose score is 0, to the
largest; below the smallest g is constant and g⁻¹ gives the smallest. A fitted value within
4ε(1 + |z|) of the score z of a statistic, with ε the spacing of float32 at 1, is taken as z, so
that a learner that rounds to float32 keeps the atoms that it fits. A learner's absolute
tolerances then do not depend on the statistic's scale, and its errors do not grow where that
scale varies with θ (DECISIONS #202).
`"pvalue"` gives its classifier the raw cutoff τ: the default network maps τ through the
training cutoffs' empirical distribution and the boosting classifiers split it by rank
(histogram bins, CatBoost borders), so they need no such step, but a user's classifier
that is sensitive to scale should be given a scaled τ. The learners:

* `estimator=` takes any scikit-learn-compatible estimator of the kind §7.1 describes,
  so a user can bring any learner.
* The default learners. For `"quantile"` and `"quantile_conformal"`, `NeuralQuantile`
  per level (DECISIONS #69): `lf2i`'s network, two ReLU layers of 64 on θ scaled to
  [0, 1] by the training range and clipped there at prediction, the pinball loss, Adam
  at 10⁻³, minibatches of 64, 100 epochs, beyond 2,048 pairs minibatches of ⌈n / 32⌉
  for n pairs, so 32 steps an epoch, at a rate √(⌈n / 32⌉ / 64) times 10⁻³ (DECISIONS
  #79), in float64, whose fitted weights are the
  moving average below with decay 0.99, and whose output is then shifted by the
  q-quantile of its residuals over all the pairs, the shift's exact pinball minimizer,
  which restores the first-order condition the averaged weights miss (DECISIONS #74). In
  `notes/experiments/2026-12-07-quantile-net-averaging` the network's worst deficit was
  about half the boosting regressor's on the three continuous examples and two thirds
  on the discrete one, and the averaging divided the spread of the coverage over
  initializations by 2.6 to 4.2. Its option `folds=k` averages the predictions of k
  such networks, each fitted on all but one of k random folds of the pairs, which
  lowered the worst deficit by a further 0.0035 on average at 3.1 to 3.9 times the
  cost, so it is not the default (DECISIONS #73). For `"pvalue"`, `NeuralMonotone` (DECISIONS #68): logit Ĝ(τ ∣ θ) =
  a(θ) − s(θ) z − Σₖ cₖ(θ) σ((z − κₖ)/h) with s, cₖ ≥ 0, so Ĝ is non-increasing in τ
  by construction, where z = Φ⁻¹(F̂(τ)) is τ through the training cutoffs' empirical
  distribution, 16 knots κₖ at the 2% to 98% quantiles of z, h = 0.25, and a, s, cₖ
  from two tanh layers of 64 on standardized θ; AdamW at 3·10⁻³ with weight decay 10⁻⁴,
  minibatches of 1,024 rows, at most 40 epochs; an exponential moving average of the
  weights with decay min(0.99, (1 + t)/(10 + t)) at step t, which is the fitted network;
  early stopping with patience 5 on the held-out loss of the averaged network. In
  `notes/experiments/2026-12-07-net-regularization` the averaging divided the spread of
  Ĝ over initializations by 4.1 to 4.5, and the network's worst deficit at level 0.9
  was below the boosting classifier's in all twelve cells. Its evaluation runs in blocks
  of 512 rows, zero-padded, because a matrix product's rounding depends on its shape.
  On macOS CI a row's value still changed by 1 ulp with the other rows of its block, so
  the blocks narrow this dependence and do not remove it (DECISIONS #75). Neither default is
  searched at fit time. A `"pvalue"` learner's held-out share is drawn as whole pairs: a
  pair's five rows share its statistic, so for any learner whose `fit` takes `X_val` and
  that has a `validation_fraction`, such as `NeuralMonotone` and a
  `HistGradientBoostingClassifier` that early-stops (one inside a pipeline keeps its own
  row split), the calibrator holds out that share of pairs and passes their rows as
  `X_val` and `y_val` (DECISIONS #58).
* Public in `fab.calibration.backends`: `NeuralQuantile(quantile=0.5, **options)`, the
  `"quantile"` default; `NeuralMonotone(**options)`, the `"pvalue"` default;
  `boosting_quantile(**options)`, `HistGradientBoostingRegressor(loss="quantile")`
  with learning rate 0.05, at most 500 iterations with early stopping (20 rounds, 10%
  validation), at most 15 leaves and at least 50 samples per leaf, the `"quantile"`
  default before DECISIONS #69, which fits three levels on 50,000 pairs in under 1.5 s
  (median); and
  `boosting_monotone(dim, **options)`, the boosting classifier with a monotonic
  constraint in τ and the boosting setting above, the `"pvalue"` default before
  DECISIONS #68. The options replace the setting (DECISIONS #50); `dim` counts the
  calibration parameter columns, p, or p + q under `nuisance="max"`, and a constraint
  of another length is refused at `fit` before the statistic runs.
* Extensions, in `fab.calibration.backends`:
  `catboost_quantile(**options)` and `catboost_monotone(**options)`, which return
  a CatBoost quantile regressor and a CatBoost classifier with a monotone constraint in
  τ, with `lf2i`'s setting without a search, behind the `catboost` extra.
  The inherited
  parametric CDF estimator (a logistic function of T) is misspecified for χ²-like
  statistics and under-covers (D-28); `NeuralMonotone`'s sum of steps in z has no such
  fixed form, and entered with its evidence (DECISIONS #24, #68).
* The clones of a quantile learner are checked after their fit (DECISIONS #49). A
  learner of level 1 − α leaves at most α of the calibration statistics strictly above
  its fitted values and at least α at or above them, where a fitted value at an atom, up
  to the learner's rounding above, ties with it, and an infinite critical value with the
  infinite statistics. One `CalibrationWarning` names the levels whose bracket misses the
  band whose odds are within a factor of 2 of α's, widened by four binomial standard
  deviations √(α(1 − α)/n), and the pairs of levels fitted with identical values whose
  brackets do not hold both levels' α. A NaN fitted
  value raises. The check costs one prediction over the calibration θ per level, and
  skips the reference learner. Where n · α is small it also flags a fit far from its
  quantile, and a valid cutoff placed in the gap above atoms that move with θ can leave
  fewer than α/2 above it and warn.
* Every `random_state` a learner leaves None, a back end's or a user's, nested ones
  included, is seeded from the calibrator's `random_state`, so that one `random_state`
  reproduces the fit.
* `benchmarks/calibrators/` compares learners under stated conditions (budget n,
  dimension p, heteroscedasticity, discreteness, proposal), from the harness of issue
  #4, so a user or a later release can choose by evidence.

The default learners are a sensible start, not a claim of optimality. Both are networks,
whose smooth fits in θ erred locally about half as much as gradient boosting on the
continuous examples (DECISIONS #68, #69), at the cost of about 2 s per level at 2,000
pairs and 8 s at 50,000 for the quantile network (one thread of a 2.3 GHz Xeon), about four
times that under `"quantile_conformal"`, where boosting takes under two seconds; `boosting_quantile`
and `boosting_monotone` remain for a fast fit, or for a statistic whose law jumps in θ, which trees follow and a
network smooths over. `"auto"` prefers `"quantile"` when the levels are known (S6).

### 7.7 Budget warnings

`fit` emits a `CalibrationWarning` when the calibration set is too small for a level to
be estimated locally. By §2.2 the local coverage error has standard deviation about
√(α(1 − α)/m_loc), with m_loc the points pooled at θ; what matters is that error relative
to α, the miscoverage rate the user asked for, and it reaches about α/4.5 when the
neighborhood holds 20 points beyond the cutoff (m_loc · α = 20). The warning fires when
n · α / m < 20, where m is the number of effective
neighborhoods (for `"quantile"`, `"quantile_conformal"` and `"pvalue"`, m = 10ᵖ; for `"partition"`, the number of
cells; for `"marginal_conformal"`, m = 1), for the smallest α requested or, without levels,
α = 0.05. The warning names the
level, n, and the n that would remove it. `critical_values`, `confidence_sets` and
`PValues.sets` repeat the check for the levels they are asked for, so a level requested
after fitting is checked too; a `"quantile"` calibrator accepts only its fitted levels,
which `fit` checked. (S9 records the threshold and its source.)

### 7.8 The misfit warning

`fit` emits a `CalibrationWarning` where the calibration pairs contradict the learned
cutoffs (DECISIONS #204). A pair counts when its set misses its θᵢ: tᵢ > ĉ(θᵢ), or
p̂(tᵢ; θᵢ) ≤ α. Under exact cutoffs this has probability α, or less where the statistic has
atoms, so the number K of such pairs among the k nearest to a θ, in standardized
coordinates, is at most Binomial(k, α). The check takes the smallest P(Binomial(k, α) ≥ K)
over the neighborhoods of at most 5,000 of the θᵢ and over the levels, and warns when it is
below the 10th smallest of 199 values simulated for exact cutoffs on the same
neighborhoods. The probability of a warning is then at most 5% under exact cutoffs. The
neighborhoods hold k = 100 pairs and, beyond 10,000 pairs, also 1% of the pairs, up to
1,000. The simulation is seeded from a copy of the fit's generator, so the fitted values do
not depend on it.

* The levels are those given, at most ten of them, evenly spaced; 0.9 for `"pvalue"`
  without levels.
* The cutoffs are those that the sets use, fitted on the same pairs, which pulls the counts
  toward α, so that the check is conservative, and blind to a learner that memorizes its
  pairs. This holds for `"quantile_conformal"` too, whose out-of-fold predictions can be too
  low where its cutoffs, a quantile over all the folds, are not.
* `"marginal_conformal"` and `"partition"` are not checked: their cutoff is one for all θ,
  or one for each cell, and holds on average over them alone.
* Under `nuisance="max"` the neighborhoods are of (θᵢ, νᵢ), and a pair counts when it is
  beyond the cutoff at its own (θᵢ, νᵢ) and its set, after the maximum over ν, misses θᵢ.
  The first condition matters only where the nuisance grid leaves out a νᵢ with a higher
  cutoff.
* The sets of a discrete statistic are those after the projection of §7.2, here on at most
  1,000 of the distinct calibration observations. With fewer observations, fewer pairs
  count.
* The maximum and the projection only remove counts, so the pairs are first counted
  without them. Where that shows an excess, the pairs that count in its neighborhoods are
  evaluated again with them.

The warning names the neighborhood with the smallest probability by its range of θ, the
share of its pairs beyond the cutoff, the nominal share, and the remedies.
`Calibrator._misfit` keeps the counts and the θ with an excess.

## 8. Inversion and results

### 8.1 `Grid`

```python
fab.Grid(points, *, names=None, weights=None, support=None)     # arbitrary points (m, p)
fab.Grid.regular(bounds, n, *, names=None, support=None)        # Cartesian product
fab.Grid.sample(dist_or_callable, m, *, rng=None, names=None, support=None)  # from a prior
```

A `Grid` holds `points` (m, p) float64, optional parameter `names`, by default those of a
data frame's columns (DECISIONS #206), `bounds` (p, 2),
optional `weights` (m,) summing to one (used by BFF and by `volume`), `support` (p, 2),
the bounds of each parameter's possible values (−∞ and ∞ unless given; it must contain
`bounds`, and a bound of the grid is one of the support only when exactly equal), and,
for regular grids, `shape` and `spacing`. It is immutable and cheap to pass around.

### 8.2 Construction

`cal.confidence_sets(grid, x, level)` evaluates `statistic.grid(grid, x)` once and
compares it with ĉ_α on the grid (or p̂ with α) for each level. `level` may be a
sequence; sets at several levels share the one evaluation.

### 8.3 `ConfidenceSets`

Holds `mask` (n_obs, n_levels, m) bool, `grid`, `levels`, and, when available,
`pvalues` (a `PValues`).

* Indexing: `sets[i]` is the sets of observation i, a `ConfidenceSets` of length 1 (it
  keeps the observation and levels axes, and its `contains` takes one θ);
  `sets.at(level)` keeps one level. Length is n_obs.
* `points(i, level)`: the grid points in the set.
* `contains(theta, *, rng=None)`: membership of arbitrary parameter values, decided by
  evaluating the statistic and the calibrator at θ itself, never by the nearest grid
  point (§2.6); returns (n_obs, n_levels) for one θ per observation. Available when the
  sets came from a calibrator, of which they keep a snapshot, with a copy of the
  observations, so that a refit does not change them.
* `volume`: (n_obs, n_levels). On a regular grid, the volume of the set's cells, each the
  box of side h_k centered on its point, clipped to the bounds (so the whole grid has the
  volume of `bounds`, and a set without holes has the volume of its `intervals`); on
  other grids, the set's share of the grid's weight (uniform when the grid has none).
* `intervals()`: per observation, level and coordinate, the outer projection of the set
  on that axis: [min − h/2, max + h/2] over the set's grid points, with h the grid's
  spacing on that axis (regular grids), clipped to the grid's bounds. On irregular grids
  it is the inner projection, and the method says so in a `GridWarning`.
* `empty`, `full`: bool (n_obs, n_levels).
* `plot(i=0, **kwargs)`: `fab.plot.sets` for one observation (with `fab.plot`, Phase 4).

Construction emits a `GridWarning` when a set touches the grid's boundary (it may be
truncated) or covers the whole grid, where the boundary is the grid's bounds that are
not bounds of its `support` (a set that reaches a bound of the support is whole there),
and when a set spans fewer than 10 grid spacings along some axis (the grid is too
coarse to represent it; S12), each once per call with counts.

### 8.4 `PValues`

Holds `values` (n_obs, m) float64 in [0, 1] and `grid`; `.sets(level)` returns
`ConfidenceSets`; `.plot(i=0)` (with `fab.plot`, Phase 4).

### 8.5 Files and tables of results

`ConfidenceSets`, `PValues`, `CoverageReport`, `PowerReport` and `ExpectedCoverageReport`
share these methods (DECISIONS #231). `SampledSets` have `save` and `to_frame`.

* `save(path)` writes the result to a compressed `.npz` of that exact name, and
  `fab.load(path)` returns it, equal to the last bit: arrays, levels, names, axes, bins, the
  counts that `CoverageReport.pvalue` tests, and the grid with its weights and support. A regular grid is stored as its bounds and shape. The file
  holds a format number, 1, the name of the class and the list of its entries. It holds no
  pickled object, and loading runs no code from it. Damaged or inconsistent content, a missing
  entry and another format number raise `ValueError`, the last with a message that asks for an
  upgrade. The file leaves out the calibrator and the observations, so loaded sets refuse
  `contains`, as sets built from a mask do. Loading does not repeat the `GridWarning` of
  construction.
* `to_frame()` gives a pandas data frame. A row is a grid point in a set (`observation`,
  `level`, the parameters), an observation at a grid point (`observation`, the parameters,
  `pvalue`), a θ of a report (the parameters, `level`, `estimate`, `lower`, `upper`), or a level
  of an expected coverage report (`level`, `estimate`, `lower`, `upper`, `n`). `observation`
  counts from 0 within the object. Parameters without names are θ, or θ1, θ2, …, as in the plots.
  `CoverageReport.bins` is left out.
* `to_xarray()`, of sets and p-values, gives a `DataArray` with the dimensions `observation`,
  `level` for sets, and one for each parameter on a regular grid, or `point` on any other. It
  shares the memory of the result and is read-only.
* A parameter with the name of another column or dimension raises `ValueError`. Without pandas
  or xarray, `ImportError` names the package.
* In a notebook each result shows a table of at most ten rows, with every text escaped.

### 8.6 `SampledSets`

`cal.sample_sets(x, level)` describes each set by draws from it, for p where a grid has too many
points (DECISIONS #106). Each θ is decided as `contains` decides it, and each pair of an observation
and a level is sampled on its own.

* The members are uniform on the part of the set inside an ellipsoid, which is found from `start`, by
  default the statistic's posterior. `volume_error` is the relative standard error of the volume,
  √((1 − f)/s) for s members that are a share f of the draws. The draws stop when it is at most
  `error` or after `max_calls` evaluations.
* `volume`, `volume_error`, `found` and `calls` have the shape (n_obs, n_levels). `intervals()`,
  `points(i, level)`, `contains`, `at`, indexing and `plot` are as for `ConfidenceSets`. The ends of
  an interval are members, so inner bounds. A set with fewer than 2p + 1 members is not found, and
  has NaN. There is no `empty`, since a search cannot show it.
* θ outside `support` is in no set and is not evaluated. A randomized statistic has one state
  for each observation, used for every θ and by `contains` without an `rng`.
* A `SamplingWarning` counts the sets not found, those whose error is above `error`, and those
  that the ellipsoid may cut. The warnings of extrapolation and of infinite critical values are
  given once, for the members alone.
* The diagnostics of §10 take `SampledSets` as they take `ConfidenceSets`. The volume of a set that
  was not found raises there.

## 9. Nuisance parameters

When the simulator has nuisance parameters ν, calibration pairs carry the full
parameter (θ, ν) and the statistic is a function of x and θ only (for example a
posterior marginalized over ν, or ACORE with a reference over (θ, ν) and the maximum
taken over ν). The `Calibrator` takes `nuisance=` with one of:

* `"max"` (default): fit on (θ, ν), then ĉ_α(θ) = max over a nuisance `Grid`
  (`nuisance_grid=`, required) of ĉ_α(θ, ν), and p̂(x; θ) = max over the grid of
  p̂(x; θ, ν), the supremum p-value of the composite null θ = θ₀; the two rules give the
  same set. Locally valid in (θ, ν) up to calibration error and the nuisance grid's
  resolution; conservative.
* `"average"`: calibrate on θ alone, so ĉ_α(θ) is the quantile of Λ under θ and ν drawn
  from r(ν ∣ θ). Valid at θ only on average over r(ν ∣ θ): at a fixed ν coverage can be
  far below 1 − α (0.854 at nominal 0.95 in the review's probe on issue #3). Cheaper, and
  documented as such.

The calibration data then pass `theta` of shape (n, p + q) to `fit` or `fit_statistics`,
whose first p columns are θ. With `nuisance_grid` given, p is the number of columns of
`theta` less the grid's dimension q, so that a clone, which keeps the grid, fits the same split
(DECISIONS #77); `theta_dim=p` names the split otherwise, as `"average"` needs. The statistic is
evaluated at θ alone, and inference (`critical_values`, `pvalues`, `confidence_sets`)
takes θ of dimension p. A nuisance grid of g points multiplies the cost of each p-value
or cutoff by g. The hybrid (profile) construction of LF2I is research track (§13, S10).

## 10. Diagnostics

### 10.1 Coverage

```python
fab.coverage(sets_or_indicators, theta, *, grid=None, level=None, n_boot=100, bins=10, axes=None, rng=None) -> fab.CoverageReport
fab.coverage_exact(method, simulator, theta, *, n_rep, level=None, theta_dim=None, rng=None) -> fab.CoverageReport
fab.hpd_indicators(posterior, theta, x, grid, level) -> bool array (n,), or (n, L) for L levels
```

* `fab.coverage` takes either `ConfidenceSets` or `SampledSets` built on held-out pairs (θᵢ, xᵢ), with
  `theta` the true θᵢ, whose indicators are p̂(xᵢ; θᵢ) > α evaluated at θᵢ itself, never
  at the nearest grid point (§2.6), or a bool array of indicators 1{θᵢ ∈ R(xᵢ)} from
  *any* method (credible regions, conformal sets). It estimates C(θ) by a probabilistic classifier of the
  indicator on θ (the same learner family as §7.6) and returns variability bands from a
  nonparametric bootstrap of that fit (`n_boot`, default 100). They show how much the
  fit moves with the data, and are not confidence bands for C(θ): a smoothing learner
  is biased where C(θ) changes quickly. Beside them, binned Clopper–Pearson intervals on
  a partition of θ estimate the average of C(θ) over each bin, exactly, without
  depending on the learner (S11, fixes D-24). The bands are 95% bootstrap percentile
  bands and the intervals 95% Clopper–Pearson; the bins cut each axis at ⌊bins^(1/d)⌋
  quantiles, d the number of columns fitted, at most `bins` cells (DECISIONS #32). With
  `axes`, distinct columns of θ, the fit, the grid and the cells use those columns
  alone, and estimate coverage averaged over the others under the held-out distribution
  of θ (DECISIONS #63). They are given by index or, where the parameters have names, by name.
  The names of `grid` are checked against those of these columns, as a `Grid` is against the
  calibration's (§4), and a difference raises (DECISIONS #247).
  `Calibrator.coverage` starts from the held-out pairs (§7.1).
* The fit's leaves hold at least 50 pairs, or a third of the pairs below 112, where
  leaves of 50 leave the fit too few to split. Below 30 pairs the estimate is the fraction
  covered over all pairs, with its Clopper–Pearson interval as the band, and a
  `DiagnosticWarning` says so. The band is that interval too where every pair is covered, or
  none, since the refits are then equal (DECISIONS #226). The same warning is emitted for
  1 ≤ `n_boot` < 39, the least number of refits that resolves the tails of a 95% band, and
  for points of `grid` that extrapolate from the held-out θ by the calibrator's rule (§7.1).
  `n_boot=0` gives a report without a band (DECISIONS #207).
* `fab.coverage_exact` simulates `n_rep` observations at each θ of `theta` with
  `simulator(theta, rng=rng)` (shape (n, *event_shape)), applies `method(x)` (anything
  that returns `ConfidenceSets` or a bool membership function, or a fitted `Calibrator`,
  whose `contains` decides), and reports the
  empirical coverage with Clopper–Pearson intervals. It is the reference the tests use.
  With `theta_dim=p`, the rows of `theta` are (θ, ν): the simulator gets them whole, and
  membership is decided on the first p columns. The report holds the whole rows and does not
  reduce over ν (`notes/decisions/79.md`).
* Region methods that are not fabulous sets plug in through indicators;
  `fab.hpd_indicators` computes them for highest-posterior-density regions of a
  `PosteriorModel` on a grid (in `fabulous.diagnostics`, not `fab.adapters`, which the
  statistics import; DECISIONS #32). A `GridWarning` counts the regions whose level is
  reached by grid points that each hold more than 5% of the posterior's mass, or, on a
  regular grid of several parameters, by one value of a parameter that holds more than half
  of the mass (DECISIONS #207).

### 10.2 `CoverageReport`

Holds `theta` (k, d), `estimate`, `lower`, `upper` (k,), `level` (nominal), `axes` (the
d columns of the parameter that `theta`'s are, which name them in `plot` and `summary`;
all p in order by default), `names` (the names of those columns: from the report's grid,
which is `theta` for `coverage_exact`, when it is a `Grid`, or else from the calibration given
to `coverage_exact` or from the sets' grid; with nuisance parameters, columns without a name
are called θ and ν), and for the binned estimate `bins`. `lower` and `upper` are
None in a report without a band. NaN, coverage outside [0, 1] by more than rounding
error and `lower` above `upper` raise. Methods: `undercovered(tol=0)` (the θ whose upper
band is below the nominal level minus `tol`; a screening flag for where to look, not a
test with a stated error rate), `pvalue()` (a valid test that C(θ) ≥ 1 − α at every θ: the
least binomial p-value over cells of θ at every scale, or over the θ of `coverage_exact`,
times their number; DECISIONS #232), `worst()` (θ and its estimate), `summary()` (a short
text table: nominal, mean, minimum, fraction under-covering, p-value),
`plot(*, ax=None, label=None, color=None)`.

### 10.3 Power

```python
fab.power(sets_or_volumes, theta, *, grid=None, level=None, n_boot=100, axes=None, rng=None) -> fab.PowerReport
fab.power_exact(method, simulator, theta, *, n_rep, level=None, theta_dim=None, rng=None) -> fab.PowerReport
```

`fab.power` estimates the expected set volume V(θ) = E[|R(X)| ∣ θ] from the volumes of
held-out sets (`ConfidenceSets` or `SampledSets`) or of any method, by a gradient-boosted
regression on θ with the learner setting of §7.6, bootstrap variability bands and
`axes`, as `coverage` does; `Calibrator.power` starts from the held-out pairs (§7.1).
`fab.power_exact` simulates `n_rep` ≥ 2 observations per θ,
or per (θ, ν) with `theta_dim`, as `coverage_exact` does,
and reports the mean volume with a 95% Student t interval. Both return a `PowerReport`:
`theta`, `estimate`, `lower`, `upper` (nonnegative), `level`, `axes`, `names`, with `worst()` (the θ of largest expected volume)
and `summary()`; it has no `undercovered` or bins, which belong to coverage
(DECISIONS #33).

### 10.4 Expected coverage

```python
fab.expected_coverage(sets_or_indicators, theta, *, levels=None, rng=None) -> fab.ExpectedCoverageReport
```

The marginal check: at each nominal level, the fraction of the n held-out pairs whose
region covers θᵢ, an unbiased estimate of the expected coverage E_θ[C(θ)] under the
pairs' distribution of θ (Hermans et al., arXiv:2110.06581, Definition 2.1, there for
highest posterior density regions), with a two-sided 95% Clopper–Pearson
interval exact at each level. It takes `ConfidenceSets` at all their levels, decided at
θᵢ itself and checked for reuse of calibration data as in §11.3, or bool indicators of
shape (n, L) with their L `levels`. The report holds `levels`, `estimate`, `lower`,
`upper` (L,) and `n`, with `undercovered()` (the levels whose interval lies wholly
below them, each exact alone), `band()` (a 95% band that holds at all levels at once, by the
union bound; DECISIONS #232), `summary()` and
`plot(*, difference=False, ax=None, label=None, color=None)`, which draws the coverage against the
nominal level over the diagonal, or their difference with the band about zero (DECISIONS #233). A method can pass it while
under-covering at some θ, which §10.1 estimates; SBC and TARP, the marginal checks of a
posterior from its samples, are `sbi`'s, used as they are (DECISIONS #76).

### 10.5 All diagnostics of a calibrator

```python
fab.diagnose(calibrator, theta, x, level=None, *, grid=None, report_grid=None, n_boot=100, axes=None, randomize=False, rng=None, batch_size=None) -> fab.Diagnosis
```

The results of `Calibrator.coverage`, `expected_coverage`, `Calibrator.critical_values` at the
held-out θ and, with the `grid` of the sets, `Calibrator.power`, at every fitted level or those
given, from one evaluation of the statistic at the pairs and one on the grid. `Diagnosis` holds
`coverage` and `power` (a report for each level), `expected_coverage`, `theta`, `statistics` and
`critical_values`, with `pvalue()` (the least p-value over the levels times their number),
`summary()` (first the levels at which the band of average coverage or, at the 5% level, the
test is below nominal, then what the test can see, then a line for each level, with the mean
volume over the pairs) and `plot()` (one
figure with a panel for each). `axes` chooses the parameters of the reports and their panels, and
the test is of all the parameters for any `axes`. Reports over more than two have no panel
(DECISIONS #232). The reports have one set of names: those of `report_grid`, or else of `grid`,
or else of the calibration (DECISIONS #247).

## 11. Warnings, errors and data hygiene

### 11.1 Classes

`FabulousWarning` (base, a `UserWarning`); `CalibrationWarning` (budget, extrapolation,
crossing, clipping, a learner that misses its quantile, pairs that contradict the cutoffs); `GridWarning` (boundary, full,
coarse, or a tuple of two increasing numbers in place of a grid, DECISIONS #226, #247); `SamplingWarning` (a sampled set not found, cut off, or with a larger error than asked for, DECISIONS #106); `DiagnosticWarning` (too few pairs or refits, extrapolation); `DataReuseWarning`.

### 11.2 Emission

Each warning is emitted at most once per public call, with counts, and names the action
that removes it. No function prints or reports progress. fabulous silences its own warnings where
they do not concern the user in one thread alone, and never changes the filters of the process.
Warnings of a user's statistic or posterior are left to those filters (DECISIONS #252).

### 11.3 Data reuse

A calibrator stores the distinct rows of its calibration θ. `Calibrator.contains`,
`pvalues_at`, `coverage` and `power`, and `fab.coverage` and `fab.power` given
`ConfidenceSets` from a calibrator, match each diagnostic θ against them exactly
(DECISIONS #32e) and emit a `DataReuseWarning`, with the count, when any row is shared,
so reuse of part of the calibration set is caught as well as reuse of all of it; they
cannot detect reuse of training data, which the documentation warns about instead. When all
values of one of the two sets are exact in float32, the sets are compared at that precision,
where independent θ also repeat values. The shared rows then count only when more of the
repeated values lie between the sets than two independent sets give in 1 of 10,000 cases
(DECISIONS #226).
`Calibrator.score` matches them in the same way when more than 99% of the calibration θ are distinct.
Otherwise it does not warn, since cross-validation of a design that repeats its θ holds out pairs
that share θ with the others (DECISIONS #234, #252).

## 12. Plotting (`fab.plot`)

Functions that draw on a given or new matplotlib axis and return it: `sets` (1-D
intervals, 2-D filled regions, corner plots for p > 2 whose panels share their axes, several
levels nested, for all parameters or a `subset` by index or name), `pvalues` (a p-value map),
`pvalues_at` (the p-values at the true θ of held-out pairs against the uniform law, one curve
of coverage minus the nominal level for each region of one parameter, with a simultaneous band),
`coverage` (estimate, bands, nominal level, and the exact intervals of a report: at each θ for
`coverage_exact`, on each cell for `coverage`), `expected_coverage` (coverage against the
nominal level, with the diagonal, or their difference), `power` (in two dimensions in the green
of `pairs`), `critical_values` (the learned
critical value of a calibrator of one parameter over held-out statistics, with the ranges that the misfit check of §7.8 flagged), `compare` (several region
methods for one observation), and `pairs` (a corner of coverage and
power reports over chosen axes, each in the panel named by its `axes` and its class, with the
expected volume over one axis in a row below the corner; DECISIONS #64, #233).
`style(theme)` returns the identity's matplotlib settings for `matplotlib.rc_context`; each plot draws its roles in the identity's colors whatever the
style, in the theme whose background is nearer the one behind the axes, with nested sets
as a gradient of the frequentist color by level and under-coverage marked in the alert
color (DECISIONS #37, #56). Maps of coverage have a scale of colors centered on the nominal
level, from 1 − 2α to 1, and ring the θ whose interval or band excludes it. The plots of one
parameter take `label` and `color`, for several reports on one axis; `sets` and `compare` take
`points`, values of the parameter to mark, show the whole grid and mark empty sets
(DECISIONS #112). `seaborn`, `alphashape` and `descartes` are not used (D-03).
`ConfidenceSets`, `PValues`, `CoverageReport`, `ExpectedCoverageReport` and `PowerReport`
have `plot` methods that
call these. Two-dimensional maps draw the cells of a regular grid and colored points
otherwise; p-value maps, reports and `compare` draw p ≤ 2, and `sets` draws a corner
plot of projections for p > 2 (DECISIONS #34).

## 13. Out of scope for v1 (research track)

Each enters only through `notes/experiments/` and Josh's review of its evidence:

* The hybrid (profile) nuisance construction (S10).
* Lowering the worst-case local error of learned calibrators at a fixed budget
  (smoothing or bagging the quantile regressor; cross-conformal corrections), the open
  question of issue #4.
* Calibration under prior shift and selection effects.
* Active or sequential calibration designs.
* Discrete θ and model comparison as hypothesis sets.
* A continuous optimizer for ACORE's maximum.
* Training conveniences for `sbi` models (DECISIONS #5).

Uncertainty on calibration was measured and not adopted: no standard error tested gave an honest
95% band for ĉ_α (#109).

## 14. Removed from the inherited code

* Model training inside statistics (`estimate`), the `ESTIMATORS` string registry and
  XGBoost (D-13).
* The `Simulator` base class and its `simulate_for_*` methods: a simulator is any
  callable `simulator(theta, *, rng)`.
* `LF2I` and its `inference`, `coverage`, `power`, `diagnostics`, `mc_diagnostics`
  methods (D-10, D-16); `PriorPosteriorRatio` (S1 makes it redundant); `SqrtWaldo`, a
  monotone transform of Waldo with the same Neyman sets (DECISIONS #22).
* The per-module `utils/*_inputs.py` preprocessing (D-32), the CLI, the animation and
  alpha-shape plotting, the deprecation shims (D-33).
* CatBoost as a core dependency (DECISIONS #7): its calibration learners return as an
  extension behind an extra (§7.6); PyTorch is in the core (DECISIONS #60). The
  logistic parametric CDF estimator is replaced (D-28).

## 15. Decision table

| # | Decision | Reason | Alternatives |
|---|---|---|---|
| S1 | One orientation for every statistic: larger means less agreement | removes `acceptance_region` and the duplicated posterior-ratio classes (D-31); p-values and critical values then have one definition | an `acceptance_region` flag per statistic, as in `lf2i` |
| S2 | Paired and batched model protocols; fabulous builds grids from paired calls | a model author writes one method; batching and memory live in one place | separate grid methods per model; per-observation loops (D-30) |
| S3 | A single `Calibrator` class with a `method` string, rather than one class per method | the methods share inputs, outputs and diagnostics; one name to learn | `QuantileCalibrator`, `PValueCalibrator`, ...; the cost is one string option, validated against a closed list |
| S4 | Results are objects (`ConfidenceSets`, `PValues`, reports) with a stable array layout | fixes the shape-dependent returns of D-14; makes plotting and diagnostics one call | lists of arrays |
| S5 | ACORE and BFF take their maximum or average over a reference set of points | exact at the reference's resolution, vectorized, no optimizer to tune | coordinate descent or Nelder-Mead per observation, as in `lf2i` |
| S6 | Calibration learners are pluggable; the core's default learners are networks on the core's PyTorch, a quantile network for `"quantile"` (DECISIONS #69) and a monotone network for `"pvalue"` (DECISIONS #68); CatBoost learners are an extension behind an extra and neural learners use the core's PyTorch (DECISIONS #60), compared by `benchmarks/calibrators/`; `"auto"` is `"quantile"` when levels are given, `"pvalue"` otherwise | fabulous wraps models it does not train, but the calibration regression is its own step; a light core (DECISIONS #7) with learners swapped by evidence; at fixed levels the quantile regressor's local errors were about half the classifier's (issue #4); with the networks of DECISIONS #68 and #69 as defaults (#148, #154), the worst deficits at level 0.9 were 0.020, 0.025 and 0.047 for `"quantile"` against 0.010, 0.033 and 0.086 for `"pvalue"` on three continuous examples and 0.035 against 0.030 on a discrete one, so neither errs less everywhere, and only the quantile regressor covers at the nominal level on average over r(θ) by its loss | one fixed back end; CatBoost in the core; `"pvalue"` always |
| S7 | Five cutoffs per calibration pair for `"pvalue"` | the inherited default; issue #4 may revise it | 1 (the inherited function's own default), 10 |
| S8 | `min_cell_size` for `"partition"`: max(100, ⌈20/α_min⌉) pairs in the conformal half, α_min the smallest requested level (0.05 for p-values alone) | gives each cell enough points for its smallest conformal quantile to be informative | a fixed number of cells; counting the tree half |
| S9 | Budget warning when n · α / m < 20 | with 20 points beyond the cutoff per neighborhood the standard deviation of the local coverage error is about α/4.5 (§2.2, §7.7), so the miscoverage rate is known to about ±20% of itself | a fixed n; no warning; a learned diagnostic |
| S10 | Nuisance strategies `"max"` (default, supremum p-value over a nuisance grid) and `"average"`; hybrid deferred | `"max"` is the only one locally valid in (θ, ν), which is the package's promise; `"average"` under-covers at fixed ν (0.854 at nominal 0.95, issue #3) and is offered as a cheaper, documented alternative | `"average"` as default; include the hybrid in v1 |
| S11 | Coverage bands from a bootstrap of the learner (variability) plus binned Clopper–Pearson intervals | the learner gives a smooth estimate, the binned intervals an exact statement about bin averages that does not depend on it | the learner alone (D-24); Wilson intervals, which under-cover near 0 and 1 where coverage lives; GAM smoothing in R, as `lf2i` once did |
| S12 | `GridWarning` when a set spans fewer than 10 grid spacings on some axis | at 10 spacings the outer projection of §8.3 adds at most 10% to the width; the threshold is in spacings so it does not depend on the dimension | a count of grid points (5), which depends on p |
| S13 | `"pvalue"` cutoffs drawn from the 50 nearest calibration pairs in θ, leaving pair i out | the label's mean is then exactly G(τ ∣ θ), rejection is possible at small α, and it works in any dimension; the inherited binned draw is in effect marginal (D-27) | binned resampling (p ≤ 3 only); marginal draws; including tᵢ |
| S14 | Infinity is the largest value of the statistic, so a critical value can be infinite; outside the calibrated range it excludes θ (DECISIONS #203) | dropping infinite statistics would be anti-conservative, and sets that always exclude them cover at most 1 − P(Λ_θ = ∞) | drop them; raise; always exclude θ (the rule before #203) |
| S15 | Discrete statistics: non-randomized, conservative tests by default, with estimated cutoffs projected up onto the statistic's support; randomized tests as `randomize=True` | the Neyman construction with a discrete statistic is conservative unless randomized (Clopper–Pearson, Feldman–Cousins); projection removes the loss of a whole atom from small estimation errors (Poisson benchmark, issue #4 e2: worst deficit at 0.90 from 0.164 to 0.039); randomization is exact but not reproducible from the data | randomized by default; mid-p values (not valid); no projection |
