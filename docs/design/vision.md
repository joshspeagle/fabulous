# fabulous: vision

> **F**requentist **a**nd **B**ayes. Bayesian power, frequentist guarantees.

Status: draft for Josh's review (2026-12-05). This document says what the package is
for, who uses it and how it should feel. It is the input to the specification
(`spec.md`, Phase 1), which turns it into requirements. Choices that need Josh's ruling
were put to him as questions and are now recorded in `notes/DECISIONS.md`.

## 1. The pitch

fabulous turns any simulation-based inference model (a neural posterior, a
likelihood-ratio classifier or a plain point predictor) into confidence sets that
cover the true parameters at the stated rate *whatever their value*, and tells you
where your model's own uncertainties can and cannot be trusted.

## 2. The problem

Simulation-based inference (SBI) gives fast, amortized models of p(θ | x) or of the
likelihood ratio p(x | θ) / p(x). Their uncertainties are only as good as the training
budget, the architecture and the prior:

* Credible regions can under-cover badly for particular values of θ while looking
  fine on average. Standard checks (SBC, TARP, L-C2ST, expected coverage) are
  averages over the prior, or local in x, so they cannot see this.
* Bayesian coverage is an average over the prior. A physicist setting an exclusion
  limit, or an astronomer recovering parameters near a boundary, needs a statement that
  holds for the true θ.
* The training prior is rarely the distribution of θ in nature (selection effects,
  prior shift), so "calibrated under the prior" is the wrong guarantee for the data.

## 3. The method

fabulous treats the inference model as the source of a *test statistic*, not as the
answer (the LF2I framework: Dalmasso et al. 2020, 2024; Masserano et al. 2023;
Carzon et al. 2026; see `research_notes/literature.md`).

1. **Statistic.** The model yields a score λ(x; θ): the log posterior density (FreB),
   the posterior-to-prior ratio, Waldo's
   (E[θ | x] − θ)ᵀ Cov[θ | x]⁻¹ (E[θ | x] − θ), an estimated likelihood ratio
   maximized (ACORE) or integrated (BFF) over the parameters, or any user function.
2. **Calibration.** On simulations {(θᵢ, xᵢ)} held out from training, learn how λ is
   distributed *at each θ*: a critical value C_α(θ) at a fixed level (quantile
   regression), or the whole conditional distribution F(t | θ), which gives p-values at
   every level at once (monotone probabilistic classification or a partition-based
   conformal calibrator).
3. **Inversion.** The Neyman construction: R(x) = {θ : λ(x; θ) is not rejected at
   level α}. Its coverage holds at every θ, to the accuracy of step 2, under any prior
   and any sample size.
4. **Diagnostics.** Estimate the coverage function θ ↦ P(θ ∈ R(X) | θ) on fresh
   simulations, for *any* method that produces regions: fabulous sets, posterior
   credible regions, conformal sets, analytic intervals.

The prior and the quality of the model decide **power** (how small the sets are). They
do not decide **validity** (whether the sets cover). That is the bargain in the name:
Bayes supplies efficiency, frequentist calibration supplies the guarantee.

### Relation to conformal prediction

| | Conformal prediction | fabulous |
|---|---|---|
| Wraps | a predictor | an inference model (posterior, likelihood ratio, predictor) |
| Covers | a future observation Y | the fixed θ that generated x |
| Guarantee | marginal over (X, Y), or local in x | conditional on θ, at every θ |
| Calibration data | exchangeable held-out pairs | simulations (θ, x) |
| Calibration object | one quantile | a function of θ (critical values or a CDF) |

fabulous is to SBI what conformal prediction is to regression: a thin calibration layer
that does not care which model is underneath. Split conformal is the special case
whose critical value does not depend on θ, and ships as a baseline.

### What sets fabulous apart

* **From SBI libraries** (`sbi`, `zuko`, `swyft`, `ltu-ili`): they train models and
  check calibration on average. fabulous consumes their trained models and delivers
  sets that are valid at each θ.
* **From conformal libraries** (MAPIE, crepes, TorchCP): they cover observations, not
  parameters.
* **From TRUST/TRUST++ and CP4SBI** (Izbicki group, 2024 to 2025): the nearest methods.
  TRUST targets the same θ-local coverage with tree-based conformal calibration;
  fabulous should offer such a calibrator rather than compete with it. CP4SBI's
  guarantee is local in x (Bayesian), and fabulous can diagnose its θ-coverage.

## 4. Users

**Primary.** A scientist (astrophysics, particle physics, climate, biology) who has a
simulator and a trained SBI model and needs uncertainty statements a referee will
accept. They know their science and some statistics; they have not read Neyman (1937).

**Secondary.** A methods researcher who wants a clean reference implementation of the
Neyman construction with machine-learned calibration, to plug in new statistics and
calibrators and benchmark them.

## 5. What using it feels like

* **Bring your own model.** fabulous does not need to own training. A small protocol
  (`log_prob`, `sample`, `predict`, or a plain callable) is all a model needs, and
  adapters wrap `sbi`, `zuko` and scikit-learn objects directly (DECISIONS #5).
* **A valid set in three lines.**

  ```python
  import fabulous as fab

  stat = fab.LogPosterior(posterior)                  # or fab.Waldo, fab.ACORE, fab.Statistic(fn)
  cal = fab.Calibrator(stat).fit(theta_cal, x_cal)    # learns F(t | θ) once, for every level
  sets = cal.confidence_set(x_obs, grid, level=0.9)   # a ConfidenceSet per observation
  ```

  The names above are illustrative; the specification fixes them.
* **Honest defaults.** A default calibrator that works without tuning, automatic
  validation splits, and warnings when the calibration budget is too small for the
  level, when quantiles cross, when the grid is too coarse, and when sets come out empty
  or fill the space.
* **Diagnostics stand alone.** `fab.coverage(method, theta_test, x_test)` returns a
  coverage report (estimate with uncertainty bands, plots, where coverage fails) for any
  region method, so people who never build a fabulous set still have a reason to install
  it.
* **Results are objects, not bare arrays.** A confidence set knows its grid, its level
  and its observation, and offers membership, bounds, volume, plotting and nesting
  across levels. Likewise for p-value maps, coverage reports and power reports.
* **NumPy and PyTorch in, NumPy out**, with no hidden device or dtype changes, and the
  same result for the same seed.
* **Fast.** Statistics are vectorized and model calls batched; no Python loop over
  observations or grid points on the hot path.

## 6. Scope

### Core (v1)

* Statistics: log posterior, posterior-to-prior ratio, Waldo (from a posterior or from
  a predictor with a variance model), ACORE and BFF from a likelihood-ratio classifier,
  user callables.
* Calibration: quantile regression at fixed levels (non-crossing across levels),
  amortized p-values monotone in t, split conformal as a baseline, and a partition
  (tree) conformal calibrator (DECISIONS #10).
* Neyman inversion on grids: many observations, many levels, batched.
* Coverage and power diagnostics, estimated by regression and exact by Monte Carlo,
  with uncertainty.
* Nuisance parameters, by a documented strategy (the supremum p-value over a nuisance
  grid by default, locally valid in every nuisance value; averaging over the nuisance
  prior as a cheaper option that is valid only on average).
* Plots of sets, p-value maps, coverage and power, in the package's visual identity.
* Adapters for `sbi`, `zuko`, scikit-learn and plain callables.
* Example simulators with exact Neyman sets for tests and tutorials (Gaussian mean,
  Gaussian mixture, on-off Poisson counting).

### Out of scope

* Training density estimators or classifiers; `sbi` and `zuko` do that well (DECISIONS #5).
* Simulators or a simulator language.
* Bayesian samplers.
* Conformal prediction of observables.

### Research track (evidence first, API after Josh sees it)

* Grid-free inversion for more than about three parameters (sampling or level-set
  surrogates).
* Uncertainty on the calibration itself: confidence bands on critical values and
  coverage, and the calibration budget a level needs.
* Calibration priors that differ from the target prior, and selection effects.
* Active or sequential choice of calibration simulations.
* Discrete parameters and model comparison as hypothesis sets.

## 7. Principles

1. **Validity is the product.** Every default keeps coverage; anything that can break
   it warns. Power comes second.
2. **Separate concerns.** Statistic, calibrator, inversion and diagnostics are each
   usable alone; one object composes them for the common path.
3. **Small surface, deep implementation.** Few public names in a flat namespace,
   scikit-learn verbs (`fit`, `predict`), keyword-only options, no string-keyed dispatch
   on dictionaries of options.
4. **Protocols, not inheritance**, for user models.
5. **A light core.** NumPy, SciPy, scikit-learn and PyTorch (and matplotlib for plots);
   CatBoost, `sbi` and the rest are optional extras (DECISIONS #7, #60).
6. **Every guarantee is tested.** The suite checks coverage on models with exact Neyman
   sets, not just shapes.
7. **The docs teach the method**, with schematics and worked science, not only the API.

## 8. Version 1.0 is done when

* It installs with pip on Python 3.10 to 3.14 and CI passes on Linux and macOS.
* A user goes from a trained `sbi` posterior to 90% confidence sets and a coverage
  report in under 15 lines by following the quickstart.
* Every public object has a NumPy-style docstring with an example.
* The documentation has Start, Concepts (with schematics), Tutorials, Gallery, How-to
  guides, Theory, a searchable API reference and the changelog.
* The statistical tests confirm, on at least three models with exact answers, exact
  coverage at every θ given the true calibration, and for learned calibrators the
  behavior that theory predicts (unbiased on average, local error shrinking with the
  budget), and the documentation explains the local error and how to diagnose it.
* Results that `lf2i` 0.4.x also computes agree with it, or each difference is a
  recorded decision.
