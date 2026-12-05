# Literature survey for `fabulous` (LF2I fork): annotated bibliography

Compiled 2026-12-05 from web search and the arXiv API. arXiv IDs and titles below were checked against the arXiv API unless marked **[unverified]**. "Package implication" says what each item suggests for `fabulous`. For orientation, the existing `lf2i` layout is `test_statistics/{acore,bff,waldo,posterior}`, `calibration/{critical_values,p_values}`, `confidence_regions/neyman_inversion`, `diagnostics/coverage_probability`, `estimators/base_*`, and `plot/*`.

---

## 1. The core LF2I line (Lee / Izbicki / Masserano / Dalmasso)

**ACORE.** Dalmasso, Izbicki, Lee. *Confidence Sets and Hypothesis Testing in a Likelihood-Free Inference Setting.* arXiv:2002.10399, ICML 2020 (PMLR 119). Approximates the likelihood ratio statistic with a parametrized probabilistic classifier (odds ratio between simulator and reference distribution), estimates critical values by regressing on θ, and inverts the test (Neyman). Also includes a goodness-of-fit check for the calibration step.
*Package implication:* this is the canonical "odds → LR statistic" test statistic. It needs a classifier interface that is (θ, x) → P(Y=1 | θ, x), plus a reference distribution G. The max over Θ in the LRT makes it expensive, so ACORE should expose an optimizer or grid choice.

**LF2I framework.** Dalmasso, Masserano, Zhao, Izbicki, Lee. *Likelihood-Free Frequentist Inference: Bridging Classical Statistics and Machine Learning for Reliable Simulator-Based Inference.* arXiv:2107.03920 (v1 2021, v10), Electronic Journal of Statistics 18(2), 2024. Earlier versions were titled "Confidence Sets with Correct Conditional Coverage." It sets out the modular three-branch design: (i) estimate a test statistic, (ii) calibrate critical values or p-values as a function of θ by quantile regression or probabilistic classification on a separate calibration set (no Monte Carlo at each θ), and (iii) run an amortized diagnostic of empirical coverage across Θ. It introduces **BFF (Bayes Frequentist Factor)**, the Bayes factor used as a frequentist test statistic, which integrates rather than maximizes. It treats nuisance parameters with Θ = Φ × Ψ and proposes hybrid variants (h-ACORE, h-BFF).
*Package implication:* this is the architectural spec. Keep the three branches as separable objects. Support both critical-value calibration at a fixed α and amortized p-value calibration (regression of 1{λ ≤ t} on (θ, t)), which gives sets at every α. Coverage diagnostics belong in the core API, not an add-on. Nuisance handling is first-class.

**WALDO.** Masserano, Dorigo, Izbicki, Kuusela, Lee. *Simulator-Based Inference with WALDO: Confidence Regions by Leveraging Prediction Algorithms and Posterior Estimators for Inverse Problems.* arXiv:2205.15680, AISTATS 2023 (PMLR 206:2960–2974). Reframes the Wald statistic as (E[θ|x] − θ₀)ᵀ Cov[θ|x]⁻¹ (E[θ|x] − θ₀), with the moments taken from any point predictor or posterior estimator (for example a normalizing flow), and calibrates it by regression. Demonstrated on muon energy regression in a calorimeter, where the DNN predictions are biased (application from Kieseler, Strong, Chiandotto, Dorigo, arXiv:2107.02119, EPJC 2022), and on correcting overconfident flow posteriors. Valid even when the prior is badly misspecified.
*Package implication:* this is the cheapest and most scalable statistic, needing only predictive mean and covariance. It is the natural bridge to "bring your own NPE/regressor." Provide adapters for estimators that output only samples (moments estimated by Monte Carlo).

**Posterior-based statistic / FreB.** Carzon, Masserano, Ingram, Shen, Herling Ribeiro Junior, Dorigo, Doro, Speagle, Izbicki, Lee. *Trustworthy scientific inference with generative models.* arXiv:2508.02602 (2025), Machine Learning: Science and Technology 7(3), 2026. **Frequentist-Bayes (FreB)** uses λ = π̂(θ|x) (BFF or WALDO also work), regresses 1{λ < t} on (θ, t) with a model monotone in t to get an amortized p-value function, and takes level sets as confidence regions B_α(x) = {θ : π̂(θ|x) > F⁻¹(α;θ)}. Under prior or dataset shift the sets stay locally valid, provided calibration uses the same likelihood, and they are smallest when the training and target priors match. Case studies: gamma-ray source energy and direction (trained on Crab simulations, applied to Mrk 421 and a hypothetical dark-matter source), Milky Way halo-vs-disk star model comparison (priors from brutus), and stellar parameters (log g, Teff, [Fe/H]) from Gaia BP/RP coefficients under selection bias, cross-matched with APOGEE DR17. Supplementary website: lee-group-cmu.github.io/tsi. **[No code repo link found.]**
*Package implication:* this is the closest prior art to the "conformal for parameter inference" pitch. It is the existing `test_statistics/posterior.py` and is likely the flagship use case (wrap any `sbi`/`zuko` posterior). Implement a monotone-in-t p-value regressor. Make the "calibration prior r(θ) ≠ target prior" workflow explicit, and add a model-comparison or discrete-θ mode.

**Nuisance parameters and label shift.** Masserano, Shen, Doro, Dorigo, Izbicki, Lee. *Classification under Nuisance Parameters and Generalized Label Shift in Likelihood-Free Inference.* arXiv:2402.05330 (2024). **[Publication venue unverified.]** Recasts classification as a hypothesis test with nuisance parameters. It estimates the ROC curve as a function of the nuisances to set cutoffs that are invariant to generalized label shift, giving valid prediction sets for a pretrained classifier. Applications: biology and astroparticle physics (gamma vs hadron, from Doro and Dorigo).
*Package implication:* this supports discrete θ (class labels) and nuisance-aware calibration. Cutoffs computed from the worst case over nuisances (a sup over ψ of the critical value) are a reusable primitive.

**Focused power in HEP.** Carzon, Ghosh, Izbicki, Lee, Masserano, Whiteson. *On Focusing Statistical Power for Searches and Measurements in Particle Physics.* arXiv:2507.17831 (2025), EPJC 86(7), 2026. For composite hypotheses the LRT is not optimal. The paper proposes a statistic that concentrates power on physics-motivated regions of θ, with ML-calibrated critical values inverted into intervals. Demonstrated on ATLAS H→ττ open data and an LZ-like dark-matter search.
*Package implication:* this argues for a plug-in "custom test statistic" API (any callable λ(x, θ)) and for power diagnostics (the existing `plot/power_diagnostics.py`).

**Amortized LF2I extension (external).** Al Kadhim, Prosper, Prosper. *Amortized Simulation-Based Frequentist Inference for Tractable and Intractable Likelihoods.* arXiv:2306.07769 (2023). Extends LF2I by training a single network to output the CDF of the test statistic as a function of (θ, λ), applied to cosmology, HEP, astronomy and epidemiology.
*Package implication:* this is independent evidence that amortized p-value (CDF) regression is the right primitive. Offer a neural CDF regressor (the existing `estimators/torch_utils/cdf.py`).

**Uncertainty in the calibration step.** Cabezas, Rodrigues, Izbicki. *A Three-Way Testing Framework for Quantifying Epistemic Calibration Uncertainty in SBI.* arXiv:2609.24419 (2026). Uses a three-way test (accept, reject, undetermined) to quantify how uncertain the learned cutoffs are, and to estimate the calibration simulation budget needed.
*Package implication:* add "how many calibration sims do I need?" tooling, and report uncertainty bands on critical values and on coverage.

**High-dimensional θ (external).** Tang, Allen. *RECAP: Representation-Based Calibration with Amortized Pooling for Frequentist SBI.* arXiv:2610.28332 (2026). Pools calibration scores across θ through a representation that preserves how the null distribution depends on θ, which lets calibration work in high-dimensional Θ. Coverage guarantees, with an application to population genomics.
*Package implication:* this marks the scaling frontier. Allow calibration regressors to take features φ(θ) rather than raw θ, and make Neyman inversion work without a grid (sampling or MCMC over Θ) for d > 3.

**Not found:** I could not find a standalone Lee-group paper titled along the lines of "SBI with prior shift." The prior-shift story appears to be told in FreB (2508.02602) and in the GLS paper (2402.05330). I also found no dedicated LF2I paper on cosmic rays. The astroparticle applications are gamma-ray (FreB and 2402.05330) and muon calorimetry (WALDO).

---

## 2. Closely related methods

### 2a. Conformal and calibration approaches for SBI

**TRUST / TRUST++.** Cabezas, Soares, Ramos, Stern, Izbicki. *Conformal Calibration of Statistical Confidence Sets.* arXiv:2411.19368 (2024). Calibrates confidence sets purely from simulated data, using tree and forest partitions of Θ applied to conformity scores. Gives finite-sample local coverage and asymptotic conditional coverage, handles nuisance parameters, and is strongest in small samples. This is the most direct competitor and complement to quantile-regression calibration.
*Package implication:* offer a tree or forest "local conformal" calibrator as an alternative to quantile regression. It is a drop-in in `calibration/`, with partition-cell guarantees.

**CP4SBI.** Cabezas, Santos, Ramos, Rodrigues, Izbicki. *CP4SBI: Local Conformal Calibration of Credible Sets in SBI.* arXiv:2508.17077 (2025, v3 2026). Model-agnostic conformal recalibration of NPE credible sets, with *local Bayesian* coverage (conditional on regions of x, not on θ). Two variants: regression-tree local calibration and CDF-based calibration. Works for any score (HPD, symmetric, quantile). **[Code repo not found.]**
*Package implication:* conditioning on x (Bayesian-local) and conditioning on θ (frequentist-local) are complementary. `fabulous` can sit on the θ-conditional side and state the distinction clearly in its docs.

**CANVI.** Patel, McNamara, Loper, Regier, Tewari. *Variational Inference with Coverage Guarantees in SBI.* arXiv:2305.14275, ICML 2024 (PMLR 235). Split conformal on top of amortized variational posteriors, with *marginal* coverage. Also selects the most efficient candidate approximator.
*Package implication:* this is a marginal-coverage baseline. Include it as a comparator, and include "pick the test statistic that gives the smallest sets" model selection.

**Clover.** Cabezas, Otto, Izbicki, Stern. *Regression Trees for Fast and Adaptive Prediction Intervals.* arXiv:2402.07357 (2024). Local conformal via trees and forests on conformity scores, shipped as the scikit-learn-style `clover` package.
*Package implication:* reuse or borrow its sklearn-compatible calibrator API.

**Earlier and general conformal work.** Izbicki, Shimizu, Stern, arXiv:1910.05575 (CD-split, conditional bands from density estimators). Romano, Patterson, Candès, arXiv:1905.03222 (Conformalized Quantile Regression). Chernozhukov, Wüthrich, Zhu, arXiv:1909.07889 (Distributional Conformal Prediction, PNAS 2021; conditional validity by way of ranks or estimated CDFs). Gibbs, Cherian, Candès, arXiv:2305.12616 (conditional guarantees as coverage under a class of covariate shifts).
*Package implication:* the CQR and DCP ideas map directly onto LF2I calibration. Quantile regression of λ given θ is CQR with θ as the covariate; the p-value CDF regression is DCP. Optionally add a conformal correction on top of learned quantiles for finite-sample marginal-over-r(θ) validity. **[Unverified: I could not identify which specific "Chernozhukov et al. regression quantiles for critical values" paper the brief meant. Candidates are DCP (1909.07889) and the classic Koenker–Bassett (1978) regression quantiles.]**

**Conservative training (alternative philosophy).** Hermans et al., arXiv:2110.06581 (TMLR 2022), shows that NPE, NRE, NLE and ABC are often overconfident. Delaunoy et al., arXiv:2208.13624 (BNRE, NeurIPS 2022), and Delaunoy, Miller, Forré, Weniger, arXiv:2304.10978 (balanced NPE / contrastive NRE). Laplante et al., arXiv:2605.28516 (2026, DRO-NPE with Wasserstein-robust training). Hermans also showed that ensembles reduce overconfidence.
*Package implication:* these methods are motivating evidence, not guarantees. `fabulous` should accept balanced or ensemble estimators as inputs and show that post-hoc calibration gives guarantees that training-time conservativeness cannot.

### 2b. Coverage diagnostics

**LCT / ALP.** Zhao, Dalmasso, Izbicki, Lee. *Diagnostics for Conditional Density Models and Bayesian Inference Algorithms.* arXiv:2102.10473, UAI 2021. Local Coverage Test and Amortized Local P-P plots: regress PIT or HPD coverage indicators on the conditioning variable to locate miscalibration.
*Package implication:* this is the basis of `diagnostics/coverage_probability.py`. Regress the indicator 1{θ ∈ C(x)} on θ, add confidence bands, and add a formal test.

**Cal-PIT / LADaR.** Dey, Zhao, Andrews, Newman, Izbicki, Lee. arXiv:2205.14568 (2022). Learns local P-P maps and *reshapes* conditional densities toward instance-wise calibration (photo-z application). A related earlier paper is Dey et al., arXiv:2110.15209.
*Package implication:* this is an optional "recalibrate the posterior" utility, as distinct from building confidence sets.

**SBC.** Talts, Betancourt, Simpson, Vehtari, Gelman, arXiv:1804.06788 (2018). Rank-based global (marginal) calibration check.

**TARP.** Lemos, Coogan, Hezaveh, Perreault-Levasseur, arXiv:2302.03026 (ICML 2023). Sample-only coverage test, claimed to be necessary and sufficient. Implemented in `sbi` as `run_tarp` / `check_tarp`.

**L-C2ST.** Linhart, Gramfort, Rodrigues, arXiv:2306.03580 (NeurIPS 2023). Local classifier two-sample test of the posterior at a given x. Implemented as `sbi.diagnostics.LC2ST`.

*Package implication (SBC/TARP/L-C2ST):* these are all Bayesian (marginal or x-local). `fabulous` provides the θ-local frequentist analogue. Interoperate with `sbi.diagnostics` rather than reimplementing these, and contrast them in the docs.

### 2c. Neyman construction, likelihood ratios, nuisances

**Feldman–Cousins.** Feldman, Cousins, *A Unified Approach to the Classical Statistical Analysis of Small Signals*, physics/9711021, PRD 57 (1998). Ordering principle for Neyman belts. This is the HEP benchmark for coverage near physical boundaries.

**Calibrated classifiers for likelihood ratios.** Cranmer, Pavez, Louppe, arXiv:1506.02169 (2015/16). The basis of ACORE and NRE.

**Mining gold.** Brehmer, Louppe, Pavez, Cranmer, arXiv:1805.12244 (PNAS 2020). Augments training with the joint likelihood ratio and joint score.

**Frontier of SBI.** Cranmer, Brehmer, Louppe, arXiv:1911.01429 (PNAS 2020). Field review.

**ATLAS NSBI.** ATLAS Collaboration, arXiv:2412.01600 (Rep. Prog. Phys. 2025). Full-scale neural density-ratio analysis with many systematics. Intervals come from a Neyman construction on pseudo-experiments and deviate slightly from asymptotic χ² (off-shell H→4ℓ).
*Package implication:* this is a high-value HEP target. It replaces per-μ toy Monte Carlo with amortized calibration, and the χ²-deviation result motivates the package directly.

**Learned test statistics with nuisances.** Heinrich, arXiv:2203.13079 (2022). Learns test statistics equivalent to the profile LR, likelihood-free.

**Nuisance handling: profile vs hybrid.** Chuang & Lai, "Hybrid resampling methods for confidence intervals," *Statistica Sinica* 10 (2000). Sen, Walker & Woodroofe, "On the Unified Method with Nuisance Parameters," *Statistica Sinica* 19 (2009), which extends Feldman–Cousins with nuisances by simulating at the profiled ψ̂(θ) ("hybrid" or profile construction). Coverage is approximate, not exact.
*Package implication:* offer three nuisance modes: (1) worst-case (sup over ψ) critical values, exact but conservative; (2) hybrid/profiled calibration, cheap but approximate; (3) marginalized (h-BFF). Run coverage diagnostics over (φ, ψ) to show the trade-off.

**Other valid-by-construction alternatives.** Wasserman, Ramdas, Balakrishnan, *Universal Inference*, arXiv:1912.11436 (PNAS 2020). Split LRT with finite-sample validity, but needs a likelihood. Thornton, Li, Xie, *Approximate Confidence Distribution Computing*, arXiv:2206.01707 (2022). Gives conditions for frequentist validity of ABC-like procedures.

---

## 3. Software ecosystem and API patterns

**`sbi`** (sbi-dev). Boelts, Deistler, Gloeckler, Tejero-Cantero et al., *sbi reloaded*, arXiv:2411.17337 (2024). The original paper is Tejero-Cantero et al., JOSS 2020 **[not re-verified]**. PyTorch. Workflow: `inference = NPE(prior); inference.append_simulations(theta, x).train(); posterior = inference.build_posterior()`, then `posterior.sample((n,), x=x_o)` and `posterior.log_prob(theta, x=x_o)`. NRE_A/B/C, NLE, and score/flow-matching NPE. Diagnostics include SBC, TARP and LC2ST, plus predictive checks. `append_simulations` returns self (2025 release). **[Exact current version and signatures not verified.]**
*Implication:* this is the primary interop target. Accept `sbi` posterior objects and ratio estimators directly as test-statistic backends: `log_prob` for FreB/BFF, samples or moments for WALDO, and the classifier logit for ACORE. Reuse `sbi` prior objects (torch Distributions with `.sample` / `.log_prob`), and match the `simulator(theta) -> x` convention.

**`lampe`** (probabilists). Amortized NPE/NRE in PyTorch. The README states that development **has stopped in favor of `sbi`**.
*Implication:* low priority. Support it through a generic "callable log-ratio" adapter only.

**`zuko`** (probabilists). Normalizing flows (NSF, MAF, NICE, CNF, …). The conditional idiom `flow(c)` returns a torch `Distribution` with `.log_prob` and `.sample`. **`nflows`** is its predecessor; `sbi` uses `zuko` and `nflows` internally.
*Implication:* the duck-typed adapter "anything with `(context) -> Distribution`" covers zuko, sbi and custom flows. The `zuko` flows are also good building blocks for a neural CDF or quantile calibrator.

**`swyft`** (undark-lab). Miller, Cole, Weniger et al., JOSS 2022 (doi:10.21105/joss.04205). TMNRE (arXiv:2107.01214). Built on PyTorch Lightning since v0.4, with marginal ratio estimators, truncation and simulation reuse.
*Implication:* marginal NRE maps naturally to parameter-of-interest inference with nuisances marginalized. Provide a Lightning-friendly adapter for its ratio estimators.

**`ltu-ili`.** Ho, Bartlett, Chartier, Cuesta-Lazaro et al., arXiv:2402.05137 (OJA 2024). A config-driven astro/cosmo pipeline wrapping `sbi` and pydelfi backends (and earlier `lampe`) **[backend list not re-verified]**, with ValidationRunner coverage metrics (TARP, rank checks).
*Implication:* this is the astro user base. A `fabulous` validation "metric" plug-in or an ILI-compatible runner would reach this community at low cost.

**`sbibm`.** Lueckmann et al., *Benchmarking SBI*, arXiv:2101.04653 (AISTATS 2021). Standard tasks (two moons, SLCP, Gaussian linear, SIR, Lotka–Volterra, …) with a `task.get_simulator()` / `get_prior()` API.
*Implication:* use `sbibm` tasks for benchmarks and examples. Report local coverage and set size alongside C2ST.

**`sbijax`.** Dirmeier, Mira, Albert, arXiv:2409.19435 (2024). JAX SBI.
*Implication:* if a backend-agnostic (array-API / NumPy) core is feasible, JAX users come for free.

**Conformal libraries.**
- **MAPIE.** Taquet et al., arXiv:2207.12274. The v1 API is `SplitConformalRegressor(estimator, confidence_level=...)` with `.fit()`, `.conformalize(X_cal, y_cal)` and `.predict_interval(X)`, using sklearn estimators. **[Defaults vary by version.]**
- **crepes.** Boström, COPA 2022 (PMLR 179). Conformal regressors and *predictive systems* (full CDFs), with Mondrian (binned) calibration and a `WrapRegressor` for sklearn.
- **TorchCP.** Huang et al., arXiv:2402.12683 (2024). PyTorch-native and GPU-batched.

*Implication:* the conformal community has converged on a train / calibrate (`conformalize`) / predict split with explicit `confidence_level`. Mirror that vocabulary, for example `fabulous.fit_statistic()`, `.calibrate(theta_cal, x_cal)`, `.confidence_set(x_obs, level=...)`, so that LF2I reads as "conformal for parameters." Crepes' predictive systems are the closest analogue to the amortized p-value function. Mondrian bins over Θ are analogous to the TRUST partitions. Any sklearn regressor (quantile GBM, quantile forest) should be accepted as a calibrator.

---

## Verification flags (summary)
- Not found: a Lee-group paper titled "SBI with prior shift" (the topic is covered by FreB 2508.02602 and the GLS paper 2402.05330); an LF2I cosmic-ray paper; code repositories for FreB, CP4SBI and TRUST.
- Venue unverified: 2402.05330, 2411.19368, 2508.17077.
- Unverified: the ltu-ili backend list; the `sbi` JOSS 2020 citation details; current `sbi` / MAPIE signatures (versions move quickly).
- Ambiguous: "Chernozhukov et al. regression quantiles for critical values."
- 2026-dated preprints (2609.24419, 2610.28332, 2605.28516) were confirmed through the arXiv API, but only abstracts were read.
