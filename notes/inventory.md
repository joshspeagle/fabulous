# Inventory of the inherited `lf2i` code (Phase 0)

The state of the code this fork starts from: commit `1e339e5` (`lf2i` 0.4.1, 2026-08-10),
read on 2026-12-05. Each item is a defect or debt (`D-nn`) that the redesign must
resolve or deliberately keep. Items are confirmed by reading the code unless marked
*suspected*; a suspected item needs a probe before it becomes an issue. Questions for
Josh are in `QUESTIONS.md`, not here.

## Size and shape

About 6,900 lines of Python in `src/lf2i/` across eleven subpackages: `inference`
(the `LF2I` entry point, 894 lines), `test_statistics` (ACORE, BFF, Waldo, Posterior and
two ratio statistics), `calibration` (critical values, p-values), `confidence_regions`
(Neyman inversion, 72 lines), `diagnostics` (estimated and Monte Carlo coverage),
`estimators` (protocols, a parametric neural CDF, a neural quantile regressor),
`simulator` (Gaussian, GMM, on-off), `plot` (about 3,000 lines) and `utils` (shape
preprocessing for each module). Five tutorial notebooks. Two test files.

## Packaging, tests and infrastructure

| ID | Item |
|---|---|
| D-01 | Not installable on Python 3.12 or newer (`python_requires="<3.12"`). `setup.py` only, no `pyproject.toml`. The version is 0.3.1 in `setup.py` and 0.4.1 in `docs/source/conf.py`. |
| D-02 | No working tests. `tests/conftest.py` builds `Waldo` with keywords that no longer exist (`param_dim`, `method`, `'gb'`, `'snpe'`); `tests/test_gpu_tensor_cpu_boundaries.py` imports `lf2i.calibration.torch_utils`, which does not exist; `tests/waldo.py` is empty. No CI. |
| D-03 | Heavy hard dependencies: PyTorch, CatBoost, XGBoost, alphashape, descartes, seaborn, click (the CLI is a stub). |
| D-04 | Built HTML documentation is committed under `docs/` beside its sources (`docs/source/`). `environment_dev.yml` pins a macOS-arm64 Python 3.9 stack. |
| D-05 | The README and the docs say the diagnostics need R and `mgcv`; the code no longer uses R. The README's usage example passes `prior=` to `LF2I`, which takes no such argument, and calls the deprecated `diagnostics`. |
| D-06 | Upstream `lee-group-cmu/lf2i` released 0.4.2 on 2026-12-01 (split conformal, square-root Waldo, scaled neural quantile regression, tomographic binning, a PyPI workflow, four test files): about 700 source lines not in this fork. |
| D-07 | The repository is a GitHub fork: issues are disabled, and pull requests default to the upstream repository as their base. |
| D-08 | The name `fabulous` is taken on PyPI, and as an import name, by a terminal-text library (0.4.0). |

## API

| ID | Item |
|---|---|
| D-10 | `LF2I.inference` takes 14 parameters, several meaningful only in combination (`T`/`T_prime` or `simulator`/`b`/`b_prime`; `calibration_method` decides which of `num_augment`, `recalibrate_p_values` apply). Options travel as dictionaries keyed by strings, with mutable `{}` defaults. |
| D-11 | `calibration_model` is a name, an estimator or a cache dictionary keyed by `f'{confidence_level:.2f}'`, so levels 0.9 and 0.904 share a key and a list of levels shares the key `'multiple_levels'`. |
| D-12 | Several levels are recovered for diagnostics by parsing CatBoost's `loss_function` string (`inference/lf2i.py`, `_estimated_coverage`). |
| D-13 | Statistics carry their training (`estimate`) as well as their evaluation, so the package owns model training it cannot do as well as `sbi` or `zuko`. |
| D-14 | Return types vary with the inputs: a list or a list of lists of arrays by number of levels; a 5- or 6-tuple from `coverage` depending on the region type. |
| D-15 | Validation by `assert`, which `python -O` removes. |
| D-16 | `coverage` and `power` each dispatch between an estimated and an exact path with different parameters and returns; `diagnostics` and `mc_diagnostics` remain as deprecated aliases. |

## Correctness and numerics

| ID | Item |
|---|---|
| D-20 | `PosteriorPriorRatio` and `PriorPosteriorRatio` compute `log(exp(a) / exp(b))` instead of `a − b`, which underflows to `-inf` or `nan` for ordinary log densities. |
| D-21 | `ACORE.estimate` wraps fitting in a bare `except:`, which hides errors; the fallback path never marks the estimator as trained. |
| D-22 | The p-value recalibration holdout is the last rows of the calibration set, which is not a random split if the set is ordered. |
| D-23 | BFF's integration over nuisance parameters is not implemented (the tutorial works around it). |
| D-24 | Estimated coverage always returns `None` for its upper and lower bands. |
| D-25 | Multi-level quantile regression can cross (warned, not prevented). |
| D-27 | `conditional_sampling` in `calibration/p_values.py` concatenates cutoff draws in the order of the θ bins but pairs them with calibration rows in their original order, so "conditional" resampling is in effect marginal (Spearman correlation of ∣θ∣ with τ: −0.004, against 0.39 in the data; `notes/experiments/2026-12-05-calibrators/e1/lf2i_augment_check.py`). It also draws from the global NumPy state. Confirmed by reading the code. |
| D-28 | The default neural p-value estimator (`ParametricCDFEstimator`, a logistic CDF in T) is anti-conservative at almost every θ on heteroscedastic Gaussian models: mean coverage bias −0.11 at nominal 0.90, and its fit takes over 100 s at n = 10,000 (e1 of the same experiments). |
| D-26 | *Suspected:* `_estimated_power` sizes its regressor from `self.parameters_calib`, which is unset when calibration was passed in prebuilt. |

## Performance and code quality

| ID | Item |
|---|---|
| D-30 | Waldo and the posterior statistics loop over observations in Python through joblib, one model call per observation, and invert a covariance per sample. |
| D-31 | The three posterior statistics are near copies (about 400 lines for one idea with three sign conventions). |
| D-32 | Each module has its own `utils/*_inputs.py` shape-preprocessing layer (about 1,000 lines), which a single input-normalization step at the public boundary would replace. |
| D-33 | Deprecation shims and commented-out code remain (`utils/other_methods.py`, README). |

## What is worth keeping

* The three-branch architecture and the protocols in `estimators/base_*.py`.
* The amortized p-value construction (augmentation with resampled cutoffs, conditional
  resampling by θ bins) and the monotone parametric CDF estimator.
* The example simulators, which have known answers.
* Monte Carlo coverage and power, as the exact references for tests.
* The tutorials' scientific content (on-off counting, GMM, Waldo), to be rewritten
  against the new API.
