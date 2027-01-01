# fabulous: implementation plan (v1)

How to build what [`spec.md`](spec.md) specifies: layout, internal interfaces, the
milestones of roadmap Phases 2 to 4 in dependency order, and what each owes in tests
([`test-plan.md`](test-plan.md)) and documentation. Each milestone is one issue and one
pull request under `CLAUDE.md` (Changes) unless it says otherwise.

## 1. Repository layout (end of Phase 4)

```
fabulous/
├── pyproject.toml            # hatchling; version from src/fabulous/__init__.py; extras; dependency groups; ruff, mypy, pytest, coverage, codespell
├── README.md  CHANGELOG.md  CONTRIBUTING.md  CITATION.cff  LICENSE.txt  CLAUDE.md  AGENTS.md
├── .pre-commit-config.yaml
├── .github/workflows/        # ci.yml (lint, types, tests: matrix and no-extras job, oldest dependencies); slow.yml (the slow tests on main); docs.yml (Phase 5); release.yml (TestPyPI from 4.3, PyPI in Phase 6)
├── scripts/verify.sh         # the gate: what CI's lint and fast-test jobs run
├── src/fabulous/
│   ├── __init__.py           # the public names of spec §3.1, __version__
│   ├── _arrays.py            # input normalization (spec §4): as_parameters, as_observations, rng handling, chunking
│   ├── _warnings.py          # how the package warns: from the user's line, silenced or once in one thread (DECISIONS #252)
│   ├── _torch.py             # PyTorch's state (DECISIONS #195): evaluation mode, seeded draws, densities outside the support
│   ├── warnings.py           # FabulousWarning and subclasses (spec §11)
│   ├── grid.py               # Grid (spec §8.1)
│   ├── models.py             # PosteriorModel, RatioModel protocols; as_posterior, as_ratio (spec §5)
│   ├── adapters.py           # SbiPosterior, SbiRatio, DistributionPosterior, ClassifierRatio, HPD indicators (public submodule)
│   ├── statistics.py         # Statistic and the built-ins (spec §6)
│   ├── calibration/
│   │   ├── __init__.py       # exports Calibrator
│   │   ├── _calibrator.py    # Calibrator (spec §7.1)
│   │   ├── _settings.py      # the checks of the calibrator's parameters, θ columns, levels and randomize
│   │   ├── _inputs.py        # the form of the calibration pairs, which inference's inputs must share
│   │   ├── _fitted.py        # what one fit evaluates: critical values, p-values, membership, the maximum over ν (spec §9)
│   │   ├── _discrete.py      # the values of a discrete statistic at the calibration observations (spec §7.2)
│   │   ├── _budget.py        # the warnings: budget (spec §7.7), infinite critical values
│   │   ├── _extrapolation.py # the reach of the calibration parameters, and the warning beyond it (spec §7.1)
│   │   ├── _sampling.py      # Calibrator.sample_sets: the start, the support and the membership of sampled sets (spec §8.6)
│   │   ├── _ellipsoid.py     # the draws in an ellipsoid around one set, and the search for its intervals (spec §8.6)
│   │   ├── _misfit.py        # the calibration pairs against the learned cutoffs, and the warning (spec §7.8)
│   │   ├── _base.py          # the interface of the methods, and the cloning and seeding of learners
│   │   ├── _quantile.py      # "quantile" (spec §7.2)
│   │   ├── _pvalue.py        # "pvalue" (spec §7.3), the augmentation
│   │   ├── _conformal.py     # "quantile_conformal", "marginal_conformal" and "partition" (spec §7.4, §7.5)
│   │   ├── _networks.py      # NeuralQuantile and NeuralMonotone (spec §7.6)
│   │   └── backends.py       # the learners' public module: the networks, gradient boosting, and CatBoost behind an extra
│   ├── results.py            # ConfidenceSets, PValues (spec §8.3, §8.4)
│   ├── _sampled.py           # SampledSets (spec §8.6)
│   ├── _sets.py              # what ConfidenceSets and SampledSets share: levels, membership, indexing
│   ├── _files.py             # save and load of the results (spec §8.5)
│   ├── _tables.py            # the results as data frames, labeled arrays and tables of a notebook (spec §8.5)
│   ├── diagnostics/          # spec §10 (public submodule)
│   │   ├── __init__.py       # the public names
│   │   ├── _reports.py       # CoverageBins, CoverageReport, ExpectedCoverageReport, PowerReport (spec §10.2)
│   │   ├── _regions.py       # membership at one level and binomial intervals, shared by _estimate.py and _exact.py
│   │   ├── _estimate.py      # coverage, expected_coverage, power: from held-out pairs
│   │   ├── _diagnose.py      # diagnose, Diagnosis: all the diagnostics of a calibrator
│   │   ├── _local.py         # the cells of θ and the p-value of the test of local coverage
│   │   ├── _exact.py         # coverage_exact, power_exact: from replicates at each θ
│   │   └── _hpd.py           # hpd_indicators
│   ├── plot/                 # spec §12 (public submodule)
│   │   ├── __init__.py       # the public names
│   │   ├── _colors.py        # style, and the identity's colors on the background behind an axis
│   │   ├── _axes.py          # new axes and corners, names, legends and marked values, shared by the plots
│   │   ├── _sets.py          # sets, pvalues, compare: the cells or points of a grid
│   │   ├── _reports.py       # coverage, power, expected_coverage, pairs
│   │   ├── _pvalues.py       # pvalues_at
│   │   └── _critical.py      # critical_values
│   └── examples/             # test-plan §2 (public submodule)
│       ├── __init__.py       # the public names
│       ├── _base.py          # what every model shares: named statistics, exact sets, priors
│       ├── _laws.py          # the exact laws of the statistics
│       ├── _gaussian.py      # GaussianMean, Heteroscedastic
│       └── _counting.py      # Counting, OnOff
├── tests/                    # test-plan §1
├── benchmarks/               # timing scripts, run by hand
├── docs/                     # Phase 5
└── notes/  research_notes/  .agents/
```

`src/lf2i/` is deleted in milestone 3.8, once the golden tests stand on their recorded
outputs alone.

## 2. Internal interfaces

* `_arrays.as_parameters(name, value, *, dim=None) -> np.ndarray (n, p)` and
  `_arrays.as_observations(name, value) -> array` (NumPy float64, or the tensor
  unchanged when it is one), raising the errors of spec §4.
* `_arrays.positive_int(name, value)` validates every count argument, `batch_size`
  included, at the public entry; grid evaluations then batch with scikit-learn's
  `gen_batches(n, batch_size)`.
* `_arrays.as_rng(rng) -> np.random.Generator`, and the context manager
  `_torch.torch_seeded(rng)` for every PyTorch draw (spec §4).
* `_arrays.read_only(array)` freezes the arrays that immutable results hold.
* Calibration back ends share one internal shape:
  `fit(theta (n, p), t (n,), *, rng) -> self`, `critical_values(theta, alphas) -> (n, k)`,
  and, where supported, `survival(t (n, m), theta (m, p)) -> (n, m)`. The `Calibrator`
  owns validation, warnings, the nuisance strategies and the fingerprint; back ends own
  only the estimation.

## 3. Milestones

### Phase 2: foundations

* **2.1 Upstream and golden files.** Merge `lf2i` 0.4.2 into `main` (DECISIONS #8).
  Write `tests/golden/record.py`, which runs the legacy code on fixed seeded inputs for
  every computation listed in test-plan §5, and commit its outputs and manifest.
  The golden tests compare the legacy code to its own records until the new code exists.
* **2.2 Packaging and the gate.** `pyproject.toml` with name `fabulous-sbi`, Python ≥ 3.10,
  the core dependencies and extras of spec §3 (the legacy package keeps working through
  a `legacy` extra until 3.8); `scripts/verify.sh`; pre-commit; delete the built HTML
  under `docs/` except `docs/source/` (D-04), `environment_dev.yml`, `setup.py`,
  `setup.cfg` and the dead tests (D-02). `CLAUDE.md` (Commands) documents the gate.
* **2.3 CI.** `ci.yml`: lint, types, fast tests on Python 3.10 and 3.14 on Linux and
  macOS, a no-extras job, an oldest-dependencies job, slow tests on `main`. A coverage
  floor applies from milestone 3.2 on (before then there is no new code to cover).

**Gate:** CI green on `main`; golden tests pass.

### Phase 3: core

* **3.1 Foundations of the new package.** `src/fabulous/` with `__init__.py`,
  `_arrays.py`, `warnings.py`, `grid.py`; tests of test-plan §3 Inputs and Grid.
* **3.2 Examples.** `examples/` with `GaussianMean`, `Heteroscedastic` and `Counting`,
  the exact quantities of test-plan §2 and their slow Monte Carlo checks. Built early
  because every later test needs them. `OnOff` comes with the nuisances (3.7) and
  `GaussianMixture` with the first test or tutorial that uses it (DECISIONS #20).
* **3.3 Models and adapters.** `models.py`, `adapters.py` (spec §5).
* **3.4 Statistics.** `statistics.py` (spec §6), fixing D-20, D-30, D-31; golden
  comparison of Waldo and the posterior statistics.
* **3.5 Calibration.** `calibration/` (spec §7) with the reference learners of spec
  §7.6 and the discrete projection; the exact-coverage tests of test-plan §4.
* **3.5b Calibration back ends.** `calibration/backends.py` (CatBoost and neural
  learners behind their extras, spec §7.6) and `benchmarks/calibrators/` from the
  harness of issue #4.
* **3.6 Inversion and results.** `results.py` for `ConfidenceSets` and `PValues`, and the
  `Calibrator` methods that build them (spec §8), with `randomize` (spec §7.2), an option
  of those methods; golden comparison of inversion.
* **3.7 Nuisances.** spec §9, the `OnOff` example and its tests.
* **3.8 End to end and removal.** The vision's quickstart as a test; the end-to-end and
  "statistic does not matter" coverage tests; delete `src/lf2i/` and the `legacy` extra;
  the golden tests now read only recorded files.

**Gate:** the coverage tests of test-plan §4 pass; the quickstart runs.

### Phase 4: diagnostics and plots

* **4.1 Coverage and power.** `diagnostics/`, `CoverageReport`, `PowerReport` (spec
  §10), with the calibrator's row hashes and the data-reuse check (§11.3); "diagnostics
  find failure".
* **4.2 Plots.** `fabulous.plot` (spec §12) with matplotlib defaults, restyled in Phase 5.
* **4.3 Release 0.5 to TestPyPI.** CHANGELOG, `CITATION.cff` crediting the `lf2i` authors
  and papers, `release.yml` with trusted publishing behind an approval environment.

**Gate:** diagnostics recover known miscoverage; 0.5 installs from TestPyPI.

### Phase 5: documentation and identity

* **5.1 Identity board.** The options of `brand.md` rendered, with contrast and
  color-vision measurements, in `notes/experiments/`; Josh picks.
* **5.2 Identity.** `src/fabulous/_brand.py` holds the chosen colors, and `docs/_scripts/brand.py` the fonts;
  `fab.plot.style` gives the matplotlib style, which `fab.plot` draws by; and
  `docs/_scripts/brand.py` writes the marks and CSS tokens (DECISIONS #37). The tests
  check contrast and color-vision separation; `brand.md` records the choice.
* **5.3 Documentation site.** The stack, chosen for the design and recorded as a decision;
  the sections of `brand.md` §5; the word marks W3 and W1 and the favicon from mark B
  (DECISIONS #40); the API reference; a strict build in CI (`docs.yml`)
  deployed to GitHub Pages; the inherited `docs/source` and notebooks removed.
* **5.4 Concepts and theory.** Those pages, with the schematic figures of `brand.md` §5
  drawn by `docs/_scripts/figures.py` at every build, so that they cannot go stale
  (DECISIONS #43).
* **5.5 Tutorials and how-to guides.** Executed at build, each in under two minutes; a
  page over two minutes with the default learner is stored with its outputs and flagged
  when they are outdated (DECISIONS #90).
* **5.6 Landing page and gallery.** The landing page, quickstart and gallery; the README
  points to the site.

**Gate:** a strict documentation build in CI; every tutorial runs in under two minutes;
Josh signs off the landing page and quickstart.

## 4. Inventory

Every item of `notes/inventory.md` is resolved by a milestone or a decision:

| Items | Resolved by |
|---|---|
| D-01, D-02, D-04 | 2.2 |
| D-03 | 2.2, 3.8, 4.2 (spec §3, §12) |
| D-05 | 2.2 (README rewritten in 3.8), Phase 5 |
| D-06 | 2.1 |
| D-07 | issues enabled by Josh (2026-12-05); the base-repository rule in `CLAUDE.md` (Changes) |
| D-08 | DECISIONS #6; 2.2 |
| D-10 to D-16 | 3.5, 3.6, 3.8 (spec §7, §8, S3, S4) |
| D-20, D-30, D-31 | 3.4 |
| D-21, D-26, D-33 | 3.8 (the code is removed; spec §14) |
| D-22 | 3.5 (the holdout recalibration is not carried over; spec §7) |
| D-23 | 3.4 (BFF averages over a reference, S5) |
| D-24 | 4.1 |
| D-25 | 3.5 |
| D-32 | 3.1 |

## 5. Documentation owed per milestone

Every public name ships with its NumPy-style docstring and example in its milestone.
The site is rebuilt in Phase 5; until then, each milestone that changes user-visible
behavior updates `README.md` only where it would otherwise be false.
