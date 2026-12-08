# fabulous: roadmap

The long-term plan: phases, what each delivers and the gate it must pass. It changes
only by a recorded decision (`notes/DECISIONS.md`). The current position is not kept
here: it is the State table of the open phase's tracking issue on GitHub, and the short
term is that issue's open sub-issues and session log (DECISIONS #12).

Priorities throughout: correctness (coverage), then API quality, then performance.

## Horizons

| Horizon | Phases | Outcome |
|---|---|---|
| Short (weeks 1 to 2) | 0, 1 | Agreed vision, process and specification; nothing in `src/` changed yet |
| Medium (weeks 3 to 8) | 2, 3, 4 | A rebuilt, tested core with diagnostics and plots, released as 0.5 on TestPyPI |
| Long (weeks 9 and after) | 5, 6, research track | Full documentation and identity, 0.6 (alpha) on PyPI, research directions promoted on evidence |

The weeks are a guide for sizing, not a commitment.

## Phase 0: scoping and process (this pull request)

* Vision (`vision.md`), process (`CLAUDE.md`, `CONTRIBUTING.md`, `.agents/briefs/`,
  issue and pull request templates), records (`notes/`), inventory of the inherited code
  (`notes/inventory.md`), literature and process surveys (`research_notes/`), identity
  brief (`brand.md`), this roadmap.
* **Gate:** Josh has answered the questions of Phase 0 (DECISIONS #5 to #14); issues
  are enabled on the repository. Passed 2026-12-05.

## Phase 1: specification

* `spec.md`: the public API (names, signatures, return objects, errors and warnings),
  the protocols for user models, the statistics and calibrators with their equations in
  the notation of the theory page, nuisance handling, randomness and dtype rules, and a
  decision table. Written against the literature survey and checked by one adversarial
  review of its statistical claims.
* `test-plan.md`: the exact-answer models, the coverage tests and their Monte Carlo
  tolerances, the golden-output tests against `lf2i` 0.4.2, property tests, and what is
  `slow`.
* `implementation-plan.md`: the module layout, internal interfaces, milestones in
  dependency order, and the documentation each milestone owes.
* Benchmarks that settle the default calibrator (DECISIONS #7, #10), as experiments in
  `notes/experiments/`.
* **Gate:** Josh signs off the spec in its pull request; this sign-off covers the
  routine pull requests that implement it (DECISIONS #14). From then on it is the
  requirement every change and review is checked against. Passed 2026-12-05
  (DECISIONS #16).

## Phase 2: foundations

* Merge upstream `lf2i` 0.4.2 (DECISIONS #8), then record its outputs on the example models as
  golden files with a manifest of hashes and tolerances, *before* any refactor.
* Packaging: `pyproject.toml` (hatchling), dependency groups, extras, Python 3.10 to
  3.14, the distribution name `fabulous-sbi` (DECISIONS #6).
* Tooling: `scripts/verify.sh` (ruff lint and format, codespell, mypy, fast tests),
  pre-commit, CI on a matrix of Python and operating systems with an oldest-dependencies
  job, slow tests on `main`, a coverage floor.
* Remove the built HTML from `docs/`, the stale environment file and the dead tests.
* **Gate:** CI green on `main` with the golden tests passing against the legacy code.

## Phase 3: core rebuild

Milestones in dependency order, each one pull request with its tests, docstrings and
changelog line:

1. Input normalization and parameter-space objects (grid, bounds, prior), replacing the
   per-module preprocessing layers (D-32).
2. Model protocols and adapters (`sbi`, `zuko`, scikit-learn, callables).
3. Statistics, vectorized and batched: log posterior, posterior-to-prior ratio, Waldo,
   ACORE, BFF, user callables (D-20, D-30, D-31).
4. Calibrators: quantile regression with non-crossing levels, monotone amortized
   p-values, split conformal, and the partition calibrator if the spec includes it
   (D-11, D-12, D-25).
5. Neyman inversion and the result objects (confidence sets, p-value maps).
6. The composing entry point and nuisance-parameter strategies (D-10, D-23).
7. Golden comparison against `lf2i` 0.4.2: each difference fixed or recorded.

* **Gate:** the coverage tests of `test-plan.md` §4 pass on every exact-answer model; the
  quickstart of the vision runs; Josh reviews the public API pull requests.

## Phase 4: diagnostics, power and plots

* Coverage and power reports, estimated and exact, with uncertainty bands (D-24), usable
  on any region method (credible regions from `sbi`, conformal sets).
* A plotting module rebuilt on the identity's matplotlib style, much smaller than the
  inherited 3,000 lines.
* Release 0.5 to TestPyPI.
* **Gate:** the diagnostics recover known miscoverage on a deliberately broken model.

## Phase 5: documentation and identity

* The identity: Josh picks from a board of options generated from `brand.md`; then
  the package holds its colors and fonts, `fab.plot.style` gives the matplotlib style and
  `docs/_scripts/brand.py` writes the marks and CSS tokens, with contrast and
  color-blindness checks in CI.
* The site, with a design of its own (DECISIONS #11), structured as in `brand.md` §5,
  with tutorials executed at build, generated schematic and data figures checked for
  staleness in CI, and a searchable API reference, built by GitHub Actions and served by
  GitHub Pages.
* **Gate:** strict docs build in CI; every tutorial runs in under two minutes; Josh signs
  off the landing page and quickstart.

## Phase 6: release

* Trusted publishing to TestPyPI then PyPI from a tag, behind Josh's approval; a citation
  file; the changelog; the announcement text. The first PyPI release is 0.6.0, an alpha;
  1.0 waits until the API is stable (DECISIONS #92).
* **Gate:** Josh approves the release.

## Research track (alongside Phases 3 to 6)

Directions from `vision.md` §6, each run as in `.agents/briefs/README.md` (survey, a
falsification test fixed in advance, an experiment at matched cost). A direction enters
the public API only after Josh has seen its evidence. First candidates: grid-free
inversion for more than three parameters; uncertainty on critical values and the
calibration budget; calibration under prior shift and selection.
