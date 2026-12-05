# How brutus and binference were redeveloped by agents: practices, artifacts and dates

Sources: clones of `brutus` (773 commits, full history) and `binference` (753 commits, full history). Dates come from `git log --date=short`. GitHub issues, labels and PR bodies could not be read (this session has no API access to those repos), so everything below rests on files and commit history. Where a PR number appears, it comes from merge-commit subjects.

## 0. Where the modern redevelopment starts

**brutus** (`astro-brutus`, created 2018). The history has five eras, and the agent and model changes mark them out:
| Era | Dates | Who/what | Character |
|---|---|---|---|
| Legacy | 2018-04 to 2025-05 | Josh plus contributors | flat `brutus/*.py`, `demos/`, `setup.py` |
| Manual refactor | 2025-08-20 ("complete refactor") to v1.0.0, 2025-12-08 | Josh | `src/` layout, subpackages, tests, docs |
| Ad-hoc agent passes | 2025-12-03 (first CLAUDE.md, "Phase 2/Stage N" docs audits), 2026-03 (Opus 4.6 under Josh's name: "Fix 22 MEDIUM severity code review issues"), 2026-05-29 (Opus 4.8 overnight audit, v1.1.0), 2026-06-27 (perf pass, 1.1.1), 2026-07-16/17 (Claude Fable 5 audit fixes, 1.2.0) | various models | big batch commits, Copilot reviews, `docs/superpowers/specs/` |
| **Modern regime** | **2026-10-18/19** onward: PR #73 `72-claude-md-rules`, then commit 1bcce44 "docs: rewrite CLAUDE.md as the project rules" (2026-10-19) | Claude Opus 5.5 in cloud sessions | issue→branch→PR→/simplify→/code-review, 271 commits in Oct and 116 in Nov, about 49 PRs after 10-19 plus about 30 on 10-19/20 alone |
| Releases | 2.0.0 (2026-10-29), 3.0.0 (2026-11-24, "phase #275") | | |

The 1bcce44 message says the rules were imported from sibling repos: "The new one follows the rules of joshspeagle/GSPICE and joshspeagle/dorothy". **binference** says its landing copied "telescopic's landing (tracking issue #1, phase issues, PRs #21–#60…)". So GSPICE, dorothy and telescopic are three more reference repos worth studying.

**binference.** This is not a refactor of legacy code. The repo held only a 2018 "Initial commit" (LICENSE and README). On 2026-10-22 Claude wrote a new package, `pastry`, in about a day. The steps were a landscape census, `research_notes/`, a spec, a test plan, an implementation plan, then the code. The "legacy" it replaces is the population samplers of Josh's `frankenz`, audited in spec Appendix B. A human-led **walkthrough** followed (2026-10-22 to 10-25), then a **landing** onto `main` through stacked PRs (10-25 onward) and the rename `pastry`→`binference` (10-25, DECISIONS #45). Releases: 0.1.0, 0.2.0 (11-07), and 0.3.0 "first beta" (11-27, released by Codex). 566 commits are by Claude, 16 by Codex (11-24 to 11-27, the release stage) and 5 by Antigravity (11-03/04).

## 1. Agent and dev-process docs

**brutus**
- `CLAUDE.md` (170 lines, 22 KB) is canonical. `AGENTS.md` is a symlink to it, and `.agents/rules/CLAUDE.md` contains only `@[CLAUDE.md](../../CLAUDE.md)` (the Antigravity bridge). Both were added 2026-11-02 (58018c4, by Antigravity): "This file is the canonical repository instruction set shared across Claude Code (`CLAUDE.md`), Antigravity (`.agents/rules/CLAUDE.md`), and OpenAI Codex (`AGENTS.md` symlink)."
- Sections: Layout, Commands, Plan, GitHub, Git, Minor changes, Pull requests, Code, Numerics, Fit quality, Behaviour to know, Tests, Documentation, Measurements, Agents, Writing.
- Key rules (quoted):
  - "Priorities: correctness, then API quality, then performance. Never trade the first for the others."
  - "Work larger than one pull request runs as a phase. A phase has a tracking issue from `.github/ISSUE_TEMPLATE/phase.md`, with its issues as sub-issues and a decision log. It ends with a report on that issue."
  - "When a requested behaviour conflicts with current results, or a numerical problem appears, record it as a decision in the pull request. Never choose silently."
  - "The lead must approve… before any tag, release or package upload. The lead makes any upload to PyPI."
  - Branch `<issue>-<slug>`. Commit subject `type(scope): summary`, at most 72 characters, from fix/feat/perf/refactor/test/docs/build/ci/chore. "An output change adds `[output-change]` before the colon."
  - Review gate: "Run `/simplify`, then `/code-review`; a pull request that changes only prose runs `/code-review` alone." The size table: under 100 lines, one simplify reviewer and code-review `low`. 100 to 500 lines, two reviewers and `medium`. Over 500 lines, four reviewers and `high`. "A change to numerics or the public API takes the next size."
  - Before marking ready, fold fixes into their commits: `git commit --fixup` plus `GIT_SEQUENCE_EDITOR=: git rebase -i --autosquash origin/main`, then `--force-with-lease`. This applies only if every commit is Claude's. As a result, review-fix commits do not show in brutus history.
  - Draft PR after the first commit. Merge commit when CI is green. "Claude watches every pull request it opens until it merges or closes."
  - Output change: "needs a test that shows the new result, `[output-change]` in its commit subjects, and a line marked *(output-changing)* in `CHANGELOG.md`." Brutus has 65 such commits since 10-19.
  - Minor changes (10 lines or fewer, prose only) are pushed directly to main with no issue (added 2026-10-29).
  - "If CI fails on `main`, Claude reverts the breaking commit at once… then reopens the issue" (2026-10-29).
  - Agents post as the lead's account, and every issue, PR or comment ends with `---` plus `_Generated by [Claude Code](https://claude.ai/code)_`. "Text carrying an agent footer is never an approval." Commits keep the native author and add a `Co-Authored-By:` trailer (2026-11-02).
  - Code: "Prefer removing to adding; deleting a concept beats adding a flag." "Public functions never modify their input arrays." "No no-ops… dead code, or new linter-ignore rules."
  - Tests: "Write a test only when it catches a plausible bug in this code that no other test catches." Tests are named as sentences. Tolerances come from Monte Carlo standard error. No timing asserts.
  - Docstrings: NumPy style, with the equation implemented, shapes and units in Parameters/Returns, and computational cost. Raw strings for LaTeX. No "promotional boilerplate ('clean separation of concerns', 'key innovation')".
  - Measurements: "State only measured figures"; a benchmark records commit, machine, threads and library versions.
  - Agents: "Delegate implementation through self-contained briefs… Each use of a more expensive model needs the lead's approval. A pull request has one implementer. Subagents never commit or push. The primary agent reads every line a subagent writes." "A rule goes in the narrowest place it applies: a path-scoped file in `.claude/rules/`…"
  - Writing: the "Synergistic Prose Register" (`<Dropbox>/.agents/memory/writing-and-voice.md`, a path outside the repo). Rules: no em-dashes, no "This page describes…", "because" clauses, at most one "X, not Y" contrast per page, one term per concept.
- Also: `docs/source/contributing.md`, the human-facing version ("`CLAUDE.md` at the repository root holds the full rules").
- Retired on 2026-10-19 (024abfb, "remove the guides that CLAUDE.md supersedes"): `DOCSTRING_STYLE.md` (919 lines, from 2025-10-04), `TESTING_COVERAGE_NOTES.md` and `run_tests_with_coverage.sh`.

**binference**
- `CLAUDE.md` is short (about 110 lines, 5 KB) and points elsewhere. `AGENTS.md` symlink and `.agents/rules/CLAUDE.md` were added 2026-11-03 (5fc30c5, Antigravity). Rules live in `CONTRIBUTING.md` (173 lines: set-up, tests, style, architecture map, "Extending", docs build, breaking-change policy, release steps) and `docs/writing.md` (sentences of 25 words or fewer, readers ranked "students… practitioners… expert statisticians", "Give each fact one home", "Do not cite design records ('DECISIONS #n') in user pages or docstrings").
- "Start here": "`notes/review/PLAN.md` is the current position… Then read the last entries of `notes/review/LOG.md` and the open items of `notes/review/QUESTIONS.md`. Every settled choice is in `notes/review/DECISIONS.md`."
- Recording rules: "A question only Josh can answer goes to `notes/review/QUESTIONS.md` with a recommended default; work continues on the default."
- PR flow (DECISIONS #58): issue first, then branch `land/NN-topic` (later `fix/…`, `feat/…`), stacked PRs allowed. The review table is the same as brutus. "Review reports are not committed (DECISIONS #60)." "Claude merges." Differences from brutus: **"Never force-push, rebase or amend a pushed commit. Bring `main` into a branch with a merge commit."** Commit subjects are plain imperative with no conventional-commit type. Review fixes show as separate commits: "Simplify after review: …" and "Fix the code-review findings on …" (37 such commits).
- Code: "Each concept is implemented once (DECISIONS #57)." "Expose every tunable with a sensible default (DECISIONS #16)." Type hints on public signatures. Docstrings use the notation of `docs/reference/notation.md`.
- Agents: "Personal tooling (skills, voice files, local paths) goes in `CLAUDE.local.md`, which is not committed" (2026-11-15).

## 2. Planning and tracking artifacts

**binference** (the richest set):
- `notes/review/` (from 2026-10-22, 8efa643): `PLAN.md` (91 revisions), `LOG.md` (161 revisions, dated append-only), `DECISIONS.md` (256 revisions, 151 numbered decisions in a table with columns # / Date / Step-or-issue / Topic / Outcome [keep, change now, change later, revisit, decided] / Rationale / Commit), `QUESTIONS.md` (checkbox parking lot, each item resolved to a decision), `api-ledger.md` (every public argument: current default, proposed default, why, status), and `experiments/` (scripts and `.out` files that decisions cite, such as `experiments/204/`, `222/` and `233/`).
- Archived 2026-11-15 (45fe604, kept at commit `3c12aa3`): `vision.md` ("as easy to pick up as scikit-learn… blazing fast… make doing the right thing so easy that *not* doing it feels almost criminal", plus 11 principles), `naming.md`, `post-v1.md`, `landing-plan.md`, seven `audit/*.md` reports (inputs, model-map, nuts-laplace, outputs-api, priors, gibbs-vb-validation, tests-docs; findings with IDs such as I-12 and N-1), and `briefings/<step>.{md,html}`. The briefings were interactive "phone-first" HTML pages, published as private artifacts, one per walkthrough step. Also archived: `docs-design/round1,1b,2` logo rounds with generator scripts, and `research_notes/` (10 notes).
- Walkthrough plan (PLAN.md around 10-23): nine phases (big picture, statistical model, priors, engines, outputs, testing, API/UX, docs/infra, roadmap). Each step runs briefing, discussion at level L1/L2/L3, outcome (keep / change now / change later / open), then commit. Big API changes were batched into "Phase 7 so we restructure once." DECISIONS #13 deferred all audit findings until after the walkthrough.
- `docs/design/`: `spec.md` (726 lines, requirement IDs `R-…`, Must/Should/Roadmap), `test-plan.md`, `implementation-plan.md`, `landscape.md`, `python-patterns.md` and `brand.md`. Exempt from the "docs state what the code does now" rule.
- Current PLAN.md tracks stages to 0.3.0 by issue (#225 tracker, #226 to #261), each with a status and closing PR. Deferred ideas were closed as not planned "with reopening criteria" (DECISIONS #151).

**brutus**:
- Phases are GitHub tracking issues (phase.md template). Example: "phase #275", the Galactic prior for 3.0.0. Decision logs live on those issues and in PR "Decisions" sections, not in repo files.
- In-repo records: `bench/RESULTS.md` (dated findings) and `docs/superpowers/specs/2026-05-29-*.md`. The latter is a single "audit cleanup design" plus a "morning handoff" from an overnight autonomous session. This style was not repeated.
- No vision doc. CLAUDE.md "Plan" section only.

## 3. Restructuring the legacy code

**brutus.** Before: flat `brutus/{fitting,seds,priors,dust,los,cluster,pdf,filters,utils}.py`, `demos/`, `setup.py`. After the 2025-08 refactor: `src/brutus/{core,analysis,priors,dust,data,plotting,utils}`, tests per subpackage, and tutorials 00 to 11. Versions 2.0 and 3.0 kept the layout but reshaped the API:
- Removals were made without shims and documented in per-major **migration guides**: `docs/source/migration.md` (1.x→2.0, 2026-10-21) and `migration_3.md` (2.x→3.0, 2026-11-24). They are tables of "1.x usage | 2.0 usage". "No public name was renamed. 1.x code that uses a removed argument… fails with a `TypeError`, `AttributeError` or `ImportError`."
- Deprecation was used sparingly. In 3.0, `wt_thresh`/`cdf_thresh` "default to None and raise a `FutureWarning` when given… will be removed (#307)". Most other items were removed outright at the major version, and post-3.0 cleanup removed `logp_parallax_scale` (#308, 2026-11-27).
- Numerical equivalence: `bench/` (since 2026-06-27). `harness.py capture/compare` freezes deterministic outputs. `fullfit.py` bitwise-compares end-to-end `fit()` HDF5 output ("the strongest regression check"). `disteq.py` checks distributional equivalence against the method's own MC scatter on a 12-star Orion cohort. `mcgold.py` compares against a high-Nmc gold run. `broad.py` covers 108 fits. The A/B scripts (`ab.sh`, `fullfit_ab.sh`, `broad_ab.sh`, `verify_cohort.sh`) check out the baseline in a temporary git worktree (`BASE_REF=origin/main`). Rule: "A change for speed keeps saved results bitwise-identical, or states the measured difference and why it is acceptable." Any intended change carries the `[output-change]` tag. These tools are not in CI because they need about 780 MB of grids.
- Deleted on 2026-10-19 alone: import, placeholder and coverage-only tests; "tests that check numpy or their own mocks"; merged `_fixes/_audit/_comprehensive/_coverage` test files; old PNG logo; internal guides.

**binference.** Old frankenz code was not ported. Correctness against references:
- `validation.exact_posterior`: "Every engine is checked against exact posteriors". SBC and Geweke checks run in the slow suite.
- Golden values from external solvers (2026-11-15, #77/#255): `tests/data/golden/make_mixsqp.R` and `make_empirikos.jl` write JSON that `tests/test_golden.py` compares against.
- `tests/matrix_reference.json` and `test_matrix_regression.py` cover the benchmark matrix.
- Breaking-change policy (2026-11-15, CONTRIBUTING): before 1.0, renames go at once with a "**Breaking:**" CHANGELOG entry. After 1.0, there is one major release of `FutureWarning`. Josh's ruling (DECISIONS #149): "We can just kill the names. This is alpha." `tests/test_api.py` enforces keyword-only options and `rng`.

## 4. CI, testing and packaging

**brutus**: `tests.yml` runs a `data` job once per OS that caches Dataverse downloads, because concurrent downloads drew 403s. The matrix is Ubuntu and macOS, Python 3.10 to 3.13, with `NUMBA_DISABLE_JIT=1` for coverage plus one JIT-on leg (10-19). Codecov, plus a pre-commit lint job. `docs.yml` builds with `-W --keep-going` and deploys GitHub Pages; ReadTheDocs (`.readthedocs.yml`) also builds. `release.yml` checks the tag is on main and matches the version, validates classifiers, publishes to TestPyPI, installs from TestPyPI and checks it is this run's wheel, then publishes to PyPI behind an environment approval (10-19, b13da13). Tooling: setuptools, static `version = "3.0.0"`, black, isort, flake8 (88 columns), pre-commit. Tests skip when data is absent (`find_brutus_data_file`), and a `slow` marker exists. A tutorial notebook CI job was added 2026-02-16 and removed 2026-02-17.

**binference**: a single `ci.yml`. A `changes` path filter (dorny) lets docs-only PRs skip tests. Lint runs `pipx run pre-commit` ("the single pin of the lint and format tools"). Tests run on Ubuntu, macOS and Windows with Python 3.13 and 3.14, `--cov-fail-under=90` (from 11-07, DECISIONS #131), and a 30-minute timeout. A `minimum-dependencies` job uses `uv --resolution lowest-direct`. The `slow` suite runs only by hand or when a PR carries the `slow` label. `linkcheck` and a DOI check run by hand only. The docs job runs `brand.py --check`, `defaults_table.py --check`, the explainers' still frames via Node 22, `run_snippets.py` on README and guides, then executes the notebooks with a jupyter cache. Pages deploy happens on main. A `dist` job checks that the version is in CITATION.cff and CHANGELOG. `release.yml` uses trusted publishing with environment approval and creates a GitHub release with the changelog section as notes. Zenodo issues the DOI. Tooling: hatchling with dynamic `_version.py`, ruff (99 columns, many rule sets) and pytest `filterwarnings = error`, `--strict-markers` and `xfail_strict`. `BINFERENCE_TEST_SEEDS="0,1,2"` sweeps seeds. Tests are grouped by module (#229, 11-15), including `test_api_docs.py` ("every public name exactly once, and no page or docstring cites a design record") and `test_hygiene.py`.

## 5. Documentation

**brutus**: Sphinx with **Furo**, MyST Markdown (converted from RST 2026-10-19), myst-nb and sphinxcontrib-bibtex (`references.bib`, entries checked against Crossref and arXiv). The nav is Getting started (installation, quickstart, glossary), Scientific background (method, stellar models, priors, grid generation, populations, offsets), Tutorials (12 notebooks copied from `tutorials/`, executed offline, plots stored in `tutorials/plots/`), User guide (understanding results, FAQ), and Reference (API per subpackage, references, migration guides, changelog, contributing). Figures are inline SVG schematics drawn by `docs/source/figures/make_figures.py` and data figures by `make_data_figures.py`. Both are run by hand, not at build time, and draw in `currentColor` and CSS variables so they follow light and dark themes. Each data SVG carries a provenance comment, for example `<!-- make_data_figures.py 9d29127a0e, make_figures.py 891c1e9a13, brutus 1.2.0; data: grid_mist_v9.h5 7d128a5cad; seed 42 -->`. Hosting is ReadTheDocs (canonical) plus GitHub Pages. A rule says to "visually inspect rendered screenshots in light and dark mode with Playwright."

**binference**: Sphinx with a **custom local theme** (`docs/_themes/binference/`: layout, home and hero templates, `tokens.css`, self-hosted fonts) and myst-nb. **Tutorials are MyST notebooks executed at build time** (under two minutes each), with values "glued" into prose. The nav has Start, Concepts (no code; at most one `{plain-words}` box), Tutorials (14), Guides, How it works (theory), Fields (the same model in astronomy, gravitational waves, unfolding, empirical Bayes, quantification, ecology and neuroscience; condensed from the landscape census), Reference (API, glossary, notation, generated defaults table, warnings, bibliography, changelog, citing), Design and Contributing. Distinctive pieces are **interactive explainers**: JS modules in `docs/_static/explainers/vN.mjs` numbered "V-n". Each has a still frame pre-rendered by `node docs/_scripts/explainers.mjs`, and its numbers are checked against Python by `tests/test_explainers.py`. Every number on a page must come from CI-run code or a named, dated benchmark. A matplotlibrc generated from brand tokens is handed to the notebook kernels. Hosting is GitHub Pages from Actions.

## 6. Brand identity

**brutus** (2026-10-19, 3e9ce05): `docs/source/_static/brutus-logo-{light,dark}.svg` and `favicon.svg` replace `brutus_logo.png`. The commit gives the reason: "its dark red was hard to see on a dark page." The palette is "derived from the brutus logo (gold, sand, amber, copper, and deep red)". Light theme: primary `#7C0008`, content `#A3401A`, background `#FFFDF9`. Dark theme: `#FCD07C` on `#15110F`. These live in `conf.py` `html_theme_options`. `brutus.css` adds motifs: a gold→amber→red gradient bar under h1 ("as on the logo's isochrone"), and a hero with a dotted model grid "densest where a posterior would peak". Tagline: "*Et tu, Brute?*", plus the hero line "Distances, extinctions and stellar properties from photometry and astrometry, by evaluating every model on a grid." No generator script for the logo is committed.

**binference** (locked 2026-10-27, issue #99, after logo rounds 1, 1b and 2): `docs/design/brand.md` is generated from `docs/_scripts/brand.py`, "the one home of the design's numbers". That script writes the SVG marks (three cuts: full, mid and tiny, each light and dark), the lockups with the wordmark as outlines, the favicon, `tokens.css`, `hero.html` (animated draws, pause control, reduced motion) and the matplotlibrc. CI runs `brand.py --check`. Concept: the mark is "a letter b built as a histogram", posterior draws overlaid as pale fills, plus one coral sample; the dot of the i is "a measurement with an error bar". Colours: indigo `#4A4FC4` = population, coral `#EC5F3E` = object or sample, each token with WCAG contrast recorded. Categorical palette checked with a dataviz validator. Fonts: Sora (headings), Atkinson Hyperlegible Next and Mono (OFL, self-hosted). Six "drawing rules", for example "Uncertainty is drawn, never hidden" and "Bins are steps". WCAG 2.2 AA, with pages checked at 390 and 1440 px. Tagline: "**Population inference from noisy measurements.**"

## 7. How autonomous agent work was organized

- **Templates.** brutus has `ISSUE_TEMPLATE/task.md` (Summary / Background / Done when), `phase.md` (plus a Decision log) and a PR template (Summary, Closes #, Background, Decisions, Testing, and a checklist covering /simplify plus /code-review, fixups folded, output changes tested, docs current). binference has `bug.md` (labels: bug), `change.md` (labels: enhancement; Scope / Why / Acceptance criteria) and a PR template (Closes # / Scope [name DECISIONS #n and audit IDs] / Checks / Reviews / Records).
- **Labels.** brutus uses bug, enhancement, documentation, question, wontfix, duplicate. binference's landing plan specified `phase:*`, `area:*`, `type:{bug,design,refactor,docs,infra}`, `deferred`, plus a `slow` label (triggers CI) and release labels such as `0.3.0`.
- **Tracking hierarchy.** Tracking issue → phase issues → work issues (sub-issues) → one PR each. binference's landing ran in phases A (land history as merge commits that preserve hashes), B (process plus rename) and C1 to C14 (decisions and audit, stacked by dependency), then a phase-wide /simplify plus /code-review (C15).
- **Worklogs.** binference keeps LOG.md and DECISIONS.md in-repo. brutus keeps decision logs on phase issues and PRs. Commit trailers record agent and session (`Co-Authored-By: Claude Opus 5.5`, `Claude-Session: https://claude.ai/code/session_…`).
- **Multi-agent.** Claude Opus 5.5 did most of the work. Antigravity did prose and docstring overhauls (brutus 11-02/03, binference 11-03/04). Codex did binference's 0.3.0 release (11-24 to 11-27). Subagents never commit, and parallel writers get worktrees. The brutus 2026-05-29 overnight run documented its own guardrails: "No push, no PR… Prepare the release but DO NOT publish… Adversarially verify bugs before fixing… Parallel file-mutating agents are deliberately avoided."
- **Human interaction.** binference used phone-first HTML briefings for Josh, with Josh's answers recorded as numbered decisions ("Josh's ruling on #93"). Questions carry a recommended default so work never blocks.

## 8. Introduced late vs abandoned

**Introduced late (most recent first, i.e., current best practice):**
- 2026-11-24 to 27 (binference): duplicate-test audit (#248), qp input example, Zenodo DOI, beta status. "Document approval of PyPI deployments."
- 2026-11-15 (binference): archive the walkthrough and research notes off main, linked by commit `3c12aa3` rather than a tag (DECISIONS #135). Also: contributor set-up from a fresh clone, with machine paths moved to an uncommitted `CLAUDE.local.md`; tests regrouped by module instead of by the review that added them; golden tests against R/Julia solvers; keyword-only options plus a written breaking-change policy; API renames with no shims.
- 2026-11-03 (brutus): rule that tutorials embed every plot inline as `image/png`, keep code visible and keep outputs concise.
- 2026-11-02/03 (both): multi-agent bridge (AGENTS.md symlink, `.agents/rules`), the agent-footer and approval rules, native git author plus Co-Authored-By, and the Synergistic Prose Register (no em-dashes, no "This page…").
- 2026-11-07 (binference): 90% coverage floor and seed sweep. 2026-11-02: weekly scheduled CI **dropped** ("went red on a slow external server while every test passed").
- 2026-10-31 (binference): decision citations moved out of public docstrings into comments, enforced by a test.
- 2026-10-29 (brutus): master→main, the minor-change direct-push rule, and the auto-revert-on-red-main rule.
- 2026-10-19 (brutus): the whole modern rule set in one day. CLAUDE.md as rules, templates, Furo plus MyST, warnings-as-errors docs, SVG figures with provenance, test-suite purge, JIT-on CI leg, gated release with TestPyPI verification, and a benchmark-setup recording rule (RESULTS.md now notes the June figures "have no record of the commit, thread settings or library versions").

**Abandoned or superseded:**
- Long standalone style guides (`DOCSTRING_STYLE.md`, `TESTING_COVERAGE_NOTES.md`) were folded into CLAUDE.md.
- The "superpowers" spec-and-handoff docs (2026-05) and batch "Fix 22 MEDIUM severity issues" commits gave way to issue and PR granularity.
- Copilot PR review (06/07 2026) was replaced by /simplify plus /code-review.
- A tutorial-execution CI job in brutus (one day in 2026-02).
- Coverage-only and mock-only tests, and timing asserts.
- The binference in-repo walkthrough briefings and audits were archived once their decisions landed.
- Committing review reports was rejected (DECISIONS #60).
- Machine-specific paths in committed rules: binference removed the Dropbox `github-flow` skill and voice-file pointers on 11-15, but brutus CLAUDE.md still cites `<Dropbox>/.agents/memory/writing-and-voice.md`.
- An Antigravity prose overhaul of brutus docs (11-02, PRs #310 to #315) was largely rolled back the next day: "restore concise v2.0.0 Sphinx layout and web copy" (#316). That produced the rule to keep pages concise for the Furo layout and to check screenshots with Playwright.
- Release by tag alone gave way to gated and verified releases.
- The two repos still differ on history rewriting. brutus folds Claude-only fixups with an autosquash rebase before ready; binference never rebases and merges main into branches.

## Takeaways for fabulous (lf2i)

The most recent consensus (Nov 2026) in both repos:
- A short CLAUDE.md with AGENTS.md and `.agents/rules` bridges, and personal paths in CLAUDE.local.md.
- An issue for every change, one PR per issue, and /simplify then /code-review sized by diff (one size up for numerics or API).
- Merge commits, and decisions recorded and never chosen silently.
- An `[output-change]` discipline backed by a bitwise or distributional A/B harness against the old code.
- Migration tables per major release.
- Tests that each catch a distinct bug, seeded, with MC-derived tolerances.
- Docs in Sphinx MyST with executed or provenance-stamped figures, a generated brand with a `--check` in CI, and "one home per fact".
- Gated trusted-publishing releases approved by Josh.

For a fresh redesign (closer to binference): a landscape census, a spec with requirement IDs, a human walkthrough with numbered DECISIONS and QUESTIONS that carry defaults, then a stacked-PR landing, then archiving the scaffolding by commit link.
