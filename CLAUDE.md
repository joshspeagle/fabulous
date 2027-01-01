# CLAUDE.md

fabulous (**F**requentist **a**nd **B**ayes) turns any simulation-based inference model
(a neural posterior, a likelihood-ratio classifier or a point predictor) into confidence
sets with frequentist coverage at every value of the parameters, by Neyman inversion of
a test statistic whose critical values or p-values are calibrated as a function of the
parameters (the LF2I framework). It also diagnoses the local coverage of any method that
produces parameter regions. It is a redevelopment of `lee-group-cmu/lf2i`.

## Start here

- Read the tracking issue of the current phase on GitHub. No phase is open now, and the
  last was #189, closed with 0.8.0 (this line is updated when a new phase opens its issue). Its
  State table is the current position, and its last log comments say what the latest
  sessions did. Then read the open items of `notes/QUESTIONS.md`.
- The vision is `docs/design/vision.md` and the phases are `docs/design/roadmap.md`.
  From Phase 1 the requirement is `docs/design/spec.md`; tests follow
  `docs/design/test-plan.md`, and the order of work follows
  `docs/design/implementation-plan.md`.
- What the inherited code gets wrong is in `notes/inventory.md`; the literature behind
  the design is in `research_notes/literature.md`.
- Work shared between several agents follows `.agents/briefs/README.md`.

## Layout

| Path | What it is |
|---|---|
| `src/fabulous/` | the package |
| `tests/` | the pytest suite; `slow` marks statistical tests; `tests/golden/` compares with the recorded outputs of `lf2i` 0.4.2 |
| `benchmarks/` | comparisons of calibration learners, and of coverage, time and memory between two commits |
| `scripts/` | `verify.sh`, the gate |
| `docs/` | the site's sources: `conf.py`, the pages in MyST Markdown, the theme in `_themes/fabulous/`, the scripts that write its tokens and figures and join its two versions in `_scripts/`; `docs/design/` holds the vision, roadmap, identity brief, spec and plans, read in the repository and not built |
| `notes/` | decisions, questions, the inventory and experiments; not part of the site |
| `changelog.d/` | one fragment for each user-visible change since the last release |
| `research_notes/` | the literature survey and the surveys of Josh's other packages behind the process |
| `.agents/briefs/` | the briefs of each agent role and the formats of their outputs |

## Commands

```bash
pip install -e ".[sbi,catboost]" --group dev  # once (pip ≥ 25.1): the package, extras, tools
pre-commit install                                  # once: runs the gate before each push
scripts/verify.sh                                   # the gate: ruff lint and format check, codespell, mypy, fast tests
OMP_NUM_THREADS=1 pytest -m slow -n auto --dist loadgroup  # the statistical tests
sphinx-build -W -b html docs docs_build             # the site (needs --group docs), failing on any warning
```

`pyproject.toml` holds every tool's configuration. `.github/workflows/ci.yml` runs the
gate's commands, `slow.yml` runs the slow tests on `main` and on a pull request with the
label `slow-tests`, and `docs.yml` builds the site and, on `main`, deploys it to GitHub
Pages in `dev/`, with the site of the newest release at the root.

## Plan

- The lead is Josh Speagle (`joshspeagle`). Priorities: correctness, then API quality,
  then performance. Never trade the first for the others. Correctness starts with
  validity: a change that can lower coverage below the nominal level is a bug until a
  test shows otherwise.
- The package starts from published methods and goes past them. A new construction is
  developed as an experiment in `notes/experiments/`, with its evidence, and enters the
  public API only after Josh has seen that evidence.
- A decision is a choice that another competent developer could make differently and
  that affects behavior, the public API, a number, a tolerance, a dependency or the
  process. Record it with its reason and alternatives: in the spec's decision table
  while the spec is being written, in `notes/decisions/<issue>.md` afterwards, cited as
  DECISIONS #<issue>. The numbers up to 93 are taken, so a decision for one of those
  issues has the number of its pull request. Never choose silently.
- A change that departs from the spec edits the spec in the same commit and records the
  departure as a decision.
- A question only Josh can answer goes to `notes/QUESTIONS.md` with a recommended
  default, and work continues on the default.
- Every number in a spec, test or experiment (a target, threshold or tolerance) states
  the goal it serves and the theory it comes from. When evidence misses a target, first
  ask whether the target was motivated, then whether the design serves the package's
  goal; bring Josh that reasoning, not only the numbers.

## Changes

Each change is one reviewed unit: an issue, a branch and a pull request. A milestone of
the implementation plan is such a unit. A change's record is its issue and its pull
request, whose description holds its checks, decisions and reviews.

1. Open or choose the issue. It states the scope, the reason and the acceptance
   criteria. Branch `<issue>-<slug>` from `main`, and open a draft pull request that
   closes the issue after the first commit. The repository is a fork: always set the
   pull request's base to `joshspeagle/fabulous`, never the upstream repository.
2. Implement it with its tests, docstrings and changelog fragment (`changelog.d/README.md`),
   in commits that each make one logical change. Record each decision in the pull request
   and in `notes/decisions/<issue>.md`.
3. Run the gate until it passes, then the `slow` tests of the changed modules. Fix a
   failing test at its cause: never by loosening a tolerance, skipping the test or
   changing its seed.
4. Adversarial review, only for a significant departure from the spec. One independent
   agent tries to refute it; it gets the diff, the decision and the spec, not the
   author's reasoning. A refuted decision is changed, or the objection is answered in
   the pull request. A departure that changes a statistical result gets three reviewers
   and stands only if two uphold it.
5. A simplification pass, then a code review, on the pull request's diff, by agents that
   did not write it, at the size the table sets. A change to numerics or the public API
   takes the next size. The simplification pass looks for reuse, simpler forms,
   efficiency and the right level of abstraction; the code review looks through the
   correctness and compliance lenses of `.agents/briefs/review.md`. On Claude Code
   these are `/simplify` and `/code-review`, which take the level named in the table;
   without subagents, make each a separate pass that starts from the diff alone.
   Fix each valid finding, answer the rest in the pull request, and run step 3 again
   after the fixes.

   | Lines added plus removed | Simplification | Code review |
   |---|---|---|
   | under 100 | one reviewer for all four | one reviewer (`low`) |
   | 100 to 500 | two reviewers | three reviewers (`medium`) |
   | over 500 | four reviewers, one for each | five reviewers (`high`) |

6. Update the documentation that the change touches.
7. Push, and watch CI on the pull request without waiting on it; fix a failing job at
   its cause. Mark the pull request ready when the gate, CI and the reviews of step 5
   pass, and then merge it, with a merge commit, and check CI on `main` afterwards.
   Josh signed off the plan in advance and does not review routine pull requests,
   including reasonable changes to the public API or behavior. The exception: a pull
   request that makes a big, non-obvious, opinionated choice about behavior that the
   spec did not settle is not merged until Josh has reviewed it. Say so at the top of
   its description, mention `@joshspeagle` there, and continue with other work. When in
   doubt, record the decision and proceed (DECISIONS #14).
8. Add a dated log comment for the session to the phase's tracking issue: what was done,
   found and ruled, with issue, pull request and commit numbers, and update its State
   table when an epic moves. Without GitHub access, end the reply with that text.

A fix of at most 10 lines to prose, a comment or configuration that changes no behavior
needs no issue.

## Git

- A commit passes every test that passed before it. Subject in the imperative, at most
  72 characters; a body only for why. A commit that changes a numeric literal (a
  default, a tolerance, a threshold) states the old value, the new value and the source
  of the new one.
- Keep git's own author and committer. A commit that an agent helped to write ends with
  a `Co-Authored-By:` trailer that names the agent.
- Push only after the commands pass. Never force-push, and never rebase or amend a pushed
  commit.
- Every tracked file, issue, pull request and comment is written for a public reader: no
  machine-specific paths, hostnames, local URLs or names of private tools.
- Text that an agent posts to GitHub ends with a horizontal rule and a line that names
  the agent, `_Generated by [<agent>](<the agent's public page>)_`, so that it is never
  read as Josh's own words or approval.

## Code

- Write the minimum code that is correct, clear and fast. Prefer removing to adding;
  deleting a concept beats adding a flag.
- Write no code when NumPy, SciPy, scikit-learn or the codebase already does it.
- Validate public inputs early, with errors that name the argument and say what was
  expected; never with `assert`. Internal functions trust their callers. Leanness never
  removes input validation or numerical safety checks.
- Public functions never modify their input arrays.
- No no-ops, dead code, deprecation shims or linter-ignore rules.
- One purpose per function, one group of things per module. Add a helper only when it is
  reused or a function is too long.
- Type hints on every public signature; options after the data are keyword-only. Names
  are readable words, except symbols that follow the theory page's notation.

## Numerics and statistics

- float64 throughout. Work with log densities; a ratio of densities is a difference of
  logs, never a quotient of exponentials.
- Randomness comes only from `numpy.random.Generator` objects derived from the caller's
  `rng` (PyTorch draws inside `_torch.torch_seeded(rng)`).
- Hot paths are vectorized and batched: no Python loop over observations or grid points.
- Data that trains a model, data that calibrates it and data that diagnoses it are
  disjoint; a function that could reuse them refuses or warns.
- A NaN statistic raises with the offending input.

## Tests

- Hermetic: no network, no files outside the repository.
- Write a test only when it catches a plausible bug in this code that no other test
  catches. Test contracts, invariants, agreement with exact references, and regressions:
  each bug fix adds a test that fails without it. Do not test NumPy's, SciPy's or
  scikit-learn's behavior.
- Every statistic and calibrator is tested for coverage at the nominal level, at each θ
  of a grid, on a model whose exact Neyman set is known, with tolerances from the
  binomial Monte Carlo error.
- Results shared with `lf2i` 0.4.2 are compared with its golden outputs (Phase 2); a
  difference is fixed or recorded as a decision with a test that shows both results.
- Statistical tests are seeded, with tolerances from the Monte Carlo error, never set by
  trying seeds until a test passes.
- Mark a test `slow` when it needs many replicates for its tolerance or takes more than
  5 s.
- Name a test as a sentence that states the behavior:
  `test_waldo_sets_cover_at_nominal_level_on_gaussian_mean`.

## Documentation

- A public module has a one-line docstring. A public class, function or method has a
  NumPy-style docstring: a one-line summary, the equation it implements if any, in the
  notation of the theory page, parameters and returns with shapes, the cost when it is
  not obvious, and an example. Private code has no docstring; a comment explains only a
  non-obvious why, such as a numerical subtlety or the paper equation it implements.
- Docs state only what the code does now, except `docs/design/`. Each fact has one home.
  Why a change was made goes in its commit and its pull request, and a decision in
  `notes/decisions/`.
- A page never types a result that its code measures. A cell tagged `remove-cell` stores
  the number with MyST-NB's `glue`, as a Python float, and the text inserts it with the
  role `glue:text`. A claim that a rebuild could falsify is an `assert` in that cell, and
  an alt text describes a figure's shape without measured numbers (DECISIONS #216).
- A page whose code draws sets `fab.plot.style("light")` in a `remove-cell` cell and draws in
  the colors of that style. The build recolors each figure for the dark theme, and
  `tests/test_docs.py` searches the pages for other colors (DECISIONS #216).
- Pages, docstrings and messages cite no internal record: no spec section, DECISIONS,
  issue number or path in `notes/`. `tests/test_docs.py` searches for them.
- Colors and the fill opacity come from `src/fabulous/_brand.py`; fonts, marks and CSS
  tokens from `docs/_scripts/brand.py`; and figures follow the drawing rules of
  `docs/design/brand.md`. The site's design is
  its own, not shared with Josh's other packages (DECISIONS #11).

## Measurements

- State only measured figures, or figures computed from them with the computation shown.
- A benchmark records the commit, machine, thread settings and library versions. Figures
  from different setups are not compared.

## Agents

A lead agent may brief other agents for one task each. `.agents/briefs/README.md` says
how: the roles, the brief and output format of each, where a task's working files go,
and the path of a review and of a research direction.

- Brief an agent with the goal, the files, the rules and the output format, and nothing
  of the lead agent's own conclusions.
- Briefed agents never commit or push, and post to GitHub only a text the lead agent has
  read, verbatim. Read every line an agent writes before committing it.
- A finding becomes an issue only after an agent that did not produce it has tried to
  refute or reproduce it from the code alone.
- Agents that write tracked files get separate files, or separate worktrees under
  `.claude/worktrees/`.
- The record is GitHub and `notes/`. On GitHub: a tracking issue for each phase, whose
  body holds the current position, what is next and the rulings by reference (date and
  issue numbers), with a log comment for each session that names the agents run and
  what each returned in a line; its epics and sub-issues; each ruling as a comment on
  the issue ruled on; a review's report as a comment on its epic, or on its issue when
  it has none; and each change's pull request. In `notes/`: `DECISIONS.md`, `decisions/`,
  `QUESTIONS.md`, `inventory.md` and `experiments/`. What lives only in a session is
  lost.

## Writing

- Pair concrete statistical intuition with exact technical terminology, write complete
  sentences before code blocks and equations, and use American English spelling in
  user-facing documentation and docstrings. Literal over metaphor. No em dashes.
- Session replies lead with the answer, then the reason, then the next step.
