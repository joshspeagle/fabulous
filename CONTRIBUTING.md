# Contributing to fabulous

Thank you for helping. fabulous is being redeveloped from `lee-group-cmu/lf2i`; the plan
is in `docs/design/roadmap.md` and the goals in `docs/design/vision.md`.

## Reporting a problem

Open an issue with the **Bug** template: a minimal script that runs as is, seeded with
`numpy.random.default_rng`, what happened, what should have happened, and your versions.
A coverage problem is a bug: say which model, level and parameter values, and how you
measured coverage.

## Proposing a change

1. Open an issue (the **Task** template) that states the change, why, and how we will
   know it works, and wait for a maintainer's reply before large work.
2. Branch from `main` as `<issue>-<slug>`, and open a draft pull request against
   `joshspeagle/fabulous` that closes the issue.
3. Ship the change with its tests, NumPy-style docstrings and a changelog fragment
   (`changelog.d/README.md`), and fill in the pull request template (checks, decisions,
   reviews). Run the gate, `scripts/verify.sh`, until it passes (setup in `CLAUDE.md`,
   Commands).

The full rules, which agents and maintainers follow, are in `CLAUDE.md`. The parts that
matter most:

- **Validity first.** A change that can lower coverage below the nominal level needs a
  test, on a model with an exact answer, that shows it does not.
- **Less code.** Remove before adding; reuse NumPy, SciPy and scikit-learn.
- **Honest tests.** Never loosen a tolerance, skip a test or change a seed to make a test
  pass. Statistical tolerances come from the Monte Carlo error.
- **One home per fact.** Documentation says what the code does now.

## Research ideas

Use the **Research direction** template: the idea, why it should work, the nearest
published work, the predicted outcome and the cheapest experiment that could show it
fails. Ideas are tested as experiments in `notes/experiments/` before they reach the
public API.
