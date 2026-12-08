# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-29. The version of the first PyPI release (#179, #181)

The roadmap plans 1.0 on PyPI for Phase 6, and `vision.md` §8 lists when 1.0 is done.
0.5.0 went to TestPyPI only (Phase 4), and `main` is at `0.6.0.dev0` (DECISIONS #35).
Version 1.0.0 promises, under semantic versioning, no breaking change to the public API
until 2.0.0; a 0.x version promises no stability. Three open issues could change the
public API: #108 (an explicit training, calibration and test split), #110 (nuisances
without a grid) and #112 (calibration plots).

- (a) 1.0.0, as planned, once a check of vision §8 finds each criterion met (part of
  #179). The three issues then add to the API without breaking it, or wait for 2.0.0.
- (b) 0.6.0 first, a departure from the roadmap that keeps the API free to change while
  the three issues are open; the roadmap's Phase 6 line would change with it.

Default: (a).
