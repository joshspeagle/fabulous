# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-29. The version of the first PyPI release (#179, #181)

0.5.0 went to TestPyPI only (Phase 4). Under semantic versioning, a 0.x version may break
its API in a minor release, and 1.0.0 promises that it will not until 2.0.0. Open issues
could still change the public API: #108 (an explicit training, calibration and test
split), #110 (nuisances without a grid) and #112 (calibration plots).

- (a) 0.6.0: the API may still change in a minor release, which keeps #108, #110 and
  #112 free to change it. Recommended default.
- (b) 1.0.0: the API is frozen until 2.0.0; those issues then add to it without
  breaking it, or wait for 2.0.0.
