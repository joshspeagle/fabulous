# Open questions for Josh

Each item has the default that work proceeds on until Josh answers. When Josh answers,
the item moves to `DECISIONS.md`.

## Q-27. Pages over the two-minute target with the network default (#154)

Implementation plan 5.5 asks every tutorial and how-to to run in under two minutes. With
`NeuralQuantile` as the default of `"quantile"` (DECISIONS #74), four pages that
calibrate on 120,000 to 510,000 pairs took longer in a local build (`size-the-budget`
about 8 minutes, `handle-nuisances` about 4, `credible-region` about 2.6) or exceeded the
120 s cell limit in CI (`go-beyond-a-grid`), since the network's cost grows with the
budget (about 57 s per level at 50,000 pairs). The network erred less than gradient
boosting on the continuous examples, so a reader's own fit at such budgets will take
minutes too.

- (a) These four pages pass `estimator=boosting_quantile()`, with a sentence saying why,
  and keep their earlier outputs; the plan's target and the 120 s cell limit stand.
- (b) They keep the default, with a page-level execution timeout, and the site build
  grows from about 7 to about 25 minutes.
- (c) A faster default network, for example larger minibatches at large budgets, which
  needs its own experiment.

Default: (a), done in #155.

## Q-28. The worst deficit of a discrete statistic need not shrink with n (#164)

`test_the_worst_local_deficit_shrinks_as_the_calibration_set_grows` asserts that the mean
over five seeds of the worst deficit at 50,000 pairs is below that at 2,000, at each
level, citing a standard deviation that falls as 1/√n. With the default of DECISIONS #79,
it fails on `"counting"` with `"quantile_conformal"` at 0.90 only: 0.020 at 50,000 pairs
against 0.018 at 2,000. With minibatches of 64 it was 0.016 and passed. The per-seed worst
deficits of this discrete statistic are masses of single atoms (0.0129, 0.0132, 0.0208,
0.0299), and they sit at the same θ in every seed (1.131 for `"quantile"` at 50,000
pairs), where a smooth fit leaves an atom just outside the set. Such a deficit is set by
the atoms and the fit's smoothness, not by the estimation error, so it need not fall as
1/√n, and five seeds separate 0.016 from 0.020 by one seed's atom.

- (a) Keep the assertion for the continuous examples. For `"counting"`, assert only the
  recorded deficit at 10,000 pairs, which holds, and the mean coverage over the proposal,
  at least nominal, which holds.
- (b) Keep the assertion for `"counting"`, and find a default network that passes it,
  for example more steps per epoch at large n.
- (c) Assert it for `"counting"` over more seeds, with a tolerance from the atoms' masses.

Default: #164 stays a draft until this is answered. Recommended: (a), since the test's
premise does not hold for a discrete statistic's worst deficit.
