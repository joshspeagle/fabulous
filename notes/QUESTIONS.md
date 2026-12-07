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
