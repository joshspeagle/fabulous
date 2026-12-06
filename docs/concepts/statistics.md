# Statistics

The statistic λ(x; θ) measures how badly x agrees with θ. The Neyman construction is
valid for any statistic, so the choice affects only power: how small the sets are. A
good statistic is one that a trained inference model already provides.

Each statistic's formula is in {ref}`Theory <theory-statistics>` and in its entry of
the API reference.

| Statistic | From |
|---|---|
| {class}`fab.LogPosterior <fabulous.LogPosterior>` | a posterior density, such as a trained `sbi` posterior; `fab.Calibrator(posterior)` uses it |
| {class}`fab.PosteriorRatio <fabulous.PosteriorRatio>` | a posterior density and its prior |
| {class}`fab.Waldo <fabulous.Waldo>` | posterior samples, or a predictor of the mean and its covariance |
| {class}`fab.ACORE <fabulous.ACORE>` | a likelihood-to-evidence ratio |
| {class}`fab.BFF <fabulous.BFF>` | a likelihood-to-evidence ratio |
| {class}`fab.Statistic(fn) <fabulous.Statistic>` | any function `fn(x, theta)` |

A posterior-based statistic turns a Bayesian model into a frequentist procedure. The
model's beliefs shape the sets, and so their power, while the calibration makes them
cover at every θ. A posterior that is miscalibrated, too narrow or shifted, still gives
valid sets after calibration; they are usually larger, on average, than a correct
posterior's would be.

Two conditions do matter for validity:

- The same statistic must be used to calibrate and to build sets. Waldo from posterior samples is random, and the calibrator takes its statistic once, when it is built, and builds sets with the statistic it was fitted with.
- The data that calibrate the statistic must be independent of the data that trained the model. Pairs reused from training make the critical values too small, and no diagnostic can detect it.
