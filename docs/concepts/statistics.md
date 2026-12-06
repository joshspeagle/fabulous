# Statistics

The statistic λ(x; θ) measures how badly x agrees with θ. The Neyman construction is
valid for any statistic, so the choice affects only power: how small the sets are. A
good statistic is one that a trained inference model already provides.

| Statistic | λ(x; θ) | From |
|---|---|---|
| `fab.LogPosterior` | −log π̂(θ ∣ x) | a posterior density, such as a trained `sbi` posterior |
| `fab.PosteriorRatio` | −[log π̂(θ ∣ x) − log π(θ)] | a posterior density and its prior |
| `fab.Waldo` | (μ̂(x) − θ)ᵀ Σ̂(x)⁻¹ (μ̂(x) − θ) | posterior samples, or a predictor of the mean and its covariance |
| `fab.ACORE` | max over θ′ of log r̂(x; θ′) − log r̂(x; θ) | a likelihood-to-evidence ratio |
| `fab.BFF` | log mean over θ′ of r̂(x; θ′) − log r̂(x; θ) | a likelihood-to-evidence ratio |
| `fab.Statistic(fn)` | any function `fn(x, theta)` | anything |

A posterior-based statistic turns a Bayesian model into a frequentist procedure. The
model's beliefs shape the sets, and so their power, while the calibration makes them
cover at every θ. A posterior that is miscalibrated, too narrow or shifted, still gives
valid sets after calibration; they are only larger than a correct posterior's would be.

Two conditions do matter for validity:

- The same statistic must be used to calibrate and to build sets. Waldo from posterior samples is random, and the calibrator remembers the statistic it was fitted with and refuses another.
- The data that calibrate the statistic must be independent of the data that trained the model. Pairs reused from training make the critical values too small, and no diagnostic can detect it.
