# Local and average coverage

The coverage of a method that maps x to a region R(x) is the function
C(θ) = P(θ ∈ R(X)) when X is drawn from θ. A method is *locally valid* when
C(θ) ≥ 1 − α at every θ, and *marginally valid* under a prior when its coverage is at
least 1 − α on average over the prior. fabulous aims at local validity. Bayesian credible
regions and split conformal sets are marginally valid at best.

The difference shows wherever the prior and the truth disagree. A 90% credible interval
for the mean of a Gaussian, under a prior that shrinks estimates toward zero, covers more
than 90% of the time near zero and far less in the tails. Averaged over the prior, its
coverage is exactly 90%.

```{image} /_static/figures/coverage-light.svg
:class: only-light
:alt: Coverage against θ. The credible interval's coverage is a hump, near 1 at θ = 0 and falling to about 0.05 at θ = ±4; the fabulous set's coverage is flat at 0.9. The prior is drawn faintly underneath.
```
```{image} /_static/figures/coverage-dark.svg
:class: only-dark
:alt: Coverage against θ. The credible interval's coverage is a hump, near 1 at θ = 0 and falling to about 0.05 at θ = ±4; the fabulous set's coverage is flat at 0.9. The prior is drawn faintly underneath.
```

*Exact coverage of the 90% credible interval and of the 90% Neyman set for a Gaussian
mean with noise σ = 1 and prior N(0, 1).*

For one observation the two answers differ in place, not only in size. The credible
interval is pulled toward the prior's center; the confidence set is built from the same
posterior but placed so that it covers whatever the true θ is.

```{image} /_static/figures/credible-and-set-light.svg
:class: only-light
:alt: A posterior density for one observation x = 2.5, with the 90% credible interval beneath it, and below that a 90% confidence set that is wider and reaches further toward the observation.
```
```{image} /_static/figures/credible-and-set-dark.svg
:class: only-dark
:alt: A posterior density for one observation x = 2.5, with the 90% credible interval beneath it, and below that a 90% confidence set that is wider and reaches further toward the observation.
```

*The posterior of the same model for x = 2.5 (dotted), its 90% credible interval, and
the 90% confidence set calibrated from the log-posterior statistic.*

## Diagnosing coverage

`fab.coverage` estimates C(θ) for any method that produces regions, from held-out
simulations, with uncertainty bands, and says where coverage falls short:

```python
sets = calibrator.confidence_sets(x_test, grid, 0.9)
report = fab.coverage(sets, theta_test)
report.plot()
```

It takes either fabulous sets or, for any other method, whether each region contained
its true θ, so it diagnoses credible regions and other methods as well.
