# The Neyman construction

A confidence set at level 1 − α is a rule that maps an observation x to a set of
parameter values R(x) such that, if the data were drawn again and again from the same θ,
the set would contain that θ a fraction 1 − α of the time. Jerzy Neyman's construction
builds such a rule from a family of tests, one at each θ.

At each θ, choose a test statistic λ(x; θ), larger when x agrees less with θ, and a
critical value $c_\alpha(\theta)$: the value that λ stays below with probability 1 − α when the data
come from θ. The test at θ accepts x when λ(x; θ) ≤ $c_\alpha(\theta)$. Drawn in the plane of (θ, x),
the accepted x form a band, the *confidence belt*. For an observed x, the confidence set
is every θ whose test accepts it: the shadow on the θ axis of the belt cut along x.

```{image} /_static/figures/belt-light.svg
:class: only-light
:alt: A band rising across the plane of θ and x, the x accepted at each θ. A horizontal line at the observed x crosses it; the θ where the line lies inside the band form an interval, the confidence set, drawn on the θ axis.
```
```{image} /_static/figures/belt-dark.svg
:class: only-dark
:alt: A band rising across the plane of θ and x, the x accepted at each θ. A horizontal line at the observed x crosses it; the θ where the line lies inside the band form an interval, the confidence set, drawn on the θ axis.
```

*The 90% belt of the Waldo statistic for the mean of a Gaussian
(`fab.examples.GaussianMean`), and the set of one observation.*

Coverage follows in one line. Whatever the true θ, the set contains it exactly when the
test at θ accepts the data, which happens with probability 1 − α by the choice of
$c_\alpha(\theta)$. The guarantee holds at every θ, for any statistic: a statistic that describes
the data badly gives larger sets, not wrong ones.

## What fabulous adds

The construction needs $c_\alpha(\theta)$ at every θ, and for most scientific models the law of
λ(X; θ) is known only through a simulator. fabulous estimates $c_\alpha(\theta)$, or the p-value
function, from simulated pairs (θᵢ, xᵢ), as a smooth function of θ, and inverts the
calibrated test on a grid. This is the likelihood-free frequentist inference (LF2I)
framework of Dalmasso, Masserano, Zhao, Izbicki and Lee.

```{image} /_static/figures/pipeline-light.svg
:class: only-light
:alt: Four boxes in a row joined by arrows, simulations, statistic, calibration and confidence set, with a diagnostics box fed by the confidence sets.
```
```{image} /_static/figures/pipeline-dark.svg
:class: only-dark
:alt: Four boxes in a row joined by arrows, simulations, statistic, calibration and confidence set, with a diagnostics box fed by the confidence sets.
```

*The three steps, each usable alone: a [statistic](statistics.md) from your model, its
[calibration](calibration.md) on simulations, and the inversion into sets, with
[diagnostics](coverage.md) that check the result on held-out simulations.*
