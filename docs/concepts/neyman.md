---
myst:
  html_meta:
    description: The Neyman construction tests every candidate parameter value against the data and keeps the accepted values as the confidence set.
---

# The Neyman construction

Suppose a simulator predicts the kinds of data you would see if a candidate parameter value were true. A test compares the observed data with those simulations. Repeat the test for every candidate and keep the ones it accepts. Those candidates form the confidence set.

## From acceptance regions to a set

At a candidate $\theta$, a statistic $\lambda(x;\theta)$ measures disagreement between $x$ and $\theta$. Choose a critical value $c_\alpha(\theta)$ so that the test accepts simulated data with probability at least $1-\alpha$. The confidence set is

$$
R_\alpha(x) = \{\theta : \lambda(x;\theta) \le c_\alpha(\theta)\}.
$$

```{fab-figure} belt
:alt: A diagonal band shows which observations the test accepts at each candidate mean. A horizontal line for the observed value intersects that band. The horizontal extent of the intersection gives the confidence set.

The shaded band gives the observations accepted at each Gaussian mean by a 90% Waldo test. Fix the observed value on the vertical axis and read the accepted means along the horizontal axis.
```

If $\theta$ generated the data, the set contains it exactly when the test at $\theta$ accepts. Exact critical values therefore give at least nominal coverage at each $\theta$. A continuous statistic can attain the nominal level exactly. With a discrete statistic, accepting ties can make coverage conservative.

(what-fabulous-adds)=
## Estimate the tests using a simulator

For many models, the distribution of the statistic is available only through simulation. Fabulous estimates critical values or p-values from simulated parameter–observation pairs. It evaluates the tests on a grid, or at [draws in the set](#beyond-draws) for four or more parameters.

```{fab-figure} pipeline
:alt: Simulations feed a statistic, whose values feed calibration. The calibrated test produces a confidence set. A separate diagnostics step evaluates the resulting procedure.

Calibration learns the test from simulated data. Diagnostics use independent simulations to estimate coverage and power.
```

- [Choose a statistic for your model](statistics.md).
- [See how simulated pairs determine the critical value](calibration.md).
- [Check the resulting coverage](coverage.md).
