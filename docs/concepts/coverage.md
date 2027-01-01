---
myst:
  html_meta:
    description: Local coverage holds at each parameter value and marginal coverage is an average, which can hide values where a credible region falls short.
---

# Local and average coverage

A 90% credible interval for a Gaussian mean under a prior centered at zero may contain the true mean on nearly every repeat of the experiment when the mean is near zero, yet miss most of the time when the mean is far from zero. Averaging over a prior can hide that variation because the prior puts most of its mass near zero.

For a region rule $R(X)$, the **local coverage** at $\theta$ is

$$
C(\theta) = \Pr_{X\sim p(\cdot\mid\theta)}[\theta \in R(X)].
$$

A method has local validity at level $1-\alpha$ when $C(\theta) \ge 1-\alpha$ at every $\theta$. **Marginal coverage** averages $C(\theta)$ over a specified distribution of $\theta$, such as a prior or a simulation proposal.

```{fab-figure} coverage
:alt: The credible interval's coverage peaks near 1 at zero and falls toward the edges. The Neyman set maintains 0.90 coverage across the shown range.

For a Gaussian mean with unit noise and a standard normal prior, the 90% credible interval has 90% coverage averaged over the prior. The exact 90% Neyman set has 90% coverage at each fixed mean.
```

## Compare the sets for one observation

The prior pulls the posterior toward zero. For an observation of $x=2.5$, the credible interval follows that posterior. The Neyman set uses thresholds that adjust for the shift separately at each candidate mean.

```{fab-figure} credible-and-set
:alt: The posterior density is centered to the left of the observation at 2.5. The credible interval sits to the left of a wider confidence set.

The dotted line marks the observation $x=2.5$. The lower bar shows the set obtained by calibrating the log-posterior statistic with exact critical values.
```

(diagnosing-coverage)=
## Estimate coverage on independent simulations

Use {func}`~fabulous.coverage_exact` to simulate repeatedly at chosen parameter values. Its estimates have binomial uncertainty even when the simulator is exact. Use {func}`~fabulous.coverage` when you already have independent parameter–observation pairs. It estimates a coverage curve from their membership indicators and can show where to investigate shortfalls. For a fitted calibrator, `calibrator.coverage(theta, x)` computes those indicators and the estimate in one call.

The report answers two questions:

- **Is coverage below nominal somewhere?** `report.pvalue()` tests that the coverage is at least nominal at every $\theta$. It rejects a valid method at the 5% level in at most 5% of samples. A small p-value is evidence of a shortfall, and a large one does not exclude it. {ref}`The theory page <theory-local-test>` derives the test and gives its power.
- **Where should I look?** `report.undercovered()` lists each $\theta$ whose band lies below the nominal level. It has no error rate, and it lists some $\theta$ for many valid methods.

Use the p-value as evidence of a shortfall, and `undercovered` to find the $\theta$ to examine.

For a fitted calibrator, {func}`~fabulous.diagnose` gives the coverage, the expected coverage, the critical values and, on a grid, the expected volume of the sets. The statistic is evaluated once at the pairs for all of them.

```python
diagnosis = fab.diagnose(calibrator, theta_test, x_test, grid=grid)
print(diagnosis.summary())  # first whether coverage is below nominal
diagnosis.plot()
```

- {ref}`Check coverage on test pairs <quickstart-coverage>`.
- [Count coverage at selected parameter values](../tutorials/gaussian-mean.md).
- [Diagnose a credible region](../tutorials/credible-region.md).
- [Read plots of good and bad calibration](../gallery/calibration.md).
- [Compare local and marginal diagnostics](../how-to/check-marginal-calibration.md).
