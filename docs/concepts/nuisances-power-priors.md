---
myst:
  html_meta:
    description: How confidence sets treat nuisance parameters, how power relates to the size of a set, and what a prior and a proposal change.
---

# Nuisance parameters, power and priors

## Nuisance parameters

In a counting experiment, the background rate changes the distribution of the counts. If the question is about the signal strength, the background rate is a nuisance parameter. A set for the signal strength can aim to cover at every combination of signal and background.

With `nuisance="max"`, Fabulous calibrates over both parameters. At each candidate signal strength, it takes the largest critical value over the nuisance grid. The test accepts a candidate if the observation is compatible with at least one grid value for the nuisance parameter. Coverage depends on calibration accuracy and how well the grid represents the nuisance range.

With `nuisance="average"`, Fabulous calibrates after averaging the simulator over the proposal for the nuisance parameter. The target then averages over that distribution for each parameter of interest. See [how to choose and check a nuisance grid](../how-to/handle-nuisances.md).

## Power and set size

A powerful test rejects false parameter values more often. Inverting those tests tends to produce smaller sets. Compare methods at a common coverage level before comparing set volumes.

{func}`~fabulous.power` estimates the expected set volume as a function of the true parameter. In the continuous case, integrating the probability of including a candidate over the parameter space gives that expected volume. See the [formal relationship](../theory.md), and the guide to [comparing the power of two methods](../how-to/compare-power.md).

(priors-and-proposals)=
## Priors and proposals

A **prior** can enter the model that defines the statistic. For example, a prior that concentrates near zero pulls a Gaussian posterior toward zero and changes the ordering induced by its density.

A **proposal** determines where you draw calibration parameters. Give it support across the range where you will use the sets. Sparse regions are harder to calibrate reliably.

Exact local coverage holds at each fixed parameter value. Learned calibration needs enough information to approximate the exact test in the region where you use it.
