---
myst:
  html_meta:
    description: Worked examples, from a Gaussian mean with a known answer to a neural posterior, a counting experiment and a check of a credible region.
---

# Tutorials

Work through a complete example with a simulator. These notebooks run as part of the documentation build.

| I want to… | Start here |
| --- | --- |
| Compare a learned confidence set with a known answer | [Calibrate a Gaussian mean](gaussian-mean.md). |
| Use a point predictor to construct confidence sets | [Build sets from a regressor](regressor.md). |
| Turn a neural posterior into sets that can have multiple components | [Calibrate a normalizing flow](flow-posterior.md). |
| Account for an unknown background rate | [Analyze an on-off counting experiment](on-off.md). |
| Check a region from a model I already have | [Diagnose a credible region](credible-region.md). |

If you are installing Fabulous for the first time, start with the [quickstart](../quickstart.md).

```{toctree}
:hidden:

Calibrate a Gaussian mean <gaussian-mean>
Build sets from a regressor <regressor>
Calibrate a normalizing flow <flow-posterior>
Analyze an on-off experiment <on-off>
Diagnose a credible region <credible-region>
```
