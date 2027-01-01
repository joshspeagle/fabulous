---
myst:
  html_meta:
    description: Examples from particle physics, gamma-ray astronomy and stellar photometry, and galleries of the plots and of calibration patterns.
---

# Scientific examples

| Observations | Parameters of interest | Example |
| --- | --- | --- |
| Event counts with a known background rate | Signal strength | [Particle physics](particle-physics.md) |
| Source-region and control-region counts | Source strength with an unknown background | [Gamma-ray astronomy](gamma-rays.md) |
| Fluxes in four bands | Temperature and angular size | [Stellar photometry](stellar-parameters.md) |

Each example includes a runnable model and a figure of the inferred sets.
[Plots of good and bad calibration](calibration.md) shows what each diagnostic plot says about the
sets and what to do. [The plots of fabulous](plots.md) shows the figures that `fab.plot` draws and
the code of each.

```{toctree}
:hidden:

Particle physics <particle-physics>
Gamma-ray astronomy <gamma-rays>
Stellar photometry <stellar-parameters>
Good and bad calibration <calibration>
Plots <plots>
```
