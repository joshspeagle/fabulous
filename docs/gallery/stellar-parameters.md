---
myst:
  html_meta:
    description: Joint confidence sets for the temperature and the angular size of a star from its fluxes in four bands, two degenerate parameters.
file_format: mystnb
kernelspec:
  name: python3
---

# The temperature and size of a star from its photometry

A toy model of stellar photometry: a star radiates as a blackbody of temperature T, and
its fluxes in four bands, at 0.45, 0.55, 0.65 and 0.80 μm, are the Planck function times
a scale set by its angular size, each measured with 5% Gaussian noise. A hotter star
seen smaller can give nearly the same fluxes as a cooler one seen larger, so the two
parameters are degenerate. The statistic is the exact log-likelihood, and the calibrator
learns its critical values from 40,000 simulations over T from 3,500 to 10,000 K.

```{code-cell} python
import numpy as np

import fabulous as fab

BANDS = np.array([0.45, 0.55, 0.65, 0.80])  # μm
C2 = 14387.77  # μm K, the second radiation constant hc/k


def planck(wavelength, temperature):  # in μm and K, up to a constant
    return wavelength**-5 / np.expm1(C2 / (wavelength * temperature))


REFERENCE = planck(0.55, 5800.0)  # a Sun-like star's flux at 0.55 μm


def fluxes(theta):  # θ = (T in thousands of K, log10 of the scale)
    return 10 ** theta[:, 1:2] * planck(BANDS, theta[:, :1] * 1000.0) / REFERENCE


def simulate(theta, rng):
    f = fluxes(theta)
    return f * (1 + 0.05 * rng.standard_normal(f.shape))


def log_likelihood(theta, x):
    f = fluxes(theta)
    return -0.5 * np.sum(((x - f) / (0.05 * f)) ** 2 + 2 * np.log(f), axis=1)


rng = np.random.default_rng(0)
low, high = np.array([3.5, -0.5]), np.array([10.0, 0.5])
theta_calibration = rng.uniform(low, high, size=(40_000, 2))
x_calibration = simulate(theta_calibration, rng)
statistic = fab.Statistic(log_likelihood, larger_means="agreement")
calibrator = fab.Calibrator(statistic, levels=[0.68, 0.95], random_state=rng)
calibrator.fit(theta_calibration, x_calibration)

star = np.array([[5.8, 0.0]])  # a star like the Sun
grid = fab.Grid.regular([[5.0, 6.6], [-0.2, 0.25]], [161, 181], names=["T (kK)", "log10 scale"])
sets = calibrator.confidence_sets(grid, simulate(star, rng), [0.68, 0.95])
```

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

plt.rcParams.update(fab.plot.style("light"))
```

```{code-cell} python
---
mystnb:
  figure:
    caption: The 68% and 95% confidence sets for the temperature and scale of one simulated Sun-like star; the cross marks the true values.
  image:
    alt: Two nested, narrow regions elongated along a line from high scale at low temperature to low scale at high temperature, with a cross at the true values.
---
fab.plot.sets(sets, points=star);
```

The sets follow the degeneracy between temperature and size. Their shape comes from the
data, and their coverage at each (T, scale) from the calibration, without a prior on
either parameter.
