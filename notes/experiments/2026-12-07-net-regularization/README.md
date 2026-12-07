# Regularizing the monotone network's fit-to-fit variation (Q-22, #30)

Josh ruled that the monotone network's fit-to-fit variation is reduced by regularization
before a default is chosen between boosting and the network ensemble (DECISIONS #65). The
five-member ensemble of `../2026-12-06-monotone-net/` reduced that variation by averaging
five fits, at five times the cost of one. This experiment asks whether one regularized
fit does as well.

## Setup

- **The network.** `regularized.py` holds `RegularizedNet`, the sigmoid-basis
  `MonotoneNet` of `../2026-12-06-monotone-net/net.py` with three optional regularizers:
  - `weight_decay`: AdamW's decoupled weight decay (the reference keeps 10⁻⁴);
  - `plateau`: 100 epochs, early-stopping patience 8, and `ReduceLROnPlateau` (factor
    1/3, patience 2) on the held-out loss;
  - `ema`: an exponential moving average of the weights (Polyak averaging) with the given
    decay, updated after each step; the averaged network gives the held-out loss for early
    stopping and the final weights;
  - `ema_warmup`: the decay at step t is min(decay, (1 + t)/(10 + t)), so the average does
    not keep the initial weights for the first few hundred steps.
- **The variants** (`experiment.py`), fixed before any run and not tuned:

  | Variant | Settings |
  |---|---|
  | reference | none of the above |
  | decay | weight decay 10⁻² |
  | plateau | plateau |
  | ema | EMA decay 0.99 |
  | combined | weight decay 10⁻², plateau, EMA decay 0.99 |
  | ema_warmup | EMA decay 0.99 with warm-up (round 2) |

  Round 1 ran the first five. Round 2 added `ema_warmup` alone, declared before it ran,
  because `ema` was behind `reference` at 2,000 pairs; nothing else changed.
- **Spread** (`experiment.py spread`). On fixed data (10,000 pairs, data seed 0) each
  variant is fitted five times, differing only in the network's seed. At each θ of the
  coverage grid and each exact u-quantile τ of the statistic's law, u = 0.025, ...,
  0.975, it records the standard deviation of Ĝ(τ ∣ θ) over the five fits and the mean of
  Ĝ − G, with G = 1 − u; both are averaged over θ with prior weights (`spread.jsonl`).
  This is the quantity Q-22 targets.
- **Coverage** (`experiment.py coverage`). The exact coverage of each variant under
  `"pvalue"`, by the runner of `../2026-12-06-smooth-pvalue/run.py`, on the four examples
  of `tests/exact_coverage.py` at 2,000, 10,000 and 50,000 pairs and seeds 0 to 4
  (`coverage.jsonl`). `analyze.py` compares it with the default learner (boosting,
  `../2026-12-06-smooth-pvalue/run.jsonl`) and the five-member `sigmoid_ensemble`
  (`../2026-12-06-monotone-net/coverage.jsonl`), and writes `analyze.out`.
- **The band.** A fit's mean coverage over θ at a level is below the band when its
  deficit exceeds 3√(α(1 − α)/n), #30's band for one fit; the count is over 4 examples ×
  5 seeds × 3 levels = 60 cells per budget.

Machine: 4 CPUs, `OMP_NUM_THREADS=1`, one PyTorch thread per fit. Python 3.13.18,
PyTorch 2.15.0+cpu, NumPy 2.5.3, scikit-learn 1.9.1, SciPy 1.18.1, at commit 63f8a0e
plus this directory.

## Results

**Spread.** Mean over u of the standard deviation of Ĝ over five initializations, and of
|mean Ĝ − G| (`analyze.out`):

| Variant | Gaussian sd | Gaussian bias | Heteroscedastic sd | Heteroscedastic bias |
|---|---|---|---|---|
| reference | 0.0123 | 0.0226 | 0.0136 | 0.0112 |
| decay | 0.0117 | 0.0221 | 0.0138 | 0.0113 |
| plateau | 0.0093 | 0.0213 | 0.0074 | 0.0043 |
| ema | 0.0033 | 0.0064 | 0.0039 | 0.0050 |
| combined | 0.0031 | 0.0066 | 0.0045 | 0.0048 |
| ema_warmup | 0.0028 | 0.0059 | 0.0033 | 0.0040 |

- Weight averaging is what reduces the spread: `ema` divides it by 3.7 on the Gaussian
  (0.0123 / 0.0033) and by 3.5 on the heteroscedastic example (0.0136 / 0.0039), and the
  warm-up by 4.5 and 4.1 (ratios of the unrounded records). A five-member ensemble of independent fits would divide it by
  at most √5 = 2.2.
- Weight decay at 10⁻², a hundred times the reference's, changes nothing measurable.
  The learning-rate schedule lowers the spread by 24% and 45%, and adds nothing to the
  average (`combined` against `ema`).
- The averaging lowers the bias as well, which the schedule does not (on the
  heteroscedastic example `plateau`'s bias is below `ema`'s at twice its spread). Five
  fits average away a standard deviation of 0.012 to about 0.0055, so the reference's
  bias of 0.0226 on the Gaussian is not the noise of its mean: its fits land off G in the
  same direction, below it at 38 of the 39 values of u. The warm-up's bias of 0.0059 is
  still about five times its own five-fit standard error (0.0028/√5 = 0.0013), so the
  average is closer to G, not on it. The data are fixed, so the bias also holds that one
  sample's estimation error, which all five fits share and which this record cannot
  separate from the fit's.

**Coverage.** The worst deficit at level 0.9 (mean over five seeds) and the cells below
the band, for the reference, the warm-up, the ensemble and the default (`analyze.out`
holds every variant, the standard deviations and the mean at 0.68):

| n | Example | reference | ema_warmup | sigmoid_ensemble | default |
|---|---|---|---|---|---|
| 2,000 | gaussian | 0.035 | 0.050 | 0.043 | 0.108 |
| | heteroscedastic | 0.067 | 0.074 | 0.075 | 0.111 |
| | heteroscedastic_2d | 0.123 | 0.139 | 0.126 | 0.148 |
| | counting | 0.056 | 0.045 | 0.050 | 0.067 |
| | cells below band | 3/60 | 1/60 | 2/60 | 2/60 |
| 10,000 | gaussian | 0.017 | 0.014 | 0.012 | 0.055 |
| | heteroscedastic | 0.035 | 0.039 | 0.044 | 0.066 |
| | heteroscedastic_2d | 0.089 | 0.073 | 0.095 | 0.126 |
| | counting | 0.026 | 0.030 | 0.031 | 0.049 |
| | cells below band | 11/60 | 3/60 | 7/60 | 3/60 |
| 50,000 | gaussian | 0.003 | 0.008 | 0.009 | 0.037 |
| | heteroscedastic | 0.032 | 0.017 | 0.021 | 0.046 |
| | heteroscedastic_2d | 0.048 | 0.049 | 0.049 | 0.084 |
| | counting | 0.023 | 0.013 | 0.020 | 0.033 |
| | cells below band | 9/60 | 1/60 | 7/60 | 8/60 |
| | median seconds at 10,000 | 1.3 | 1.9 | 7.2 (earlier run) | 0.5 (earlier run) |

- The warm-up network's worst deficit at level 0.9 is below the default's in all
  twelve cells. At 0.95 it is not in one (`heteroscedastic_2d` at 2,000 pairs, 0.121
  against 0.106).
- Against the ensemble, it is worse by at most 0.013 (`heteroscedastic_2d` at 2,000
  pairs) and better by up to 0.022 (the same example at 10,000 pairs). The seeds share
  their data across variants, so differences are paired: those two are 2.4 and 2.9
  paired standard errors (0.0056 and 0.0075), so neither is noise.
- Its cells below the band are 1, 3 and 1 of 60, against 2, 3 and 8 for the default,
  2, 7 and 7 for the ensemble and 3, 11 and 9 for the reference; `ema` ties it at 10,000
  and 50,000 pairs. Counts this small are not tested against each other; the reference's
  11 and 9 against the averaged variants' 1 to 4 is the difference that stands out.
- At 2,000 pairs the warm-up network has larger worst deficits than the reference on
  all three continuous examples, by 0.007 to 0.017, which is 1.6 to 2.4 paired standard
  errors: a small but consistent loss at the smallest budget. Without the warm-up, `ema`
  is behind by 0.020 to 0.032.
- It costs 1.2 to 1.5 times a reference fit (ratios of the unrounded medians). The
  ensemble's and the default's times come from earlier runs on the same machine, whose
  load varied, so they are not compared here; in the earlier run a single sigmoid
  network took within 10% of this run's reference, and the ensemble five times that.

## What this says for #30

One network with weight averaging and its warm-up meets Q-22's target: it divides the
fit-to-fit spread by 4.1 to 4.5, more than the √5 = 2.2 that averaging five independent
fits can give (the ensemble's spread was not measured here), for about a quarter of the
ensemble's fitting. Its worst deficits are close to the ensemble's, better in some cells
and worse in others, below the default's at level 0.9 in every cell, and a little behind
the unaveraged network at 2,000 pairs. Weight decay and learning-rate schedules are not
needed for it.
The choice of the default between boosting and this network is Josh's, after he has seen
this evidence; nothing here changes the package.
