# A smooth default learner for `"pvalue"` (issues #117, #104)

Josh asked whether the default learners should be smooth: boosted trees are piecewise
constant in θ, and their jumps show as speckle and disconnected pieces in sets (#117).
e1 and e2 of `2026-12-06-pvalue-deficit` found that scikit-learn's `MLPClassifier` gave
`"pvalue"` connected sets and a smaller worst deficit. But they compared it with the
default as it was then, before #120 (early stopping on held-out pairs) and #124 (reading
Ĝ below each value of a discrete statistic). This experiment repeats the comparison
against the fixed default, through the public API.

## Setup

- `run.py` as committed in b2faa23, all 180 fits in one run.
- Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, SciPy 1.18.1; one thread per fit on a
  shared 4-core machine.
- An earlier run of a draft of `run.py` gave the same coverage figures to every digit
  stored; only its timings differed, by machine load.
- The four exact examples of `tests/exact_coverage.py`, with its seeding: n = 2,000,
  10,000 and 50,000 pairs, seeds 0 to 4. "quantile" and the default at 10,000 reproduce
  its `RECORDED` values.
- Three calibrators:
  - "default": `"pvalue"` with its default learner;
  - "mlp": `"pvalue"` with e2's `MLPClassifier`, passed as `estimator=`. The setting was
    fixed in e2 before any run and is not tuned here: standardized (τ, θ), two ReLU
    layers of 64, Adam at 10⁻³, batches of 512, 20 epochs, no early stopping;
  - "quantile" at the three levels.
- Coverage is exact at each θ of the grid (200 points; 900 in 2-D). Where the package
  refuses critical values, coverage is P(p̂(Λ; θ) > α), by the midpoint quadrature of e2
  over 1,000 quantiles of the law.
- "Disconnected" is the share of 300 fixed test observations whose 1-D set has more than
  one run of accepted grid points. The exact sets are connected.

Every figure below is in `analyze.out`, which `analyze.py` writes from `run.jsonl`.

## Results

Worst deficit at 0.68 / 0.90 / 0.95, mean over five seeds. A smaller deficit is better.

| example, n | default | mlp | quantile |
|---|---|---|---|
| Gaussian 2k | .170 / .108 / .066 | .070 / .054 / .044 | .150 / .106 / .070 |
| Gaussian 10k | .079 / .055 / .038 | .041 / .024 / .023 | .100 / .061 / .049 |
| Gaussian 50k | .042 / .037 / .035 | .017 / .013 / .013 | .056 / .036 / .027 |
| Heteroscedastic 2k | .144 / .111 / .080 | .071 / .066 / .053 | .161 / .131 / .131 |
| Heteroscedastic 10k | .095 / .066 / .053 | .043 / .043 / .035 | .104 / .076 / .049 |
| Heteroscedastic 50k | .062 / .046 / .033 | .041 / .034 / .022 | .050 / .037 / .038 |
| Heteroscedastic 2-D 2k | .247 / .148 / .106 | .128 / .122 / .083 | .214 / .223 / .185 |
| Heteroscedastic 2-D 10k | .167 / .126 / .100 | .080 / .059 / .050 | .153 / .126 / .094 |
| Heteroscedastic 2-D 50k | .112 / .084 / .064 | .050 / .027 / .024 | .110 / .065 / .059 |
| Counting 2k | .142 / .067 / .027 | .084 / .023 / .008 | .060 / .063 / .040 |
| Counting 10k | .057 / .049 / .030 | .063 / .035 / .019 | .026 / .028 / .038 |
| Counting 50k | .047 / .033 / .020 | .040 / .023 / .018 | .017 / .023 / .017 |

Disconnected share in 1-D (not measured in 2-D): the MLP's is 0 at every level on
Gaussian and Heteroscedastic, and at most 0.04 on Counting. At 0.90 the default's is
0.10 to 0.47, and that of "quantile" is 0.13 to 0.42 on the continuous models and 0.72 to
0.75 on Counting.

Cost, median CPU seconds per fit at 2k / 10k / 50k: default 0.14 / 0.55 / 2.7, mlp
0.45 / 2.3 / 11.1, quantile (three levels) 0.30 / 0.50 / 1.3. Per fit, the MLP costs
2.3 to 5.4 times the default fitted on the same data, with a median of 3.9.

The package refused the MLP's critical values in 2 of its 60 fits, Heteroscedastic at
2k (seed 2) and Heteroscedastic 2-D at 50k (seed 1). In these fits its Ĝ rose in τ at
some θ of the grid. The check looks at 60 quantiles of the statistic, so the other
fits' critical values, found by bisection, can differ slightly from the sets of
`pvalues` where Ĝ rises between those points. A user calling `critical_values` or the sets' threshold form
there gets an error. `pvalues` still works.

Mean coverage minus the level. The Monte Carlo band of one fit is ±3√(α(1 − α)/n); a mean
over five seeds is tighter.

- **Below the band**, the direction that matters for validity:
  - the MLP on Heteroscedastic at 10k (−0.009 at 0.90) and at 50k (−0.009 at 0.68,
    −0.008 at 0.90);
  - the default on Heteroscedastic 2-D at 50k (−0.008 at 0.68).
- **Above the band**:
  - every calibrator on Counting at 10k and 50k at every level, the projection onto the
    support being conservative, and some Counting cells at 2k;
  - the default at 0.95 on both Heteroscedastic models at every n, and at 0.90 on the
    2-D one;
  - the MLP at 0.90 and 0.95 on Heteroscedastic at 2k, at 0.95 on the 2-D one at every
    n, and at all three levels on the 2-D one at 50k.

  Gaussian stays inside the band for both "pvalue" learners at every n and level.

## What the evidence supports

- **Shown, on the three continuous models: a smooth learner roughly halves the worst
  local deficit of the fixed default** (0.33 to 0.74 of it at 10k and 50k, median 0.47),
  and errs less than "quantile" in every case. On the 1-D models it gives connected sets.
  The speckle Josh saw comes from the trees, not from `"pvalue"`.
- **Shown: on Counting the MLP is level with or a little better than the default** at
  10k and 50k: within one seed standard deviation in five of six cells, and 0.010 lower
  at 50k and 0.90. "quantile" errs least at 0.68 at 10k and 50k, and at 0.90 at 10k.
- **Shown: e2's MLP cannot be the default as it stands.**
  - It is not monotone in τ: 2 of 60 fits had critical values refused.
  - Its mean coverage on Heteroscedastic at 50k is below the band at two levels, so its
    small worst deficit hides a small average under-coverage that the default does not
    have there.
  - It costs about four times as much (median 3.9).
- **Not tested:** a network monotone in τ by construction (e1's `MonotoneNet`, which
  needs PyTorch; #30), rearrangement of the MLP's Ĝ in τ, tuning of any learner, or the
  smooth learners at steps in the law (#117's question 3).

## Josh's ruling on Q-20, and the monotone network

Josh ruled (2026-12-06): the smooth learners are to be built on an autodiff framework,
PyTorch (or JAX), for its gradients and for GPUs, and not on scikit-learn's MLP, which is
slow. The package already uses PyTorch (`NeuralQuantile`, the `torch` extra), so
`monotone.py` measured e1's `MonotoneNet`, unchanged, on the same runs
(`monotone.jsonl`, 60 fits, commit 09ffa81, same setup). A second candidate, the MLP
rearranged in τ, was stopped when Josh ruled and its partial records discarded.

Worst deficit at 0.68 / 0.90 / 0.95, mean over five seeds, for the network:

| example | 2k | 10k | 50k |
|---|---|---|---|
| Gaussian | .085 / .057 / .033 | .032 / .017 / .006 | .025 / .010 / .003 |
| Heteroscedastic | .119 / .096 / .056 | .057 / .042 / .033 | .045 / .025 / .018 |
| Heteroscedastic 2-D | .208 / .152 / .094 | .134 / .102 / .073 | .082 / .057 / .042 |
| Counting | .074 / .075 / .059 | .084 / .051 / .039 | .056 / .023 / .009 |

- **It is monotone.** None of its 60 fits had critical values refused. Its 1-D sets are
  connected but for 0.2% on Heteroscedastic at 2k and 0.95, and at most 3% on Counting
  (seed means; one Counting fit reaches 14%).
- **It errs less than the default on the continuous models at 10k and 50k,** at 0.09 to
  0.81 of the default's worst deficit (median 0.61). At 10k and 50k it errs less than the MLP
  on Gaussian and on Heteroscedastic at 0.90 and 0.95, and more on the 2-D model (1.5 to
  2.1 times the MLP's).
- **Its mean coverage at 0.68 is below nominal on every continuous case,** by 0.008 to
  0.015, and below the band of one fit on Gaussian, Heteroscedastic and the 2-D model at
  50k. At 0.95 it is above nominal in every continuous case but Gaussian at 2k (−0.0001).
  The sign is the same in all nine cases, so it is a bias, not seed noise. A set accepts
  where Ĝ > α, and Ĝ is the survival function P(Λ ≥ t), so the inference is that Ĝ is
  too low near the law's 68th percentile and too high near its 95th. Ĝ itself was not
  recorded, and an error that varies with θ could also give these averages.
- **Cost:** median CPU seconds per fit at 2k / 10k / 50k are 0.91 / 2.1 / 9.5, against
  0.14 / 0.55 / 2.7 for the default. That is one thread on a CPU; the network does not
  use a GPU here. The network ran after the other variants, on the same shared machine.
  Its times at 2k fall in groups (about 0.3 s, about 0.85 s, and five fits at 2.8 to
  3.6 s), which suggests load or start-up overhead. Its ratio to the default at 2k
  (19 times on Gaussian, in `analyze.out`) should not be read as its cost.

Josh then ruled on Q-21: PyTorch becomes a core dependency (DECISIONS #60).

The network is the right family, but not yet a default. Its bias at 0.68 must be found
and removed first (#30). Untested hypotheses for its cause: the fixed knot width; the
knots at the 2% to 98% quantiles of z only; the clip of the empirical CDF of τ at
5 × 10⁻⁴ and 1 − 5 × 10⁻⁴ before Gaussianizing; and its early stopping on the last 10% of
rows.

## Recommendation before the ruling (Q-20)

Keep the boosting default for now. The next step is a smooth learner that is monotone in
τ by construction, measured on these same runs before any default changes. Either:

- e1's `MonotoneNet`, with PyTorch as an optional dependency that `"auto"` uses when it
  is installed; or
- a scikit-learn-only form, the MLP with its Ĝ rearranged in τ, as `"quantile"`
  rearranges across levels.
