---
myst:
  html_meta:
    description: "The definitions, equations and guarantees behind fabulous in one notation: statistics, critical values, p-values, coverage and references."
---

# Theory

This page states what fabulous computes and what it guarantees, in one notation. The
[Concepts](concepts/index.md) pages explain the same ideas with pictures.

## Notation

| Symbol | Meaning |
|---|---|
| $\theta \in \Theta \subset \mathbb{R}^p$ | the parameters of interest |
| $\nu$ | nuisance parameters, when present |
| $x$ | one observation, of any shape; it may hold a batch of i.i.d. draws |
| $F_\theta$ | the law of $x$ under $\theta$, available only through a simulator |
| $\lambda(x; \theta)$ | a test statistic, larger when $x$ agrees less with $\theta$ |
| $\Lambda_\theta$ | the random variable $\lambda(X; \theta)$ with $X \sim F_\theta$ |
| $G(t \mid \theta)$ | the survival function $P(\Lambda_\theta \ge t)$ |
| $c_\alpha(\theta)$ | the critical value $\inf\{t : P(\Lambda_\theta \le t) \ge 1 - \alpha\}$ |
| $p(x; \theta)$ | the p-value $G(\lambda(x; \theta) \mid \theta)$ |
| $R_\alpha(x)$ | the confidence set $\{\theta : p(x; \theta) > \alpha\}$ |
| $r(\theta)$ | the proposal from which calibration parameters are drawn |
| $\pi(\theta)$, $\hat\pi(\theta \mid x)$ | a prior and an estimated posterior density |

For a continuous statistic, $R_\alpha(x) = \{\theta : \lambda(x; \theta) \le
c_\alpha(\theta)\}$ up to a null event. For a discrete one with isolated values, such as a
count, the two sets are equal. Both cover at level $1 - \alpha$ or more.

The coverage of a method that maps $x$ to a region $R(x)$ is

$$
C(\theta) = P_{X \sim F_\theta}\bigl(\theta \in R(X)\bigr).
$$

The method is **locally valid** at level $1 - \alpha$ when $C(\theta) \ge 1 - \alpha$
for every $\theta$, and **marginally valid** under a prior $\pi$ when
$\int C(\theta)\, \pi(\theta)\, d\theta \ge 1 - \alpha$. fabulous targets local validity.

## Guarantees

**Neyman.** If the calibrator returned the true $c_\alpha$ or $G$, then $R_\alpha$ would
cover with probability exactly $1 - \alpha$ at every $\theta$ for a continuous statistic,
and at least $1 - \alpha$ for a discrete one, under any prior and for any observation
size. The true p-value is super-uniform, $P(G(\Lambda_\theta \mid \theta) \le \alpha)
\le \alpha$, with equality for a continuous statistic, so

$$
P_{X \sim F_\theta}\bigl(\theta \in R_\alpha(X)\bigr)
= P\bigl(G(\Lambda_\theta \mid \theta) > \alpha\bigr) \ge 1 - \alpha .
$$

This holds for any statistic, including a randomized one such as Waldo from posterior
samples, provided the same statistic with the same settings is used at calibration and
at inference. A poor model lowers power, not validity.

**Estimated calibration.** Conditionally on the calibration set, and provided the
calibration pairs are independent of the data that trained the model and of the
observation, the coverage at $\theta$ is
$P(\Lambda_\theta \le \hat c_\alpha(\theta))$ for `"quantile"`, and
$P(\hat G(\Lambda_\theta \mid \theta) > \alpha)$ for `"pvalue"`. fabulous does not
claim exact validity for a learned calibrator. To first order, the coverage error at
$\theta$ is

$$
f_\theta\bigl(c_\alpha(\theta)\bigr)\,\bigl(\hat c_\alpha(\theta) - c_\alpha(\theta)\bigr),
$$

with $f_\theta$ the density of $\Lambda_\theta$: the calibrator's estimation error on
the probability scale. A learner that pools about $m(\theta)$ calibration points at
$\theta$ (roughly $n\, r(\theta)$ times the volume of its neighborhood) has an error
with standard deviation about $\sqrt{\alpha(1 - \alpha)/m(\theta)}$, plus a bias that
grows with the neighborhood's size and with how fast $c_\alpha(\theta)$ changes inside
it. The error is largest where $r(\theta)$ is thin and where the law of $\Lambda_\theta$
changes quickly, and it shrinks as $n$ grows. The worst point of a grid of $K$ roughly
independent neighborhoods sits about $\sqrt{2 \log K}$ standard deviations below the
typical one. Averaged over $r(\theta)$ the errors nearly
cancel. The package estimates the local error with its diagnostics and warns when the
budget makes it large. Calibration pairs reused from training make $\hat c_\alpha$ too
small. No warning detects this, and the coverage on new pairs shows it
([an example](concepts/data-split.md)).

**Conformal calibrators** carry finite-sample guarantees when the calibration pairs are
i.i.d. draws of $(\theta, x)$ from $r(\theta) F_\theta$ and the test pair is drawn from
the same law: split conformal covers at level at least $1 - \alpha$ on average over
$r(\theta)$, and at most $1 - \alpha + 1/(n + 1)$ for a continuous statistic; partition
conformal does the same within each cell, with $n$ the cell's count. These are marginal
statements, not local validity. A designed calibration set, with several $x$ per
$\theta$ on a grid, breaks exchangeability and voids them.

**Nuisance parameters.** With `nuisance="max"`, calibration is on $(\theta, \nu)$ and

$$
\hat c_\alpha(\theta) = \max_{\nu \in \mathcal{N}} \hat c_\alpha(\theta, \nu), \qquad
\hat p(x; \theta) = \max_{\nu \in \mathcal{N}} \hat p(x; \theta, \nu)
$$

over a nuisance grid $\mathcal{N}$, the supremum p-value of the composite null. This is
locally valid in $(\theta, \nu)$ up to the calibration's error and the grid's resolution,
and conservative. With `nuisance="average"`, calibration is on $\theta$ alone, valid only
on average over $r(\nu \mid \theta)$.

**Proposal and prior.** The proposal $r(\theta)$ affects the accuracy of calibration
where it puts few points, never the definition of validity, provided $r(\theta) > 0$
wherever sets are built. A prior used by a statistic affects power only.

**Grids.** Sets are evaluated at the points of a grid, so these statements hold at grid
points. Every summary that reaches between grid points is built to contain the set, and
every coverage indicator is computed at the true $\theta$ itself. Without a grid, a set is
described by [uniform draws](#theory-sampled-sets).

(theory-local-test)=
## A test of local coverage

`CoverageReport.pvalue` tests the hypothesis that $C(\theta) \ge 1 - \alpha$ at every
$\theta$, from held-out pairs $(\theta_i, x_i)$ and the indicators
$Z_i = 1\{\theta_i \in R(x_i)\}$. Given the $\theta_i$, the $Z_i$ are independent, and $Z_i$ is
1 with probability $C(\theta_i)$. Take a cell of $\theta$ that is chosen from the $\theta_i$
alone and holds $m$ pairs, of which $K$ are covered. Under the hypothesis each of the $m$
probabilities is at least $1 - \alpha$, so $K$ is stochastically at least as large as a
binomial count, and

$$
p_{\text{cell}} = P\bigl(\operatorname{Bin}(m, 1 - \alpha) \le K\bigr)
$$

is a valid p-value: $P(p_{\text{cell}} \le u) \le u$ for every $u$. By the union bound over the
$c$ cells, the smallest of their p-values times $c$ is a valid p-value for the hypothesis. The
cells may overlap, and the statement holds at any number of pairs and in any dimension.

The cells are all pairs together, and then halves, quarters and so on at medians of the pairs,
of each parameter alone and of all the parameters in turn. Broad shortfalls show in the large
cells and narrow ones in the small cells. The halving continues while the smallest cells are
large enough. A method that misses with probability $3\alpha$ throughout such a cell is then
found in at least half of all samples, after the correction for $c$. With few pairs one cell is
left, and the test is of average coverage.

A p-value that is not small does not show that the coverage is nominal everywhere. For
$\theta$ uniform on its range, level 0.9, and a coverage of 0.8 on a tenth of the range of one
parameter, the test at level 0.05 finds the shortfall with these probabilities:

| Parameters | 1,000 pairs | 2,000 pairs | 5,000 pairs |
|---|---|---|---|
| 1 | 0.39 | 0.70 | 0.99 |
| 5 | 0.24 | 0.56 | 0.96 |

With many pairs, a shortfall of a fraction of a percentage point also gives a small p-value. A
learned critical value has errors of that size, so read the p-value together with the estimate
of the coverage.

(theory-sampled-sets)=
## Sets described by uniform draws

`Calibrator.sample_sets` finds an ellipsoid $E$ around the set $R = R_\alpha(x)$ and draws
$\theta_1, \dots, \theta_N$ uniformly in it. With $s$ of them in $R$, the estimate of the volume is

$$
\hat V = \operatorname{vol}(E)\, \hat f, \qquad \hat f = \frac{s}{N} .
$$

For a given $E$ and $N$, $s$ is a binomial count with the probability
$f = \operatorname{vol}(R \cap E)/\operatorname{vol}(E)$. So $\hat V$ is an unbiased estimate of
$\operatorname{vol}(R \cap E)$, and its relative standard error is

$$
\sqrt{\frac{1 - f}{f N}} \approx \sqrt{\frac{1 - \hat f}{s}} .
$$

`volume_error` is the expression on the right. The draws come in batches and stop when it is small
enough. Stopping in this way adds a bias that is smaller than the error itself.

The volume is an integral over $\theta$ in which each value has the same weight, as in the expected
volume of [Pratt's identity](#theory-power). Uniform draws have that weight. Draws from
another density $q$, such as a posterior, estimate the volume with the weights $1/q(\theta)$:

$$
\operatorname{vol}(R) = \mathbb{E}_{\theta \sim q}\left[\frac{1\{\theta \in R\}}{q(\theta)}\right] .
$$

The weights are largest at the edge of the set, where a posterior is small, and a few draws can
then decide the estimate. A calibrated set can also reach values of $\theta$ to which a wrong
posterior gives almost no probability. So the posterior serves to find $E$, and the
draws in $E$ do not depend on it. The accepted draws are independent and uniform on $R \cap E$.
Uniform refers to $\theta$ as it is given, so the volume and the draws change if a parameter is replaced by
its logarithm.

`volume_error` excludes these errors:

- **Parts outside the ellipsoid.** $\hat V$ estimates $\operatorname{vol}(R \cap E)$, which is at
  most $\operatorname{vol}(R)$. The search for the intervals also tests $\theta$ outside $E$. Members
  that it finds well outside give a [warning](#warnings-sampling). It starts from the draws,
  so a piece of $R$ apart from them stays unnoticed.
- **The calibration.** $R$ is the set for the estimated $\hat c_\alpha$. The volume of a set of $p$
  parameters grows with the power $p$ of its width, so where an error of $\hat c_\alpha$ changes the width
  by 1%, it changes the volume by about $p$%.

The ends of the intervals have no standard error. They are the coordinates of members of $R$, so
they lie inside the exact projection of $R$. Membership of a given $\theta$ is decided by the test at
that $\theta$, so the draws do not change the coverage.

(theory-statistics)=
## Statistics

| Statistic | $\lambda(x; \theta)$ |
|---|---|
| `LogPosterior` | $-\log \hat\pi(\theta \mid x)$ |
| `PosteriorRatio` | $-[\log \hat\pi(\theta \mid x) - \log \pi(\theta)]$ |
| `Waldo` | $(\hat\mu(x) - \theta)^\top \hat\Sigma(x)^{-1} (\hat\mu(x) - \theta)$ |
| `ACORE` | $\max_{\theta' \in \mathcal{R}} \log \hat r(x; \theta') - \log \hat r(x; \theta)$ |
| `BFF` | $\log \operatorname{mean}_{\theta' \in \mathcal{R}} \hat r(x; \theta') - \log \hat r(x; \theta)$ |

Here $\hat r(x; \theta)$ estimates the likelihood-to-evidence ratio
$p(x \mid \theta)/p(x)$, $\mathcal{R}$ is a reference set of parameters, and
$\hat\mu$, $\hat\Sigma$ are the posterior mean and covariance, from samples or from a
predictor.

(theory-power)=
## Power

The expected volume of a method's sets at $\theta$ is, by Pratt's identity,

$$
V(\theta) = \mathbb{E}\bigl[\operatorname{vol} R(X) \mid \theta\bigr]
= \int P\bigl(\theta' \in R(X) \mid \theta\bigr)\, d\theta' ,
$$

the integrated probability of accepting each false value. `fab.power` estimates it from
test pairs by a regression of the observed volumes on $\theta$.

(bff-power)=
With the exact ratio and exact critical values, `BFF` has the smallest expected volume on
average over $\theta$, for the weights that $\mathcal{R}$ gives to $\theta$. By Pratt's
identity, that average is an integral over $\theta'$ of the probability that a set contains
$\theta'$, when $x$ is drawn from the average of $p(x \mid \theta)$ over those weights. Among
the tests of $\theta'$ at level $\alpha$, the one that rejects when the ratio of this average
density to $p(x \mid \theta')$ is large minimizes the probability, by the Neyman–Pearson lemma.
The logarithm of the ratio is the statistic of `BFF`.

## References

- Neyman, J. (1937). Outline of a theory of statistical estimation based on the
  classical theory of probability. *Phil. Trans. R. Soc. A*, 236, 333–380.
- Pratt, J. W. (1961). Length of confidence intervals. *JASA*, 56, 549–567.
- Dalmasso, N., Izbicki, R. and Lee, A. B. (2020). [Confidence sets and hypothesis
  testing in a likelihood-free inference setting](https://arxiv.org/abs/2002.10399).
  ICML.
- Masserano, L., Dorigo, T., Izbicki, R., Kuusela, M. and Lee, A. B. (2023).
  [Simulator-based inference with WALDO](https://arxiv.org/abs/2205.15680). AISTATS.
- Dalmasso, N., Masserano, L., Zhao, D., Izbicki, R. and Lee, A. B. (2024).
  [Likelihood-free frequentist inference](https://arxiv.org/abs/2107.03920).
  *Electron. J. Statist.*, 18(2).
- Carzon, J. et al. (2026). [Trustworthy scientific inference with generative
  models](https://arxiv.org/abs/2508.02602). *Mach. Learn.: Sci. Technol.*, 7(3).
