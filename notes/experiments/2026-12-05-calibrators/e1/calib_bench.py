"""Benchmark calibrators of critical values and amortized p-values (issue #4, experiment e1).

Question
    Which calibrator should be the default of a core that depends only on NumPy, SciPy,
    scikit-learn and matplotlib? Two tasks: (a) critical values C_q(theta), the conditional
    q-quantile of T | theta at q in {0.68, 0.90, 0.95} (acceptance T <= C_q); (b) amortized
    p-values p(x; theta) = 1 - F_hat(T_obs | theta), accept iff p >= alpha = 1 - q.

Design (fixed before any result was seen)
    Models with a closed-form law of T | theta, so local coverage of a fitted calibrator is
    computed exactly on a theta grid (no Monte Carlo):
      M1  X ~ N(theta, 1), theta in [-5, 5], T = (X - theta)^2 ~ chi2_1.
      M2  X ~ N(theta, s(theta)^2), s = 0.3 + 0.2|theta|, theta in [-5, 5], T = (X - theta)^2.
      M3  theta in [-3, 3]^2, X ~ N(theta, diag(s1^2, s2^2)), s1 = 0.3 + 0.2|theta_1|,
          s2 = 0.4 + 0.15|theta_1 + theta_2|, T = ||X - theta||^2 (weighted chi2; CDF by a
          64-node Gauss-Legendre rule after the substitution z = sqrt(t/a) sin(phi)).
      M4  X ~ Poisson(s), s = 1 + 4 theta, theta in [0, 5], T = 2[x log(x/s) - (x - s)]
          (exact CDF: finite Poisson sum over x = 0..120).
    Proposal: uniform on the box. Grid: 200 points (1D), 30 x 30 (2D).
    Task (a): coverage(theta) = F_true(C_hat(theta) | theta), exact.
    Task (b): coverage(theta) = sum_k w_k 1{F_hat(t_k | theta) <= 1 - alpha}, with t_k the
      midpoints of K = 1000 equal-probability cells of the true law (weights 1/K; error at
      most 1/(2K) = 0.0005 per threshold crossing for a monotone F_hat) for M1-M3, and the
      exact Poisson support with pmf weights for M4.
    Seeds: numpy SeedSequence([20261205, model_index, n, seed_index]), seed_index 0..4; one
      calibration set per (model, n, seed), shared by every candidate (matched simulator
      budget). Threads: 1 (OMP/OPENBLAS/MKL=1, torch.set_num_threads(1), CatBoost
      thread_count=1).

Run
    PYTHONPATH=<repo>/src:. bash run_all.sh   (results.jsonl), then the post hoc candidate:
    python calib_bench.py --cands hgb_qr_smooth --seeds 0,...,9 --out smooth.jsonl;
    summarize.py and tables.py aggregate. calib_bench.out holds the raw records.

Result (commit 1f6f54b; sklearn 1.9.1, scipy 1.18.1, numpy 2.5.3, catboost 1.2.10, torch 2.15 cpu)
    Falsification test (n = 10,000, level 0.90, mean worst-case deficit over the grid <= 0.03 on
    M2 and M3; fit <= 60 s at n = 50,000): only linear_qr passes (0.024, 0.027), a parametric
    floor whose features nearly contain the true quantile. Every general-purpose candidate fails:
    hgb_qr_tuned 0.067 / 0.114, hgb_qr 0.141 / 0.238, catboost_qr 0.110 / 0.746, nn_qr
    0.041 / 0.069 (and 76 s fit at 50k), hgb_clf 0.133 / 0.298, nn_cdf 0.167 / 0.170 (mean
    bias -0.11: anti-conservative at almost every grid point), split_conf 0.176 / 0.301,
    part_conf 0.107 / 0.209. Best core candidate for (a): hgb_qr_tuned; for (b): hgb_clf
    with knn_augment. lf2i's conditional cutoff resampling is in effect marginal
    (lf2i_augment_check.py).
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy import stats
from scipy.special import i0e, xlogy

LEVELS = (0.68, 0.90, 0.95)
SEED_ROOT = 20261205
K_CELLS = 1000


# ---------------------------------------------------------------------------- models
class Gauss1D:
    dim, lo, hi = 1, -5.0, 5.0

    def __init__(self, hetero):
        self.hetero = hetero
        self.grid = np.linspace(self.lo, self.hi, 200)[:, None]

    def sigma(self, theta):
        th = theta[:, 0]
        return 0.3 + 0.2 * np.abs(th) if self.hetero else np.ones_like(th)

    def sample(self, n, rng):
        theta = rng.uniform(self.lo, self.hi, size=(n, 1))
        x = theta[:, 0] + self.sigma(theta) * rng.standard_normal(n)
        return theta, (x - theta[:, 0]) ** 2

    def cdf(self, t, theta):  # t (G, K)
        s2 = self.sigma(theta)[:, None] ** 2
        return stats.chi2.cdf(np.maximum(t, 0) / s2, 1)

    def quantile(self, u, theta):  # u (K,) -> (G, K)
        return self.sigma(theta)[:, None] ** 2 * stats.chi2.ppf(u, 1)[None, :]

    def cells(self, theta):
        u = (np.arange(K_CELLS) + 0.5) / K_CELLS
        t = self.quantile(u, theta)
        return t, np.full_like(t, 1.0 / K_CELLS)

    def accept_prob(self, theta0, cut):
        # P_{theta0}(T(X; theta_j) <= cut_j) for all pairs: (G0, G)
        s = self.sigma(theta0)[:, None]
        r = np.sqrt(np.maximum(cut, 0))[None, :]
        th = self.grid[:, 0][None, :]
        mu = theta0[:, 0][:, None]
        return stats.norm.cdf((th + r - mu) / s) - stats.norm.cdf((th - r - mu) / s)


class Gauss2D:
    dim, lo, hi = 2, -3.0, 3.0
    _nodes, _weights = np.polynomial.legendre.leggauss(64)

    def __init__(self):
        g = np.linspace(self.lo, self.hi, 30)
        a, b = np.meshgrid(g, g, indexing="ij")
        self.grid = np.column_stack([a.ravel(), b.ravel()])

    @staticmethod
    def sigmas(theta):
        return 0.3 + 0.2 * np.abs(theta[:, 0]), 0.4 + 0.15 * np.abs(theta[:, 0] + theta[:, 1])

    def sample(self, n, rng):
        theta = rng.uniform(self.lo, self.hi, size=(n, 2))
        s1, s2 = self.sigmas(theta)
        z = rng.standard_normal((n, 2))
        return theta, (s1 * z[:, 0]) ** 2 + (s2 * z[:, 1]) ** 2

    def cdf(self, t, theta):
        # P(a Z1^2 + b Z2^2 <= t) = int_{-pi/2}^{pi/2} phi(r_a sin p) (2 Phi(r_b cos p) - 1) r_a cos p dp
        s1, s2 = self.sigmas(theta)
        a, b = (s1**2)[:, None, None], (s2**2)[:, None, None]
        p = (np.pi / 2) * self._nodes[None, None, :]
        w = (np.pi / 2) * self._weights[None, None, :]
        tt = np.maximum(t, 0)[:, :, None]
        ra, rb = np.sqrt(tt / a), np.sqrt(tt / b)
        f = stats.norm.pdf(ra * np.sin(p)) * (2 * stats.norm.cdf(rb * np.cos(p)) - 1) * ra * np.cos(p)
        return np.clip((f * w).sum(-1), 0.0, 1.0)

    def pdf(self, t, theta):
        # density of a Z1^2 + b Z2^2: exp(-t (a + b) / (4ab)) I0(t (b - a) / (4ab)) / (2 sqrt(ab))
        s1, s2 = self.sigmas(theta)
        a, b = (s1**2)[:, None], (s2**2)[:, None]
        tt = np.maximum(t, 1e-300)
        y = tt * np.abs(b - a) / (4 * a * b)
        return np.exp(-tt * (a + b) / (4 * a * b) + y) * i0e(y) / (2 * np.sqrt(a * b))

    def quantile(self, u, theta):
        # 12 bisection steps on a valid bracket, then safeguarded Newton steps
        s1, s2 = self.sigmas(theta)
        hi = (np.maximum(s1, s2)[:, None] ** 2 * stats.chi2.ppf(u, 2)[None, :]) * 1.0001 + 1e-12
        lo = np.zeros_like(hi)
        uu = np.broadcast_to(u[None, :], hi.shape)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid, theta) < uu
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        q = 0.5 * (lo + hi)
        for _ in range(8):
            step = (self.cdf(q, theta) - uu) / np.maximum(self.pdf(q, theta), 1e-300)
            q = np.clip(q - step, lo, hi)
        return q

    def cells(self, theta):
        # the grid's cells take ~1.5 min to compute; cached beside the script (deterministic)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"m3_cells_K{K_CELLS}.npy")
        if theta is self.grid and os.path.exists(path):
            t = np.load(path)
        else:
            t = self.quantile((np.arange(K_CELLS) + 0.5) / K_CELLS, theta)
            if theta is self.grid:
                np.save(path, t)
        return t, np.full_like(t, 1.0 / K_CELLS)

    accept_prob = None  # set size not computed for M3


class Poisson1D:
    dim, lo, hi = 1, 0.0, 5.0
    xs = np.arange(121)

    def __init__(self):
        self.grid = np.linspace(self.lo, self.hi, 200)[:, None]

    @staticmethod
    def stat(x, s):
        return 2 * (xlogy(x, x) - xlogy(x, s) - (x - s))

    def sample(self, n, rng):
        theta = rng.uniform(self.lo, self.hi, size=(n, 1))
        s = 1 + 4 * theta[:, 0]
        return theta, self.stat(rng.poisson(s), s)

    def _support(self, theta):
        s = (1 + 4 * theta[:, 0])[:, None]
        return self.stat(self.xs[None, :], s), stats.poisson.pmf(self.xs[None, :], s)

    def cdf(self, t, theta):  # P(T <= t)
        ts, pm = self._support(theta)
        return (pm[:, None, :] * (ts[:, None, :] <= t[:, :, None])).sum(-1)

    def quantile(self, u, theta):
        ts, pm = self._support(theta)
        order = np.argsort(ts, axis=1)
        tso = np.take_along_axis(ts, order, 1)
        cum = np.cumsum(np.take_along_axis(pm, order, 1), axis=1)
        idx = np.array([np.searchsorted(c, u - 1e-12) for c in cum])
        return np.take_along_axis(tso, np.minimum(idx, len(self.xs) - 1), 1)

    def cells(self, theta):
        return self._support(theta)

    def accept_prob(self, theta0, cut):
        ts_j = self.stat(self.xs[None, :], (1 + 4 * self.grid[:, 0])[:, None])  # (G, X)
        ok = (ts_j <= cut[:, None]).astype(float)  # (G, X)
        pm0 = stats.poisson.pmf(self.xs[None, :], (1 + 4 * theta0[:, 0])[:, None])  # (G0, X)
        return pm0 @ ok.T


MODELS = {"M1": lambda: Gauss1D(False), "M2": lambda: Gauss1D(True), "M3": Gauss2D, "M4": Poisson1D}


# ---------------------------------------------------------------------------- candidates
def _int_seed(rng):
    return int(rng.integers(2**31 - 1))


class QuantileCandidate:
    """Task (a): fit(theta, T, rng); cutoffs(grid) -> (G, len(LEVELS))."""


class HGBQuantile(QuantileCandidate):
    def __init__(self, tuned):
        self.kw = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=15, min_samples_leaf=50,
                       early_stopping=True, n_iter_no_change=20, validation_fraction=0.1) if tuned else {}

    def fit(self, theta, T, rng):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.models = [HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=_int_seed(rng),
                                                     **self.kw).fit(theta, T) for q in LEVELS]

    def cutoffs(self, grid):
        return np.column_stack([m.predict(grid) for m in self.models])


class HGBQuantileSmooth(HGBQuantile):
    """Post hoc (defined after seeing seeds 0-4, once, not iterated): leaves scale with n."""

    def __init__(self):
        super().__init__(False)

    def fit(self, theta, T, rng):
        self.kw = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=8, min_samples_leaf=max(50, len(T) // 50),
                       early_stopping=True, n_iter_no_change=20, validation_fraction=0.1)
        super().fit(theta, T, rng)


class CatBoostQuantile(QuantileCandidate):
    def fit(self, theta, T, rng):
        from lf2i.calibration.critical_values import train_qr_algorithm
        self.model = train_qr_algorithm(T, theta, algorithm="cat-gb", alpha=list(LEVELS), param_dim=theta.shape[1],
                                        algorithm_kwargs=dict(thread_count=1, silent=True, allow_writing_files=False,
                                                              random_seed=_int_seed(rng)), verbose=False, n_jobs=1)

    def cutoffs(self, grid):
        return np.asarray(self.model.predict(grid)).reshape(len(grid), -1)


class NNQuantile(QuantileCandidate):
    def fit(self, theta, T, rng):
        import torch
        from lf2i.calibration.critical_values import train_qr_algorithm
        torch.manual_seed(_int_seed(rng))
        self.model = train_qr_algorithm(T, theta, algorithm="nn", alpha=list(LEVELS), param_dim=theta.shape[1],
                                        algorithm_kwargs=dict(hidden_layer_shapes=[64, 64], epochs=100, batch_size=64),
                                        verbose=False, n_jobs=1)

    def cutoffs(self, grid):
        import torch
        return self.model.predict(torch.from_numpy(grid)).numpy().astype(np.float64)


class LinearQuantile(QuantileCandidate):
    @staticmethod
    def features(theta):
        if theta.shape[1] == 1:
            t = theta[:, 0]
            return np.column_stack([t, t**2])
        a, b = theta[:, 0], theta[:, 1]
        return np.column_stack([a, b, a**2, b**2, a * b])

    def fit(self, theta, T, rng):
        from sklearn.linear_model import QuantileRegressor
        X = self.features(theta)
        self.models = [QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(X, T) for q in LEVELS]

    def cutoffs(self, grid):
        X = self.features(grid)
        return np.column_stack([m.predict(X) for m in self.models])


def _conformal_quantile(sorted_T, q):
    n = len(sorted_T)
    k = int(np.ceil((n + 1) * q))
    return sorted_T[k - 1] if k <= n else np.inf


class SplitConformal(QuantileCandidate):
    def fit(self, theta, T, rng):
        self.sorted = np.sort(T)

    def cutoffs(self, grid):
        return np.tile([_conformal_quantile(self.sorted, q) for q in LEVELS], (len(grid), 1))

    def cdf(self, t, theta):
        # accept iff p >= alpha with p = (1 + #{T_i >= t}) / (n + 1); return 1 - p so that the
        # common rule "F_hat <= 1 - alpha" is exactly "p >= alpha".
        n = len(self.sorted)
        ge = n - np.searchsorted(self.sorted, t, side="left")
        return 1 - (1 + ge) / (n + 1)


class PartitionConformal(QuantileCandidate):
    """Honest partition conformal: a regression tree of T on theta is fit on a random half;
    the other half gives the finite-sample conformal quantile within each leaf.
    Leaf rule fixed in advance: min_samples_leaf = ceil(2 * m^(2/3)), m = size of the tree half."""

    def fit(self, theta, T, rng):
        from sklearn.tree import DecisionTreeRegressor
        idx = rng.permutation(len(T))
        a, b = idx[: len(T) // 2], idx[len(T) // 2:]
        m = len(a)
        self.tree = DecisionTreeRegressor(min_samples_leaf=int(np.ceil(2 * m ** (2 / 3))),
                                          random_state=_int_seed(rng)).fit(theta[a], T[a])
        leaves = self.tree.apply(theta[b])
        self.sorted = {leaf: np.sort(T[b][leaves == leaf]) for leaf in np.unique(leaves)}
        self.n_leaves = self.tree.get_n_leaves()

    def _leaf_sorted(self, theta):
        leaves = self.tree.apply(theta)
        empty = np.array([np.inf])
        return leaves, lambda leaf: self.sorted.get(leaf, empty)

    def cutoffs(self, grid):
        leaves, get = self._leaf_sorted(grid)
        table = {leaf: [_conformal_quantile(get(leaf), q) for q in LEVELS] for leaf in np.unique(leaves)}
        return np.array([table[leaf] for leaf in leaves])

    def cdf(self, t, theta):
        leaves, get = self._leaf_sorted(theta)
        out = np.empty(t.shape)
        for leaf in np.unique(leaves):
            rows = leaves == leaf
            s = get(leaf)
            ge = len(s) - np.searchsorted(s, t[rows], side="left")
            out[rows] = 1 - (1 + ge) / (len(s) + 1)
        return out


class CDFCandidate:
    """Task (b): fit(theta, T, rng); cdf(t (G, K), theta (G, d)) -> F_hat (G, K)."""

    def cutoffs(self, grid):
        # C_q = inf{t : F_hat(t | theta) >= q}, by bisection on t (F_hat monotone in t).
        lo = np.zeros((len(grid), len(LEVELS)))
        hi = np.full_like(lo, 2.0 * self.tmax)
        q = np.array(LEVELS)[None, :]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            F = np.column_stack([self.cdf(mid[:, [j]], grid)[:, 0] for j in range(len(LEVELS))])
            below = F < q
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return hi


def knn_augment(theta, T, rng, num_augment=5, k=50):
    """Conditional cutoff resampling that works in any dimension: each tau is the statistic of
    one of the k nearest calibration neighbors of theta_i (theta standardized, i itself excluded)."""
    from sklearn.neighbors import NearestNeighbors
    z = (theta - theta.mean(0)) / theta.std(0)
    nbr = NearestNeighbors(n_neighbors=k + 1).fit(z).kneighbors(z, return_distance=False)[:, 1:]
    pick = nbr[np.arange(len(T))[:, None], rng.integers(0, k, size=(len(T), num_augment))]
    tau = T[pick].reshape(-1)
    X = np.column_stack([tau, np.repeat(theta, num_augment, axis=0)])
    y = (np.repeat(T, num_augment) <= tau).astype(int)
    return X, y


class HGBClassifierCDF(CDFCandidate):
    """Augmented (tau, theta) with labels 1{T <= tau}, num_augment = 5 (LF2I.inference's default),
    and a HistGradientBoostingClassifier with an increasing monotonic constraint in tau.
    augment='knn': knn_augment above; augment='lf2i': lf2i's augment_calibration_set with its
    default conditional resampling (per-coordinate bins of >= 50 points)."""

    def __init__(self, tuned, augment="knn"):
        self.augment = augment
        self.kw = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=15, min_samples_leaf=50,
                       early_stopping=True, n_iter_no_change=20, validation_fraction=0.1) if tuned else {}

    def fit(self, theta, T, rng):
        from sklearn.ensemble import HistGradientBoostingClassifier
        if self.augment == "lf2i":
            from lf2i.calibration.p_values import augment_calibration_set
            np.random.seed(_int_seed(rng))  # lf2i draws from the global NumPy state
            X, y = augment_calibration_set(T, theta, num_augment=5, conditional_resampling=True, min_points_per_bin=50)
        else:
            X, y = knn_augment(theta, T, rng)
        cst = [1] + [0] * theta.shape[1]
        self.model = HistGradientBoostingClassifier(monotonic_cst=cst, random_state=_int_seed(rng), **self.kw).fit(X, y)
        self.tmax = T.max()

    def cdf(self, t, theta):
        G, K = t.shape
        X = np.column_stack([t.reshape(-1), np.repeat(theta, K, axis=0)])
        return self.model.predict_proba(X)[:, 1].reshape(G, K)


class NNParametricCDF(CDFCandidate):
    def fit(self, theta, T, rng):
        import torch
        from lf2i.calibration.p_values import estimate_rejection_proba
        torch.manual_seed(_int_seed(rng))
        self.model = estimate_rejection_proba(T, theta, algorithm="nn", algorithm_kwargs=dict(device="cpu"),
                                              verbose=False)
        self.tmax = T.max()

    def cdf(self, t, theta):
        G, K = t.shape
        X = np.column_stack([t.reshape(-1), np.repeat(theta, K, axis=0)])
        return np.asarray(self.model.predict_proba(X=X))[:, 1].reshape(G, K).astype(np.float64)


CANDIDATES = {
    "hgb_qr": (lambda: HGBQuantile(False), "a"),
    "hgb_qr_tuned": (lambda: HGBQuantile(True), "a"),
    "catboost_qr": (CatBoostQuantile, "a"),
    "nn_qr": (NNQuantile, "a"),
    "linear_qr": (LinearQuantile, "a"),
    "split_conf": (SplitConformal, "ab"),
    "part_conf": (PartitionConformal, "ab"),
    "hgb_clf": (lambda: HGBClassifierCDF(False), "ab"),
    "hgb_clf_tuned": (lambda: HGBClassifierCDF(True), "ab"),
    "hgb_clf_lf2iaug": (lambda: HGBClassifierCDF(False, augment="lf2i"), "ab"),
    "nn_cdf": (NNParametricCDF, "ab"),
    "hgb_qr_smooth": (HGBQuantileSmooth, "a"),  # appended last so earlier candidates keep their fit seeds
}


# ---------------------------------------------------------------------------- evaluation
def metrics(cov, q, interior):
    err = cov - q
    return dict(deficit=float(q - cov.min()), deficit_interior=float(q - cov[interior].min()),
                mace=float(np.abs(err).mean()), bias=float(err.mean()), frac_under=float((err < -0.02).mean()))


def evaluate(model, cand, task):
    g = model.grid
    out = {}
    t0 = time.perf_counter()
    if task == "a":
        C = cand.cutoffs(g)  # (G, L)
        out["predict_s"] = time.perf_counter() - t0
        cov = model.cdf(np.where(np.isfinite(C), C, 1e300), g)  # (G, L)
        out["crossing"] = float(((C[:, 0] > C[:, 1]) | (C[:, 1] > C[:, 2])).mean())
        cuts = C
    else:
        if not hasattr(model, "_cells"):
            model._cells = model.cells(g)
        t, w = model._cells
        F = cand.cdf(t, g)  # (G, K)
        out["predict_s"] = time.perf_counter() - t0
        covs, cuts = [], []
        for q in LEVELS:
            acc = F <= q + 1e-12  # F_hat <= 1 - alpha with alpha = 1 - q
            covs.append((w * acc).sum(1))
            cuts.append(np.where(acc, t, -np.inf).max(1))  # largest accepted cell: effective cutoff
        cov, cuts = np.column_stack(covs), np.column_stack(cuts)
    for j, q in enumerate(LEVELS):
        # interior: the central 80% of the box in every coordinate (diagnostic, not the test)
        mid, half = 0.5 * (model.lo + model.hi), 0.5 * (model.hi - model.lo)
        interior = np.all(np.abs(g - mid) <= 0.8 * half + 1e-9, axis=1)
        m = metrics(cov[:, j], q, interior)
        if model.accept_prob is not None:
            oracle = model.quantile(np.array([q]), g)[:, 0]
            num = model.accept_prob(g, np.where(np.isfinite(cuts[:, j]), cuts[:, j], 1e300)).sum(1)
            den = model.accept_prob(g, oracle).sum(1)
            m["size_ratio"] = float(np.mean(num / den))
        out[str(q)] = m
    return out


def run(model_name, n, seeds, cand_names, outfile):
    model = MODELS[model_name]()
    midx = list(MODELS).index(model_name)
    for s in seeds:
        data_rng = np.random.default_rng(np.random.SeedSequence([SEED_ROOT, midx, n, s]))
        theta, T = model.sample(n, data_rng)
        for name in cand_names:
            make, tasks = CANDIDATES[name]
            cand = make()
            fit_rng = np.random.default_rng(np.random.SeedSequence([SEED_ROOT, midx, n, s, 1000 + list(CANDIDATES).index(name)]))
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cand.fit(theta, T, fit_rng)
            fit_s = time.perf_counter() - t0
            for task in tasks:
                res = evaluate(model, cand, task)
                rec = dict(model=model_name, n=n, seed=s, cand=name, task=task, fit_s=fit_s, **res)
                if hasattr(cand, "n_leaves"):
                    rec["n_leaves"] = int(cand.n_leaves)
                line = json.dumps(rec)
                print(line, flush=True)
                with open(outfile, "a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="M1,M2,M3,M4")
    p.add_argument("--n", default="2000,10000,50000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--cands", default=",".join(CANDIDATES))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    for mname in a.models.split(","):
        for n in map(int, a.n.split(",")):
            run(mname, n, list(map(int, a.seeds.split(","))), a.cands.split(","), a.out)
