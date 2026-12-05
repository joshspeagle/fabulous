"""Local conformal correction of HGB quantile regression (experiment e2; pre-registered in hypothesis.md).

Question
    Does a split, local conformal correction of hgb_qr_tuned (kNN or honest-tree localized
    scores, raw or normalized) bring the worst-case local coverage deficit at n = 10k,
    level 0.90 to at most 0.03 on M2 and M3, with fit time at 50k at most 60 s and set size
    over the oracle's at most 1.15 on M1, M2 and M4? For M4, does rounding the cutoff up to the
    next support point fix the discreteness deficit?

Design
    See hypothesis.md. The models, grids, exact-coverage evaluator, seeds and the hgb_qr_tuned
    setting are imported unchanged from ../e1/calib_bench.py. All split candidates of one
    (model, n, seed) share the half split and the HGB fits; each candidate's fit_s is the time of
    the HGB fits it uses plus its own correction time. Threads: 1.

Run
    PYTHONPATH=<repo>/src bash run_e2.sh (e2_results.jsonl); then round_best on M4 with
    --cands round_best --best cqr_norm_knn200 (round_best.jsonl; "best" by the pre-registered
    rule); e2_tables.py aggregates into e2_tables.out.

Result
    The harness reproduces e1 exactly (48 base records, deficit differences 0). Every
    correction fails the pre-registered test (n = 10k, 0.90, M2 / M3 worst-case deficit):
    cqr_knn200 0.080 / 0.120, cqr_knn500 0.095 / 0.107, cqr_tree 0.084 / 0.129,
    cqr_norm_knn200 0.071 / 0.117, cqr_norm_knn500 0.086 / 0.110, against base 0.067 / 0.114.
    Sizes and fit times pass (size at most 1.016; fit at most 1.3 s at 50k). On M4 the round-up
    alone takes the 0.90 deficit from 0.164 to 0.039 at 10k and from 0.125 to 0.011 at 50k,
    with set size 1.034 of the oracle's.
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "e1"))
import calib_bench as cb  # noqa: E402

LEVELS = cb.LEVELS
TUNED = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=15, min_samples_leaf=50,
             early_stopping=True, n_iter_no_change=20, validation_fraction=0.1)


def conformal_quantile(sorted_scores, q):
    # sorted_scores (..., k) sorted on the last axis; the ceil((k+1)q)-th smallest, +inf beyond k
    k = sorted_scores.shape[-1]
    r = int(np.ceil((k + 1) * q))
    return sorted_scores[..., r - 1] if r <= k else np.full(sorted_scores.shape[:-1], np.inf)


class SplitFit:
    """The shared half split and HGB fits at 0.5, 0.68, 0.90, 0.95 on the fit half."""

    def __init__(self, model, theta, T, rng):
        from sklearn.ensemble import HistGradientBoostingRegressor
        idx = rng.permutation(len(T))
        a, b = idx[: len(T) // 2], idx[len(T) // 2:]
        self.theta_a, self.T_a, self.theta_b, self.T_b = theta[a], T[a], theta[b], T[b]
        self.lo, self.width = model.lo, model.hi - model.lo
        self.models, self.fit_s = {}, {}
        seed = int(rng.integers(2**31 - 1))
        for q in (0.5,) + LEVELS:
            t0 = time.perf_counter()
            self.models[q] = HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=seed,
                                                           **TUNED).fit(self.theta_a, self.T_a)
            self.fit_s[q] = time.perf_counter() - t0
        self.tree_seed = int(rng.integers(2**31 - 1))

    def predict(self, q, theta):
        return self.models[q].predict(theta)

    def scale(self, theta):
        return (theta - self.lo) / self.width


class Base:
    """hgb_qr_tuned on all n (e1's candidate, with e1's fit generator)."""

    def __init__(self, ctx):
        self.ctx = ctx

    def fit(self):
        c = self.ctx
        self.m = cb.HGBQuantile(True)
        t0 = time.perf_counter()
        self.m.fit(c["theta"], c["T"], np.random.default_rng(np.random.SeedSequence(c["key"] + [1001])))
        return time.perf_counter() - t0

    def cutoffs(self, grid):
        return self.m.cutoffs(grid)


class SplitOnly:
    def __init__(self, ctx):
        self.sf = ctx["split"]

    def fit(self):
        return sum(self.sf.fit_s[q] for q in LEVELS)

    def cutoffs(self, grid):
        return np.column_stack([self.sf.predict(q, grid) for q in LEVELS])


class CQRKnn:
    def __init__(self, ctx, k, normalized):
        self.sf, self.k, self.normalized = ctx["split"], k, normalized

    def fit(self):
        from sklearn.neighbors import NearestNeighbors
        sf = self.sf
        t0 = time.perf_counter()
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(sf.scale(sf.theta_b))
        if self.normalized:
            d_a = sf.predict(0.9, sf.theta_a) - sf.predict(0.5, sf.theta_a)
            self.delta = 0.01 * np.median(d_a)
            self.scores = (sf.T_b - sf.predict(0.5, sf.theta_b)) / self._d(sf.theta_b)
        else:
            self.scores = {q: sf.T_b - sf.predict(q, sf.theta_b) for q in LEVELS}
        used = sf.fit_s[0.5] + sf.fit_s[0.9] if self.normalized else sum(sf.fit_s[q] for q in LEVELS)
        return used + time.perf_counter() - t0

    def _d(self, theta):
        return np.maximum(self.sf.predict(0.9, theta) - self.sf.predict(0.5, theta), self.delta)

    def cutoffs(self, grid):
        sf = self.sf
        nbr = self.nn.kneighbors(sf.scale(grid), return_distance=False)  # (G, k)
        if self.normalized:
            s = np.sort(self.scores[nbr], axis=1)
            med, d = sf.predict(0.5, grid), self._d(grid)
            return np.column_stack([med + d * conformal_quantile(s, q) for q in LEVELS])
        return np.column_stack([sf.predict(q, grid) + conformal_quantile(np.sort(self.scores[q][nbr], axis=1), q)
                                for q in LEVELS])


class CQRTree:
    def __init__(self, ctx):
        self.sf = ctx["split"]

    def fit(self):
        from sklearn.tree import DecisionTreeRegressor
        sf = self.sf
        t0 = time.perf_counter()
        m = len(sf.T_a)
        self.tree = DecisionTreeRegressor(min_samples_leaf=int(np.ceil(2 * m ** (2 / 3))),
                                          random_state=sf.tree_seed).fit(sf.theta_a, sf.T_a)
        leaves = self.tree.apply(sf.theta_b)
        self.table = {}
        for q in LEVELS:
            s = sf.T_b - sf.predict(q, sf.theta_b)
            self.table[q] = {leaf: conformal_quantile(np.sort(s[leaves == leaf]), q) for leaf in np.unique(leaves)}
        return sum(sf.fit_s[q] for q in LEVELS) + time.perf_counter() - t0

    def cutoffs(self, grid):
        leaves = self.tree.apply(grid)
        return np.column_stack([self.sf.predict(q, grid) + np.array([self.table[q].get(l, np.inf) for l in leaves])
                                for q in LEVELS])


class RoundUp:
    """Round each cutoff up to the smallest support point >= it, the support at theta being
    {lambda(x_i; theta)} over the distinct calibration observations x_i (M4 only)."""

    def __init__(self, ctx, parent):
        self.parent, self.xs = parent, np.unique(ctx["x"])

    def fit(self):
        return self.parent.fit()

    def cutoffs(self, grid):
        C = self.parent.cutoffs(grid)
        s = (1 + 4 * grid[:, 0])[:, None]
        S = cb.Poisson1D.stat(self.xs[None, :], s)  # (G, X)
        out = C.copy()
        for j in range(C.shape[1]):
            up = np.where(S >= C[:, [j]], S, np.inf).min(1)
            out[:, j] = np.where(np.isfinite(up), up, C[:, j])
        return out


def make(name, ctx, best):
    if name == "base":
        return Base(ctx)
    if name == "split_only":
        return SplitOnly(ctx)
    if name.startswith("cqr_norm_knn"):
        return CQRKnn(ctx, int(name[len("cqr_norm_knn"):]), True)
    if name.startswith("cqr_knn"):
        return CQRKnn(ctx, int(name[len("cqr_knn"):]), False)
    if name == "cqr_tree":
        return CQRTree(ctx)
    if name == "round_base":
        return RoundUp(ctx, Base(ctx))
    if name == "round_best":
        return RoundUp(ctx, make(best, ctx, best))
    raise ValueError(name)


def run(model_name, n, seeds, cands, best, outfile):
    model = cb.MODELS[model_name]()
    midx = list(cb.MODELS).index(model_name)
    for s in seeds:
        key = [cb.SEED_ROOT, midx, n, s]
        data_rng = np.random.default_rng(np.random.SeedSequence(key))
        theta, T = model.sample(n, data_rng)
        ctx = dict(theta=theta, T=T, key=key)
        if model_name == "M4":  # redraw the same stream to recover the observations x_i
            r = np.random.default_rng(np.random.SeedSequence(key))
            th2 = r.uniform(model.lo, model.hi, size=(n, 1))
            x = r.poisson(1 + 4 * th2[:, 0])
            assert np.array_equal(th2, theta) and np.array_equal(model.stat(x, 1 + 4 * th2[:, 0]), T)
            ctx["x"] = x
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if any(c != "base" and c != "round_base" for c in cands):
                ctx["split"] = SplitFit(model, theta, T, np.random.default_rng(np.random.SeedSequence(key + [2000])))
            for name in cands:
                if name.startswith("round") and model_name != "M4":
                    continue
                cand = make(name, ctx, best)
                fit_s = cand.fit()
                rec = dict(model=model_name, n=n, seed=s, cand=name, task="a", fit_s=fit_s, **cb.evaluate(model, cand, "a"))
                line = json.dumps(rec)
                print(line, flush=True)
                with open(outfile, "a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="M1,M2,M3,M4")
    p.add_argument("--n", default="2000,10000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--cands", default="base,split_only,cqr_knn200,cqr_knn500,cqr_tree,cqr_norm_knn200,cqr_norm_knn500,round_base")
    p.add_argument("--best", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    for m in a.models.split(","):
        for n in map(int, a.n.split(",")):
            run(m, n, list(map(int, a.seeds.split(","))), a.cands.split(","), a.best, a.out)
