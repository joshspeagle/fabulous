"""e1 round 3: is the deficit of "pvalue" the non-smoothness of its tree learner?

Question (added by the coordinator): boosted trees are piecewise constant in (τ, θ),
which may explain the speckled, disconnected "pvalue" sets. Do learners smooth in
(τ, θ) cover better locally, and give connected sets, at matched simulation budget?

Design: GaussianMean(1) and Heteroscedastic(1), n = 10,000, seeds 0-4, the calibration
sets of tests/exact_coverage.py. Learners: "quantile" and "pvalue" (baselines), "groupES"
and "groupES_bins63" (round 2's fix), "mlp" (scikit-learn MLPClassifier, smooth, not
monotone) and "monotone_net" (a PyTorch network smooth and non-increasing in τ, weight
decay, early stopping on held-out pairs), both in smooth.py. Coverage of every "pvalue"
variant is computed from its p-values, C(θ) = P_θ(Ĝ(T ∣ θ) > α), at the 1,000 midpoint
quantiles of the exact law (resolution 0.001), so a non-monotone Ĝ is evaluated
correctly; "quantile" uses its cutoffs. Jaggedness: 300 fixed test observations
(θ from the prior, rng 12345), each one's set on the 200-point grid; the share whose
set has more than one run of accepted grid points ("disconnected") and the share that
are empty, against the exact Neyman sets (connected on these models). Fit cost is CPU
seconds of one single-threaded fit over the baseline "pvalue"'s.

Run: OMP_NUM_THREADS=1 PYTHONPATH=src:. python <this file>
Result (round3.out): the smooth learners beat even "quantile": worst deficit at 0.90 of
.024 (.007) and .020 (.008) for "mlp", .018 (.012) and .042 (.015) for "monotone_net",
against .061 and .076; none of their 1D sets is disconnected, against 41-56% for "pvalue",
13-22% for "groupES" and 26-40% for "quantile" (exact: 0%). Their mean coverage is low
at 0.68 (-0.008 to -0.014, z -1.8 to -2.9) and high at 0.95 on Heteroscedastic(1)
(+0.011 to +0.013, z +5 to +6). Cost 1.7-1.8x (mlp), 2.2-4.5x (monotone_net).
"""

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import smooth  # noqa: E402

import fabulous as fab  # noqa: E402
from fabulous.calibration.backends import boosting_monotone  # noqa: E402
from tests import exact_coverage as cases  # noqa: E402

HERE = Path(__file__).parent
MODELS = ("gaussian", "heteroscedastic")
VARIANTS = {
    **{v: common.VARIANTS[v] for v in ("quantile", "pvalue", "groupES", "groupES_bins63")},
    "mlp": ("pvalue", smooth.mlp, 5, None),
    "monotone_net": ("pvalue", smooth.monotone_net, 5, None),
}
QUANTILES = (np.arange(1000) + 0.5) / 1000
TESTS = 300


def runs(accepted):
    # the number of runs of accepted grid points in each row
    padded = np.pad(accepted, ((0, 0), (1, 0)))
    return (np.diff(padded.astype(int), axis=1) == 1).sum(axis=1)


def run(case):
    name, variant, seed = case
    method, options, cutoffs, augment = VARIANTS[variant]
    model, statistic_name, grid = cases.example(name)
    statistic = fab.Statistic(lambda x, th: model.evaluate(x, th, statistic=statistic_name))
    if options is None:
        estimator = None
    elif callable(options):
        estimator = options(model.theta_dim)
    else:
        estimator = boosting_monotone(model.theta_dim, **options)
    alpha = 1 - common.LEVELS
    with warnings.catch_warnings(), common.patched(cutoffs, augment):
        warnings.simplefilter("ignore")
        start = time.process_time()
        calibrator = cases.fit(
            model, statistic, common.N, seed, method=method,
            levels=common.LEVELS if method == "quantile" else None, estimator=estimator,
        )
        seconds = time.process_time() - start
        law = model.law(grid, statistic=statistic_name)
        rng = np.random.default_rng(12345)
        theta_test = model.prior.sample(TESTS, rng=rng)
        x_test = model.simulate(theta_test, rng=rng)
        lam = model.evaluate(
            np.repeat(x_test, len(grid), axis=0), np.tile(grid, (TESTS, 1)),
            statistic=statistic_name,
        ).reshape(TESTS, len(grid))
        exact = np.asarray(model.critical_value(grid, common.LEVELS, statistic=statistic_name))
        exact = exact.reshape(len(grid), -1)
        nonmonotone = 0.0
        if method == "quantile":
            covered = cases.law_coverage(law, calibrator.critical_values(grid, common.LEVELS))
            cut = calibrator.critical_values(grid, common.LEVELS)
            accepted = [lam <= cut[None, :, j] for j in range(len(alpha))]
        else:
            inner = calibrator._method
            t = law.ppf(QUANTILES)  # (m, 1000), increasing in each row
            p = inner.pvalues(t.ravel(), np.repeat(grid, len(QUANTILES), axis=0))
            p = p.reshape(len(grid), -1)
            covered = np.column_stack([(p > a).mean(axis=1) for a in alpha])
            # where Ĝ rises by more than 0.01 between consecutive quantiles of the law
            nonmonotone = float((np.diff(p, axis=1) > 0.01).any(axis=1).mean())
            p_test = inner.pvalues(lam.ravel(), np.tile(grid, (TESTS, 1))).reshape(lam.shape)
            accepted = [p_test > a for a in alpha]
    weights = np.exp(model.prior.log_prob(grid))
    weights = weights / weights.sum()
    count = [runs(a) for a in accepted]
    count_exact = [runs(lam <= exact[None, :, j]) for j in range(len(alpha))]
    return {
        "name": name, "variant": variant, "seed": seed, "seconds": seconds,
        "worst": (common.LEVELS - covered.min(axis=0)).tolist(),
        "mean": (weights @ covered - common.LEVELS).tolist(),
        "disconnected": [float((c > 1).mean()) for c in count],
        "empty": [float((c == 0).mean()) for c in count],
        "disconnected_exact": [float((c > 1).mean()) for c in count_exact],
        "size": [float(a.mean()) for a in accepted],
        "nonmonotone": nonmonotone,
    }


def table(records, variants):
    se = np.sqrt(common.LEVELS * (1 - common.LEVELS) / common.N)
    for name in MODELS:
        base = np.mean([r["seconds"] for r in records
                        if r["name"] == name and r["variant"] == "pvalue"])
        print(f"\n{name}, n = {common.N}, {len({r["seed"] for r in records})} seeds: mean (sd) over seeds; levels .68 .90 .95")
        print(f"{'variant':<15}{'worst deficit':<38}{'mean cov - nominal (z)':<42}"
              f"{'cost':>6}  {'disconnected share':<20}{'empty':<18}size (grid share)")
        for v in variants:
            rs = [r for r in records if r["name"] == name and r["variant"] == v]
            w, m = np.array([r["worst"] for r in rs]), np.array([r["mean"] for r in rs])
            d = np.mean([r["disconnected"] for r in rs], axis=0)
            e = np.mean([r["empty"] for r in rs], axis=0)
            s = np.mean([r["size"] for r in rs], axis=0)
            cost = np.mean([r["seconds"] for r in rs]) / base
            print(
                f"{v:<15}"
                + " ".join(f"{a:.3f}({b:.3f})" for a, b in zip(w.mean(0), w.std(0, ddof=1)))
                + "  " + " ".join(f"{a:+.4f}({a / b:+.1f})" for a, b in zip(m.mean(0), se))
                + f" {cost:6.2f}  " + " ".join(f"{a:.3f}" for a in d)
                + "  " + " ".join(f"{a:.3f}" for a in e)
                + "  " + " ".join(f"{a:.3f}" for a in s)
            )
        ex = np.mean([r["disconnected_exact"] for r in records if r["name"] == name], axis=0)
        print(f"{'exact Neyman':<15}{'':<38}{'':<42}{'':>6}  "
              + " ".join(f"{a:.3f}" for a in ex))


if __name__ == "__main__":
    variants = sys.argv[1:] or list(VARIANTS)
    grid = [(m, v, s) for v in variants for m in MODELS for s in common.SEEDS]
    with Pool(4) as pool:
        records = pool.map(run, grid, chunksize=1)
    if not sys.argv[1:]:
        with open(HERE / "round3.jsonl", "w") as file:
            file.writelines(json.dumps(r) + "\n" for r in records)
    table(records, variants)
