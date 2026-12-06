"""Direct test of the leak mechanism (C1): fit the default monotone HGB for 500 rounds without
early stopping on the augmented rows, holding out 10% either as random rows or as whole pairs, and
trace the held-out log loss per round against the log loss on augmented rows built from an
independent fresh calibration set of the same size (the generalization target). A leaky
holdout keeps improving after the fresh loss has turned up. Seeds 100-102, n = 10,000."""
import warnings, numpy as np
from sklearn.metrics import log_loss
from fabulous.calibration._methods import augment, _CUTOFFS
from fabulous.calibration.backends import boosting_monotone
from tests.exact_coverage import example

def rows(model, sn, n, rng):
    theta = model.prior.sample(n, rng=rng); x = model.simulate(theta, rng=rng)
    t = model.evaluate(x, theta, statistic=sn)
    c = augment(theta, t, rng)
    X = np.column_stack([t[c].ravel(), np.repeat(theta, _CUTOFFS, axis=0)])
    return X, (t[:, None] >= t[c]).ravel().astype(int)

for name in ["gaussian", "heteroscedastic", "counting"]:
    model, sn, _ = example(name)
    for seed in range(100, 103):
        rng = np.random.default_rng([seed, 7])
        X, y = rows(model, sn, 10000, rng)
        Xf, yf = rows(model, sn, 10000, rng)
        out = []
        for kind in ["row", "pair"]:
            if kind == "row":
                val = rng.random(len(y)) < 0.1
            else:
                val = np.repeat(rng.random(len(y) // _CUTOFFS) < 0.1, _CUTOFFS)
            m = boosting_monotone(1, early_stopping=False, random_state=seed).fit(X[~val], y[~val])
            lv = [log_loss(y[val], p) for p in m.staged_predict_proba(X[val])]
            lf = [log_loss(yf, p) for p in m.staged_predict_proba(Xf)]
            iv, i_f = int(np.argmin(lv)) + 1, int(np.argmin(lf)) + 1
            out.append(f"{kind}: argmin holdout {iv:3d}, argmin fresh {i_f:3d}, fresh loss at holdout-argmin minus fresh min {lf[iv-1]-min(lf):.5f}, holdout loss drop from fresh-argmin to 500 {lv[i_f-1]-lv[-1]:+.5f}")
        print(name, seed, " | ".join(out), flush=True)
