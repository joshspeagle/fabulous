"""Rank correlations between the score and the exact local coverage error, from run.py's files.

python <this file> <output of run.py>
"""

import sys
from pathlib import Path

import numpy as np
from scipy import stats

from fabulous.calibration._quantile import NormalScores

LEVELS = np.array([0.68, 0.9, 0.95])


# each map gives an infinite critical value, which "pvalue" fits at some θ of `edge` and `scale`,
# a finite place: normal scores as `Calibrator.score` does, the others that of the largest t
def normal_scores(t):
    normal = NormalScores(t)
    return lambda s: np.minimum(normal.forward(s), normal.scores[-1] + 1)


def raw(t):
    return lambda s: np.minimum(s, t.max())


def ranks(t):
    values = np.sort(t)
    grid = np.arange(1, len(t) + 1) / len(t)
    return lambda s: np.interp(s, values, grid, left=0)


def logarithm(t):
    floor = np.quantile(t[t > t.min()], 1e-3)
    return lambda s: np.log(np.clip(s, floor, t.max()))


# the map of the statistics under the loss, from the calibration's or the held-out ones
SCALES = {
    "raw": lambda calibration, held_out: raw(held_out),
    "normal scores, calibration": lambda calibration, held_out: normal_scores(calibration),
    "normal scores, held-out": lambda calibration, held_out: normal_scores(held_out),
    "ranks, held-out": lambda calibration, held_out: ranks(held_out),
    "logarithm": lambda calibration, held_out: logarithm(held_out),
}


def losses(forward, t, cutoffs):
    # the pinball loss at each held-out pair, (learners, n, levels)
    error = forward(t)[None, :, None] - forward(cutoffs)
    return np.maximum(LEVELS * error, (LEVELS - 1) * error)


def errors(coverage, weights):
    # each (learners, levels): the mean absolute error under the proposal, the root mean
    # square, the largest deficit
    deviation = coverage - LEVELS
    return {
        "mean": np.einsum("lgk,g->lk", np.abs(deviation), weights),
        "rms": np.sqrt(np.einsum("lgk,g->lk", deviation**2, weights)),
        "worst": -deviation.min(axis=1),
    }


def spearman(a, b):
    return stats.spearmanr(a, b).statistic


def learners(output, cases):
    for size in (2_000, 10_000):
        table = {}
        for case in cases:
            for path in sorted(output.glob(f"learners-{case}-*.npz")):
                data = np.load(path)
                t, cutoffs = data["held_out"][:size], data["cutoffs"][:, :size]
                exact = errors(data["coverage"], data["weights"])
                mean = exact["mean"]
                for scale, make in SCALES.items():
                    loss = losses(make(data["calibration"], t), t, cutoffs).mean(axis=1)
                    for j, level in enumerate(LEVELS):
                        for kind, each in exact.items():
                            table.setdefault((kind, scale, case, level), []).append(
                                spearman(loss[:, j], each[:, j])
                            )
                        # the mean error of the learner chosen, over the least one's
                        chosen = mean[loss[:, j].argmin(), j] / mean[:, j].min()
                        table.setdefault(("chosen", scale, case, level), []).append(chosen)
                        # the default network is the first learner
                        default = mean[0, j] / mean[:, j].min()
                        table.setdefault(("default", scale, case, level), []).append(default)
        for kind, title in KINDS.items():
            print(f"\n{size} held-out pairs: {title}")
            print(f"{'':33}" + "".join(f"{case[:9] + case[15:]:>13}" for case in cases))
            for scale in SCALES if kind != "default" else ["raw"]:
                for level in LEVELS:
                    row = [np.mean(table[kind, scale, case, level]) for case in cases]
                    print(f"{scale:28}{level:5}" + "".join(f"{value:13.2f}" for value in row))


KINDS = {
    "mean": "rank correlation of the loss with the mean absolute error",
    "rms": "rank correlation of the loss with the root mean square error",
    "worst": "rank correlation of the loss with the largest deficit",
    "chosen": "mean absolute error of the learner chosen, over that of the best",
    "default": "mean absolute error of the default network, over that of the best",
}


def sizes(output, cases):
    # one learner on growing calibration sets, at level 0.9
    for size in (2_000, 10_000):
        print(f"\n{size} held-out pairs: loss less that of the largest budget, times 10⁴")
        for case in cases:
            table = {"own": [], "held-out": [], "error": []}
            for path in sorted(output.glob(f"sizes-{case}-*.npz")):
                data = np.load(path)
                t, cutoffs = data["held_out"][:size], data["cutoffs"][:, :size]
                own = [
                    losses(normal_scores(data["calibration"][: int(n)]), t, c[None]).mean(axis=1)
                    for n, c in zip(data["names"], cutoffs, strict=True)
                ]
                table["own"].append(np.concatenate(own)[:, 1])
                held_out = losses(normal_scores(t), t, cutoffs).mean(axis=1)[:, 1]
                table["held-out"].append(held_out)
                table["error"].append(errors(data["coverage"], data["weights"])["mean"][:, 1])
            print(f"{case}: budgets {', '.join(data['names'])}")
            print(f"  mean absolute error        {np.mean(table['error'], axis=0).round(4)}")
            for name in ("own", "held-out"):
                gaps = np.array([loss - loss[-1] for loss in table[name]]) * 1e4
                rank = np.mean(
                    [spearman(a, b) for a, b in zip(table[name], table["error"], strict=True)]
                )
                print(
                    f"  normal scores, {name:9}   {gaps.mean(axis=0).round(1)}"
                    f" ± {gaps.std(axis=0, ddof=1).round(1)}, rank correlation {rank:.2f}"
                )


def main():
    output = Path(sys.argv[1])
    for part, summarize in {"learners": learners, "sizes": sizes}.items():
        cases = sorted({path.stem.split("-")[1] for path in output.glob(f"{part}-*.npz")})
        summarize(output, cases)


if __name__ == "__main__":
    main()
