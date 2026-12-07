"""Tables for README.md from spread.jsonl and coverage.jsonl, with the default (boosting)
of notes/experiments/2026-12-06-smooth-pvalue/run.jsonl and the ensemble of
notes/experiments/2026-12-06-monotone-net/coverage.jsonl for reference. Writes
analyze.out.

Run from the repository root: python <this file>
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
LEVELS = np.array([0.68, 0.9, 0.95])
VARIANTS = ("reference", "decay", "plateau", "ema", "combined", "ema_warmup")
EXAMPLES = ("gaussian", "heteroscedastic", "heteroscedastic_2d", "counting")


def records(path, keep=None):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if keep is None or r["variant"] in keep]


def band(n):
    # #30's one-fit band on mean coverage, 3√(α(1 − α)/n), per level
    return 3 * np.sqrt((1 - LEVELS) * LEVELS / n)


def main():
    out = []
    spread = records(HERE / "spread.jsonl")
    out.append("Spread over five initializations on fixed data (n = 10,000), mean over u:")
    out.append(f"{'example':20s} {'variant':10s} {'sd of G':>8s} {'|bias|':>8s}")
    for name in ("gaussian", "heteroscedastic"):
        for variant in VARIANTS:
            (r,) = [r for r in spread if r["example"] == name and r["variant"] == variant]
            sd, bias = np.mean(r["sd"]), np.mean(np.abs(r["bias"]))
            out.append(f"{name:20s} {variant:10s} {sd:8.4f} {bias:8.4f}")
    rows = records(HERE / "coverage.jsonl")
    rows += records(HERE.parent / "2026-12-06-smooth-pvalue" / "run.jsonl", {"default"})
    rows += records(
        HERE.parent / "2026-12-06-monotone-net" / "coverage.jsonl", {"sigmoid_ensemble"}
    )
    variants = (*VARIANTS, "sigmoid_ensemble", "default")
    for n in (2_000, 10_000, 50_000):
        out.append("")
        out.append(f"n = {n:,}: worst deficit at 0.90 (mean ± sd over seeds), mean at 0.68")
        out.append(f"{'example':20s} " + " ".join(f"{v[:16]:>18s}" for v in variants))
        for name in EXAMPLES:
            cells = []
            for variant in variants:
                sel = [
                    r for r in rows if (r["example"], r["variant"], r["n"]) == (name, variant, n)
                ]
                worst = [r["worst"][1] for r in sel]
                cells.append(f"{np.mean(worst):.3f}±{np.std(worst, ddof=1):.3f}")
            out.append(f"{name:20s} " + " ".join(f"{c:>18s}" for c in cells))
        for name in EXAMPLES:
            cells = []
            for variant in variants:
                sel = [
                    r for r in rows if (r["example"], r["variant"], r["n"]) == (name, variant, n)
                ]
                cells.append(f"{np.mean([r['mean'][0] for r in sel]):+.3f}")
            out.append(f"{name + ' mean@.68':20s} " + " ".join(f"{c:>18s}" for c in cells))
        below = []
        for variant in variants:
            sel = [r for r in rows if (r["variant"], r["n"]) == (variant, n)]
            below.append(sum(int((np.array(r["mean"]) < -band(n)).sum()) for r in sel))
        out.append(f"{'fits below band':20s} " + " ".join(f"{b:>15d}/60" for b in below))
        seconds = [
            np.median([r["seconds"] for r in rows if (r["variant"], r["n"]) == (v, n)])
            for v in variants
        ]
        out.append(f"{'median seconds':20s} " + " ".join(f"{s:>18.1f}" for s in seconds))
    text = "\n".join(out) + "\n"
    (HERE / "analyze.out").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
