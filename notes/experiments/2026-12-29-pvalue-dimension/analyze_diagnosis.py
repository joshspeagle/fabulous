"""The tables of the diagnosis, from diagnose.jsonl and trajectory.jsonl.

Run: python <this file> > diagnosis.out
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LEVEL = 0.9
AXIS = np.linspace(-5, 5, 30)
GRID = np.stack(np.meshgrid(AXIS, AXIS), axis=-1).reshape(-1, 2)
EDGE = (np.abs(GRID) > 4.5).any(axis=1)
KINK = ~EDGE & (np.abs(GRID) < 0.5).any(axis=1)
CORNERS = (np.abs(GRID) == 5).all(axis=1)
REGIONS = {"edge": EDGE, "kink": KINK, "rest": ~EDGE & ~KINK}


def main():
    records = defaultdict(list)
    path = Path(__file__).parent / "diagnose.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        records[record["part"]].append(record)
    shares = [f"{name} {at.mean():.3f}" for name, at in REGIONS.items()]
    print("share of the grid: " + ", ".join(shares))
    print(
        "worst deficit: mean (sd) over fits. bias: 0.9 - the mean coverage over fits, its worst\n"
        "and root mean square over the grid. spread: the root mean square of the sd over fits.\n"
        "worst at: the number of fits whose worst point is in the edge / kink / rest."
    )
    for part, fits in records.items():
        deficit = LEVEL - np.array([fit["coverage"] for fit in fits])
        worst = deficit.max(axis=1)
        bias, spread = deficit.mean(axis=0), deficit.std(axis=0, ddof=1)
        at = deficit.argmax(axis=1)
        print(
            f"\n{part:10} fits {len(fits):2}  worst deficit {worst.mean():.3f} "
            f"({worst.std(ddof=1):.3f})  bias worst {bias.max():.3f} at "
            f"{GRID[bias.argmax()].round(2)}, rms {np.sqrt((bias**2).mean()):.4f}  "
            f"spread {np.sqrt((spread**2).mean()):.4f}  worst at "
            + " / ".join(str(int(region[at].sum())) for region in REGIONS.values())
            + f"  epochs {sorted(fit['epochs'] or 0 for fit in fits)}"
            + f"  seconds {np.median([fit['seconds'] for fit in fits]):.1f}"
        )
        inside = deficit[:, ~EDGE].max(axis=1)
        print(f"    more than 0.5 inside the range: {inside.mean():.3f} ({inside.std(ddof=1):.3f})")
        for name, region in REGIONS.items():
            print(
                f"    {name}: worst deficit {deficit[:, region].max(axis=1).mean():.3f}, mean "
                f"deficit {bias[region].mean():+.4f}, rms bias "
                f"{np.sqrt((bias[region] ** 2).mean()):.4f}, spread "
                f"{np.sqrt((spread[region] ** 2).mean()):.4f}"
            )
        print(f"    the four corners: mean deficit {bias[CORNERS].mean():+.4f}")
    trajectories(Path(__file__).parent / "trajectory.jsonl")


def trajectories(path):
    print(
        "\nTraining without early stopping, by epoch: the mean over fits of the held-out loss\n"
        "less its value at the epoch that the present rule keeps, the worst deficit, the mean\n"
        "deficit at the four corners, and the root mean square deficit over the grid."
    )
    fits = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for n in sorted({fit["n"] for fit in fits}):
        same = [fit for fit in fits if fit["n"] == n]
        paths = np.array([fit["path"] for fit in same])
        kept = [fit["kept"] - 1 for fit in same]
        at_kept = paths[np.arange(len(same)), kept]
        paths[:, :, 0] -= at_kept[:, None, 0]
        print(f"\n{n:,} pairs, {len(same)} fits; epochs kept {[k + 1 for k in kept]}")
        print("  kept " + "  ".join(f"{v:.4f}" for v in [0, *at_kept[:, 1:].mean(axis=0)]))
        for epoch in (5, 10, 20, 30, 40, 60, 80, 100, 150, 200):
            if epoch <= paths.shape[1]:
                row = paths[:, epoch - 1].mean(axis=0)
                print(f"  {epoch:4} " + "  ".join(f"{value:.4f}" for value in row))
        if len(same) > 1:
            fall = at_kept[:, 1:3] - paths[:, 39, 1:3]
            error = fall.std(axis=0, ddof=1) / np.sqrt(len(same))
            print(
                "  fall from the kept epoch to 40, mean (standard error): worst deficit "
                f"{fall[:, 0].mean():.4f} ({error[0]:.4f}), corners "
                f"{fall[:, 1].mean():.4f} ({error[1]:.4f})"
            )


if __name__ == "__main__":
    main()
