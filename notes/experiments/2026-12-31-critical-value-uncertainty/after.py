"""Issue #109: tables added after the results of analyze.py were seen.

1. Does se(θ) say where to raise ĉ? The worst coverage of ĉ + 1.645·se against that of
   (1 + δ)·ĉ, with one δ for all θ, chosen for each set and level so that the volumes agree.
2. The share of θ whose coverage is more than 0.01 below the level, for ĉ and for both of these.
3. Where the mean error of 24 plain fits is largest relative to c, and what it is at the θ with the
   lowest coverage.

Run from the repository root: PYTHONPATH=src:. python <this file>
"""

import numpy as np
from analyze import SIZES, Cell, FloatArray, shown, table
from run import HARD, LEVELS, SMOOTH
from scipy import optimize

from tests import exact_coverage as ec

SHORT = 0.01  # a coverage below the level by more than this counts as too low


def matched(cell: Cell, cut: FloatArray, target: FloatArray) -> FloatArray:
    # (1 + δ)·ĉ with the volume of target at each level; the volume is a step function of δ,
    # which bisection follows to within one observation
    volume = cell.volume(target)
    factors = [
        optimize.bisect(
            lambda factor, j=j: cell.volume(cut * factor)[j] - volume[j] - 1e-12, 0.9, 3, xtol=1e-4
        )
        for j in range(len(LEVELS))
    ]
    return cut * np.array(factors)


def coverage(cell: Cell, cuts: FloatArray) -> FloatArray:
    """The exact coverage at each θ of cutoffs (sets, θ, levels), of the same shape."""
    law = cell.model.law(cell.grid, statistic=cell.statistic)
    return np.stack([ec.law_coverage(law, cut) for cut in cuts])


def main() -> None:
    cells = [Cell(name, n) for n in SIZES for name in (*SMOOTH, *HARD)]
    rows, shares = [], []
    for cell in cells:
        raised = cell.plain + 1.645 * cell.se["refits"]
        factor = np.stack(
            [matched(cell, cut, target) for cut, target in zip(cell.plain, raised, strict=True)]
        )
        found = [coverage(cell, cuts) for cuts in (cell.plain, raised, factor)]
        _, by_se, flat = (own.min(axis=1) for own in found)
        start = [cell.name, f"{cell.n:,}"]
        rows.append(
            start + [f"{flat[:, j].mean():.3f}, {shown((by_se - flat)[:, j])}" for j in range(3)]
        )
        short = [cell.average(own < LEVELS - SHORT) for own in found]
        shares.append(start + [", ".join(shown(own[:, j]) for own in short) for j in range(3)])
    table(
        "The worst coverage of (1 + δ)·ĉ, and the gain of ĉ + 1.645·se at the same volume",
        ["Case", "Pairs", *(f"{level:.2f}" for level in LEVELS)],
        rows,
    )
    table(
        "The share of θ with a coverage over 0.01 below the level: ĉ, ĉ + 1.645·se, (1 + δ)·ĉ",
        ["Case", "Pairs", *(f"{level:.2f}" for level in LEVELS)],
        shares,
    )
    largest: list[list[str]] = []
    lowest: list[list[str]] = []
    for cell in cells:
        relative = cell.bias / cell.exact
        covered = coverage(cell, cell.plain).mean(axis=0)
        for rows, chosen in (
            (largest, np.abs(relative).argmax(axis=0)),
            (lowest, covered.argmin(axis=0)),
        ):
            row = [cell.name, f"{cell.n:,}"]
            for j, i in enumerate(chosen):
                error = cell.sd[i, j] / cell.exact[i, j] / np.sqrt(cell.sets)
                row.append(
                    f"{relative[i, j]:+.3f} ({error:.3f}), {covered[i, j]:.3f} "
                    f"at {cell.grid[i].round(2).tolist()}"
                )
            rows.append(row)
    for title, rows in (
        ("The largest mean error of ĉ relative to c", largest),
        ("The mean error of ĉ relative to c where the mean coverage is lowest", lowest),
    ):
        table(
            f"{title}, the mean coverage there, and the θ",
            ["Case", "Pairs", *(f"{level:.2f}" for level in LEVELS)],
            rows,
        )


if __name__ == "__main__":
    main()
