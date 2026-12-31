"""Issue #109: the tables of README.md from the arrays of run.py.

Result: refits give the spread of the critical value and miss its bias, and the binomial standard
errors have the wrong size, so no estimate passes the criterion.

`--check` puts the band's share through a known answer in place of the fits: critical values
drawn from normal laws with known spreads, for which the bands must hold 95%.

Run from the repository root: PYTHONPATH=src:. python <this file> [--check]
"""

import argparse
import functools
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from run import HARD, LEVELS, PLAIN, RAW, REFITS, SETS, SMOOTH
from scipy import stats

from tests import exact_coverage as ec

FloatArray = npt.NDArray[np.float64]
SIZES = (2_000, 10_000)
B_KINDS = ("placebo", "leverage", "window")
KINDS = ("refits", "refits z", *B_KINDS)
OBSERVATIONS = 2_000


class Cell:
    """One case and size: arrays with the axes (set, θ, level)."""

    def __init__(self, name: str, n: int, check: bool = False):
        self.name, self.n = name, n
        self.model, self.statistic, self.grid = ec.example(name)
        self.exact = exact(name)
        weights = np.exp(self.model.prior.log_prob(self.grid))
        self.weights = weights / weights.sum()
        files = [RAW / f"{name}-{n}-{s}.npz" for s in range(PLAIN)]
        self.raw = [dict(np.load(path)) for path in files if path.exists()]
        if check:
            self.raw = [self.known(s) for s in range(PLAIN)]
        self.full = [record for record in self.raw if "refits" in record]
        self.plain = np.stack([record["plain"] for record in self.full])
        every = np.stack([record["plain"] for record in self.raw])
        self.bias, self.sd = every.mean(axis=0) - self.exact, every.std(axis=0, ddof=1)
        self.sets = len(every)
        # for each set, the mean error of the other sets
        errors = self.plain - self.exact
        self.bias_others = (self.sets * self.bias - errors) / (self.sets - 1)
        self.refits = np.stack([record["refits"] for record in self.full])
        self.se = {"refits": self.refits.std(axis=1, ddof=1)}
        self.se["refits z"] = self.se["refits"]
        self.se |= {kind: np.stack([r[f"se_{kind}"] for r in self.full]) for kind in B_KINDS}
        self.reseeded = np.stack([record["reseeded"] for record in self.full])

    def known(self, s: int) -> dict[str, FloatArray]:
        # an unbiased ĉ with a spread of 5% of c, and standard errors that are right
        rng = np.random.default_rng([109, s])
        spread = 0.05 * self.exact

        def draw(*shape: int) -> FloatArray:
            return self.exact + spread * rng.standard_normal((*shape, *self.exact.shape))

        record = {"plain": draw()}
        if s < SETS[self.name]:
            record |= {"refits": draw(REFITS), "reseeded": draw(4)}
            record |= {f"se_{kind}": spread for kind in B_KINDS}
        return record

    def held(self, kind: str, bias: FloatArray | float = 0.0) -> FloatArray:
        """The share of the proposal whose band holds the exact value plus bias, (sets, levels)."""
        z = stats.t(REFITS - 1).ppf(0.975) if kind == "refits" else stats.norm.ppf(0.975)
        errors = self.plain - self.exact - bias
        return self.average(np.abs(errors) <= z * self.se[kind])

    def average(self, values: FloatArray | npt.NDArray[np.bool_]) -> FloatArray:
        return np.einsum("m,...mk->...k", self.weights, values.astype(np.float64))

    def worst(self, cut: FloatArray) -> FloatArray:
        """The worst exact coverage over θ of sets with cutoffs (m, 3)."""
        law = self.model.law(self.grid, statistic=self.statistic)
        return ec.law_coverage(law, cut).min(axis=0)

    def volume(self, cut: FloatArray) -> FloatArray:
        """The mean share of the proposal that a set holds, for cutoffs (m, 3)."""
        t = observed(self.name)
        return np.stack([((t <= own).mean(axis=0) @ self.weights) for own in cut.T])


@functools.cache
def observed(name: str) -> FloatArray:
    # λ(x; θ) of fresh observations from the proposal at each θ of the grid, (observations, m)
    model, statistic_name, grid = ec.example(name)
    rng = np.random.default_rng(109)
    x = model.simulate(model.prior.sample(OBSERVATIONS, rng=rng), rng=rng)
    statistic = model.statistic(statistic_name)
    return np.column_stack(
        [statistic.paired(np.broadcast_to(point, (len(x), len(point))), x) for point in grid]
    )


@functools.cache
def exact(name: str) -> FloatArray:
    model, statistic, grid = ec.example(name)
    if name in HARD:
        return model.scale(grid) ** 2 * stats.chi2(1).ppf(LEVELS)
    return np.asarray(model.critical_value(grid, LEVELS, statistic=statistic))


def mean_error(values: FloatArray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def over_cells(values: list[FloatArray]) -> FloatArray:
    """The mean over cells and levels for each seed, (sets,), from (sets, levels) of each cell.

    The cells of one size draw their pairs with the same seeds, so a seed is the unit of the
    standard error.
    """
    count = min(len(own) for own in values)
    return np.mean([own[:count].mean(axis=1) for own in values], axis=0)


def shown(values: FloatArray, digits: int = 3) -> str:
    center, error = mean_error(values)
    return f"{center:.{digits}f} ({error:.{digits}f})"


def verdict(values: FloatArray) -> str:
    center, error = mean_error(values)
    if abs(center - 0.95) <= 3 * error:
        return " "
    return "-" if center < 0.95 else "+"


def table(title: str, header: list[str], rows: list[list[str]]) -> None:
    print(f"\n**{title}**\n\n| {' | '.join(header)} |\n|{'---|' * len(header)}")
    for row in rows:
        print(f"| {' | '.join(row)} |")


def correlation(cell: Cell, first: FloatArray, second: FloatArray) -> FloatArray:
    # over θ, with the proposal's weights, (sets, levels)
    a, b = first - cell.average(first)[:, None], second - cell.average(second)[:, None]
    return cell.average(a * b) / np.sqrt(cell.average(a**2) * cell.average(b**2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    names = [(name, n) for n in SIZES for name in (*SMOOTH, *HARD)]
    if not check:
        names = [(m, n) for m, n in names if (RAW / f"{m}-{n}-0.npz").exists()]
    cells = [Cell(name, n, check) for name, n in names]
    smooth = [cell for cell in cells if cell.name in SMOOTH]

    print("Sets with both estimates, and plain fits:")
    for cell in cells:
        print(f"  {cell.name} {cell.n}: {len(cell.full)}, {cell.sets}")

    label = "The share of θ whose 95% band holds c(θ); - below and + above 0.95 by over 3 SE"
    rows, failed = [], dict.fromkeys(KINDS, 0)
    for cell in cells:
        held = {kind: cell.held(kind) for kind in KINDS}
        for j, level in enumerate(LEVELS):
            marks = {kind: verdict(held[kind][:, j]) for kind in KINDS}
            if cell in smooth:
                failed = {kind: failed[kind] + (marks[kind] != " ") for kind in KINDS}
            row = [cell.name, f"{cell.n:,}", f"{level:.2f}"]
            rows.append(row + [f"{shown(held[kind][:, j])}{marks[kind]}" for kind in KINDS])
    table(label, ["Case", "Pairs", "Level", *KINDS], rows)
    print(f"\nCells of the {3 * len(smooth)} smooth ones that fail: {failed}")

    offsets: list[tuple[str, Callable[[Cell], FloatArray | float]]] = [
        ("", lambda cell: 0.0),
        (", after the mean error of all sets is subtracted", lambda cell: cell.bias),
        (", after that of the other sets is subtracted", lambda cell: cell.bias_others),
    ]
    for what, bias in offsets:
        rows = []
        for n in SIZES:
            group = [cell for cell in smooth if cell.n == n]
            if not group:
                continue
            row = [f"{n:,}"]
            for kind in KINDS:
                values = over_cells([cell.held(kind, bias(cell)) for cell in group])
                center, error = mean_error(values)
                row.append(f"{center:.3f} ({error:.3f}), z = {(center - 0.95) / error:+.1f}")
            rows.append(row)
        table(f"The mean over the smooth cells{what}", ["Pairs", *KINDS], rows)

    rows = []
    for cell in cells:
        spread = np.sqrt(cell.average((cell.sd / cell.exact) ** 2))
        # the square of the mean error, less what the spread of the sets adds to it
        square = cell.average((cell.bias**2 - cell.sd**2 / cell.sets) / cell.exact**2)
        reseeded = np.sqrt(cell.average(cell.reseeded.var(axis=1, ddof=1).mean(axis=0)
                                        / cell.exact**2))  # fmt: skip
        ratios = [
            np.sqrt(cell.average((cell.se[kind] / cell.exact) ** 2).mean(axis=0)) / spread
            for kind in ("refits", *B_KINDS)
        ]
        for j, level in enumerate(LEVELS):
            total = spread[j] ** 2 + square[j]
            rows.append(
                [cell.name, f"{cell.n:,}", f"{level:.2f}", f"{spread[j]:.3f}"]
                + [f"{square[j] / total:.2f}", f"{reseeded[j] / spread[j]:.2f}"]
                + [f"{ratio[j]:.2f}" for ratio in ratios]
            )
    head = ["Case", "Pairs", "Level", "sd/c", "share of bias²", "seed alone / sd"]
    table(
        "The error of ĉ relative to c, root mean square over θ, and each se against sd",
        [*head, *(f"{kind} / sd" for kind in ("refits", *B_KINDS))],
        rows,
    )

    rows = []
    for cell in cells:
        error = np.abs(cell.plain - cell.exact)
        spread = np.broadcast_to(cell.sd, error.shape)
        row = [cell.name, f"{cell.n:,}"]
        for scale in (1.0, cell.exact):
            for se in (cell.se["refits"], cell.se["placebo"], spread):
                row.append(shown(correlation(cell, se / scale, error / scale).mean(axis=1), 2))
        rows.append(row)
    head = ["refits", "placebo", "sd between sets"]
    table(
        "The correlation over θ of se with |ĉ − c|, mean of the levels, then of both over c",
        ["Case", "Pairs", *head, *(f"{own}, relative" for own in head)],
        rows,
    )

    rows, volumes = [], []
    for cell in cells:
        base = cell.volume(cell.exact)
        row, sizes = {}, {}
        for kind, z in (("plain", 0), ("refits", 1), ("refits", 1.645), ("placebo", 1),
                        ("placebo", 1.645)):  # fmt: skip
            se = cell.se["refits" if kind == "plain" else kind]
            cuts = cell.plain + z * se
            row[kind, z] = np.stack([cell.worst(cut) for cut in cuts])
            sizes[kind, z] = np.stack([cell.volume(cut) for cut in cuts]) / base
        for j, level in enumerate(LEVELS):
            start = [cell.name, f"{cell.n:,}", f"{level:.2f}"]
            rows.append(start + [shown(own[:, j]) for own in row.values()])
            plain = sizes["plain", 0][:, j]
            volumes.append(
                [*start, shown(plain)]
                + [shown(own[:, j] / plain) for key, own in sizes.items() if key[1]]
            )
    head = ["plain", "refits z=1", "refits z=1.645", "placebo z=1", "placebo z=1.645"]
    table("The worst coverage over θ", ["Case", "Pairs", "Level", *head], rows)
    table(
        "The volume: plain over that of the exact c, then conservative over plain",
        ["Case", "Pairs", "Level", *head],
        volumes,
    )

    rows = []
    for cell in cells:
        for j, level in enumerate(LEVELS):
            row = [cell.name, f"{cell.n:,}", f"{level:.2f}"]
            for kind in ("refits", *B_KINDS):
                raised = cell.plain + 1.645 * cell.se[kind]
                row.append(shown(cell.average(raised >= cell.exact)[:, j]))
            rows.append([*row, shown(cell.average(cell.plain >= cell.exact)[:, j])])
    head = ["refits", *B_KINDS, "z = 0"]
    for n in SIZES:
        group = [cell for cell in smooth if cell.n == n]
        if not group:
            continue
        row = ["mean of the smooth cells", f"{n:,}", ""]
        for z, kind in ((1.645, "refits"), *((1.645, own) for own in B_KINDS), (0, "refits")):
            above = [cell.average(cell.plain + z * cell.se[kind] >= cell.exact) for cell in group]
            row.append(shown(over_cells(above)))
        rows.append(row)
    table("The share of θ where ĉ + 1.645·se ≥ c", ["Case", "Pairs", "Level", *head], rows)

    rows = []
    for cell in cells:
        row = [cell.name, f"{cell.n:,}"]
        for count in (4, 8, 16):
            se = cell.refits[:, :count].std(axis=1, ddof=1)
            z = stats.t(count - 1).ppf(0.975)
            error = np.abs(cell.plain - cell.exact)
            row.append(shown(cell.average(error <= z * se).mean(axis=1)))
            row.append(shown(correlation(cell, se / cell.exact, error / cell.exact).mean(axis=1)))
        for own in (cell.plain, cell.refits.mean(axis=1)):
            square = cell.average((own / cell.exact - 1) ** 2).mean(axis=0)
            row.append(f"{np.sqrt(square.mean()):.3f}")
        rows.append(row)
    head = [f"{what}, {count}" for count in (4, 8, 16) for what in ("held", "correlation")]
    table(
        "Fewer refits, with the Student quantile, and the relative error of ĉ and of the mean of "
        "the refits",
        ["Case", "Pairs", *head, "error of ĉ", "error of the mean"],
        rows,
    )
    if check:
        return

    rows = []
    for cell in cells:
        flagged = np.stack([record["flagged_plain"] for record in cell.full])
        row = [cell.name, f"{cell.n:,}", f"{len(cell.full)}"]
        row += [str(sum(int(r[f"warned_{key}"]) for r in cell.full)) for key in ("plain", "raised")]
        deficit = np.stack(
            [
                LEVELS - ec.law_coverage(cell.model.law(cell.grid, statistic=cell.statistic), cut)
                for cut in cell.plain
            ]
        )
        # where the sets miss a level by more than 0.03
        missed = (deficit > 0.03).any(axis=2)
        above = (cell.plain + 1.645 * cell.se["refits"] < cell.exact).any(axis=2)
        for where in (missed & flagged, missed & ~flagged):
            row.append(f"{above[where].mean():.2f} of {where.sum()}" if where.any() else "none")
        rows.append(row)
    table(
        "The misfit check on ĉ and on ĉ + 1.645·se, and, of the grid points and sets where the "
        "coverage is over 0.03 below a level, the share where c exceeds ĉ + 1.645·se at a level",
        ["Case", "Pairs", "Sets", "Warned", "Warned, raised", "Flagged", "Not flagged"],
        rows,
    )

    rows = []
    for cell in cells:
        row = [cell.name, f"{cell.n:,}"]
        row += [f"{np.mean([r[f'm_{kind}'].mean() for r in cell.full]):.0f}" for kind in B_KINDS]
        keys = ("seconds_plain", "seconds_refits", "seconds_binomial")
        row += [f"{np.mean([r[key] for r in cell.full]):.1f}" for key in keys]
        rows.append(row)
    table(
        "m, mean over θ, levels and sets, and the CPU time in seconds",
        ["Case", "Pairs", *B_KINDS, "plain fit", "16 refits", "binomial without the placebo"],
        rows,
    )
    total = sum(float(record["seconds"]) for cell in cells for record in cell.raw)
    print(f"\nCPU time of the jobs: {total:.0f} s")


if __name__ == "__main__":
    main()
