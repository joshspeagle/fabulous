import numpy as np
import numpy.typing as npt
from scipy import stats

from fabulous._arrays import BoolArray, FloatArray, miscoverage
from fabulous.diagnostics._regions import _BAND

# pairs in each cell and how many of them are covered
_Counts = tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]
# What the smallest cells must be able to show: a region that misses this many times as often
# as its level allows, found at least as often as not (DECISIONS #232)
_MISSES = 3
_POWER = 0.5


def _cell_counts(theta: FloatArray, indicators: BoolArray, level: float) -> _Counts:
    # the pairs and the covered pairs in cells of θ at every scale: all of θ, then halves,
    # quarters and so on at medians, of each parameter alone and, with several, of all of them
    # in turn. The cells depend on θ alone, on which the validity of the test rests
    n, d = theta.shape
    families = [[j] for j in range(d)] + ([list(range(d))] if d > 1 else [])
    sizes, hits = [np.array([n])], [np.array([indicators.sum()])]
    scales = _scales(n, len(families), level)
    for columns in families:
        cell, size = np.zeros(n, dtype=np.int64), sizes[0]
        for scale in range(scales):
            cell = _halved(cell, theta[:, columns[scale % len(columns)]])
            whole, size = np.repeat(size, 2), np.bincount(cell, minlength=2 * len(size))
            # a cell of equal values has no halves, and is counted once
            new = (size > 0) & (size < whole)
            sizes.append(size[new])
            hits.append(np.bincount(cell[indicators], minlength=len(size))[new])
    return np.concatenate(sizes).astype(np.int64), np.concatenate(hits).astype(np.int64)


def _halved(cell: npt.NDArray[np.int64], column: FloatArray) -> npt.NDArray[np.int64]:
    # cell i becomes 2i below its median of the column and 2i + 1 from it on. Pairs of equal
    # values stay together, so a median that is the least value goes to the lower half
    order = np.lexsort((column, cell))
    values, ordered = column[order], cell[order]
    first = np.flatnonzero(np.diff(ordered, prepend=-1))
    middle = first + np.diff(first, append=len(cell)) // 2
    median, least = np.empty((2, ordered[-1] + 1))
    median[ordered[first]], least[ordered[first]] = values[middle], values[first]
    upper = (column > median[cell]) | ((column == median[cell]) & (column > least[cell]))
    return np.asarray(2 * cell + upper, np.int64)


def _scales(n: int, families: int, level: float) -> int:
    # how often to halve n pairs: as long as the smallest cells, corrected for the number of
    # all cells, find a miss rate of _MISSES times nominal with probability _POWER
    coverage = max(1 - _MISSES * float(miscoverage(level)), 0.0)
    scales = 0
    while True:
        cells = 1 + families * (2 ** (scales + 2) - 2)
        size = n >> (scales + 1)
        # the test rejects below the quantile
        rejected = stats.binom.ppf(miscoverage(_BAND) / cells, size, level) - 1
        if not stats.binom.cdf(rejected, size, coverage) >= _POWER:
            return scales
        scales += 1


def _smallest_pvalue(counts: _Counts, level: float) -> float:
    # each cell's P(Bin(size, level) ≤ covered), by the union bound over the cells
    size, covered = counts
    return float(min(1.0, len(size) * stats.binom.cdf(covered, size, level).min()))
