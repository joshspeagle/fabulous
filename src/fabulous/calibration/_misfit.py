import copy
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import sparse, stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    blocks,
    miscoverage,
    symbols,
    user_stacklevel,
)
from fabulous.calibration._base import AtLevels
from fabulous.calibration._fitted import Fitted
from fabulous.calibration._pvalue import PValue
from fabulous.results import _above
from fabulous.warnings import CalibrationWarning

# The misfit warning (spec §7.8, DECISIONS #204). Under exact cutoffs, a pair's statistic
# lies beyond the cutoff at its θ with probability α, or less where the statistic has
# atoms, so the number beyond among k neighboring pairs is at most Binomial(k, α). The
# smallest binomial tail probability over the neighborhoods and levels is compared with its
# law under exact cutoffs, simulated on the same neighborhoods: at most 5% of such fits warn
_FALSE_ALARM = 0.05
# with 199 replicates, the 10 smallest of 200 values are exactly 5%
_REPLICATES = 199
# a neighborhood holds 100 pairs. Beyond 10,000 pairs, 1% of the pairs are counted too, up
# to 1,000, which finds a smaller excess over a range of θ that wide
_NEIGHBORS, _SHARE, _MOST_NEIGHBORS = 100, 0.01, 1_000
# the most θᵢ whose neighborhoods are counted
_CENTERS = 5_000
# the most values of a discrete statistic to compare with at each θᵢ. With fewer values,
# fewer statistics count as beyond the cutoff, never more
_ATOMS = 1_000
# the level checked for a "pvalue" calibrator without levels, and the most levels checked,
# evenly spaced among those given
_LEVEL, _LEVELS = 0.9, 10


@dataclass(frozen=True, eq=False)
class Misfit:
    # the calibration pairs around m of the θᵢ against the learned cutoffs, in the form that
    # a plot of the critical value with its flagged θ needs (#112)
    theta: FloatArray  # (m, d)
    levels: FloatArray  # (k,)
    neighbors: npt.NDArray[np.intp]  # the sizes of the neighborhoods, (s,)
    # how many of the nearest pairs lie beyond the cutoffs, (s, m, k)
    counts: npt.NDArray[np.intp]
    # whether that is more than exact cutoffs explain, (s, m, k)
    excess: BoolArray
    # the size, θ and level, by index, of the smallest tail probability, the index of each
    # pair of its neighborhood, and the range of their θ, (d, 2)
    worst: tuple[int, int, int]
    around: npt.NDArray[np.intp]
    bounds: FloatArray
    # the ranges of the θ of the f neighborhoods with an excess at any level, (f, d, 2)
    ranges: FloatArray

    @classmethod
    def from_pairs(
        cls,
        theta: FloatArray,
        beyond: BoolArray,
        levels: FloatArray,
        rng: np.random.Generator,
        missed: Callable[[npt.NDArray[np.intp]], BoolArray] | None = None,
    ) -> "Misfit":
        # beyond (n, k): whether each pair counts at each level. missed gives, for the pairs
        # at some rows, whether they still count by a second and costly test. A pair can only
        # stop counting, so it is applied where the first count shows an excess
        #
        # in a random order, so that the first pairs are a sample of all, and which of the
        # pairs at one θ are neighbors does not depend on their statistics
        order = rng.permutation(len(theta))
        theta, beyond = theta[order], beyond[order]
        n, m, alpha = len(theta), min(len(theta), _CENTERS), miscoverage(levels)
        sizes = np.unique(np.clip([0, int(_SHARE * n)], _NEIGHBORS, _MOST_NEIGHBORS).clip(max=n))
        z = StandardScaler().fit_transform(theta)
        nearest = NearestNeighbors().fit(z)
        # for each size, the matrix (m, n) whose rows add up the values of the nearest pairs
        near = [nearest.kneighbors_graph(z[:m], size).astype(np.float32) for size in sizes]
        limit = _limit(near, sizes, alpha, rng)
        counts, tails = _count(near, sizes, beyond, alpha)
        if missed is not None and (tails < limit).any():
            flagged = (tails < limit).any(axis=2)
            pairs = [rows[own].indices for rows, own in zip(near, flagged, strict=True)]
            rows = np.unique(np.concatenate(pairs))
            rows = rows[beyond[rows].any(axis=1)]
            beyond[rows] &= missed(order[rows])
            counts, tails = _count(near, sizes, beyond, alpha)
        s, i, j = np.unravel_index(tails.argmin(), tails.shape)
        around = near[s][[i]].indices
        excess = tails < limit
        ranges = []
        for rows, size, own in zip(near, sizes, excess.any(axis=2), strict=True):
            pairs = theta[rows[own].indices].reshape(-1, size, theta.shape[1])
            ranges.append(np.stack([pairs.min(axis=1), pairs.max(axis=1)], axis=2))
        return cls(
            theta=theta[:m],
            levels=levels,
            neighbors=sizes,
            counts=counts,
            excess=excess,
            worst=(int(s), int(i), int(j)),
            around=order[around],
            bounds=np.column_stack([theta[around].min(axis=0), theta[around].max(axis=0)]),
            ranges=np.concatenate(ranges),
        )

    def warn(self, fitted: Fitted, t: FloatArray, estimator: Any) -> None:
        if not self.excess.any():
            return
        s, _, j = self.worst
        size, level, dim = self.neighbors[s], self.levels[j], len(self.bounds)
        share, alpha = self.counts[self.worst] / size, miscoverage(level)
        p = fitted.inputs.dim
        names = fitted.inputs.names or (*symbols("θ", p), *symbols("ν", dim - p))
        ranges = ", ".join(
            _range(name, low, high)
            for name, (low, high) in zip(names[:dim], self.bounds.tolist(), strict=True)
        )
        infinite = np.isposinf(t[self.around]).mean()
        # more than α of the pairs, and most of those counted
        if infinite > max(alpha, share / 2):
            remedy = (
                f"{infinite:.0%} have an infinite statistic, which the sets exclude, so "
                "neither more pairs nor another estimator removes the excess"
            )
        else:
            remedy = (
                "simulate more pairs there, and if the excess remains, also give an estimator "
                "that follows sharper changes in θ"
            )
            boosting, call = (
                (HistGradientBoostingClassifier, f"boosting_monotone({dim})")
                if isinstance(fitted.method, PValue)
                else (HistGradientBoostingRegressor, "boosting_quantile()")
            )
            if not isinstance(estimator, boosting):
                remedy += f", such as {call}"
        warnings.warn(
            f"the critical values are too low at some θ, where the sets can under-cover: of the "
            f"{size} neighboring calibration pairs with {ranges}, {share:.0%} have a statistic "
            f"above the critical value of level {level:g}, where {100 * alpha:.3g}% should (the "
            f"largest excess; {self.excess.any(axis=(0, 2)).mean():.1%} of the calibration θ "
            f"have one); {remedy}",
            CalibrationWarning,
            stacklevel=user_stacklevel(),
        )


def check_pairs(
    fitted: Fitted,
    theta: FloatArray,
    t: FloatArray,
    levels: FloatArray | None,
    rng: np.random.Generator,
) -> Misfit | None:
    # tᵢ (n,) at θ (n, d), of the interest and then the nuisance parameters. None for the split
    # conformal methods: their cutoff is one for all θ, or one for each cell, and holds on
    # average over those θ alone
    method = fitted.method
    if not isinstance(method, AtLevels | PValue):
        return None
    if levels is None:
        levels = np.array([_LEVEL])
    levels = levels[np.unique(np.linspace(0, len(levels) - 1, _LEVELS).astype(np.intp))]
    # what the sets change of the comparison at (θᵢ, νᵢ): the maximum over ν and the place of
    # the cutoff among the values of a discrete statistic
    atoms = None if fitted.atoms is None else fitted.atoms.thinned(_ATOMS)
    sets = replace(fitted, atoms=atoms)

    def missed(rows: npt.NDArray[np.intp]) -> BoolArray:
        return ~sets.accepts(t[rows], theta[rows, : fitted.inputs.dim], levels).T

    with warnings.catch_warnings():
        # the warnings of critical values and p-values are left to inference
        warnings.simplefilter("ignore", CalibrationWarning)
        if isinstance(method, AtLevels):
            beyond = t[:, None] > method.critical_values(theta, levels)
        else:
            beyond = ~_above(method.pvalues(t, theta), levels).T
        return Misfit.from_pairs(
            theta,
            beyond,
            levels,
            # seeded from a copy of the generator, so that the caller's keeps its state
            np.random.default_rng(copy.deepcopy(rng).integers(2**63)),
            missed if atoms is not None or fitted.nuisance_points.shape[1] else None,
        )


def _count(
    near: list[sparse.csr_matrix], sizes: npt.NDArray[np.intp], beyond: BoolArray, alpha: FloatArray
) -> tuple[npt.NDArray[np.intp], FloatArray]:
    # how many pairs of each neighborhood count, and P(Binomial(size, α) ≥ count), (s, m, k)
    counts = np.stack([rows @ beyond.astype(np.float32) for rows in near]).astype(np.intp)
    return counts, stats.binom.sf(counts - 1, sizes[:, None, None], alpha)


def _limit(
    near: list[sparse.csr_matrix],
    sizes: npt.NDArray[np.intp],
    alpha: FloatArray,
    rng: np.random.Generator,
) -> float:
    # what the smallest probability of _count falls below in at most 5% of fits with exact
    # cutoffs: of the 200 values, this fit's and the replicates', at most 5% are smaller
    n, smallest = near[0].shape[1], np.empty(_REPLICATES)
    for block in blocks(_REPLICATES, n):
        draws = rng.random((n, len(smallest[block])))
        largest = np.array(
            [[(rows @ (draws < a).astype(np.float32)).max(axis=0) for a in alpha] for rows in near],
            np.float64,
        )
        tails = stats.binom.sf(largest - 1, sizes[:, None, None], alpha[:, None])
        smallest[block] = tails.min(axis=(0, 1))
    return float(np.sort(smallest)[round(_FALSE_ALARM * (_REPLICATES + 1)) - 1])


def _range(name: str, low: float, high: float) -> str:
    if low == high:
        return f"{name} = {low}"
    # three digits of the width
    size, width = np.floor(np.log10([max(abs(low), abs(high)), high - low])).astype(int)
    digits = size - width + 3
    return f"{name} in [{low:.{digits}g}, {high:.{digits}g}]"
