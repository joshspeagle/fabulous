from typing import Any

import numpy as np
from scipy import stats

from fabulous._arrays import BoolArray, FloatArray, as_levels, as_parameters
from fabulous._sampled import SampledSets
from fabulous.results import ConfidenceSets

# The confidence of the Clopper–Pearson intervals and the central probability of the
# bootstrap bands: two-sided 95%, the convention of a report read by eye (S11)
_BAND = 0.95

# the sets of fabulous, on a grid or sampled
Sets = ConfidenceSets | SampledSets


def _as_level(level: Any) -> float | None:
    if level is None:
        return None
    levels = as_levels("level", level)
    if levels.ndim:
        raise ValueError(f"level must be one number in (0, 1), got {level!r}")
    return float(levels)


def _inside(
    regions: Any, theta: FloatArray, level: float | None, rng: np.random.Generator
) -> tuple[BoolArray, float]:
    # the indicators 1{θᵢ ∈ R(xᵢ)} and their nominal level: of sets, decided at θᵢ itself
    # at one of their levels; otherwise given, with the level required
    if not isinstance(regions, Sets):
        if level is None:
            raise ValueError("level is required with indicators: the regions' nominal level")
        return _indicators(regions, (len(theta),)), level
    sets = _single(regions, theta, level)
    return sets.contains(theta, rng=rng)[:, 0], float(sets.levels[0])


def _single(sets: Sets, theta: FloatArray, level: float | None) -> Sets:
    # the sets at the level of that value, or at their only one, after checking that θ
    # has one row per set and the sets' dimension
    as_parameters("theta", theta, dim=sets._dim)
    if len(sets) != len(theta):
        raise ValueError(f"theta must have one row per set, {len(sets)}, got {len(theta)}")
    return sets._one_level(level)


def _parameter_names(regions: Any) -> tuple[str, ...] | None:
    # the names of θ's columns, which sets can carry
    return regions._names() if isinstance(regions, Sets) else None


def _volumes(sets: Sets) -> FloatArray:
    # of sets of one level
    volumes = sets.volume[:, 0]
    missed = int(np.isnan(volumes).sum())
    if missed:
        # the mean over the others would leave out the sets that are empty or hard to find
        raise ValueError(
            f"{missed} of {len(volumes)} sampled sets were not found, so their volumes are NaN and "
            "the expected volume is unknown; pass start to sample_sets where these sets are, or "
            "pass the volumes with 0 for each set known to be empty"
        )
    return volumes


def _indicators(value: Any, shape: tuple[int, ...]) -> BoolArray:
    # one row per pair, and with a second axis one column per level
    array = np.asarray(value)
    if array.dtype != bool or array.shape != shape:
        raise ValueError(
            f"indicators must be bool of shape {shape}, one row per pair, got dtype "
            f"{array.dtype} and shape {array.shape}"
        )
    return array


def _clopper_pearson(
    hits: Any, count: Any, tail: float = (1 - _BAND) / 2
) -> tuple[FloatArray, FloatArray]:
    # the two-sided exact interval for a binomial proportion, with at most `tail` beyond each
    # end; NaN where count is 0
    hits, count = np.asarray(hits, np.float64), np.asarray(count, np.float64)
    with np.errstate(invalid="ignore"):
        lower = np.where(hits > 0, stats.beta.ppf(tail, hits, count - hits + 1), 0.0)
        upper = np.where(hits < count, stats.beta.ppf(1 - tail, hits + 1, count - hits), 1.0)
    empty = count == 0
    return np.where(empty, np.nan, lower), np.where(empty, np.nan, upper)
