import contextlib
import functools
import inspect
import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from fabulous._arrays import (
    BoolArray,
    FloatArray,
    as_float64,
    as_rng,
    distinct_rows,
    positive_int,
    read_only,
    take,
    user_stacklevel,
)
from fabulous._sampled import SampledSets
from fabulous.calibration._base import AtLevels
from fabulous.calibration._ellipsoid import PILOT, Description, describe
from fabulous.calibration._extrapolation import Extrapolation
from fabulous.calibration._fitted import Fitted, Membership
from fabulous.calibration._inputs import Inputs, evaluate
from fabulous.grid import _as_box
from fabulous.models import as_posterior
from fabulous.statistics import Statistic
from fabulous.warnings import CalibrationWarning, SamplingWarning

# the start, a round of the search and a batch of draws need this many θ at least
_FEWEST_CALLS = 10_000


class _Unsearched(Extrapolation):
    # takes every θ as calibrated, without the search for its nearest calibration θ, which can
    # cost more than the statistic and the critical values together
    def __init__(self) -> None:
        pass

    def warn(self, theta: FloatArray, nuisance: FloatArray) -> BoolArray:
        return np.zeros(len(theta), dtype=bool)


class SampledMembership(Membership):
    # Membership in sets that hold no θ outside the support (p, 2). Without an rng, a randomized
    # statistic draws for each observation as it did when its sets were described, from the
    # observation's seed
    def __init__(
        self,
        fitted: Fitted,
        x: Any,
        batch_size: int | None,
        support: FloatArray,
        seeds: npt.NDArray[np.int64],
    ):
        super().__init__(fitted, x, batch_size, None)
        self.support, self.seeds = support, seeds

    def __getitem__(self, rows: Any) -> "SampledMembership":
        x, seeds = take(self.x, rows), self.seeds[rows]
        return SampledMembership(self.fitted, x, self.batch_size, self.support, seeds)

    def __call__(self, theta: FloatArray, levels: FloatArray, rng: Any) -> BoolArray:
        answer, rows = np.zeros((len(theta), len(levels)), dtype=bool), self._possible(theta)
        if not len(rows):
            return answer
        part, theta = self[rows], theta[rows]
        if rng is not None or not cast(Statistic, self.fitted.statistic).randomized:
            answer[rows] = Membership.__call__(part, theta, levels, rng)
        else:
            t = np.concatenate([part._statistic(i, theta[[i]]) for i in range(len(rows))])
            answer[rows] = self.fitted.accepts(t, theta, levels).T
        return answer

    def of(self, i: int, theta: FloatArray, level: FloatArray) -> BoolArray:
        # whether each θ (N, p) is in the set of observation i at the one level
        answer, rows = np.zeros(len(theta), dtype=bool), self._possible(theta)
        if len(rows):
            t, theta = self._statistic(i, theta[rows]), theta[rows]
            quick = replace(self.fitted, extrapolation=_Unsearched())
            inside = quick.accepts(t, theta, level)[0]
            # the calibrated range decides at an infinite statistic alone
            far = inside & np.isposinf(t)
            if far.any():
                nuisance = self.fitted.nuisance_points
                inside[far] = ~self.fitted.extrapolation.warn(theta[far], nuisance)
            answer[rows] = inside
        return answer

    def _possible(self, theta: FloatArray) -> npt.NDArray[np.intp]:
        inside = (theta >= self.support[:, 0]) & (theta <= self.support[:, 1])
        return np.flatnonzero(inside.all(axis=1))

    def _statistic(self, i: int, theta: FloatArray) -> FloatArray:
        # λ(xᵢ; θ) at each θ (N, p), with what depends on xᵢ alone computed once
        statistic, x = cast(Statistic, self.fitted.statistic), take(self.x, np.array([i]))
        try:
            values = evaluate(statistic.grid, theta, x, self.batch_size, int(self.seeds[i]))
        except ValueError as error:
            raise ValueError(
                f"the statistic of observation {i} failed at one of the θ around its set "
                f"({error}); if θ has bounds, pass them as support="
            ) from error
        return np.asarray(values[0])


def sample_sets(
    fitted: Fitted,
    x: Any,
    levels: FloatArray,
    *,
    error: Any,
    max_calls: Any,
    support: Any,
    start: Any,
    rng: Any,
    batch_size: int | None,
) -> SampledSets:
    inputs, n, k = fitted.inputs, len(x), len(levels)
    target = float(as_float64("error", error)) if np.ndim(error) == 0 else np.nan
    if not 0 < target < 1:
        raise ValueError(f"error must be a relative error in (0, 1), such as 0.02, got {error!r}")
    max_calls = positive_int("max_calls", max_calls)
    if max_calls < _FEWEST_CALLS:
        raise ValueError(f"max_calls must be at least {_FEWEST_CALLS}, got {max_calls}")
    bounds = _as_support(support, inputs.dim)
    source = _as_start(cast(Statistic, fitted.statistic), start, inputs, n)
    generators = as_rng("rng", rng).spawn(n)
    seeds = read_only(np.array([each.integers(2**63) for each in generators], dtype=np.int64))
    rule = fitted.membership(x, batch_size)
    membership = SampledMembership(fitted, rule.x, batch_size, bounds, seeds)
    if not isinstance(fitted.method, AtLevels):
        fitted.warn_budget(levels)
    described = []
    with warnings.catch_warnings():
        # most θ that the search tests are outside the sets, and many outside the calibration
        warnings.simplefilter("ignore", CalibrationWarning)
        for i, generator in enumerate(generators):
            draws = _draws(source, take(membership.x, np.array([i])), i, inputs.dim, generator)
            described += [
                describe(
                    functools.partial(membership.of, i, level=levels[[j]]),
                    draws,
                    target,
                    max_calls,
                    child,
                )
                for j, child in enumerate(generator.spawn(k))
            ]
    members = np.concatenate([each.members for each in described])
    _warn_of(described, target)
    if len(members):
        # and here the same warnings for the members alone, once for all the sets
        if isinstance(fitted.method, AtLevels):
            fitted.critical_values(members, levels)
        else:
            fitted.extrapolation.warn(members, fitted.nuisance_points)
    return SampledSets._trusted(
        levels,
        members,
        np.array([len(each.members) for each in described]).reshape(n, k),
        np.stack([each.intervals for each in described]).reshape(n, k, inputs.dim, 2),
        np.array([each.volume for each in described]).reshape(n, k),
        np.array([each.error for each in described]).reshape(n, k),
        np.array([each.calls for each in described]).reshape(n, k),
        inputs.labels,
        membership,
    )


def _warn_of(described: list[Description], target: float) -> None:
    found = [each for each in described if len(each.members)]
    missed, cut = len(described) - len(found), sum(each.edge for each in found)
    errors = np.array([each.error for each in found])
    large = errors > target
    if missed:
        warnings.warn(
            f"{missed} of {len(described)} sets were not found near the start, which does not "
            "show that they are empty; pass start, draws of θ or a posterior, where the set is",
            SamplingWarning,
            stacklevel=user_stacklevel(),
        )
    if large.any():
        warnings.warn(
            f"the volumes of {large.sum()} of {len(described)} sets have relative standard "
            f"errors up to {errors.max():.2g}, above the error {target:g} asked for, after "
            "max_calls tests of θ; raise max_calls, or accept the error",
            SamplingWarning,
            stacklevel=user_stacklevel(),
        )
    if cut:
        warnings.warn(
            f"{cut} of {len(described)} sets reach the edge of the region drawn from or lie partly "
            "beyond it, so their volumes and intervals may be too small; pass as start θ that the "
            "set accepts, drawn uniformly from a box wider than its intervals, or pass support if "
            "θ has bounds",
            SamplingWarning,
            stacklevel=user_stacklevel(),
        )


def _as_support(support: Any, p: int) -> FloatArray:
    if support is None:
        return np.tile([-np.inf, np.inf], (p, 1))
    box = _as_box("support", support)
    # a NaN fails the comparison, so it is refused too
    if box.shape != (p, 2) or not (box[:, 0] < box[:, 1]).all():
        raise ValueError(
            f"support must have shape ({p}, 2), a lower and a larger upper bound of each "
            f"parameter, got {support!r}"
        )
    return read_only(box)


def _as_start(statistic: Statistic, start: Any, inputs: Inputs, n: int) -> Any:
    # a posterior with `sample`, or draws of shape (1, s, p) for all observations or (n, s, p)
    p = inputs.dim
    if start is None:
        posterior = getattr(statistic, "posterior", None)
        if not hasattr(posterior, "sample"):
            raise TypeError(
                f"{type(statistic).__name__} holds no posterior to draw from, so sample_sets "
                "needs start, which says where to look for the sets: a posterior with "
                f"sample(n, x, *, rng), or draws of θ of shape (s, {p}) or (n, s, {p})"
            )
        return _sampler(posterior)
    if not (isinstance(start, Sequence) or hasattr(start, "__array__")):
        posterior = None
        with contextlib.suppress(TypeError):
            posterior = as_posterior(start)
        if not hasattr(posterior, "sample"):
            raise TypeError(
                "start must be a posterior with log_prob(theta, x) and sample(n, x, *, rng), or "
                f"draws of θ of shape (s, {p}) or (n, s, {p}), got {type(start).__name__}"
            )
        return _sampler(posterior)
    if np.ndim(start) <= 2:
        return _check_draws(inputs.parameters(start, "start"), "start")[None]
    draws = as_float64("start", start)
    if draws.ndim != 3 or draws.shape[0] != n or draws.shape[2] != p:
        raise ValueError(
            f"start must be draws of θ of shape (s, {p}), or ({n}, s, {p}) with the draws of "
            f"each observation, got {draws.shape}"
        )
    return np.stack([_check_draws(each, f"start[{i}]") for i, each in enumerate(draws)])


def _sampler(posterior: Any) -> Any:
    # a prior has a `sample` too, which takes no observation
    try:
        inspect.signature(posterior.sample).bind(PILOT, None, rng=None)
    except ValueError:  # a compiled function without a signature
        pass
    except TypeError as error:
        raise TypeError(
            f"the sample of {type(posterior).__name__} does not accept (n, x, *, rng), as a "
            "posterior's does; to start from a prior, pass draws of it, such as "
            "start=prior.sample(2000, rng=...)"
        ) from error
    return posterior


def _draws(source: Any, x: Any, i: int, p: int, rng: np.random.Generator) -> FloatArray:
    # where to start for observation i, of which x holds only that one
    if isinstance(source, np.ndarray):
        draws: FloatArray = source[i if len(source) > 1 else 0]
        if len(draws) <= PILOT:
            return draws
        draws = rng.choice(draws, PILOT, replace=False)
        return _check_draws(draws, "the draws chosen from start")
    draws = as_float64("start", source.sample(PILOT, x, rng=rng))
    if draws.shape != (1, PILOT, p):
        raise ValueError(
            f"the posterior's sample must return shape (1, {PILOT}, {p}) for one observation, "
            f"got {draws.shape}"
        )
    return _check_draws(draws[0], f"the posterior's draws for observation {i}")


def _check_draws(draws: FloatArray, name: str) -> FloatArray:
    if not np.isfinite(draws).all():
        raise ValueError(f"{name} must be finite, and it holds NaN or infinity")
    # enough to give the ellipsoid a shape
    fewest = 2 * draws.shape[1] + 1
    distinct = len(distinct_rows(draws)[0])
    if distinct < fewest:
        raise ValueError(f"{name} must hold at least {fewest} distinct draws of θ, got {distinct}")
    same = np.flatnonzero(np.ptp(draws, axis=0) == 0)
    if len(same):
        raise ValueError(
            f"{name} must vary in every parameter, and column {same[0]} holds one value"
        )
    return draws
