from typing import Any

import numpy as np
import numpy.typing as npt

from fabulous._arrays import BoolArray, FloatArray, as_levels, read_only, symbols
from fabulous._files import pack_names, unpack_names
from fabulous._sets import MembershipRule, SetsAtLevels
from fabulous._tables import Column, data_frame
from fabulous.grid import Grid, _check_names

# the members of a set that a plot shows, which fill its outline up to 4 parameters. A corner of
# 4 parameters and 3 levels then takes about 1.5 s
_SHOWN = 3_000


class SampledSets(SetsAtLevels):
    """Confidence sets of n observations at k levels, as points drawn uniformly from each.

    Made by `Calibrator.sample_sets`, which needs no grid. The members of a set are those of
    uniform draws in an ellipsoid around it. Their number gives the volume, and a search that
    starts from them gives the intervals. `contains` evaluates the calibrated test at the θ
    given, so its answer does not depend on the draws.

    The volume and the intervals have these limits:

    - The ends of an interval are members of the set that the search found. The interval is
      never longer than the projection of the set, and it can be shorter.
    - A piece of the set far from where the search started can be missed, and nothing shows it.
    - The ellipsoid can cut off the ends of a strongly curved set or of one with thin tails.
      Where the search for the intervals finds members well outside the ellipsoid, a
      `SamplingWarning` says so. A small cut can stay unnoticed.
    - ``volume_error`` is the error of the draws alone. It includes neither a missed part nor
      the error of the calibration.

    There is no ``empty``, as `ConfidenceSets` has. Where ``found`` is False the draws held
    fewer than 2p + 1 members, and the set can still have some elsewhere.

    Attributes
    ----------
    levels : ndarray, shape (k,)
    found : ndarray of bool, shape (n, k)
        Whether each set was found.
    volume : ndarray, shape (n, k)
        The estimated volume of each set, NaN where it was not found.
    volume_error : ndarray, shape (n, k)
        The relative standard error of the volume, √((1 − f) / s) for s members that are a
        share f of the draws; NaN where the set was not found.
    calls : ndarray of int, shape (n, k)
        How many θ were tested for each set.
    names : tuple of str or None
        The names of the parameters of interest of the calibration, if it had any.

    Examples
    --------
    >>> import fabulous as fab
    >>> model = fab.examples.GaussianMean()
    >>> theta = model.prior.sample(4000, rng=0)
    >>> x = model.simulate(theta, rng=1)
    >>> calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
    >>> sets = calibrator.fit(theta, x).sample_sets([[0.0], [1.0]], rng=3)
    >>> sets
    SampledSets(n=2, levels=[0.9], dim=1)
    >>> sets.found
    array([[ True],
           [ True]])
    >>> bool((sets.volume_error < 0.02).all())
    True
    """

    _sampled = True

    levels: FloatArray
    found: BoolArray
    volume: FloatArray
    volume_error: FloatArray
    calls: npt.NDArray[np.int64]
    names: tuple[str, ...] | None
    # the members (S, p) of all the sets, ordered by observation and then by level, and the
    # number of them in each set, (n, k)
    _members: FloatArray
    _counts: npt.NDArray[np.int64]
    _intervals: FloatArray

    def __init__(self) -> None:
        raise TypeError("SampledSets are made by Calibrator.sample_sets, or read by fabulous.load")

    @classmethod
    def _trusted(
        cls,
        levels: FloatArray,
        members: FloatArray,
        counts: npt.NDArray[np.int64],
        intervals: FloatArray,
        volume: FloatArray,
        volume_error: FloatArray,
        calls: npt.NDArray[np.int64],
        names: tuple[str, ...] | None,
        membership: MembershipRule | None,
    ) -> "SampledSets":
        # from arrays that the new sets own
        sets = cls.__new__(cls)
        sets.levels, sets._members = read_only(levels), read_only(members)
        sets._counts, sets._intervals = read_only(counts), read_only(intervals)
        sets.volume, sets.volume_error = read_only(volume), read_only(volume_error)
        sets.found, sets.calls = read_only(np.asarray(counts > 0)), read_only(calls)
        sets.names, sets._membership = names, membership
        return sets

    def intervals(self) -> FloatArray:
        """The range of each set on each axis, shape (n, k, p, 2).

        The ends are coordinates of members of the set, which a search finds that starts from
        the sampled members and moves outward. So each interval is inside the exact projection
        of the set. In tests on Gaussian models the ends were short by 0.03% of the length on
        average with 5 parameters, and by 0.7% with 10. With 5 parameters and strongly curved
        sets it was 5% on average and 53% at worst. A set that was not found gives NaN.

        Returns
        -------
        ndarray, shape (n, k, p, 2)
            The lower and upper end on each axis.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean(2)
        >>> theta = model.prior.sample(4000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(model.posterior, levels=0.5, random_state=2)
        >>> sets = calibrator.fit(theta, x).sample_sets([[0.0, 1.0]], rng=3)
        >>> sets.intervals().shape
        (1, 1, 2, 2)
        """
        return self._intervals.copy()

    def points(self, i: int, level: float) -> FloatArray:
        """The sampled members of the set of observation i at a level.

        They are independent and uniform on the part of the set inside the ellipsoid, so they
        show its shape in a corner plot. They are not draws from a posterior.

        Parameters
        ----------
        i : int
            The observation's index.
        level : float
            One of the sets' levels.

        Returns
        -------
        ndarray, shape (s, p)
            The s members; s = 0 for a set that was not found.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean(2)
        >>> theta = model.prior.sample(4000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(model.posterior, levels=0.5, random_state=2)
        >>> sets = calibrator.fit(theta, x).sample_sets([[0.0, 1.0]], rng=3)
        >>> members = sets.points(0, 0.5)
        >>> members.shape[1]
        2
        >>> bool(calibrator.contains(members[:1], [[0.0, 1.0]])[0])
        True
        """
        return self._of(range(len(self))[i], self._level_index(level)).copy()

    def to_frame(self) -> Any:
        """The sampled members as a table with one row for each member of each set.

        The columns are ``observation``, ``level``, and one for each parameter, with its
        name or θ (θ1, θ2, … for several). ``observation`` is the index i in these sets, from
        0. The sets of two levels are sampled apart, so they share no member. A set that was
        not found has no row. The rows are ordered by observation, then level.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ImportError
            Without pandas, which fabulous does not install.

        Examples
        --------
        >>> import fabulous as fab
        >>> model = fab.examples.GaussianMean()
        >>> theta = model.prior.sample(4000, rng=0)
        >>> x = model.simulate(theta, rng=1)
        >>> calibrator = fab.Calibrator(model.posterior, levels=0.9, random_state=2)
        >>> sets = calibrator.fit(theta, x).sample_sets([[0.0], [1.0]], rng=3)
        >>> sets.to_frame().columns.tolist()
        ['observation', 'level', 'θ']
        """
        n, k = self._counts.shape
        names = self.names or symbols("θ", self._dim)
        counts = self._counts.ravel()
        return data_frame(
            [
                ("observation", np.repeat(np.repeat(np.arange(n), k), counts)),
                ("level", np.repeat(np.tile(self.levels, n), counts)),
                *(
                    (name, column.copy())
                    for name, column in zip(names, self._members.T, strict=True)
                ),
            ],
            copy=False,
        )

    def _of(self, i: int, column: int) -> FloatArray:
        # the members of one set, a view
        place = i * len(self.levels) + column
        counts = self._counts.ravel()
        first = int(counts[:place].sum())
        return self._members[first : first + counts[place]]

    def _subset(self, rows: Any, columns: Any) -> "SampledSets":
        kept_rows = np.arange(len(self)) if rows is None else rows
        kept_columns = np.arange(len(self.levels))[columns]
        taken = [self._of(i, j) for i in kept_rows.tolist() for j in kept_columns.tolist()]
        membership = self._membership
        if rows is not None and membership is not None:
            membership = membership[rows]
        index = np.ix_(kept_rows, kept_columns)
        return SampledSets._trusted(
            self.levels[kept_columns],
            np.concatenate([self._members[:0], *taken]),
            self._counts[index],
            self._intervals[index],
            self.volume[index],
            self.volume_error[index],
            self.calls[index],
            self.names,
            membership,
        )

    @property
    def _dim(self) -> int:
        return int(self._members.shape[1])

    def _names(self) -> tuple[str, ...] | None:
        return self.names

    def _projections(self) -> FloatArray:
        return self._intervals

    def _sizes(self) -> list[Column]:
        return [("volume", self.volume), ("relative error", self.volume_error)]

    def _drawn(self, i: int) -> tuple[Grid, BoolArray, Any]:
        k = len(self.levels)
        members = [self._of(i, j)[:_SHOWN] for j in range(k)]
        level = np.repeat(np.arange(k), [len(each) for each in members])
        points = np.concatenate(members)
        if not len(points):
            # without a set there is no range to show, and a grid needs a point
            points, level = np.zeros((1, points.shape[1])), np.array([-1])
        # members of one level are in the sets of the higher ones too
        depth = (self.levels >= self.levels[:, None]).sum(axis=1)[level] * (level >= 0)
        return Grid(points, names=self.names), level == np.arange(k)[:, None], depth

    def _pack(self) -> dict[str, Any]:
        return {
            "levels": self.levels,
            "members": self._members,
            "counts": self._counts,
            "intervals": self._intervals,
            "volume": self.volume,
            "volume_error": self.volume_error,
            "calls": self.calls,
            **pack_names(self.names),
        }

    @classmethod
    def _unpack(cls, arrays: dict[str, Any]) -> "SampledSets":
        levels = np.atleast_1d(as_levels("levels", arrays["levels"])).copy()
        members, counts, calls = arrays["members"], arrays["counts"], arrays["calls"]
        if members.ndim != 2 or counts.ndim != 2 or counts.shape[1] != len(levels):
            raise ValueError("the members and their counts do not fit the levels")
        if (counts < 0).any() or counts.sum() != len(members):
            raise ValueError("the counts are not those of the members")
        values = {name: arrays[name] for name in ("volume", "volume_error", "intervals")}
        shapes = (counts.shape, counts.shape, (*counts.shape, members.shape[1], 2))
        if calls.shape != counts.shape or [v.shape for v in values.values()] != list(shapes):
            raise ValueError("the volumes, intervals and calls do not fit the levels")
        names = _check_names(unpack_names(arrays), members.shape[1])
        return cls._trusted(
            levels,
            members,
            counts,
            values["intervals"],
            values["volume"],
            values["volume_error"],
            calls,
            names,
            None,
        )

    def __len__(self) -> int:
        return len(self._counts)

    def __repr__(self) -> str:
        levels = ", ".join(f"{level:g}" for level in self.levels)
        names = "" if self.names is None else f", names={list(self.names)}"
        return f"SampledSets(n={len(self)}, levels=[{levels}], dim={self._dim}{names})"
