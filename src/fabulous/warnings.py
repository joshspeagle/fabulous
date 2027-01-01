"""Warning classes of fabulous."""

__all__ = [
    "CalibrationWarning",
    "DataReuseWarning",
    "DiagnosticWarning",
    "FabulousWarning",
    "GridWarning",
    "SamplingWarning",
]


class FabulousWarning(UserWarning):
    """Base class of every warning that fabulous emits.

    Filter it to silence all of them at once. The page "Warnings" of the documentation explains
    each message.

    Examples
    --------
    >>> import warnings
    >>> import fabulous as fab
    >>> warnings.simplefilter("ignore", fab.FabulousWarning)
    """


class CalibrationWarning(FabulousWarning):
    """A calibrator may be inaccurate, or its sets longer than its model allows.

    The first from too small a budget, extrapolation, crossing, clipping or critical values
    that the calibration pairs contradict; the second from a posterior whose density leaves
    out a factor that varies with x (`LogPosterior`).

    Examples
    --------
    >>> import fabulous as fab
    >>> issubclass(fab.CalibrationWarning, fab.FabulousWarning)
    True
    """


class GridWarning(FabulousWarning):
    """A grid cannot represent a region: it touches the boundary, fills the grid or is too coarse.

    A pair such as ``(-4, 4)`` in place of a grid gives it too, since the pair is read as two
    values of θ.

    Examples
    --------
    >>> import fabulous as fab
    >>> issubclass(fab.GridWarning, fab.FabulousWarning)
    True
    """


class SamplingWarning(FabulousWarning):
    """The description of a sampled set is inaccurate: too few draws, cut off or not found.

    Given by `Calibrator.sample_sets`. It concerns the volume, the intervals and the members, and
    never the calibrated test that `SampledSets.contains` evaluates.

    Examples
    --------
    >>> import fabulous as fab
    >>> issubclass(fab.SamplingWarning, fab.FabulousWarning)
    True
    """


class DataReuseWarning(FabulousWarning):
    """Diagnostic parameters share rows with the parameters a calibrator was fitted on.

    Examples
    --------
    >>> import fabulous as fab
    >>> issubclass(fab.DataReuseWarning, fab.FabulousWarning)
    True
    """


class DiagnosticWarning(FabulousWarning):
    """A diagnostic cannot support its number: too few pairs or refits, or extrapolation.

    Examples
    --------
    >>> import fabulous as fab
    >>> issubclass(fab.DiagnosticWarning, fab.FabulousWarning)
    True
    """
