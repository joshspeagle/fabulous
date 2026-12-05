"""Warning classes of fabulous."""

__all__ = ["CalibrationWarning", "DataReuseWarning", "FabulousWarning", "GridWarning"]


class FabulousWarning(UserWarning):
    """Base class of every warning that fabulous emits.

    Filter it to silence all of them at once.

    Examples
    --------
    >>> import warnings
    >>> import fabulous as fab
    >>> warnings.simplefilter("ignore", fab.FabulousWarning)
    """


class CalibrationWarning(FabulousWarning):
    """A calibrator may be inaccurate: too small a budget, extrapolation, crossing or clipping.

    Examples
    --------
    >>> import fabulous as fab
    >>> issubclass(fab.CalibrationWarning, fab.FabulousWarning)
    True
    """


class GridWarning(FabulousWarning):
    """A grid cannot represent a set: it touches the boundary, fills the grid or is too coarse.

    Examples
    --------
    >>> import fabulous as fab
    >>> issubclass(fab.GridWarning, fab.FabulousWarning)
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
