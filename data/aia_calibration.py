"""Local ITI AIA calibration tables, with a bundled snapshot for fresh installs."""

from contextlib import contextmanager
from importlib.resources import files
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)
_CHANNELS = ["0094", "0131", "0171", "0193", "0211", "0304", "0335"]
_SECONDS_PER_YEAR = 365.25 * 86400


def _check_table(table):
    """Reject a table with unusable dates, row indices, or correction factors."""
    factors = table[_CHANNELS].to_numpy(dtype=float)
    if (table.empty or not pd.api.types.is_integer_dtype(table.index.dtype)
            or not table.index.equals(pd.RangeIndex(len(table)))
            or not pd.api.types.is_datetime64_dtype(table["DATE"])
            or table["DATE"].isna().any()
            or not np.isfinite(factors).all() or (factors <= 0).any()):
        raise ValueError("Invalid ITI AIA calibration dates, row indices, or correction factors")
    return table


def _read_table(source):
    """Read ITI's CSV format and reject unusable dates or correction factors."""
    return _check_table(pd.read_csv(source, parse_dates=["DATE"], date_format="ISO8601", index_col=0))


def get_auto_calibration_table():
    """Use a valid ITI cache, otherwise the packaged table, without downloading.

    Reading the existing cache preserves calibration for established installs.
    The fallback needs neither a network connection nor a writable home folder.
    ITI still selects the nearest dated row when applying the corrections.
    """
    cache = Path.home() / ".iti" / "sdo_autocal_table.csv"
    try:
        return _read_table(cache)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Cannot use ITI AIA calibration cache %s; using packaged table: %s", cache, exc)

    resource = files("data").joinpath("calibration").joinpath("sdo_autocal_table.csv")
    with resource.open("rb") as stream:
        return _read_table(stream)


def fit_degradation_rates(table, *, fit_years=3.0):
    """Fit each channel's recent trend in the correction factor.

    Fits ``log(factor)`` against time over the last ``fit_years`` of the table
    with a straight line, so each rate is a constant fractional change per
    year. A negative rate means the channel is still losing sensitivity.

    Parameters
    ----------
    table : pandas.DataFrame
        ITI-format table, for example from :func:`get_auto_calibration_table`.
    fit_years : float, default 3.0
        Length of the trailing window used for the fit, in years.

    Returns
    -------
    pandas.Series
        Log-space rate per year, indexed by channel (``"0094"`` ...).
        ``numpy.expm1(rate)`` is the fractional change per year.
    """
    _check_table(table)
    if not fit_years > 0:
        raise ValueError("fit_years must be positive")
    if not table["DATE"].is_monotonic_increasing:
        raise ValueError("Calibration table dates must be in increasing order")
    years = (table["DATE"] - table["DATE"].iloc[-1]).dt.total_seconds() / _SECONDS_PER_YEAR
    window = (years >= -fit_years).to_numpy()
    if window.sum() < 2:
        raise ValueError(f"Need at least two table rows in the last {fit_years} years to fit a trend")
    x = years.to_numpy()[window]
    return pd.Series(
        {ch: np.polyfit(x, np.log(table[ch].to_numpy(dtype=float)[window]), 1)[0] for ch in _CHANNELS},
        name="log_rate_per_year",
    )


def extrapolate_calibration_table(table, until="2026-12-31", *, fit_years=3.0, rate_scale=1.0,
                                  allow_recovery=False, freq="7D"):
    """Extend a calibration table past its last row, for degradation experiments.

    ITI corrects each frame with the nearest dated row, so every observation
    after the table ends (2020-07-08 for the bundled snapshot) is divided by
    the final row and any later degradation goes uncorrected. This continues
    each channel from its final factor at the rate from
    :func:`fit_degradation_rates`, adding a row every ``freq`` until the
    table reaches ``until``.

    This is an extrapolation of a noisy trend, not a measured calibration.
    The model was trained with the unextended table, so use it to test how
    sensitive predictions are to degradation, not as a new default.

    Parameters
    ----------
    table : pandas.DataFrame
        ITI-format table, for example from :func:`get_auto_calibration_table`.
    until : str or datetime-like, default "2026-12-31"
        Date the new rows must reach. The last row lands on or just after it.
    fit_years : float, default 3.0
        Trailing window used to fit each channel's trend, in years.
    rate_scale : float, default 1.0
        Multiplies every fitted rate. ``0`` reproduces ITI's endpoint
        behaviour, ``2`` doubles the extrapolated degradation.
    allow_recovery : bool, default False
        If False, a channel whose factor rose over the fit window is held at
        its final value, so the extension only adds degradation correction.
        If True, rising channels keep rising, which dims their corrected
        images (94 Å rises over 2017-2020 in the bundled table).
    freq : str or pandas.Timedelta, default "7D"
        Spacing of the new rows. With weekly rows, ITI's nearest-row lookup is
        never more than 3.5 days from an observation.

    Returns
    -------
    pandas.DataFrame
        The original rows unchanged, followed by the new rows, with a fresh
        ``RangeIndex``. It passes the same checks as the packaged table.
    """
    if not np.isfinite(rate_scale):
        raise ValueError("rate_scale must be finite")
    step = pd.Timedelta(freq)
    if step <= pd.Timedelta(0):
        raise ValueError("freq must be positive")
    rates = fit_degradation_rates(table, fit_years=fit_years) * rate_scale
    if not allow_recovery:
        rates = rates.clip(upper=0.0)

    last = table.iloc[-1]
    start = last["DATE"]
    n_rows = math.ceil((pd.Timestamp(until) - start) / step)
    if n_rows <= 0:
        return table.copy()
    dates = pd.date_range(start + step, periods=n_rows, freq=step)
    elapsed = (dates - start).total_seconds().to_numpy() / _SECONDS_PER_YEAR
    factors = last[_CHANNELS].to_numpy(dtype=float) * np.exp(np.outer(elapsed, rates[_CHANNELS].to_numpy()))
    extension = pd.DataFrame(factors, columns=_CHANNELS)
    extension.insert(0, "DATE", dates)
    return _check_table(pd.concat([table[["DATE", *_CHANNELS]], extension], ignore_index=True))


@contextmanager
def use_calibration_table(table):
    """Make AIA preprocessing use ``table`` inside a ``with`` block.

    ITI's ``AIAPrepEditor`` loads its table when it's created, and FOXES
    creates new ones for every frame it processes. So everything processed
    inside the block uses ``table``: ``ObservationFetcher.fetch``,
    ``AIAProcessor.process_files``, and ``fetch_range``. ``fetch_range`` is
    lazy, so finish looping over it (or predicting on it) inside the block.
    The usual table comes back when the block exits, even after an error::

        with use_calibration_table(extrapolate_calibration_table(get_auto_calibration_table())):
            observation = fetcher.fetch("2024-10-03T12:00:00")
    """
    # Importing convert_aia installs FOXES' table loader on ITI. Do it first, or
    # a first import inside the block would replace the override.
    import data.convert_aia  # noqa: F401
    from itipy.data import editor as iti_editor

    _check_table(table)
    previous = iti_editor.get_auto_calibration_table
    iti_editor.get_auto_calibration_table = lambda: table.copy()
    try:
        yield table
    finally:
        iti_editor.get_auto_calibration_table = previous
