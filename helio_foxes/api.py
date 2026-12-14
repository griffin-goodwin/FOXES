"""Fetch AIA, HARP, and GOES SXR observations and predict solar X-ray flux.

The API is a short pipeline, and this module is laid out in the same order:

1. Get data. :class:`ObservationFetcher` downloads and processes AIA, HARP,
   and GOES data and returns an :class:`Observation`. Saved observations come
   back with :func:`load_observations`, and your own arrays go in through
   :meth:`Observation.from_array`.
2. Load a model. Create a :class:`FOXESModel` from a checkpoint. Do this
   once and reuse it.
3. Predict. :meth:`FOXESModel.predict` turns an :class:`Observation` into a
   :class:`Prediction`, and :meth:`FOXESModel.predict_time_series` turns
   many into a :class:`PredictionTimeSeries`.
4. Look at the results. :class:`Prediction` holds the flux, flux map, and
   HARP fluxes and plots them; :class:`PredictionTimeSeries` gives light
   curves and plots those.

:class:`AIAProcessor`, :class:`HARPProcessor`, and :class:`SXRProcessor` are
the lower-level pieces the fetcher is built from.

The plot methods document what each plot shows; the drawing itself is in
:mod:`helio_foxes._plotting`.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
import logging
from statistics import NormalDist
import json
import os
import re
import socket
import warnings
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, overload
from urllib.error import URLError
import astropy.units as u
import drms
import pandas as pd
import numpy as np
from sunpy.coordinates import frames
from sunpy.net import attrs as a
from sunpy.net import jsoc as sunpy_jsoc
from sunpy.net.jsoc import attrs as jsoc_attrs  # The same classes as a.jsoc.*, visible to type checkers.
from tqdm.auto import tqdm

if TYPE_CHECKING:  # Names used only in type hints; see _typing.py. Not imported at runtime.
    from ._typing import (
        ArrayLike, Axes, ColorType, Colormap, GenericTimeSeries, ProgressCallback, TimeLike,
    )

logger = logging.getLogger(__name__)

#: Whatever a retried download returns (see ObservationFetcher._with_retries).
_Result = TypeVar("_Result")
#: Waits, in seconds, before each retry of an AIA download that couldn't reach JSOC; then the last, repeated.
_RETRY_DELAYS = (5, 15, 30)

_CHECKPOINT_URL ="https://media.githubusercontent.com/media/griffin-goodwin/FOXES/main/model_assets/"
# Names FOXESModel accepts in place of a path, mapped to their location under model_assets/.
PRETRAINED_CHECKPOINTS = {
    "uncertainty": "UncertaintyModel.ckpt",
    "inverted-attention-mask": "LegacyModels/inverted-attention-mask.ckpt",
    "localized-attention-mask": "LegacyModels/localized-attention-mask.ckpt",
    "no-attention-mask": "LegacyModels/no-attention-mask.ckpt",
}


class JSOCEmailRequired(RuntimeError):
    """Raised when JSOC needs a registered email and none was given.

    JSOC hands out AIA data only to registered emails. Pass ``email=...``
    or set the ``JSOC_EMAIL`` environment variable; register at
    http://jsoc.stanford.edu/ajax/register_email.html.
    """


class ObservationFetcher:
    """Fetch everything you need for a prediction at a given time.

    This is the usual starting point. :meth:`fetch` returns an
    :class:`Observation` and :meth:`fetch_range` yields one per time; pass
    them to :class:`FOXESModel` to predict. It wraps :class:`AIAProcessor`,
    :class:`HARPProcessor`, and :class:`SXRProcessor` and bundles what they
    return into an :class:`Observation`. All three sources are on by
    default. Any of them can be turned off here or for a single call.

    The sources fail differently. If the AIA download or processing fails,
    you get an error, since there's nothing to predict on; a download that
    can't reach JSOC is tried again first (see ``retries``). HARP and GOES
    are extras: if they fail you get an empty region list or
    ``sxr_data=None`` and the observation still comes back. A source you
    turned off shows up as ``None`` (``aia_data=None`` for AIA,
    ``harp_regions=None`` for HARPs).
    """

    def __init__(self, *, email: str | None = None,
                 include_aia: bool = True, include_harps: bool = True, include_sxr: bool = True,
                 resolution: int = 512, aia_tolerance: int = 120, n_workers: int = 4,
                 harp_bbox_expansion: float = 0.0, harp_limb_height: float = 0.1,
                 sxr_tolerance: float = 120, sxr_satellite: int | None = None, retries: int = 2) -> None:
        """Set up the data sources.

        Parameters
        ----------
        email : str or None, optional
            Your registered JSOC email, used for both AIA and HARP queries.
            Defaults to the ``JSOC_EMAIL`` environment variable.
        include_aia, include_harps, include_sxr : bool, default True
            Which sources to fetch by default. Each fetch call can override
            these.
        resolution : int, default 512
            Processed AIA image size in pixels. Should match the checkpoint.
        aia_tolerance : int, default 120
            How far, in seconds, each AIA frame can be from the requested time.
        n_workers : int, default 4
            Number of parallel AIA download threads.
        harp_bbox_expansion : float, default 0.0
            Fraction of each HARP box's width and height added on every side
            (0.1 grows each side by 10%). HARP flux sums use the expanded boxes.
        harp_limb_height : float, default 0.1
            Height above the surface, in solar radii, that each HARP box is
            extended outward (away from disk centre) to take in coronal
            loops seen in projection: nothing at disk centre, the full
            height at the limb. 0.1 R☉ matches the crop's
            padding, so a box at the limb reaches the image edge. See
            :class:`HARPProcessor`. ``0`` turns it off.
        sxr_tolerance : float, default 120
            How far, in seconds, a GOES sample can be from the requested time.
        sxr_satellite : int or None, optional
            Use only this GOES satellite (e.g. ``18``). ``None`` averages all
            satellites with good data.
        retries : int, default 2
            How many more times to try an AIA download that can't reach JSOC
            (a timeout, or a refused or reset connection), waiting 5 s, then
            15 s, then 30 s. Other failures, such as no AIA data near that
            time, aren't retried. If the last try fails too, you get a
            ``ConnectionError`` saying JSOC couldn't be reached. ``0`` turns
            retrying off.
        """
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError(f"retries must be a whole number, 0 or more, not {retries!r}")
        self.include_aia = include_aia
        self.include_harps = include_harps
        self.include_sxr = include_sxr
        self.retries = retries
        # Create the processors for each source. They do the actual work, and the fetcher just bundles their results into an Observation.
        self.aia_processor = AIAProcessor(
            email=email, resolution=resolution, tolerance=aia_tolerance,
            n_workers=n_workers,
        )
        self.harp_processor = HARPProcessor(
            email=email, resolution=self.aia_processor.resolution,
            padding_factor=self.aia_processor.PADDING_FACTOR,
            bbox_expansion=harp_bbox_expansion, limb_height=harp_limb_height,
        )
        self.sxr_processor = SXRProcessor(tolerance=sxr_tolerance, satellite=sxr_satellite)

    def fetch(self, time: TimeLike, *, include_aia: bool | None = None, include_harps: bool | None = None,
              include_sxr: bool | None = None, save_dir: str | Path | None = None, overwrite: bool = False,
              on_progress: ProgressCallback | None = None) -> Observation:
        """Fetch one observation.

        Raw downloads are deleted before the method returns. The HARP and
        GOES data stay attached to the observation, so they show up again
        when you predict and plot.

        With ``save_dir``, a time already saved there is loaded instead of
        downloaded, and a new download is saved there, exactly as
        :meth:`fetch_range` does: the two share file names, so they can
        share a folder.

        Parameters
        ----------
        time : datetime.datetime, datetime.date, numpy.datetime64, or str
            Any format :func:`parse_timestamp` accepts.
        include_aia, include_harps, include_sxr : bool or None, optional
            Turn a source on or off for this call only. ``None`` keeps the
            fetcher's default. You need AIA to make a prediction.
        save_dir : str or pathlib.Path or None, optional
            Folder to save the observation in and reuse it from.
        overwrite : bool, default False
            Fetch again even if the time is saved, and replace the file.
        on_progress : callable or None, optional
            Called as ``on_progress(done, total, message)`` before each slow
            step, such as ``(0, 2, "Downloading the 7 AIA channels ...")``,
            to show progress your own way.

        Returns
        -------
        Observation
        """
        #Convert the time to a readable UTC datetime, then check which sources to fetch and whether a saved file can be reused.
        timestamp = parse_timestamp(time)
        include_aia, include_harps, include_sxr = self._sources(include_aia, include_harps, include_sxr)
        path = _saved_observation_path(save_dir, timestamp) if save_dir is not None else None
        if path is not None and path.exists() and not overwrite:
            return self._load_saved(path, timestamp, include_aia, include_harps, include_sxr)
        stamp = _utc_text(timestamp)
        steps = int(include_aia) + int(include_harps or include_sxr)
        stack = None
        #Report progress and fetch each source in turn.
        if include_aia:
            _report(on_progress, 0, steps, f"Downloading the 7 AIA channels nearest {stamp} UTC from JSOC "
                                           "(about 70 MB) and processing them")
            stack = self._with_retries(lambda: self.aia_processor.fetch(timestamp))
        if include_harps or include_sxr:
            sources = []
            if include_harps:
                sources.append("HARP active regions (JSOC)")
            if include_sxr:
                sources.append("GOES XRS (NOAA)")
            _report(on_progress, steps - 1, steps, f"Fetching {' and '.join(sources)} for {stamp} UTC")
        metadata = ObservationMetadata(
            timestamp=timestamp,
            image_shape=stack.shape if stack is not None else (
                len(self.aia_processor.WAVELENGTHS),
                self.aia_processor.resolution, self.aia_processor.resolution,
            ),
            wavelengths=self.aia_processor.WAVELENGTHS,
            padding_factor=self.aia_processor.PADDING_FACTOR,
            harp_bbox_expansion=self.harp_processor.bbox_expansion,
            harp_limb_height=self.harp_processor.limb_height,
        )
        regions = self.harp_processor.fetch(timestamp) if include_harps else None
        sxr = self.sxr_processor.fetch(timestamp) if include_sxr else None
        observation = Observation(
            metadata=metadata, aia_data=stack, harp_regions=regions, sxr_data=sxr,
        )
        #Save observation if requested. If it was already saved, overwrite it if requested; otherwise the method would have returned the saved one above.
        if path is not None:
            observation.save(path, overwrite=True)
        return observation

    def fetch_range(self, start: TimeLike, end: TimeLike, *, cadence: str | timedelta | float = "1h",
                    on_error: Literal["raise", "skip"] = "raise",
                    save_dir: str | Path | None = None, overwrite: bool = False, progress: bool = False,
                    include_aia: bool | None = None, include_harps: bool | None = None,
                    include_sxr: bool | None = None,
                    on_progress: ProgressCallback | None = None) -> Generator[Observation, None, None]:
        """Fetch observations over a time range, one at a time.

        This is a generator, so nothing gets downloaded until you start
        looping over it (or hand it to :meth:`FOXESModel.predict_time_series`).
        Only one AIA stack is held in memory at a time, which keeps long
        ranges manageable.

        **Which times.** The range starts at ``start`` and steps forward by
        ``cadence``. ``end`` is included only if it falls exactly on one of
        those steps. There's no interpolation, so two requested times close
        together can end up using the same AIA exposure.

        **How it downloads.** AIA frames for the whole range are found with
        a single JSOC query, then downloaded. HARP and GOES are still queried
        separately for each time. Very long ranges can produce large JSOC
        responses, so it's worth splitting them into chunks.

        **Saving and reusing.** With ``save_dir`` set, each observation is
        saved with :meth:`Observation.save` before it's yielded. On a later
        run, any time that already has a file is loaded from disk, with no
        downloads or queries, and only the missing times are fetched. Saved
        files are reused as they are, except that HARP boxes saved with
        other box settings are redrawn for this fetcher's (with
        :meth:`Observation.with_harp_boxes`; no download). If you change
        preprocessing or other source settings, pass ``overwrite=True`` to
        fetch everything again. Reload a saved folder without the fetcher
        using :func:`load_observations`.

        **Errors.** If the connection to JSOC drops, the rest of the range is
        asked for again, up to ``retries`` times (see the class), and the
        iterator carries on where it stopped. Otherwise an AIA failure stops
        the iterator by default. With ``on_error="skip"``, the failure is
        logged with its time and the iterator carries on. HARP and GOES
        failures never stop it (see :meth:`fetch`). Problems with reading or
        writing saved files always raise.

        Parameters
        ----------
        start, end : datetime.datetime, datetime.date, numpy.datetime64, or str
            First and last times, in any format :func:`parse_timestamp`
            accepts. ``end`` can't be before ``start``.
        cadence : str, datetime.timedelta, pandas.Timedelta, int, or float, default "1h"
            Time between observations, as a whole number of seconds. Use a
            pandas-style string like ``"12min"``, a timedelta, or a plain
            number of seconds (so ``720`` is 12 minutes).
        on_error : {"raise", "skip"}, default "raise"
            What to do when a single time fails to download or process.
        save_dir : str or pathlib.Path or None, optional
            Folder to save observations in and reuse them from.
        overwrite : bool, default False
            Fetch every time again and replace any saved files.
        progress : bool, default False
            Show a tqdm progress bar for the JSOC query and downloads, or for
            loading files if everything is already saved. If AIA is turned
            off, it tracks the HARP and GOES fetches instead.
        include_aia, include_harps, include_sxr : bool or None, optional
            Turn a source on or off for this range only, as in :meth:`fetch`.
            ``None`` keeps the fetcher's default.
        on_progress : callable or None, optional
            Called as ``on_progress(done, total, message)`` once at the start
            (``total`` is the number of times) and once per time, saying
            whether it was loaded, downloaded, or skipped; to show progress
            your own way.

        Yields
        ------
        Observation
            One per successful time, in time order.

        Examples
        --------
        >>> observations = fetcher.fetch_range(
        ...     "2023-08-01 00:00", "2023-08-01 01:00", cadence="12min",
        ...     save_dir="saved_observations", progress=True,
        ... )
        >>> series = model.predict_time_series(observations)
        """
        start, end = parse_timestamp(start), parse_timestamp(end)
        if end < start:
            raise ValueError("end must be at or after start")
        if on_error not in {"raise", "skip"}:
            raise ValueError("on_error must be 'raise' or 'skip'")
        try:
            if isinstance(cadence, bool):
                raise ValueError("boolean cadence")
            step = pd.to_timedelta(cadence, unit="s") if isinstance(cadence, (int, float)) else pd.Timedelta(cadence)
            if pd.isna(step) or step < pd.Timedelta(seconds=1) or step.value % 1_000_000_000:
                raise ValueError("invalid duration")
            step = step.to_pytimedelta()
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("cadence must be a positive finite duration in whole seconds, e.g. '12min'") from exc
        timestamps = []
        timestamp = start
        while timestamp <= end:
            timestamps.append(timestamp)
            if end - timestamp < step:
                break
            timestamp += step
        include_aia, include_harps, include_sxr = self._sources(include_aia, include_harps, include_sxr)
        paths = {} if save_dir is None else {stamp: _saved_observation_path(save_dir, stamp) for stamp in timestamps}
        cached = {stamp for stamp, path in paths.items() if path.exists()} if not overwrite else set()
        missing = [stamp for stamp in timestamps if stamp not in cached]
        total = len(timestamps)
        source = "JSOC" if include_aia else "HARP and GOES"
        if not missing:
            message = f"All {total} times already saved"
        elif save_dir is not None:
            message = f"{len(cached)} of {total} times already saved; asking {source} for the other {len(missing)}"
        else:
            message = f"Asking {source} for {total} times"
        _report(on_progress, 0, total, message)

        def samples_for(times: list[datetime]) -> Generator[tuple[datetime, np.ndarray | None], None, None]:
            """The AIA stacks for these times, in order, from one JSOC query (no stacks without AIA)."""
            if not times:
                return
            if include_aia:
                yield from self.aia_processor._iter_range(times, on_error=on_error, progress=progress)
            else:
                yield from ((stamp, None) for stamp in tqdm(
                    times, desc="Fetching observations", unit="observation", disable=not progress))
        # For missing times, get the AIA stacks in order, then fetch the HARP and GOES data for each time. If a time is already saved, load it instead of downloading.
        samples = samples_for(missing)
        grid = tqdm(timestamps, desc="Loading saved observations", unit="observation", disable=not progress) if not missing else timestamps
        pending = None
        attempt = 0  # Tries since the last time JSOC answered.
        try:
            for done, timestamp in enumerate(grid, 1):
                #First yield any cached observation, then fetch/preprocess the next missing one.
                if timestamp in cached:
                    observation = self._load_saved(paths[timestamp], timestamp, include_aia, include_harps, include_sxr)
                    _report(on_progress, done, total, f"{_utc_text(timestamp)} UTC: already saved")
                    yield observation
                    continue
                #Set pending to the next sample if it is not already set, then check if it matches the current timestamp.
                while pending is None:
                    try:
                        pending = next(samples, (None, None))
                        attempt = 0
                    except Exception as exc:  # If JSOC couldn't be reached, ask again for the rest of the range.
                        samples.close()
                        _wait_to_retry(exc, attempt, self.retries)
                        attempt += 1
                        samples = samples_for([stamp for stamp in missing if stamp >= timestamp])
                if pending[0] != timestamp:  # This time's AIA sample was skipped (or none are left); keep the lookahead.
                    _report(on_progress, done, total, f"{_utc_text(timestamp)} UTC: skipped, no AIA data")
                    continue
                #Extract the preprocessed stack and fetch the supplemental observations for this timestamp.
                _, stack = pending
                pending = None
                #Create observation from the preprocessed stack and supplemental sources. If any of those fail, skip this timestamp if on_error='skip'.
                try:
                    auxiliary = self.fetch(
                        timestamp, include_aia=False,
                        include_harps=include_harps, include_sxr=include_sxr,
                    )
                    observation = Observation(
                        metadata=auxiliary.metadata, aia_data=stack,
                        harp_regions=auxiliary.harp_regions, sxr_data=auxiliary.sxr_data,
                    )
                except Exception as exc:
                    if on_error == "raise":
                        raise
                    logger.warning("Skipping observation at %s: %s", timestamp.isoformat(), exc)
                    _report(on_progress, done, total, f"{_utc_text(timestamp)} UTC: skipped ({exc})")
                    continue
                if save_dir is not None:
                    observation.save(paths[timestamp], overwrite=overwrite)
                _report(on_progress, done, total, f"{_utc_text(timestamp)} UTC: downloaded")
                yield observation
        finally:
            samples.close()
            if isinstance(grid, tqdm):  # The progress bar over saved files, made when nothing was missing.
                grid.close()

    def _sources(self, include_aia: bool | None, include_harps: bool | None,
                 include_sxr: bool | None) -> tuple[bool, bool, bool]:
        """Which sources a call fetches: its own choices, with the fetcher's defaults for ``None``."""
        return (self.include_aia if include_aia is None else include_aia,
                self.include_harps if include_harps is None else include_harps,
                self.include_sxr if include_sxr is None else include_sxr)

    def _load_saved(self, path: Path, timestamp: datetime, include_aia: bool, include_harps: bool,
                    include_sxr: bool) -> Observation:
        """A saved observation, with only the requested sources.

        HARP boxes saved with other box settings are redrawn for this
        fetcher's settings; boxes that can't be redrawn (no JSOC
        coordinates) are kept, with a warning.
        """
        observation = Observation.load(path)
        if observation.metadata.timestamp != timestamp:
            raise ValueError(f"Cached observation timestamp does not match {path}; use overwrite=True")
        if include_aia and observation.aia_data is None:
            raise ValueError(f"Cached observation has no AIA data: {path}; use overwrite=True")
        settings = (self.harp_processor.bbox_expansion, self.harp_processor.limb_height)
        saved = (observation.metadata.harp_bbox_expansion, observation.metadata.harp_limb_height)
        # Load the saved HARP boxes if requested, redrawing them for this fetcher's settings if they were saved with different ones. If the boxes can't be redrawn, keep the saved ones and warn.
        if include_harps and observation.harp_regions and saved != settings:
            try:
                observation = observation.with_harp_boxes(bbox_expansion=settings[0], limb_height=settings[1])
            except ValueError as exc:
                logger.warning("Keeping the HARP boxes saved in %s, made with other box settings: %s", path.name, exc)
        return Observation(
            metadata=observation.metadata,
            aia_data=observation.aia_data if include_aia else None,
            harp_regions=observation.harp_regions if include_harps else None,
            sxr_data=observation.sxr_data if include_sxr else None,
        )

    def _with_retries(self, download: Callable[[], _Result]) -> _Result:
        """``download()``, tried again (up to :attr:`retries` times) while it can't reach JSOC."""
        attempt = 0
        while True:
            try:
                return download()
            except Exception as exc:
                _wait_to_retry(exc, attempt, self.retries)
                attempt += 1


@dataclass(frozen=True)
class Observation:
    """One processed AIA stack, with its metadata and any HARP or GOES data.

    You'll usually get these from :class:`ObservationFetcher`, or build
    one from your own array with :meth:`from_array`. Pass it to
    :meth:`FOXESModel.predict` to get a :class:`Prediction`.

    Parameters
    ----------
    metadata : ObservationMetadata
        Time, channel order, and crop geometry for ``aia_data``.
    aia_data : array-like or None
        Channel-first ``(C, H, W)`` array matching ``metadata.image_shape``.
        ``None`` if AIA fetching was turned off. :meth:`from_array` checks
        the values and converts them to float32; this constructor doesn't.
    sxr_data : dict or None, optional
        Measured GOES flux from :meth:`SXRProcessor.fetch`, with
        ``xrsa_flux`` and ``xrsb_flux`` in W/m². It's only there for
        comparison; the model never sees it. ``None`` if SXR was turned off
        or no data was available.
    harp_regions : list of dict or None, optional
        Active-region boxes. Each dict needs a ``HARPNUM`` (or ``harpnum``)
        and ``top_pct``, ``left_pct``, ``width_pct``, and ``height_pct``,
        given as percentages of this crop measured from its top-left corner.
        For example ``{"HARPNUM": 1234, "top_pct": 10, "left_pct": 20,
        "width_pct": 15, "height_pct": 12}``. ``None`` means HARPs were never
        requested. An empty list means they were requested but nothing usable
        came back, which includes failed queries. Prediction won't query
        HARPs for you.
    """

    metadata: ObservationMetadata
    aia_data: np.ndarray | None
    sxr_data: dict[str, Any] | None = None
    harp_regions: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.aia_data is None:
            return
        object.__setattr__(self, "aia_data", np.asarray(self.aia_data))
        if self.aia_data.shape != self.metadata.image_shape:
            raise ValueError("Observation aia_data shape does not match its metadata")

    @classmethod
    def from_array(cls, aia_data: ArrayLike, *, timestamp: TimeLike,
                   padding_factor: float = 0.1, sxr_data: dict[str, Any] | None = None,
                   harp_regions: list[dict[str, Any]] | None = None) -> Observation:
        """Wrap an AIA stack you've already preprocessed.

        The array is used as is. Nothing is downloaded, and there's no
        calibration, cropping, resizing, or normalization, so the stack needs
        to match the training preprocessing already. The model checks the
        image size when you run it.

        Parameters
        ----------
        aia_data : array-like
            Finite numeric ``(7, H, W)`` stack, usually ``(7, 512, 512)``, with
            its channels in :attr:`AIAProcessor.WAVELENGTHS` order: 94, 131,
            171, 193, 211, 304, 335 Å. A NumPy array or nested lists both work.
            Channels-last arrays aren't transposed for you. The observation
            stores a float32 copy.
        timestamp : datetime.datetime, datetime.date, numpy.datetime64, or str
            Required. Any format :func:`parse_timestamp` accepts.
        padding_factor : float, default 0.1
            Padding past the solar limb used when the stack was cropped.
        sxr_data : dict or None, optional
            Measured GOES flux; see :class:`Observation`.
        harp_regions : list of dict or None, optional
            Active-region boxes in percent of this crop; see :class:`Observation`.

        Returns
        -------
        Observation
        """
        array = np.asarray(aia_data)
        if array.ndim != 3 or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError("aia_data must be a finite real numeric channel-first (C, H, W) array")
        channels = AIAProcessor.WAVELENGTHS
        if array.shape[0] != len(channels):
            raise ValueError(f"aia_data needs {len(channels)} channels, in the order {channels} Å; "
                             f"got shape {array.shape}")
        with np.errstate(over="ignore"):
            array = array.astype(np.float32, copy=True)
        if not np.isfinite(array).all():
            raise ValueError("aia_data exceeds the float32 range")
        return cls(
            metadata=ObservationMetadata(parse_timestamp(timestamp), array.shape, channels, padding_factor),
            aia_data=array, sxr_data=sxr_data, harp_regions=harp_regions,
        )

    @classmethod
    def snapshot(cls, image: ArrayLike, *, timestamp: TimeLike, wavelength: int = 193) -> Observation:
        """Wrap one AIA channel as the image shown beside the light curves.

        :meth:`FOXESModel.predict_time_series` makes this for you when you
        pass ``snapshot_time``. Use this to show an image of your own
        instead, for :meth:`PredictionTimeSeries.plot_light_curves` with
        ``show_snapshot=True``::

            snapshot = Observation.snapshot(image, timestamp="2023-08-01 12:00", wavelength=171)
            series = PredictionTimeSeries(series.predictions, snapshot=snapshot)

        A snapshot is only for display; you can't predict on it.

        Parameters
        ----------
        image : array-like
            Finite numeric 2D ``(H, W)`` image of the same crop the predictions
            used. The observation stores a float32 copy.
        timestamp : datetime.datetime, datetime.date, numpy.datetime64, or str
            When the image was taken. It has to match the time of one of the
            series' predictions.
        wavelength : int, default 193
            Which AIA channel the image is, in Å: one of
            :attr:`AIAProcessor.WAVELENGTHS`. It picks the colormap and the
            panel title.

        Returns
        -------
        Observation
            With ``aia_data`` of shape ``(1, H, W)``.
        """
        if wavelength not in AIAProcessor.WAVELENGTHS:
            raise ValueError(f"wavelength must be one of {AIAProcessor.WAVELENGTHS} Å, not {wavelength!r}")
        array = np.asarray(image)
        if array.ndim != 2 or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError("image must be a finite real numeric 2D (H, W) array")
        with np.errstate(over="ignore"):
            array = array.astype(np.float32)[np.newaxis]
        if not np.isfinite(array).all():
            raise ValueError("image exceeds the float32 range")
        return cls(
            metadata=ObservationMetadata(parse_timestamp(timestamp), array.shape, (wavelength,)),
            aia_data=array,
        )

    def with_harp_boxes(self, *, bbox_expansion: float | None = None,
                        limb_height: float | None = None) -> Observation:
        """Return a copy with every HARP box redrawn from its JSOC coordinates.

        Use it to change how far the boxes reach without fetching again, for
        example on observations loaded from disk. Each region keeps the
        heliographic bounds JSOC reported (``LON_MIN``, ``LON_MAX``,
        ``LAT_MIN``, ``LAT_MAX``, ``RSUN_OBS``, ``T_REC``), and those are
        projected again exactly as :class:`HARPProcessor` does. Nothing is
        downloaded. The metadata records the new settings, and predictions
        made from the copy sum flux inside the new boxes::

            wider = observation.with_harp_boxes(bbox_expansion=0.3, limb_height=0.05)
            result = model.predict(wider)

        To move a box by hand instead, edit ``top_pct``, ``left_pct``,
        ``width_pct`` and ``height_pct`` in ``harp_regions`` and pass the list
        to ``dataclasses.replace(observation, harp_regions=...)``.

        Parameters
        ----------
        bbox_expansion : float or None, optional
            Fraction of each box's width and height added on every side (see
            :class:`HARPProcessor`). ``None`` keeps the observation's value.
        limb_height : float or None, optional
            How far, in solar radii, boxes reach outward toward the limb (see
            :class:`HARPProcessor`). ``None`` keeps the observation's value.

        Returns
        -------
        Observation

        Raises
        ------
        ValueError
            If the observation has no HARP regions, or a region lacks the
            JSOC coordinates (for example a box made by hand).
        """
        if self.harp_regions is None:
            raise ValueError("This observation has no HARP regions to redraw")
        metadata = self.metadata
        if metadata.image_shape[1] != metadata.image_shape[2]:
            raise ValueError("HARP boxes can only be redrawn on a square crop")
        expansion = metadata.harp_bbox_expansion if bbox_expansion is None else bbox_expansion
        height = metadata.harp_limb_height if limb_height is None else limb_height
        processor = HARPProcessor(
            resolution=metadata.image_shape[1], padding_factor=metadata.padding_factor,
            bbox_expansion=expansion, limb_height=height,
        )
        needed = ("T_REC", "RSUN_OBS", "LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX")
        regions = []
        # Recalculate region boxes from their JSOC coordinates, so they match the new expansion and limb height.
        for region in self.harp_regions:
            missing = [key for key in needed if region.get(key) is None]
            if missing:
                name = region.get("HARPNUM", region.get("harpnum", "?"))
                raise ValueError(f"HARP {name} has no JSOC coordinates ({', '.join(missing)}) to redraw from")
            box = processor._bbox_to_pixel_fractions(pd.Series(region))
            if box is not None:
                regions.append({**region, **box})
        # Return a copy with the new boxes and metadata. The aia_data and sxr_data are unchanged.
        return Observation(
            metadata=replace(metadata, harp_bbox_expansion=processor.bbox_expansion,
                             harp_limb_height=processor.limb_height),
            aia_data=self.aia_data, sxr_data=self.sxr_data, harp_regions=regions,
        )

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Save the whole observation to a compressed ``.npz`` file.

        The file holds the array (if there is one) and the metadata: time,
        crop geometry, channel order, HARP regions, and SXR data. Reload it
        with :meth:`load` and it's ready to predict on, with no need to
        preprocess or normalize it again. The data is saved exactly as is,
        and pickle isn't used.

        The file is written to a temporary name first and only moved into
        place once it's complete, so an interrupted save won't leave a
        half-written archive behind.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination ending in ``.npz``. Missing parent folders are created
            and ``~`` is expanded.
        overwrite : bool, default False
            Replace an existing file. If False and the file already exists,
            raises ``FileExistsError``.

        Returns
        -------
        pathlib.Path
            Where the archive was written.
        """
        path = Path(path).expanduser()
        if path.suffix != ".npz":
            raise ValueError("Observation.save requires a .npz path")
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        if self.aia_data is not None and (
            self.aia_data.dtype.kind not in "iuf" or not np.isfinite(self.aia_data).all()
        ):
            raise ValueError("Observation aia_data must be finite real numeric values to save")
        payload = {
            "schema_version": 1, "has_data": self.aia_data is not None,
            "metadata": asdict(self.metadata),
            "harp_regions": self.harp_regions, "sxr": self.sxr_data,
        }
        encoded = json.dumps(_encode_observation_metadata(payload), allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, prefix=".foxes-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                arrays: dict[str, Any] = {"metadata": np.asarray(encoded)}
                if self.aia_data is not None:
                    arrays["data"] = self.aia_data
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            if overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Observation:
        """Reload an observation written by :meth:`save`.

        Existing saved observations load into ``aia_data`` and ``sxr_data``
        without conversion.

        Parameters
        ----------
        path : str or pathlib.Path
            A ``.npz`` archive from :meth:`save`. For a plain ``.npy`` array,
            use ``Observation.from_array(np.load(path), timestamp=...)``.

        Returns
        -------
        Observation
            The saved array and metadata, along with any HARP and SXR data.
        """
        with np.load(path, allow_pickle=False) as archive:
            payload = json.loads(archive["metadata"].item(), object_hook=_decode_observation_metadata)
            if payload.get("schema_version") != 1:
                raise ValueError("Unsupported observation archive schema_version")
            has_data = payload["has_data"]
            if not isinstance(has_data, bool) or has_data != ("data" in archive):
                raise ValueError("Observation archive data does not match its metadata")
            data = archive["data"] if has_data else None
        # Archives saved before harp_limb_height existed have boxes without the limb extension.
        metadata = ObservationMetadata(**{"harp_limb_height": 0.0, **payload["metadata"]})
        if data is not None and (data.dtype.kind not in "iuf" or not np.isfinite(data).all()):
            raise ValueError("Observation archive data must be finite real numeric values")
        return cls(metadata=metadata, aia_data=data, harp_regions=payload["harp_regions"], sxr_data=payload["sxr"])


@dataclass(frozen=True)
class ObservationMetadata:
    """Time, channel order, and crop geometry for one processed AIA stack.

    The metadata travels with an observation through prediction and
    plotting, so HARP boxes can be drawn in the right place later on.

    Parameters
    ----------
    timestamp : datetime.datetime, datetime.date, numpy.datetime64, or str
        The time you asked for, in any format :func:`~helio_foxes.parse_timestamp`
        accepts. Each channel's actual exposure time can differ slightly.
    image_shape : sequence of three positive int
        Array shape in channel-first order, e.g. ``(7, 512, 512)``. If AIA
        fetching was turned off, this is the shape the crop would have had.
    wavelengths : sequence of int, optional
        Wavelength of each channel in Ångströms, in array order. You don't
        set this yourself: it's FOXES's seven channels,
        :attr:`AIAProcessor.WAVELENGTHS`, for a stack from
        :meth:`Observation.from_array` or the fetcher, and the one channel of
        an image from :meth:`Observation.snapshot`.
    padding_factor : float, default 0.1
        How far the crop extends past the solar limb, as a fraction of the
        solar radius. Please keep it consistent with the crop used to train the model (0.1).
    harp_bbox_expansion : float, default 0.0
        Fraction of each HARP box's width and height added on every side, so
        0.1 grows each side by 10%. Stored here so HARPs fetched later, at
        plotting time, get the same expansion.
    harp_limb_height : float, default 0.1
        Height, in solar radii, the HARP boxes were extended outward toward
        the limb (see :class:`HARPProcessor`). :meth:`Observation.load`
        reads archives saved before this setting existed as 0, since their
        boxes weren't extended.
    """

    timestamp: datetime  # A string or date also works: __post_init__ converts it.
    image_shape: tuple[int, int, int]
    wavelengths: tuple[int, ...] = (94, 131, 171, 193, 211, 304, 335)
    padding_factor: float = 0.1
    harp_bbox_expansion: float = 0.0
    harp_limb_height: float = 0.1

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", parse_timestamp(self.timestamp))
        object.__setattr__(self, "image_shape", tuple(self.image_shape))
        object.__setattr__(self, "wavelengths", tuple(self.wavelengths))
        if len(self.image_shape) != 3 or any(
            not isinstance(n, (int, np.integer)) or n <= 0 for n in self.image_shape
        ):
            raise ValueError("image_shape must contain three positive integer dimensions")
        if len(self.wavelengths) != self.image_shape[0]:
            raise ValueError("wavelengths must match the image's channel count")
        if not np.isfinite(self.padding_factor) or self.padding_factor < 0:
            raise ValueError("padding_factor must be finite and nonnegative")
        if not np.isfinite(self.harp_bbox_expansion) or self.harp_bbox_expansion < 0:
            raise ValueError("harp_bbox_expansion must be finite and nonnegative")
        if not np.isfinite(self.harp_limb_height) or self.harp_limb_height < 0:
            raise ValueError("harp_limb_height must be finite and nonnegative")


def load_observations(directory: str | Path, *, progress: bool = False) -> Generator[Observation, None, None]:
    """Load a folder of saved observations, one at a time.

    Files are read in filename order. The names that
    :meth:`ObservationFetcher.fetch_range` writes are timestamps,
    so that's chronological order. Only one file is in memory at a time,
    so you can pass the result straight to :meth:`FOXESModel.predict_time_series`::

        series = model.predict_time_series(load_observations("saved_observations"))

    Raises ``FileNotFoundError`` if the folder is missing or has no
    ``.npz`` files. A broken archive raises an error rather than being
    skipped.

    Parameters
    ----------
    directory : str or pathlib.Path
        Folder of ``.npz`` files written by :meth:`Observation.save`. ``~``
        is expanded. Every ``.npz`` file in the folder is loaded, so keep
        normalization files and other archives somewhere else.
    progress : bool, default False
        Show a tqdm progress bar.

    Yields
    ------
    Observation
    """
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"Observation directory does not exist: {directory}")
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No observation .npz archives found in {directory}")
    for path in tqdm(paths, desc="Loading observations", unit="observation", disable=not progress):
        yield Observation.load(path)


class FOXESModel:
    """A FOXES model loaded from a checkpoint, ready to make predictions.

    Loading takes a while, so do it once and reuse the model::

        model = FOXESModel()  # the current uncertainty model
        result = model.predict(observation)

    Give :meth:`predict` an :class:`Observation` to get a :class:`Prediction`,
    or give :meth:`predict_time_series` many of them to get a
    :class:`PredictionTimeSeries`.

    Parameters
    ----------
    checkpoint : str or pathlib.Path, default "uncertainty"
        A released checkpoint name or a path to a checkpoint file. The names
        are ``"uncertainty"`` (the current model) and the legacy
        ``"inverted-attention-mask"``, ``"localized-attention-mask"``, and
        ``"no-attention-mask"``. A named checkpoint is downloaded the first
        time you use it and cached in ``~/.cache/helio_foxes`` (set the
        ``HELIO_FOXES_CACHE`` environment variable to use another folder).
        If a file with that name exists, the file wins. ``~`` is expanded in
        paths. Each new ``FOXESModel("uncertainty")`` checks for updated
        published weights, downloading them only when changed. If the
        update check cannot reach the server, cached weights are reused
        with a warning. Legacy names reuse their cache without checking.
        Pass a local file path to keep using a specific checkpoint.
    device : {"auto", "cpu", "cuda", "mps"}, default "auto"
        Where to run the model. ``"auto"`` uses a GPU if one is available.
    legacy_correction_enabled : bool or None, default None
        Turn on the approximate correction for the old deterministic
        checkpoints: flux (full-disk and per patch) is multiplied by 0.7 for
        times before ``legacy_cutoff``. ``None`` turns it on for the legacy
        checkpoint names and off for everything else, including file paths,
        so pass ``True`` if you load a legacy checkpoint from a file. Keep it
        off for ``UncertaintyModel.ckpt`` and any model trained on the
        corrected targets. The weights and normalization themselves aren't
        changed.
    legacy_cutoff : datetime.datetime or str, default "2016-11-19"
        Predictions before this UTC time get the 0.7 factor. It's a rough
        stand-in for the change in GOES satellites, not a fitted calibration.
    """

    def __init__(self, checkpoint: str | Path = "uncertainty", *,
                 device: Literal["auto", "cpu", "cuda", "mps"] = "auto",
                 legacy_correction_enabled: bool | None = None,
                 legacy_cutoff: datetime | str = "2016-11-19") -> None:
        """Load the checkpoint; see the class docstring."""
        from forecasting.inference import load_model_from_config
        from forecasting.calibration import LegacyCalibration

        if legacy_correction_enabled is not None and not isinstance(legacy_correction_enabled, bool):
            raise ValueError("legacy_correction_enabled must be a boolean")
        if legacy_correction_enabled is None:
            legacy_correction_enabled = PRETRAINED_CHECKPOINTS.get(str(checkpoint), "").startswith("LegacyModels/")
        self.legacy_calibration = LegacyCalibration(legacy_correction_enabled, legacy_cutoff)
        self.legacy_correction_enabled = self.legacy_calibration.enabled
        self.legacy_cutoff = self.legacy_calibration.cutoff
        path = _resolve_checkpoint(checkpoint)
        self.model = load_model_from_config({
            "data": {"checkpoint_path": str(path)}, "device": device,
            "legacy_model": legacy_correction_enabled, "legacy_cutoff": self.legacy_cutoff,
        })
        self.device = next(self.model.parameters()).device
        self.model_kwargs = dict(self.model.hparams["model_kwargs"])

    def predict_time_series(self, observations: Iterable[Observation], *, snapshot_time: TimeLike | None = None,
                            snapshot_wavelength: int = 193) -> PredictionTimeSeries:
        """Run the model over a sequence of observations.

        Observations are processed one at a time as the iterable is consumed,
        so this works well with generators like
        :meth:`ObservationFetcher.fetch_range` and
        :func:`load_observations`. The input stacks aren't kept. If any
        prediction fails, the error is raised.

        Those generators can only be looped over once. If you pass one that
        has already been used, you get an empty series and a warning. Call
        :meth:`ObservationFetcher.fetch_range` again, or turn it into a list
        first if you need the observations more than once.

        If you pass ``snapshot_time``, one AIA channel from the observation
        closest to that time is kept (the earlier one wins a tie), so
        :meth:`PredictionTimeSeries.plot_light_curves` can show it with ``show_snapshot=True``.

        Parameters
        ----------
        observations : iterable of Observation
            A list, tuple, or generator of observations. Wrap plain arrays
            with :meth:`Observation.from_array` first.
        snapshot_time : datetime.datetime, datetime.date, numpy.datetime64, str, or None
            Time to keep a snapshot image for, in any format
            :func:`parse_timestamp` accepts. ``None`` keeps no image.
        snapshot_wavelength : int, default 193
            Which AIA channel to keep, given as a wavelength in Ångströms
            (e.g. ``171``), not as an index: one of
            :attr:`AIAProcessor.WAVELENGTHS`.

        Returns
        -------
        PredictionTimeSeries
        """
        target = parse_timestamp(snapshot_time) if snapshot_time is not None else None
        if target is not None and snapshot_wavelength not in AIAProcessor.WAVELENGTHS:
            raise ValueError(f"snapshot_wavelength must be one of {AIAProcessor.WAVELENGTHS} Å, "
                             f"not {snapshot_wavelength!r}")
        predictions = []
        snapshot = None
        best_distance = timedelta.max

        for observation in observations:
            if not isinstance(observation, Observation):
                raise TypeError("predict_time_series expects Observation instances")
            prediction = self.predict(observation)  # Also checks the channels are in FOXES order.
            # A series doesn't keep each prediction's AIA stack (about 7 MB each), only the snapshot below.
            predictions.append(replace(prediction, aia_data=None))
            if target is None:
                continue

            # Keep this image only if it is closer, or earlier on an equal distance.
            timestamp = parse_timestamp(observation.metadata.timestamp)
            distance = abs(timestamp - target)
            if (snapshot is None or distance < best_distance
                    or (distance == best_distance and timestamp < parse_timestamp(snapshot.metadata.timestamp))):
                # Extract the requested channel from the stack and wrap it in an Observation for display. The snapshot's aia_data is (1, H, W) and its wavelengths is a one-element tuple.
                image = _aia_channel(observation, snapshot_wavelength)
                snapshot = _make_aia_snapshot(image, observation, snapshot_wavelength)
                best_distance = distance

        if not predictions:
            warnings.warn(
                "predict_time_series got no observations. Generators from fetch_range "
                "and load_observations can only be used once; call them again for a "
                "new pass.", stacklevel=2,
            )
        return PredictionTimeSeries(tuple(predictions), snapshot=snapshot)

    def predict(self, observation: Observation) -> Prediction:
        """Predict the full-disk flux and per-patch flux map for one observation.

        Parameters
        ----------
        observation : Observation
            From :class:`ObservationFetcher`, :func:`load_observations`, or
            :meth:`Observation.from_array` (for your own preprocessed arrays).
            Its AIA stack has to be ``(7, H, W)`` with channels in the order
            94, 131, 171, 193, 211, 304, 335 Å, and ``H`` and ``W`` have to
            match the checkpoint (512 × 512 for the current one). Its
            metadata and HARPs are carried over to the result. Its measured
            GOES XRS-B flux becomes the result's ``ground_truth``.

        Returns
        -------
        Prediction

        Raises
        ------
        TypeError
            If ``observation`` isn't an :class:`Observation`.
        ValueError
            If the observation has no AIA data, the shape or channel order
            doesn't match the checkpoint, or the array has non-finite values.
        """
        import torch
        from forecasting.inference import uncertainty_from_prediction

        if not isinstance(observation, Observation):
            raise TypeError(
                "predict expects an Observation; wrap a plain array with "
                "Observation.from_array(array, timestamp=...)"
            )
        if observation.aia_data is None:
            raise ValueError("Observation has no AIA data; fetch with include_aia=True before prediction")
        metadata = observation.metadata
        array = np.asarray(observation.aia_data)
        patch_size = int(self.model_kwargs["patch_size"])
        patch_count = int(self.model_kwargs["num_patches"])
        grid = int(np.sqrt(patch_count))
        channels = int(self.model_kwargs["num_channels"])
        expected = (channels, grid * patch_size, grid * patch_size)
        if array.shape != expected:
            raise ValueError(f"Expected processed AIA shape {expected}, got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError("AIA image contains non-finite values")
        if metadata.wavelengths != AIAProcessor.WAVELENGTHS:
            raise ValueError("Observation wavelengths must be in FOXES AIA channel order")
        scale = self.legacy_calibration.factor(metadata.timestamp)
        tensor = torch.as_tensor(np.array(array, dtype=np.float32, copy=True))
        tensor = tensor.permute(1, 2, 0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            outputs = self.model(tensor, return_attention=False)
            if getattr(self.model, "predicts_uncertainty", False):
                flux, variance_normalized, patches, patch_variance = outputs
                intervals_raw = uncertainty_from_prediction(
                    flux, variance_normalized, self.model.sxr_norm,
                )
                prediction_intervals = {
                    level: (
                        float(intervals_raw[f"lower_{level}"].item()),
                        float(intervals_raw[f"upper_{level}"].item()),
                    ) for level in ("68", "95")
                }
                patch_uncertainty = torch.sqrt(
                    patch_variance.clamp_min(0)
                ).reshape(grid, grid).detach().cpu().numpy()
            else:
                flux, patches = outputs
                prediction_intervals = None
                patch_uncertainty = None
        flux_map = patches.reshape(grid, grid).detach().cpu().numpy()
        if scale != 1.0:
            flux_map = flux_map * scale
        ground_truth = observation.sxr_data.get("xrsb_flux") if observation.sxr_data else None
        return Prediction(
            metadata=metadata,
            total_flux=float(flux.item()) * scale, flux_map=flux_map,
            prediction_intervals=prediction_intervals, flux_std_map=patch_uncertainty,
            harp_contributions=observation.harp_regions,
            ground_truth=float(ground_truth) if ground_truth is not None else None,
            legacy_correction_enabled=self.legacy_correction_enabled, flux_scale_factor=scale,
            aia_data=observation.aia_data,
        )


@dataclass(frozen=True)
class Prediction:
    """What the model predicts for one AIA stack.

    Returned by :meth:`FOXESModel.predict`. Read the numbers from the
    attributes below, or draw them with :meth:`plot_flux_map` and
    :meth:`plot_uncertainty_map`. ``total_flux`` is the prediction and
    ``ground_truth`` is the matched measured GOES XRS-B flux. All fluxes are
    in W/m², for the 1–8 Å band.

    The Gaussian checkpoint assigns a variance contribution to each patch.
    ``flux_std_map`` contains their square roots; the squares add exactly to
    the raw-flux variance of the full-disk prediction. ``total_flux`` is its
    predictive median; its arithmetic mean differs because the Gaussian is
    defined in normalized log-flux space. Each HARP's ``flux_std`` is the
    square root of the summed variance contributions inside its box.

    Attributes
    ----------
    metadata : ObservationMetadata or None
        Metadata from the input observation, kept so HARP boxes can be drawn
        later. ``metadata.wavelengths`` gives the channel order of ``aia_data``.
    total_flux : float
        Predicted full-disk soft X-ray flux.
    flux_map : numpy.ndarray
        2D map of each patch's contribution to ``total_flux``. It's on the
        model's patch grid (64 × 64 for the current checkpoint), not at
        image resolution.
    prediction_intervals : dict or None
        ``{"68": (low, high), "95": (low, high)}`` nominal full-disk
        prediction intervals in W/m². They are asymmetric because the
        Gaussian is defined in normalized log-flux space. ``None`` for
        deterministic checkpoints.
    flux_std_map : numpy.ndarray or None
        2D map of the standard-deviation contributions described above, on
        the same patch grid as ``flux_map``. ``None`` for deterministic
        checkpoints. Add variances (squared values), rather than these values.
    harp_contributions : list of dict or None
        One dict per active region. Each has ``harpnum``, the box position
        (``top_pct``, ``left_pct``, ``width_pct``, ``height_pct``), and
        ``total_flux``, the total of the positive patch contributions whose
        centers fall inside the box. Boxes can overlap, so a patch can count
        toward more than one region. ``flux_std`` is
        ``sqrt(sum(flux_std_map**2))`` over the same patches, or
        ``None`` for deterministic checkpoints. The original JSOC columns,
        including the heliographic longitude and latitude bounds, are kept
        too. ``None`` means HARPs weren't fetched; an empty list means none
        were usable.
    ground_truth : float or None
        Matched measured GOES XRS-B flux, for comparison with ``total_flux``.
        The sample may be offset from the requested time within the fetcher's
        tolerance, and may average multiple satellites. Its provenance is in
        the input observation's ``sxr_data``. ``None`` if no sample is available.
    legacy_correction_enabled : bool
        Whether legacy correction is enabled (see :class:`FOXESModel`).
        This can be ``True`` with a scale factor of 1.0 after the cutoff.
    flux_scale_factor : float
        Factor that was applied to ``total_flux`` and ``flux_map``: 0.7 for legacy
        predictions before the cutoff date, otherwise 1.0. The measured
        ``ground_truth`` values are never scaled.
    aia_data : numpy.ndarray or None
        The input AIA stack, kept (not copied) by :meth:`FOXESModel.predict`
        so :meth:`plot_flux_map` can draw a channel under the flux map
        (``aia_wavelength``). ``None`` for the predictions in a
        :class:`PredictionTimeSeries`, which don't keep their images, to save
        memory; :meth:`PredictionTimeSeries.plot_light_curves` shows one with
        ``show_snapshot=True``.
    """

    metadata: ObservationMetadata | None = field(default=None, kw_only=True)
    total_flux: float
    flux_map: np.ndarray
    prediction_intervals: dict[str, tuple[float, float]] | None = None
    flux_std_map: np.ndarray | None = None
    harp_contributions: list[dict[str, Any]] | None = None
    ground_truth: float | None = None
    legacy_correction_enabled: bool = field(default=False, kw_only=True)
    flux_scale_factor: float = field(default=1.0, kw_only=True)
    aia_data: np.ndarray | None = field(default=None, kw_only=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "harp_contributions", _harp_region_fluxes(
                self.flux_map, self.harp_contributions, self.flux_std_map,
            ),
        )

    def plot_flux_map(self, *, ax: Axes | None = None, cmap: str | Colormap = "inferno",
                      vmin: float | None = None, vmax: float | None = None,
                      show_harp_boxes: bool = True, harp_regions: Iterable[Mapping[str, Any]] | None = None,
                      min_harp_flux: float = 1e-7, harp_label_fontsize: float = 8,
                      show_harp_uncertainty: bool = True, aia_wavelength: int | None = None,
                      flux_opacity: float | None = None, harp_colors: Mapping[int, ColorType] | None = None,
                      show_table: bool = True, harp_numbers: Mapping[int, int] | None = None,
                      theme: Literal["light", "dark"] | None = None) -> Axes:
        """Plot the per-patch flux map on a log color scale, with a table of its HARPs.

        The title shows the integrated (full-disk) FOXES prediction, with its
        uncertainty for Gaussian checkpoints, and the measured GOES XRS-B flux
        if it's available, each with its flare class. Patches with zero or
        negative flux are left blank.

        **AIA underlay.** With ``aia_wavelength``, that AIA channel (the image
        the model saw) is drawn in grey underneath, and the flux map on top of
        it: the stronger a patch, the more opaque (up to ``flux_opacity``), so
        faint patches let the image show through and active regions stand
        out. The axes are then in AIA pixels, and the channel is named in the
        corner.

        **HARP boxes and table.** Each HARP region is outlined in its own
        color and numbered in its top-left corner, 1 for the most flux. A
        table under the map lists each number and color with the region's
        HARP and NOAA numbers, summed flux, ``±`` its uncertainty, flare class
        and share of the full-disk flux. Colors go by flux rank, so a region
        keeps its color when weaker ones are hidden; the eight strongest get
        their own colors and the rest are grey. On the image, boxes are drawn
        in a slightly lighter shade. Regions under ``min_harp_flux`` are left
        off, and the table title says so ("Top 5 of 8").

        The table is drawn only when this method makes the figure (``ax``
        omitted). With your own ``ax`` you get the map and its boxes alone.

        Parameters
        ----------
        ax : matplotlib.axes.Axes or None, optional
            Axes to draw the map on, with no table. A new figure, with the
            table, is created if omitted.
        cmap : str or matplotlib.colors.Colormap, default "inferno"
            Colormap of the flux map, name or instance.
        vmin, vmax : float or None, optional
            Flux color-scale limits in W/m² (must be positive). Default to the
            smallest and largest positive values in the map.
        show_harp_boxes : bool, default True
            Draw the numbered HARP boxes and their table. Nothing is drawn if
            there are no regions; plotting never queries JSOC.
        harp_regions : list of dict or None, optional
            Regions to draw instead of the prediction's own, for example from
            :meth:`HARPProcessor.fetch`. Hand-made boxes need ``HARPNUM``
            (or ``harpnum``) and ``top_pct``, ``left_pct``, ``width_pct``,
            ``height_pct`` in percent of the crop, from its top-left corner.
        min_harp_flux : float, default 1e-7
            Hide regions whose summed flux is below this, in W/m². The
            prediction itself is unchanged.
        harp_label_fontsize : float, default 8
            Font size of the box numbers, in points.
        show_harp_uncertainty : bool, default True
            Add the table's ``± std`` column when the prediction has patch
            uncertainties.
        aia_wavelength : int or None, optional
            Draw this AIA channel under the flux map, in Å: one of 94, 131,
            171, 193, 211, 304 or 335. See **AIA underlay** above. Needs the
            AIA images, which a prediction from :meth:`FOXESModel.predict`
            keeps (``aia_data``) and the predictions in a time series don't.
        flux_opacity : float, default 0.9
            Over the AIA image, how opaque the strongest patches are, from 0
            (only the image) to 1 (solid). Fainter patches stay more
            see-through in proportion. Needs ``aia_wavelength``.
        harp_colors : dict or None, optional
            ``{harpnum: color}`` to set specific region colors, e.g. to match
            another plot. Any matplotlib color works: ``"tab:blue"``,
            ``"#56B4E9"``, or ``(0.2, 0.5, 0.8)``. Other regions keep their
            rank colors.
        show_table : bool, default True
            Draw the region table under the map when the figure is made here.
            Has no effect with your own ``ax``.
        harp_numbers : dict or None, optional
            ``{harpnum: number}`` to number regions as another plot does
            (:meth:`PredictionTimeSeries.plot_light_curves` uses it). Other
            regions are numbered by flux rank.
        theme : {"light", "dark"} or None, optional
            ``"dark"`` draws on a black background (matplotlib's
            ``dark_background`` colors), ``"light"`` on white. ``None`` (the
            default) follows your current matplotlib style, so
            ``plt.style.use("dark_background")`` works too.

        Returns
        -------
        matplotlib.axes.Axes
            The map axes. The colorbar, and the table if any, are in their own
            axes in the same figure.

        Raises
        ------
        ValueError
            If the map isn't a finite 2D array, has no positive values, or the
            color limits are invalid; or ``aia_wavelength`` isn't an AIA
            channel, or this prediction has no AIA images for it.

        Examples
        --------
        >>> prediction = model.predict(observation)
        >>> ax = prediction.plot_flux_map()
        >>> ax = prediction.plot_flux_map(aia_wavelength=193)
        >>> ax = prediction.plot_flux_map(aia_wavelength=131, flux_opacity=0.6)
        """
        # Imported here, not at the top, so that importing helio_foxes doesn't load matplotlib.
        from ._plotting.flux_map import plot_flux_map

        return plot_flux_map(
            self, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, show_harp_boxes=show_harp_boxes,
            harp_regions=harp_regions, min_harp_flux=min_harp_flux, harp_label_fontsize=harp_label_fontsize,
            show_harp_uncertainty=show_harp_uncertainty, aia_wavelength=aia_wavelength,
            flux_opacity=flux_opacity, harp_colors=harp_colors,
            show_table=show_table, harp_numbers=harp_numbers, theme=theme,
        )

    def plot_uncertainty_map(self, *, ax: Axes | None = None, cmap: str | Colormap = "magma",
                             vmin: float | None = None, vmax: float | None = None,
                             theme: Literal["light", "dark"] | None = None) -> Axes:
        """Plot ``flux_std_map`` contributions with a logarithmic color scale.

        Parameters
        ----------
        ax : matplotlib.axes.Axes or None, optional
            Axes to draw on. A new figure and axes are created if omitted.
        theme : {"light", "dark"} or None, optional
            Background, as in :meth:`plot_flux_map`.
        cmap : str or matplotlib.colors.Colormap, default "magma"
            Colormap name such as "magma", or a Colormap instance.
        vmin, vmax : float or None, optional
            Positive limits for the logarithmic color scale in W/m². By default,
            use the smallest and largest positive values in the map.

        Returns
        -------
        matplotlib.axes.Axes
            Axes containing the map. Its figure also has an uncertainty colorbar.

        Raises
        ------
        ValueError
            If the prediction has no uncertainty map (deterministic
            checkpoints), the map has no positive values, or the color limits
            are invalid. Nonpositive cells are masked.
        """
        # Imported here, not at the top, so that importing helio_foxes doesn't load matplotlib.
        from ._plotting.flux_map import plot_uncertainty_map

        return plot_uncertainty_map(self, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, theme=theme)


@dataclass(frozen=True)
class PredictionTimeSeries:
    """A set of predictions over time, for light curves.

    You'll normally get one from :meth:`FOXESModel.predict_time_series`. Times are
    the requested UTC times. Any time that was skipped during download just
    won't appear. When a HARP isn't present at some time, its light curve
    has a NaN there rather than a zero. Regional fluxes are computed as in
    :class:`Prediction`.

    Parameters
    ----------
    predictions : iterable of Prediction
        Predictions with metadata and no two sharing a timestamp. They're
        sorted by time and stored as a tuple.
    snapshot : Observation or None, optional
        A single AIA channel, shape ``(1, H, W)``, at one of the prediction
        times. It's only used for the image panel in :meth:`plot_light_curves`.
        Make one with :meth:`Observation.snapshot`, or add one from a fetched
        observation with :meth:`with_snapshot`.
    """

    predictions: tuple[Prediction, ...]
    snapshot: Observation | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        #Initialize and validate the series.
        predictions = tuple(self.predictions)
        predictions = tuple(sorted(predictions, key=_timestamp_of))
        times = [_timestamp_of(p) for p in predictions]
        if len(set(times)) != len(times):
            raise ValueError("Series predictions must have unique timestamps")
        if self.snapshot is not None:
            snapshot = self.snapshot
            if snapshot.aia_data is None or snapshot.aia_data.shape[0] != 1:
                raise ValueError("Series snapshot must contain one processed AIA channel")
            if snapshot.metadata.timestamp not in times:
                raise ValueError("Snapshot timestamp must match a series prediction")
        object.__setattr__(self, "predictions", predictions)

    def with_snapshot(self, observation: Observation, *, wavelength: int = 193) -> PredictionTimeSeries:
        """This series with one AIA channel from ``observation`` as its snapshot.

        :meth:`plot_light_curves` shows the snapshot with
        ``show_snapshot=True``. :meth:`FOXESModel.predict_time_series` keeps
        one for you if you know the time in advance (``snapshot_time``); this
        picks it afterwards, for example at the peak::

            peak = max(series.predictions, key=lambda p: p.total_flux).metadata.timestamp
            series = series.with_snapshot(fetcher.fetch(peak, save_dir="saved_observations"))

        Parameters
        ----------
        observation : Observation
            The observation at one of the series' times, with its AIA stack.
        wavelength : int, default 193
            Which AIA channel to keep, in Ångströms: one of
            :attr:`AIAProcessor.WAVELENGTHS`.

        Returns
        -------
        PredictionTimeSeries
            The same predictions, with the snapshot.
        """
        image = _aia_channel(observation, wavelength)
        return PredictionTimeSeries(self.predictions,
                                    snapshot=_make_aia_snapshot(image, observation, wavelength))

    def full_disk_light_curve(self) -> pd.DataFrame:
        """Return the full-disk light curve as a DataFrame indexed by UTC time.

        Columns are ``total_flux`` (predicted) and ``ground_truth`` (measured
        GOES XRS-B, if available), both in W/m². Series from a model with
        uncertainty also include ``flux_std``, the full-disk standard
        deviation in W/m²: the square root of the summed ``flux_std_map``
        variances, as for each region in :meth:`harp_light_curves`. Series
        with prediction intervals also include ``lower_68``, ``upper_68``,
        ``lower_95``, and ``upper_95``, copied from each prediction in W/m².
        Missing values are NaN. Legacy series also get
        ``legacy_correction_enabled`` and ``flux_scale_factor`` columns.
        """
        rows = [{
            "timestamp": _timestamp_of(p), "total_flux": p.total_flux,
            "ground_truth": p.ground_truth,
        } for p in self.predictions]
        frame = pd.DataFrame(rows, columns=["timestamp", "total_flux", "ground_truth"])
        if any(p.flux_std_map is not None for p in self.predictions):
            frame["flux_std"] = [_full_disk_std(p.flux_std_map) for p in self.predictions]
        if any(p.prediction_intervals is not None for p in self.predictions):
            for level in ("68", "95"):
                bounds = [
                    (p.prediction_intervals or {}).get(level, (np.nan, np.nan))
                    for p in self.predictions
                ]
                frame[f"lower_{level}"] = [lower for lower, _ in bounds]
                frame[f"upper_{level}"] = [upper for _, upper in bounds]
        if any(p.legacy_correction_enabled for p in self.predictions):
            frame["legacy_correction_enabled"] = [p.legacy_correction_enabled for p in self.predictions]
            frame["flux_scale_factor"] = [p.flux_scale_factor for p in self.predictions]
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame.set_index("timestamp")

    def harp_light_curves(self, *, fill_gaps: bool = True,
                          max_gap: str | timedelta | None = "1h") -> dict[int, pd.DataFrame]:
        """Return one light curve per active region, as ``{harpnum: DataFrame}``.

        Each DataFrame is indexed by UTC time and covers every prediction in
        the series, with ``total_flux``, ``flux_std``, ``lower_68``,
        ``upper_68``, ``lower_95``, ``upper_95`` (W/m²) and ``filled_box``
        columns. Bounds are computed here from raw regional flux and
        variance, the way the model forms its full-disk intervals: in the
        model's ``log10(flux + 1e-8)`` space, ``flux + 1e-8`` is log-normal
        with that as its median and ``flux_std**2`` as its variance. Missing
        uncertainty or a nonpositive regional flux gives NaN bounds. Nothing
        is interpolated or filled with zeros.

        **Gaps.** HARP boxes come from JSOC's SHARP records, one every 12
        minutes, and a record now and then skips a region (often near the
        limb). With ``fill_gaps`` (the default), a region missing from some
        predictions but seen on both sides of the gap, at most ``max_gap``
        apart, takes its box from the nearest of those predictions there; its
        flux is still this prediction's own flux map summed in that box.
        Those rows have ``filled_box`` True. A region is never extended
        before it first appears or after it last does, and other missing
        times are NaN in every column. ``fill_gaps=False`` leaves every gap.

        Parameters
        ----------
        fill_gaps : bool, default True
            Bridge short gaps in a region's HARP records, as above.
        max_gap : str, datetime.timedelta, or None, default "1h"
            The longest time between a region's sightings that is bridged,
            e.g. ``"30min"``, ``"2h"`` or ``timedelta(minutes=90)``. A box
            borrowed across a long gap may no longer fit the region, as the
            Sun turns about 0.55° an hour. ``None`` is allowed only with
            ``fill_gaps=False``.
        """
        index = self.full_disk_light_curve().index
        curves = {}
        #Fill gaps in the HARP regions, then make a DataFrame for each HARP with its fluxes and bounds.
        for harpnum, regions in self._harp_regions(_parse_gap(max_gap) if fill_gaps else None).items():
            frame = pd.DataFrame(
                [[np.nan, np.nan] if region is None else [region["total_flux"], region["flux_std"]]
                 for region in regions],
                index=index, columns=["total_flux", "flux_std"], dtype=float,
            )
            bounds = _lognormal_flux_intervals(
                frame["total_flux"].to_numpy(),
                np.square(frame["flux_std"].to_numpy()),
            )
            for name, values in bounds.items():
                frame[name] = values
            frame["filled_box"] = [bool(region and region.get("filled_box")) for region in regions]
            curves[harpnum] = frame
        return curves

    def _harp_regions(self, max_gap: timedelta | None) -> dict[int, list[dict[str, Any] | None]]:
        """Each HARP's (box, flux and std) at every prediction: ``{harpnum: [region or None, ...]}``.

        Gaps with the region seen on both sides at most ``max_gap`` (a
        timedelta) apart are filled as :meth:`harp_light_curves` describes,
        with ``filled_box=True``; ``max_gap=None`` fills none.
        """
        times = [_timestamp_of(prediction) for prediction in self.predictions]
        seen = {}  # {harpnum: {prediction position: region}}
        for position, prediction in enumerate(self.predictions):
            for region in prediction.harp_contributions or []:
                seen.setdefault(region["harpnum"], {})[position] = region
        regions = {}
        for harpnum in sorted(seen):
            present = seen[harpnum]
            row = []
            for position, prediction in enumerate(self.predictions):
                region = present.get(position)
                if region is None and max_gap is not None:
                    box = _nearest_box(present, position, times, max_gap)
                    if box is not None:
                        region = _harp_region_fluxes(prediction.flux_map, [{**box, "filled_box": True}],
                                                     prediction.flux_std_map)[0]
                row.append(region)
            regions[harpnum] = row
        return regions

    def plot_light_curves(self, *, layout: Literal["grid", "overlay"] = "grid",
                          harpnums: Iterable[int] | None = None, max_regions: int | None = 8,
                          show_full_disk: bool = True, show_observed: bool = True, show_snapshot: bool = False,
                          show_uncertainty: bool | Literal["harps", "full_disk"] = True, interval: float = 68,
                          min_peak_flux: float = 0.0, fill_gaps: bool = True,
                          max_gap: str | timedelta | None = "1h",
                          legend: bool | Literal["full", "compact"] = True, columns: int | None = None,
                          highlight: int | None = None, show_table: bool | None = None,
                          ax: Axes | None = None, snapshot_ax: Axes | None = None,
                          theme: Literal["light", "dark"] | None = None) -> Axes:
        """Plot each HARP's light curve against the FOXES full disk and the measured GOES flux.

        Two layouts, chosen with ``layout``:

        - ``"grid"`` (the default): one small panel per region, strongest
          first in reading order, each showing the region in its color over
          the full disk and GOES. All panels share both axes, so heights
          compare across panels. Each panel's header has the region's
          number, its HARP and NOAA numbers (the first two and how many
          more, ``11192 (AR13673/13674 +3)``, when there are over three),
          and its peak flare class and time. The date is in the time axis'
          label. Best for reading each region on its own.
        - ``"overlay"``: every region on one axes, numbered at its right-hand
          end. Only the ``highlight`` strongest get color and uncertainty
          bands; the rest are thin grey lines for context. A table under the
          curves gives each region's HARP and NOAA numbers, peak flux, ``±``
          its uncertainty at the peak, flare class and peak time. Best for
          comparing regions directly.

        In both, the FOXES full disk is black (white on a dark background)
        and GOES magenta, a color no region uses. The title names the event:
        the peak of the integrated (full-disk) FOXES prediction and of the
        measured GOES flux, each with its flare class and time, and how many
        regions are shown ("Top 8 of 13"). With no regions to show, the grid
        draws the full disk and GOES on one axes, as the overlay does.

        Most options apply to both layouts. ``columns`` is for the grid only;
        ``highlight``, ``show_table``, ``ax``, ``snapshot_ax`` and
        ``legend="full"``/``"compact"`` are for the overlay only. Passing one
        to the other layout raises ``ValueError``.

        **Which regions, and their colors.** Regions are ranked by their peak
        flux over the whole series: number 1 peaks highest. The strongest
        ``max_regions`` (8) are plotted, each with its number and its own
        color. Colors and numbers go by rank among the regions you ask for
        (``harpnums``), so hiding the weaker ones with ``min_peak_flux`` or
        ``max_regions`` doesn't change the others'. There are eight colors;
        regions ranked past them are grey. The flux axis is logarithmic, so
        missing, zero, or negative values leave a gap in the line rather than
        being clipped to the bottom of the plot.

        **Uncertainty.** Shading shows the central ``interval`` percent (68
        by default), for the HARPs and the full disk (``show_uncertainty``
        picks which); every grid panel gets the full disk's. Each band is a
        light tint outlined in its curve's color. At 68 and 95 the bands are
        exactly the ``lower_68``/``upper_68`` and ``lower_95``/``upper_95``
        columns of :meth:`harp_light_curves` and :meth:`full_disk_light_curve`
        (FOXES's nominal ±1σ and ±1.96σ); other levels use the normal
        quantile for that percentage in the same way. HARP and full-disk
        bands both come from a log-normal in the model's
        ``log10(flux + 1e-8)`` space, built from the summed raw flux and
        variance contributions; for the full disk that is exactly how the
        model forms its own intervals. Missing, nonpositive, or non-finite
        bounds leave gaps. Deterministic checkpoints get no bands. As in
        :class:`Prediction`, regional calibration has not been established.

        **Snapshot panel.** With ``show_snapshot=True``, the flux map at the
        snapshot time is added on the right, drawn over the AIA image
        (:meth:`Prediction.plot_flux_map` with ``aia_wavelength``), with the
        plotted regions boxed and numbered as on the curves. A dotted line marks the snapshot
        time on the curves. You need to have called
        ``predict_time_series(..., snapshot_time=...)`` (or
        :meth:`with_snapshot`) first. The snapshot is the observation closest
        to that time, with the earlier one winning a tie. Only plotted regions
        present at that time get boxes.

        Parameters
        ----------
        layout : {"grid", "overlay"}, default "grid"
            One panel per region, or every region on one axes. See above.
        harpnums : iterable of int or None, optional
            Which HARPs to consider, e.g. ``[1234, 5678]``. ``None`` means all
            of them, and ``[]`` none (only the totals are drawn). Wrap a
            single number in a list. Unknown numbers raise ``ValueError``.
        max_regions : int or None, default 8
            Plot at most this many regions, strongest peak first. ``None``
            plots them all.
        show_full_disk, show_observed : bool, default True
            Add the predicted full-disk flux and the measured GOES XRS-B flux
            (when the series has it) for comparison.
        show_snapshot : bool, default False
            Add the snapshot panel described above.
        show_uncertainty : bool, "harps" or "full_disk", default True
            Which uncertainty bands to draw, where the checkpoint provides
            them: ``True`` for all, ``False`` for none, ``"harps"`` for the
            regions' bands only, or ``"full_disk"`` for the full disk's only.
            The full-disk band also needs ``show_full_disk``. In the overlay,
            the regions' bands also bring the table's ``±`` column.
        interval : float, default 68
            The bands' confidence level in percent, between 0 and 100, e.g.
            ``95`` or ``90``. See **Uncertainty** above.
        min_peak_flux : float, default 0.0
            Hide HARPs whose highest flux over the whole series (not just at
            the snapshot) is below this value in W/m², e.g. ``1e-7``. Regions
            that never have a positive flux are always hidden. This affects
            the plot, not the data in the series.
        fill_gaps : bool, default True
            Bridge a region's short gaps in the HARP records with its nearest
            box, as :meth:`harp_light_curves` describes. On the snapshot maps,
            such a box is dashed.
        max_gap : str, datetime.timedelta, or None, default "1h"
            The longest time between a region's sightings that ``fill_gaps``
            bridges, e.g. ``"30min"`` or ``"2h"``. ``None`` is allowed only
            with ``fill_gaps=False``. Every line and band also breaks where
            the observations themselves are further apart than this (1 hour
            for ``None``), or than twice their usual spacing if that's longer,
            rather than drawing straight across time with no data.
        legend : bool, "full" or "compact", default True
            ``False`` leaves the legend off. In the grid, ``True`` adds a key
            to the full-disk and GOES lines (and the bands) under the panels;
            the panel headers name the regions. In the overlay, ``"full"``
            lists every region, ``"compact"`` shows a region count plus the
            comparison-line and marker keys, and ``True`` picks compact when
            there's a table or snapshot and full otherwise.
        columns : int or None, optional
            Grid only. Panels per row. Defaults to 4, or 2 beside the snapshot
            (1 for one or two regions).
        highlight : int, default 5
            Overlay only. How many of the strongest plotted regions get color.
        show_table : bool, default True
            Overlay only. Draw the region table under the curves. Has no
            effect with your own ``ax``.
        ax : matplotlib.axes.Axes or None, optional
            Overlay only. Axes for the light curves, with no table. If you're
            also showing the snapshot, pass ``snapshot_ax`` too, a different
            axes in the same figure. Otherwise leave them out and the layout,
            with the table, is made for you.
        snapshot_ax : matplotlib.axes.Axes or None, optional
            Overlay only. Axes for the snapshot map. See ``ax``.
        theme : {"light", "dark"} or None, optional
            ``"dark"`` draws on a black background (matplotlib's
            ``dark_background`` colors), with each region color in a step
            made for dark backgrounds and lighter uncertainty bands.
            ``"light"`` draws on white. ``None`` (the default) follows your
            current matplotlib style.

        Returns
        -------
        matplotlib.axes.Axes
            The grid's first region panel, or the overlay's light-curve axes.
            Use ``.figure`` for the whole figure.

        Examples
        --------
        >>> ax = series.plot_light_curves(show_snapshot=True, min_peak_flux=1e-7)
        >>> ax = series.plot_light_curves(max_regions=4, interval=95, theme="dark")
        >>> ax = series.plot_light_curves(layout="overlay", max_regions=None, highlight=3)
        >>> fig, ax = plt.subplots()
        >>> series.plot_light_curves(layout="overlay", ax=ax)
        """
        # Imported here, not at the top, so that importing helio_foxes doesn't load matplotlib.
        from ._plotting.light_curves import plot_light_curves

        return plot_light_curves(
            self, layout=layout, harpnums=harpnums, max_regions=max_regions, show_full_disk=show_full_disk,
            show_observed=show_observed, show_snapshot=show_snapshot, show_uncertainty=show_uncertainty,
            interval=interval, min_peak_flux=min_peak_flux, fill_gaps=fill_gaps, max_gap=max_gap, legend=legend,
            columns=columns, highlight=highlight, show_table=show_table, ax=ax, snapshot_ax=snapshot_ax,
            theme=theme,
        )

class AIAProcessor:
    """Download AIA images and turn them into a stack the model can use.

    Each stack has seven channels in the order 94, 131, 171, 193, 211, 304,
    and 335 Å. Processing uses the same ITI pipeline as training and gives
    you a channel-first ``float32`` array. Most of the time you'll want
    :class:`ObservationFetcher`, which wraps this class and also fetches
    HARP and GOES data.

    Parameters
    ----------
    email : str or None, optional
        Your registered JSOC email address. Defaults to the ``JSOC_EMAIL``
        environment variable.
    resolution : int, default 512
        Height and width of each processed channel, in pixels.
    tolerance : int, default 120
        How far, in seconds, each AIA frame can be from the requested time.
    n_workers : int, default 4
        Number of parallel download threads.
    """

    #: AIA channels in Å, in the order the model expects them.
    WAVELENGTHS = (94, 131, 171, 193, 211, 304, 335)
    # AIAStackDataset uses ITI's NormalizeRadiusEditor default crop padding.
    PADDING_FACTOR = 0.1

    def __init__(self, *, email: str | None = None, resolution: int = 512, tolerance: int = 120,
                 n_workers: int = 4) -> None:
        """Set up JSOC downloading; see the class docstring."""
        if resolution <= 0:
            raise ValueError("resolution must be positive")

        self.email = _jsoc_email(email)
        self.resolution = int(resolution)
        self.tolerance = int(tolerance)
        self.n_workers = int(n_workers)

    def fetch(self, time: TimeLike) -> np.ndarray:
        """Download and process all seven channels for one time.

        The raw FITS files go into a temporary folder that's deleted when
        the method returns, even if something fails along the way.

        Parameters
        ----------
        time : datetime.datetime, datetime.date, numpy.datetime64, or str
            Any format :func:`parse_timestamp` accepts.

        Returns
        -------
        numpy.ndarray
            ``float32`` array of shape ``(7, resolution, resolution)`` in
            :attr:`WAVELENGTHS` order.

        Raises
        ------
        TypeError
            If ``time`` isn't a type :func:`parse_timestamp` understands.
        FileNotFoundError
            If any channel has no frame within ``tolerance`` seconds.
        ValueError
            If processing returns the wrong shape or non-finite values.
        """
        from download.download_sdo import SDODownloader, aia_fits_filename

        time = parse_timestamp(time).replace(tzinfo=None)
        _require_jsoc_email(self.email)

        with TemporaryDirectory(prefix="foxes-aia-") as temporary_path:
            #Download the seven AIA FITS files in parallel into a temporary directory
            downloader = SDODownloader(
                base_path=temporary_path, email=self.email,
                wavelengths=[str(w) for w in self.WAVELENGTHS],
                n_workers=self.n_workers, tolerance=self.tolerance,
            )
            downloader.downloadDate(time)
            stamp = time.isoformat("T", timespec="seconds")
            filename = aia_fits_filename(time)
            paths = [
                Path(temporary_path) / str(w) / filename
                for w in self.WAVELENGTHS
            ]
            missing = [w for w, path in zip(self.WAVELENGTHS, paths)
                       if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"AIA frames missing within {self.tolerance}s of {stamp} UTC "
                    f"for wavelengths {missing}"
                )
            return self.process_files(paths)

    def process_files(self, paths: Iterable[str | Path]) -> np.ndarray:
        """Process AIA FITS files you already have on disk.

        This runs the same pipeline as :meth:`fetch`, just without the
        download, and your files are left untouched. Wrap the result with
        :meth:`Observation.from_array` to predict on it::

            paths = [Path("fits") / f"{w}.fits" for w in AIAProcessor.WAVELENGTHS]
            stack = processor.process_files(paths)
            observation = Observation.from_array(stack, timestamp="2023-08-01 12:00")

        Parameters
        ----------
        paths : iterable of str or pathlib.Path
            A list of exactly seven FITS files, one per channel, in
            :attr:`WAVELENGTHS` order. A folder name won't work here.

        Returns
        -------
        numpy.ndarray
            ``float32`` array of shape ``(7, resolution, resolution)``.
        """
        from data.convert_aia import AIAStackDataset

        paths = [Path(path) for path in paths]
        if len(paths) != len(self.WAVELENGTHS):
            raise ValueError(f"Provide seven FITS files in wavelength order {self.WAVELENGTHS}")
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        dataset = AIAStackDataset(
            data=[[str(path)] for path in paths], wavelengths=self.WAVELENGTHS,
            resolution=self.resolution, ext=".fits", allow_errors=False,
        )
        stack = np.asarray(dataset[0], dtype=np.float32)
        expected = (len(self.WAVELENGTHS), self.resolution, self.resolution)
        if stack.shape != expected or not np.isfinite(stack).all():
            raise ValueError(f"Processed AIA stack must be finite with shape {expected}; got {stack.shape}")
        return stack

    def _iter_range(self, timestamps: Sequence[datetime], *, on_error: Literal["raise", "skip"],
                    progress: bool = False) -> Generator[tuple[datetime, np.ndarray], None, None]:
        """Preprocess selected frames from one bulk JSOC metadata query."""
        from download.download_sdo import SDODownloader

        _require_jsoc_email(self.email)
        with TemporaryDirectory(prefix="foxes-aia-range-") as directory:
            #Download bulk AIA FITS files in parallel into a temporary directory, then process them.
            downloader = SDODownloader(
                base_path=directory, email=self.email,
                wavelengths=[str(w) for w in self.WAVELENGTHS],
                n_workers=self.n_workers, tolerance=self.tolerance,
            )
            for timestamp, paths in downloader.iter_download_range(
                [stamp.replace(tzinfo=None) for stamp in timestamps], on_error=on_error, progress=progress,
            ):
                try:
                    stack = self.process_files(paths)
                except Exception as exc:
                    if on_error == "raise":
                        raise
                    logger.warning("Skipping AIA preprocessing at %s: %s", timestamp, exc)
                else:
                    yield timestamp.replace(tzinfo=timezone.utc), stack
                finally:
                    for path in paths:
                        Path(path).unlink(missing_ok=True)


class HARPProcessor:
    """Look up HMI active regions (HARPs) and place their boxes on an AIA crop.

    Boxes come from the ``hmi.sharp_720s`` series on JSOC and are converted
    to percentages of the processed AIA image, so they line up with the
    flux map. That series is published weeks after the data are taken, so
    for recent times, where it has nothing yet, boxes come from the
    near-real-time series ``hmi.sharp_720s_nrt`` instead. Each region
    records its series in ``SHARP_SERIES``. NRT boxes are provisional, and
    NRT HARP numbers are their own: the same active region has a different
    number in the definitive series.
    """

    _LIMB_BBOX_EDGE_SAMPLES = 25
    #: QUALITY bits a series sets on records that are otherwise good. Every
    #: near-real-time SHARP record carries 0x400 (in Dec 2026, about 87% of
    #: them carry nothing else), so requiring QUALITY == 0 there would
    #: reject them all; any other bit still marks a record as bad.
    _IGNORED_QUALITY_BITS = {"hmi.sharp_720s_nrt": 0x400}

    def __init__(self, *, email: str | None = None, resolution: int = 512, padding_factor: float = 0.1,
                 bbox_expansion: float = 0.0, limb_height: float = 0.1, nrt_fallback: bool = True) -> None:
        """Configure JSOC access and the AIA crop geometry.

        Parameters
        ----------
        email : str or None, optional
            Your registered JSOC email address. Defaults to the
            ``JSOC_EMAIL`` environment variable.
        resolution : int, default 512
            Side length of the processed AIA image in pixels.
        padding_factor : float, default 0.1
            How far the AIA crop extends past the solar limb, as a fraction
            of the solar radius.
        bbox_expansion : float, default 0.0
            Fraction of each box's width and height added on every side
            (0.1 grows each side by 10%). Expanded boxes are clipped to the
            image.
        limb_height : float, default 0.1
            Height above the surface, in solar radii, of the coronal loops
            each box is extended to include. Loops at that height above a
            region a projected distance ``rho`` (in solar radii) from disk
            centre appear ``limb_height * rho`` further out, so the box's
            sides facing away from disk centre are pushed out by that much,
            along the direction from disk centre: nothing at disk centre,
            the full height at the limb, where flare loops reach past the
            HARP box. 0.1 R☉ (about 70 Mm) matches the default
            ``padding_factor``, so a box at the limb reaches the edge of the
            crop. It is a geometric choice, not a fitted value. ``0`` turns
            it off.
        nrt_fallback : bool, default True
            When the definitive series has no usable regions for a time, use
            the near-real-time series ``hmi.sharp_720s_nrt``. ``False`` keeps
            to definitive HARPs only.
        """
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        if not np.isfinite(bbox_expansion) or bbox_expansion < 0:
            raise ValueError("bbox_expansion must be finite and nonnegative")
        if not np.isfinite(limb_height) or limb_height < 0:
            raise ValueError("limb_height must be finite and nonnegative")
        self.email = _jsoc_email(email)
        self.resolution = int(resolution)
        self.padding_factor = float(padding_factor)
        self.bbox_expansion = float(bbox_expansion)
        self.limb_height = float(limb_height)
        self.nrt_fallback = bool(nrt_fallback)
        self.SHARP_SERIES = "hmi.sharp_720s"
        self.NRT_SERIES = "hmi.sharp_720s_nrt"
        self.SEARCH_WINDOW = timedelta(minutes=15)
        self._QUERY_KEYS = "HARPNUM,NOAA_ARS,T_REC,LON_MIN,LON_MAX,LAT_MIN,LAT_MAX,RSUN_OBS,QUALITY"
        self._T_REC_FORMAT = "%Y.%m.%d_%H:%M:%S"
        self._drms_clients: dict[str | None, drms.Client] = {}  # See _drms_client.

    def fetch(self, time: TimeLike) -> list[dict[str, Any]]:
        """Get the HARP regions closest in time to ``time``.

        Uses the nearest HARP record with good-quality regions. Each row
        keeps the original JSOC columns, including ``HARPNUM`` and the raw
        ``NOAA_ARS`` string, plus ``SHARP_SERIES``: the JSOC series it came
        from. Regions visible in the crop also get ``top_pct``,
        ``left_pct``, ``width_pct``, and ``height_pct``. With
        ``nrt_fallback``, a time the definitive series has no usable
        regions for gets them from the near-real-time series.

        HARPs are a nice-to-have, so if the query fails or nothing usable
        turns up, you get an empty list instead of an error. An invalid
        timestamp still raises.

        Parameters
        ----------
        time : datetime.datetime, datetime.date, numpy.datetime64, or str
            Any format :func:`parse_timestamp` accepts. JSOC's own TAI
            record times aren't supported.

        Returns
        -------
        list of dict
        """
        timestamp = parse_timestamp(time).replace(tzinfo=None)
        regions = self._fetch_series(timestamp, self.SHARP_SERIES)
        if not regions and self.nrt_fallback:
            regions = self._fetch_series(timestamp, self.NRT_SERIES)
            if regions:
                logger.info("Using near-real-time HARPs (%s) for %s", self.NRT_SERIES, timestamp)
        return regions

    def _fetch_series(self, timestamp: datetime, series: str) -> list[dict[str, Any]]:
        """:meth:`fetch` from one JSOC series; ``[]`` if it has nothing usable or the query fails."""
        try:
            df = self._query_sharp(timestamp, self.email, series=series)
            if df.empty:
                return []
            nearest = self._nearest_good_t_rec(df, timestamp, series=series)
            if nearest is None:
                return []
            sweep = df.loc[df["T_REC"] == nearest]
            good = sweep.loc[self._good_quality(sweep["QUALITY"], series)]
            regions = []
            for _, row in good.iterrows():
                try:
                    box = self._bbox_to_pixel_fractions(row)
                    if box is not None:
                        regions.append({**row.to_dict(), "SHARP_SERIES": series, **box})
                except Exception as exc:  # One bad region need not hide the others.
                    logger.warning("HARP bbox transform failed for HARP %s: %s", row.get("HARPNUM"), exc)
            return regions
        except Exception as exc:  # HARP overlays are best-effort
            logger.warning("SHARP query of %s failed: %s", series, exc)
            return []

    def _query_sharp(self, timestamp: datetime, jsoc_email: str | None, *,
                     series: str | None = None) -> pd.DataFrame:
        """Query JSOC ``series`` (default ``SHARP_SERIES``) for HARP sweeps within ``SEARCH_WINDOW`` of ``timestamp``,
        via ``drms`` primarily, falling back to ``_query_sharp_via_sunpy`` if
        that raises (see its own docstring for what the fallback does and
        doesn't protect against). An empty-but-successful result is returned
        as-is, not treated as a failure -- that's real information (no HARP
        regions/no published data for this window), not something a second
        client would resolve differently.
        """
        if timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)
        start = timestamp - self.SEARCH_WINDOW
        duration_s = int(2 * self.SEARCH_WINDOW.total_seconds())
        time_param = f"{start.strftime(self._T_REC_FORMAT)}_TAI/{duration_s}s"
        series = series or self.SHARP_SERIES
        ds = f"{series}[][{time_param}]"

        logger.info("Querying JSOC via drms: %s", ds)
        try:  # pylint: disable=too-many-try-statements
            client = self._drms_client(jsoc_email)
            # With only key= (no seg or link), drms returns a single DataFrame.
            return cast(pd.DataFrame, client.query(ds, key=self._QUERY_KEYS))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning(
                "drms query failed (%s); falling back to sunpy.net.jsoc", exc
            )
            return self._query_sharp_via_sunpy(timestamp, jsoc_email, series=series)

    def _drms_client(self, email: str | None) -> drms.Client:
        """A ``drms.Client`` for ``email``, made on first use and then reused.

        Making a client checks the email with JSOC, a round trip of its own,
        so each processor keeps the ones it has made. A client that fails to
        be made isn't kept: the next query tries again.
        """
        if email not in self._drms_clients:
            self._drms_clients[email] = drms.Client(email=email)
        return self._drms_clients[email]

    def _query_sharp_via_sunpy(self, timestamp: datetime, jsoc_email: str | None, *,
                               series: str | None = None) -> pd.DataFrame:
        if timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)
        start = timestamp - self.SEARCH_WINDOW
        end = timestamp + self.SEARCH_WINDOW
        client = sunpy_jsoc.JSOCClient()
        response = client.search(
            a.Time(start.isoformat(), end.isoformat()),
            jsoc_attrs.Series(series or self.SHARP_SERIES),
            jsoc_attrs.Notify(jsoc_email),
        )
        if len(response) == 0:
            return pd.DataFrame()
        return response.show(*self._QUERY_KEYS.split(",")).to_pandas()

    def _parse_t_rec(self, t_rec: str) -> datetime:
        return datetime.strptime(t_rec.replace("_TAI", ""), self._T_REC_FORMAT)

    def _good_quality(self, quality: pd.Series, series: str | None = None) -> pd.Series:
        """Which rows have good QUALITY: 0, apart from the series' ``_IGNORED_QUALITY_BITS``."""
        values = pd.to_numeric(quality, errors="coerce")
        ignored = self._IGNORED_QUALITY_BITS.get(series or self.SHARP_SERIES, 0)
        # A missing QUALITY is never good; fillna only lets the bit test run on every row.
        return values.notna() & ((values.fillna(0).astype("int64") & ~ignored) == 0)

    def _nearest_good_t_rec(self, df: pd.DataFrame, target: datetime, *, series: str | None = None) -> str | None:
        """Choose the closest sweep containing at least one good-quality row (see :meth:`_good_quality`)."""
        if target.tzinfo is not None:
            target = target.astimezone(timezone.utc).replace(tzinfo=None)
        t_recs = sorted(
            df["T_REC"].unique(),
            key=lambda t: abs((self._parse_t_rec(str(t)) - target).total_seconds()),
        )
        for t_rec in t_recs:
            quality = df.loc[df["T_REC"] == t_rec, "QUALITY"]
            if self._good_quality(quality, series).any():
                return t_rec
        return None

    def _bbox_to_pixel_fractions(self, row: pd.Series) -> dict[str, float] | None:
        """Project a HARP heliographic box into display-space percentages.

        The HARP record's T_REC sets the observation time. Sample 25 points
        along each edge so curved projected edges near the limb are included.
        Invalid off-limb points are ignored; the result is clipped to the
        visible crop and is ``None`` when no area remains.
        """
        obstime = self._parse_t_rec(str(row["T_REC"]))
        rsun_obs = float(row["RSUN_OBS"])
        lon_min, lon_max = float(row["LON_MIN"]), float(row["LON_MAX"])
        lat_min, lat_max = float(row["LAT_MIN"]), float(row["LAT_MAX"])

        n = self._LIMB_BBOX_EDGE_SAMPLES
        lon_sweep = np.linspace(lon_min, lon_max, n)
        lat_sweep = np.linspace(lat_min, lat_max, n)
        #Building the full box by concatenating the four edges in order: bottom, top, left, right.
        lons = np.concatenate(
            [lon_sweep, lon_sweep, np.full(n, lon_min), np.full(n, lon_max)]
        )
        lats = np.concatenate(
            [np.full(n, lat_min), np.full(n, lat_max), lat_sweep, lat_sweep]
        )
        #Convert To Proper Frame
        hg = frames.HeliographicStonyhurst(
            lons * u.deg, lats * u.deg, obstime=obstime
        )
        #Transform
        hpc = hg.transform_to(
            frames.Helioprojective(observer="earth", obstime=obstime)
        )
        #Convert To Arcseconds
        tx_all = hpc.Tx.to_value(u.arcsec)
        ty_all = hpc.Ty.to_value(u.arcsec)

        valid = np.isfinite(tx_all) & np.isfinite(ty_all)
        if not valid.any():
            return None
        tx_vals, ty_vals = tx_all[valid], ty_all[valid]
        #Calculate Arcseconds Per Pixel And Crop Edges In Pixels (1.1 Solar Radii)
        arcsec_per_pixel = (
            2 * (1 + self.padding_factor) * rsun_obs / self.resolution
        )
        #Get Pixel Coordinates Of The Box Edges In The AIA Crop
        center = self.resolution / 2
        px_left = center + min(tx_vals) / arcsec_per_pixel
        px_right = center + max(tx_vals) / arcsec_per_pixel
        # AIA array rows increase northward; display rows increase downward.
        disp_top = self.resolution - (center + max(ty_vals) / arcsec_per_pixel)
        disp_bottom = self.resolution - (center + min(ty_vals) / arcsec_per_pixel)

        #Add and expansion to the harps in X / Y
        expand_x = (px_right - px_left) * self.bbox_expansion
        expand_y = (disp_bottom - disp_top) * self.bbox_expansion
        px_left -= expand_x
        px_right += expand_x
        disp_top -= expand_y
        disp_bottom += expand_y

        # Push the sides facing away from disk centre out by the projected
        # height of loops above the box (see limb_height in __init__).
        rsun_px = rsun_obs / arcsec_per_pixel
        offset_x = (px_left + px_right) / 2 - center
        offset_y = (disp_top + disp_bottom) / 2 - center
        distance = float(np.hypot(offset_x, offset_y))
        if self.limb_height > 0 and distance > 0:
            reach = self.limb_height * min(distance / rsun_px, 1.0) * rsun_px
            shift_x, shift_y = reach * offset_x / distance, reach * offset_y / distance
            px_left, px_right = px_left + min(shift_x, 0.0), px_right + max(shift_x, 0.0)
            disp_top, disp_bottom = disp_top + min(shift_y, 0.0), disp_bottom + max(shift_y, 0.0)

        px_left = max(0.0, min(px_left, self.resolution))
        px_right = max(0.0, min(px_right, self.resolution))
        disp_top = max(0.0, min(disp_top, self.resolution))
        disp_bottom = max(0.0, min(disp_bottom, self.resolution))
        if px_right <= px_left or disp_bottom <= disp_top:
            return None
        #Return BBox Coordinates As Percentages Of The AIA Crop
        return {
            "top_pct": round(disp_top / self.resolution * 100, 2),
            "left_pct": round(px_left / self.resolution * 100, 2),
            "width_pct": round((px_right - px_left) / self.resolution * 100, 2),
            "height_pct": round((disp_bottom - disp_top) / self.resolution * 100, 2),
        }


class SXRProcessor:
    """Fetch measured GOES X-ray flux to compare against predictions.

    By default the fluxes from every GOES satellite with good data are
    averaged, the same way the training targets were built
    (see ``data.align_aia_sxr``). The average is a plain mean of the
    physical fluxes, taken before any log scaling.
    """

    def __init__(self, *, tolerance: float = 120, satellite: int | None = None) -> None:
        """Set up the GOES lookup.

        Parameters
        ----------
        tolerance : float, default 120
            How far, in seconds, a GOES sample can be from the requested time.
        satellite : int or None, optional
            Use only this GOES satellite, given as a number (``18``, not
            ``"GOES-18"``). ``None`` averages all satellites with good data.
        """
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if satellite is not None and (
            isinstance(satellite, bool) or not isinstance(satellite, (int, np.integer))
            or satellite <= 0
        ):
            raise ValueError("satellite must be a positive GOES satellite number")
        self.tolerance = float(tolerance)
        self.satellite = int(satellite) if satellite is not None else None

    def fetch(self, time: TimeLike) -> dict[str, Any] | None:
        """Get the measured XRS-A (0.5–4 Å) and XRS-B (1–8 Å) flux near a time.

        Finds the GOES sample closest to ``time`` that has good XRS-B data
        (quality flag zero and a positive flux), the same selection used for
        the training targets. If two samples are equally close, the earlier
        one wins. Only satellites reporting at that exact sample time are
        averaged. Values are used as the science product reports them, with
        no interpolation or extra scaling.

        Like HARPs, GOES data is optional, so a missing sample or failed
        query returns ``None`` instead of raising. An invalid timestamp still
        raises.

        Parameters
        ----------
        time : datetime.datetime, datetime.date, numpy.datetime64, or str
            Any format :func:`parse_timestamp` accepts.

        Returns
        -------
        dict or None
            ``xrsb_flux`` and ``xrsa_flux`` in W/m² (``xrsa_flux`` is
            ``None`` if no satellite had good XRS-A data), ``timestamp`` (the
            actual UTC sample time), ``time_offset_seconds`` (sample time minus
            requested time), ``satellites`` (which ones were averaged), and
            ``measurements`` (each satellite's own values).
        """
        timestamp = parse_timestamp(time)
        try:
            from sunpy.net import Fido
            from sunpy.net.dataretriever.attrs.goes import SatelliteNumber  # a.goes.SatelliteNumber
            from sunpy.timeseries import TimeSeries
            from ._download import ManagedDownloader

            window = timedelta(seconds=self.tolerance)
            query = [
                a.Time(timestamp - window, timestamp + window),
                a.Instrument("XRS"), a.Resolution("avg1m"),
            ]
            if self.satellite is not None:
                query.append(SatelliteNumber(self.satellite))
            response = Fido.search(*query)
            if response.file_num == 0:
                return None
            candidates = []
            with TemporaryDirectory(prefix="foxes-sxr-") as directory:
                paths = Fido.fetch(
                    response, path=str(Path(directory) / "{file}"), progress=False,
                    downloader=ManagedDownloader(progress=False),
                )
                if paths.errors:
                    logger.warning("Some GOES XRS downloads failed: %s", paths.errors)
                for path in paths:
                    try:
                        series = TimeSeries(path, source="XRS")
                        candidates.extend(self._samples(series, timestamp))
                    except ModuleNotFoundError:
                        raise  # Report environment problems with installation instructions below.
                    except Exception as exc:  # One corrupt file need not hide valid measurements.
                        logger.warning("GOES XRS processing failed for %s: %s", Path(path).name, exc)
            if not candidates:
                return None
            nearest = min(candidates, key=lambda row: (
                abs(row["time_offset_seconds"]), row["timestamp"],
            ))
            # A daily file can overlap another one; count each satellite once.
            contributors = {}
            for row in candidates:
                if row["timestamp"] == nearest["timestamp"]:
                    contributors.setdefault(row["satellite"], row)
            measurements = sorted(contributors.values(), key=lambda row: (
                -int(row["satellite"].split("-")[-1]),
            ))
            short_fluxes = [row["xrsa_flux"] for row in measurements if row["xrsa_flux"] is not None]
            return {
                "timestamp": nearest["timestamp"],
                "time_offset_seconds": nearest["time_offset_seconds"],
                "xrsb_flux": float(np.mean([row["xrsb_flux"] for row in measurements])),
                "xrsa_flux": float(np.mean(short_fluxes)) if short_fluxes else None,
                "satellites": [row["satellite"] for row in measurements],
                "measurements": measurements,
            }
        except ModuleNotFoundError as exc:
            if exc.name in {"h5netcdf", "h5py"}:
                import sys
                logger.warning(
                    "GOES XRS dependency %r is missing from %s. Install into this "
                    "environment with `%s -m pip install h5netcdf h5py`; in a notebook "
                    "run `%%pip install h5netcdf h5py` and restart the kernel.",
                    exc.name, sys.executable, sys.executable,
                )
            else:
                logger.warning("GOES XRS query failed: %s", exc)
            return None
        except Exception as exc:  # Supplemental observations are best-effort.
            logger.warning("GOES XRS query failed: %s", exc)
            return None

    def _samples(self, series: GenericTimeSeries, timestamp: datetime) -> list[dict[str, Any]]:
        """Keep valid samples in the window even for files spanning a day."""
        satellite = series.observatory
        if satellite is None:
            return []
        number = int(satellite.split("-")[-1])
        if self.satellite is not None and number != self.satellite:
            return []
        df = series.to_dataframe()
        times = pd.to_datetime(df.index, utc=True)
        offsets = np.asarray((times - pd.Timestamp(timestamp)).total_seconds())
        xrsa = np.asarray(series.quantity("xrsa").to_value(u.W / u.m**2), dtype=float)
        xrsb = np.asarray(series.quantity("xrsb").to_value(u.W / u.m**2), dtype=float)
        valid = (
            (np.abs(offsets) <= self.tolerance)
            & (pd.to_numeric(df["xrsb_quality"], errors="coerce").to_numpy() == 0)
            & np.isfinite(xrsb) & (xrsb > 0)
        )
        short_valid = (
            (pd.to_numeric(df["xrsa_quality"], errors="coerce").to_numpy() == 0)
            & np.isfinite(xrsa) & (xrsa > 0)
        )
        return [
            {
                "timestamp": times[index].to_pydatetime(),
                "satellite": f"GOES-{number}",
                "xrsa_flux": float(xrsa[index]) if short_valid[index] else None,
                "xrsb_flux": float(xrsb[index]),
                "time_offset_seconds": float(offsets[index]),
            }
            for index in np.flatnonzero(valid)
        ]


def parse_timestamp(value: TimeLike) -> datetime:
    """Parse a date/time and return it as a timezone-aware UTC datetime.

    Every function in FOXES that takes a time runs it through this parser,
    so the rules here apply everywhere:

    - A date with no time means midnight.
    - A time with no timezone is treated as UTC.
    - For other timezones, give an explicit offset such as ``-04:00``.
      Abbreviations other than UTC and GMT (``EST``, for example) aren't
      recognized.

    Year-first formats work, and so do written-out month names. All-numeric
    dates like ``01/08/2023`` are rejected because the day/month order is
    ambiguous. Unix timestamps, partial dates ("August 2023"), relative
    dates, and NaT are rejected too.

    Parameters
    ----------
    value : datetime.datetime, datetime.date, numpy.datetime64, or str
        For example ``"2023-08-01"``, ``"2023-08-01T12:00:00Z"``,
        ``"2023/08/01 12:00"``, ``"2023.08.01_12:00:00_UTC"``,
        ``"August 1, 2023 12:00 UTC"``, or ``"2023-08-01T08:00:00-04:00"``.

    Returns
    -------
    datetime.datetime
        Timezone-aware UTC time.
    """
    original = value
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("timestamp cannot be NaT")
        value = np.datetime_as_string(value, unit="us")
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, datetime.min.time())
    if isinstance(value, str):
        from dateutil.parser import parse, UnknownTimezoneWarning

        value = value.strip()
        try:
            if re.match(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{4}", value):
                raise ValueError("ambiguous numeric date; use year-month-day")
            if value.endswith("_UTC"):
                value = value[:-4] + "+00:00"
            value = re.sub(r"^(\d{4})[/.](\d{2})[/.](\d{2})", r"\1-\2-\3", value)
            value = value.replace("_", "T")
            try:
                value = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                def resolve_zone(name: str | None, offset: int | None) -> timezone | None:
                    if name not in (None, "UTC", "GMT"):
                        raise ValueError(f"timezone abbreviation {name!r} is ambiguous; use a numeric offset")
                    return timezone(timedelta(seconds=offset)) if offset is not None else None

                with warnings.catch_warnings():
                    warnings.simplefilter("error", UnknownTimezoneWarning)
                    first = parse(value, default=datetime(2000, 1, 1), tzinfos=resolve_zone)
                    second = parse(value, default=datetime(2004, 2, 2), tzinfos=resolve_zone)
                if first != second:
                    raise ValueError("a complete year, month, and day are required")
                value = first
        except (ValueError, OverflowError, UnknownTimezoneWarning) as exc:
            raise ValueError(
                f"Invalid timestamp {original!r}: {exc}. Use a complete date such as "
                "'2023-08-01 12:00:00', '2023/08/01', or 'August 1, 2023'; "
                "use Z or a numeric UTC offset for timezone information."
            ) from exc
    if not isinstance(value, datetime):
        raise TypeError("timestamp must be a datetime, date, numpy.datetime64, or date string")
    if pd.isna(value):
        raise ValueError("timestamp cannot be NaT")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _cache_root() -> Path:
    """Where FOXES keeps downloaded files: ``HELIO_FOXES_CACHE``, or ``~/.cache/helio_foxes``."""
    return Path(os.environ.get("HELIO_FOXES_CACHE", "~/.cache/helio_foxes")).expanduser()


def _resolve_checkpoint(checkpoint: str | Path) -> Path:
    """Return a checkpoint file path, downloading a released checkpoint by name."""
    path = Path(checkpoint).expanduser()
    if path.is_file():
        return path.resolve()
    relative = PRETRAINED_CHECKPOINTS.get(str(checkpoint))
    if relative is None:
        raise FileNotFoundError(
            f"{checkpoint} is not a file or a released checkpoint name "
            f"({', '.join(PRETRAINED_CHECKPOINTS)})"
        )
    target = _cache_root() / relative
    if target.is_file() and str(checkpoint) == "uncertainty":
        try:
            _download(_CHECKPOINT_URL + relative, target, check_for_updates=True)
        except (URLError, OSError) as exc:
            logger.warning(
                "Could not check for an updated uncertainty checkpoint; "
                "using cached weights at %s: %s", target, exc,
            )
    elif not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        _download(_CHECKPOINT_URL + relative, target)
    return target


def _download(url: str, target: Path, *, check_for_updates: bool = False) -> None:
    """Download atomically, using HTTP validators to refresh cached weights."""
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    metadata_path = target.with_name(target.name + ".http.json")
    request_headers = {}
    metadata: Any = {}  # The saved ETag and Last-Modified, read when checking for updates.
    if check_for_updates:
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, ValueError):
            metadata = {}
        if isinstance(metadata, dict) and metadata.get("url") == url:
            for header, key in (("If-None-Match", "etag"), ("If-Modified-Since", "last_modified")):
                if isinstance(metadata.get(key), str):
                    request_headers[header] = metadata[key]
    request = Request(url, headers=request_headers) if request_headers else url
    try:
        response = urlopen(request, timeout=10)
    except HTTPError as exc:
        if exc.code == 304 and check_for_updates and target.is_file():
            exc.close()
            return
        raise

    # Some hosts return 200 despite a conditional request. Matching version
    # headers still let us close the response without downloading its body.
    if check_for_updates and request_headers:
        etag = response.headers.get("ETag")
        modified = response.headers.get("Last-Modified")
        if ((etag is not None and etag == metadata.get("etag"))
                or (etag is None and metadata.get("etag") is None
                    and modified is not None and modified == metadata.get("last_modified"))):
            with response:
                return

    partial = metadata_partial = None
    try:
        with response, NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".part", delete=False,
        ) as handle:
            partial = Path(handle.name)
            total = int(response.headers.get("Content-Length") or 0) or None
            metadata = {
                "url": url, "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            }
            received = 0
            with tqdm(total=total, unit="B", unit_scale=True, desc=f"Downloading {target.name}") as bar:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
                    received += len(chunk)
                    bar.update(len(chunk))
        if received == 0 or (total is not None and received != total):
            raise RuntimeError(f"Incomplete checkpoint download from {url}: received {received} bytes, expected {total}")
        with open(partial, "rb") as handle:
            if handle.read(64).startswith(b"version https://git-lfs"):
                raise RuntimeError(f"{url} returned a Git LFS pointer instead of the checkpoint")
        os.replace(partial, target)
        with NamedTemporaryFile(
            mode="w", dir=target.parent, prefix=f".{target.name}.", suffix=".http.json.part", delete=False,
        ) as handle:
            metadata_partial = Path(handle.name)
            json.dump(metadata, handle)
        os.replace(metadata_partial, metadata_path)
    finally:
        for path in (partial, metadata_partial):
            if path is not None:
                path.unlink(missing_ok=True)


def _jsoc_email(email: str | None) -> str | None:
    """Use the given JSOC email, falling back to the ``JSOC_EMAIL`` environment variable."""
    return email if email is not None else os.environ.get("JSOC_EMAIL")


def _require_jsoc_email(email: str | None) -> str:
    """``email``, or a clear error saying how to get one: JSOC won't hand out AIA data without it."""
    if not email:
        raise JSOCEmailRequired("Downloading AIA data needs an email registered with JSOC: pass email=... or set "
                                "JSOC_EMAIL (register at http://jsoc.stanford.edu/ajax/register_email.html)")
    return email


def _saved_observation_path(save_dir: str | Path, timestamp: datetime) -> Path:
    """Where :meth:`ObservationFetcher.fetch` and ``fetch_range`` save the observation at ``timestamp``."""
    return Path(save_dir).expanduser() / f"observation_{timestamp.strftime('%Y%m%dT%H%M%S.%fZ')}.npz"


def _utc_text(value: TimeLike) -> str:
    """``2024-05-14T16:51:00``: a time as UTC text, to the second, with no offset.

    The one way FOXES writes a time as text: in progress messages, and in
    everything the MCP server returns or remembers a time by.
    """
    return parse_timestamp(value).replace(tzinfo=None).isoformat(timespec="seconds")


def _metadata_of(item: Observation | Prediction) -> ObservationMetadata:
    """An observation's or prediction's metadata (its time and crop), which a prediction may lack."""
    if item.metadata is None:
        raise ValueError(f"This {type(item).__name__} has no metadata, so its time and crop are unknown")
    return item.metadata


def _timestamp_of(item: Observation | Prediction) -> datetime:
    """When an observation or prediction is for, as a timezone-aware UTC datetime."""
    return _metadata_of(item).timestamp


def _report(on_progress: ProgressCallback | None, done: int, total: int, message: str) -> None:
    """Pass a progress update on, if anyone asked for them."""
    if on_progress is not None:
        on_progress(done, total, message)


def _wait_to_retry(exc: Exception, attempt: int, retries: int) -> None:
    """Before trying a JSOC download again: wait, if ``exc`` is a network failure and tries are left.

    Any other error is raised again as it is. A network failure on the
    last try becomes a ``ConnectionError`` that says so in plain words.
    """
    if not _is_network_error(exc):
        raise exc
    reason = _network_reason(exc)
    if attempt >= retries:
        raise ConnectionError(f"Couldn't reach JSOC ({reason}) after {attempt + 1} tries; it may be down or "
                              "busy. Try again in a few minutes.") from exc
    delay = _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
    logger.warning("Couldn't reach JSOC (%s); trying again in %d s", reason, delay)
    sleep(delay)


def _is_network_error(exc: BaseException | None) -> bool:
    """Whether ``exc``, or an error it was raised from, is a failure to talk to a server."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (URLError, ConnectionError, TimeoutError, socket.timeout, socket.gaierror, HTTPException)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _network_reason(exc: BaseException) -> str:
    """The innermost network error's message, e.g. ``timed out``."""
    while isinstance(exc, URLError) and isinstance(exc.reason, BaseException):
        exc = exc.reason
    if isinstance(exc, URLError):
        return str(exc.reason)
    return str(exc) or type(exc).__name__


def _encode_observation_metadata(value: Any) -> Any:
    """Keep metadata JSON-safe without pickling arrays or datetime objects."""
    if isinstance(value, np.generic):
        return _encode_observation_metadata(value.item())
    if isinstance(value, datetime):
        return {"__foxes_datetime__": parse_timestamp(value).isoformat()}
    if isinstance(value, float) and not np.isfinite(value):
        return {"__foxes_float__": str(value)}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Observation metadata dictionary keys must be strings")
        return {key: _encode_observation_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_encode_observation_metadata(item) for item in value]
    if value is pd.NA:
        return None
    return value


def _decode_observation_metadata(value: dict[str, Any]) -> Any:
    if set(value) == {"__foxes_datetime__"}:
        return parse_timestamp(value["__foxes_datetime__"])
    if set(value) == {"__foxes_float__"}:
        return float(value["__foxes_float__"])
    return value


def _aia_channel(observation: Observation, wavelength: int) -> np.ndarray:
    """One channel of an observation's processed AIA stack, by wavelength in Å."""
    if wavelength not in AIAProcessor.WAVELENGTHS:
        raise ValueError(f"wavelength must be one of {AIAProcessor.WAVELENGTHS} Å, not {wavelength!r}")
    if observation.aia_data is None:
        raise ValueError("This observation has no AIA data")
    return np.asarray(observation.aia_data[AIAProcessor.WAVELENGTHS.index(wavelength)])


def _make_aia_snapshot(image: np.ndarray, observation: Observation, wavelength: int) -> Observation:
    """Copy one channel into a visualization-only Observation with its provenance."""
    metadata = observation.metadata
    return Observation(
        aia_data=np.array(image, copy=True)[np.newaxis],
        metadata=ObservationMetadata(
            timestamp=metadata.timestamp, image_shape=(1, *image.shape),
            wavelengths=(wavelength,), padding_factor=metadata.padding_factor,
            harp_bbox_expansion=metadata.harp_bbox_expansion,
            harp_limb_height=metadata.harp_limb_height,
        ),
        harp_regions=observation.harp_regions, sxr_data=observation.sxr_data,
    )


def _lognormal_flux_intervals(flux: ArrayLike, variance: ArrayLike,
                              levels: Mapping[str, float] | None = None) -> dict[str, np.ndarray]:
    """Return 68%/95% bounds in W/m² for a flux with this raw variance.

    ``levels`` maps a column suffix to its z (default ``{"68": 1.0, "95": 1.96}``);
    each gives ``lower_<suffix>`` and ``upper_<suffix>``.

    The model works in ``log10(flux + 1e-8)``, so ``flux + 1e-8`` is taken as
    log-normal, with that as its median and ``variance`` as its raw
    variance. This is exactly how the model forms its full-disk intervals
    from the summed patch variances, and a region gets the same from its
    own. The bounds are ``(flux + 1e-8) * exp(±z·s) - 1e-8``, where ``s`` is
    the log-space standard deviation; lower bounds clip at 0, as the model's
    do. Invalid inputs and nonpositive flux give NaN bounds.
    """
    import torch
    from forecasting.model import SXR_LOG_OFFSET as offset, lognormal_log_variance

    flux, variance = np.broadcast_arrays(
        np.asarray(flux, dtype=float), np.asarray(variance, dtype=float),
    )
    valid = (
        np.isfinite(flux) & (flux > 0) & np.isfinite(variance)
        & (variance >= 0)
    )
    median = flux + offset
    log_sigma = np.full(flux.shape, np.nan)
    # The log-space standard deviation of a log-normal with this median and raw variance.
    log_sigma[valid] = torch.sqrt(lognormal_log_variance(
        torch.as_tensor(median[valid]), torch.as_tensor(variance[valid]),
    )).numpy()
    bounds = {}
    for level, z in (levels or _NOMINAL_Z_BY_COLUMN).items():
        bounds[f"lower_{level}"] = np.clip(median * np.exp(-z * log_sigma) - offset, 0, None)
        bounds[f"upper_{level}"] = median * np.exp(z * log_sigma) - offset
    return bounds


#: FOXES's nominal z for its stored 68% and 95% intervals (±1σ, ±1.96σ).
_NOMINAL_Z_BY_COLUMN = {"68": 1.0, "95": 1.96}


def _interval_z(interval: float) -> float:
    """The z for a central ``interval`` percent: 1 and 1.96 at FOXES's 68 and 95, else the normal quantile."""
    message = "interval must be a percentage between 0 and 100, e.g. 68 or 95"
    if isinstance(interval, bool):
        raise ValueError(message)
    try:
        value = float(interval)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(value) or not 0 < value < 100:
        raise ValueError(message)
    nominal = {float(level): z for level, z in _NOMINAL_Z_BY_COLUMN.items()}
    #Get the z for a central interval, e.g. 1.96 for 95% (0.975 quantile). The model's stored columns are used at 68% and 95%.
    return nominal.get(value, NormalDist().inv_cdf(0.5 + value / 200))


def _interval_band(curve: pd.DataFrame, z: float) -> tuple[np.ndarray, np.ndarray] | None:
    """A light curve's ``(lower, upper)`` bounds in W/m² at ``z``; ``None`` without uncertainty.

    ``curve`` is a frame from :meth:`PredictionTimeSeries.full_disk_light_curve`
    or :meth:`~PredictionTimeSeries.harp_light_curves`. At 68% and 95% its
    stored ``lower_``/``upper_`` columns are returned as they are. Other
    levels apply :func:`_lognormal_flux_intervals` to ``total_flux`` and
    ``flux_std``, which is how the model forms its own intervals.
    """
    for column, nominal in _NOMINAL_Z_BY_COLUMN.items():
        if z == nominal and f"upper_{column}" in curve:
            return curve[f"lower_{column}"].to_numpy(float), curve[f"upper_{column}"].to_numpy(float)
    if "flux_std" not in curve:
        return None
    band = _lognormal_flux_intervals(curve["total_flux"], np.square(curve["flux_std"]), {"band": z})
    return band["lower_band"], band["upper_band"]


def _full_disk_std(flux_std_map: ArrayLike | None) -> float:
    """The full-disk standard deviation in W/m², or NaN without a ``flux_std_map``.

    The model's full-disk variance is the sum of its patch variances.
    """
    if flux_std_map is None:
        return float("nan")
    return float(np.sqrt(np.sum(np.square(flux_std_map))))


def _harp_box_patch_sum(flux_map: np.ndarray, *, top: float, left: float, width: float, height: float) -> float:
    """Sum positive patch flux where patch centers lie inside a HARP box."""
    rows, cols = flux_map.shape
    x_centers = (np.arange(cols) + 0.5) / cols * 100
    y_centers = (rows - np.arange(rows) - 0.5) / rows * 100
    inside_x = (x_centers >= left) & (x_centers <= left + width)
    inside_y = (y_centers >= top) & (y_centers <= top + height)
    return float(np.maximum(flux_map[np.ix_(inside_y, inside_x)], 0).sum())


@overload
def _harp_region_fluxes(flux_map: ArrayLike, regions: None,
                        flux_std_map: ArrayLike | None = None) -> None: ...
@overload
def _harp_region_fluxes(flux_map: ArrayLike, regions: Iterable[Mapping[str, Any]],
                        flux_std_map: ArrayLike | None = None) -> list[dict[str, Any]]: ...
def _harp_region_fluxes(flux_map: ArrayLike, regions: Iterable[Mapping[str, Any]] | None,
                        flux_std_map: ArrayLike | None = None) -> list[dict[str, Any]] | None:
    """Copy HARP boxes and sum their flux and additive variance contributions.

    Returns None exactly when ``regions`` is None.
    """
    flux_map = np.asarray(flux_map)
    patch_variance = None
    if flux_std_map is not None:
        uncertainty = np.asarray(flux_std_map, dtype=float)
        if uncertainty.ndim != 2 or uncertainty.shape != flux_map.shape:
            raise ValueError("flux_std_map must be 2D and match flux_map shape")
        if not np.isfinite(uncertainty).all() or (uncertainty < 0).any():
            raise ValueError("flux_std_map must be finite and nonnegative")
        patch_variance = np.square(uncertainty)
    if regions is None:
        return None
    results = []
    for region in regions:
        top, left, width, height = (
            float(region[key]) for key in
            ("top_pct", "left_pct", "width_pct", "height_pct")
        )
        if not np.isfinite([top, left, width, height]).all() or width <= 0 or height <= 0:
            raise ValueError("HARP boxes need finite positive width and height percentages")
        harpnum = region.get("harpnum", region.get("HARPNUM"))
        if harpnum is None:
            raise ValueError("HARP regions need a harpnum or HARPNUM identifier")
        results.append({
            **region,
            "harpnum": int(harpnum),
            "top_pct": top, "left_pct": left,
            "width_pct": width, "height_pct": height,
            "total_flux": _harp_box_patch_sum(
                flux_map, top=top, left=left, width=width, height=height,
            ),
            "flux_std": float(np.sqrt(_harp_box_patch_sum(
                patch_variance, top=top, left=left, width=width, height=height,
            ))) if patch_variance is not None else None,
        })
    return results


def _parse_gap(max_gap: str | timedelta | None) -> timedelta:
    """The ``max_gap`` option (``"30min"``, ``"2h"``, ``timedelta(hours=1)``) as a positive timedelta."""
    if isinstance(max_gap, bool) or not isinstance(max_gap, (str, timedelta, np.timedelta64)):
        raise ValueError(f"max_gap must be a duration such as '30min', '2h' or timedelta(hours=1), "
                         f"not {max_gap!r}")
    try:
        limit = pd.Timedelta(max_gap)
    except ValueError as exc:
        raise ValueError(f"max_gap {max_gap!r} is not a duration; try e.g. '30min' or '2h'") from exc
    if pd.isna(limit) or limit <= pd.Timedelta(0):
        raise ValueError(f"max_gap must be a positive duration, not {max_gap!r}")
    return limit.to_pytimedelta()


def _nearest_box(present: Mapping[int, dict[str, Any]], position: int, times: Sequence[datetime],
                 max_gap: timedelta) -> dict[str, Any] | None:
    """The region nearest in time to ``position`` that bridges its gap, or None.

    ``present`` maps prediction positions to the region seen there; ``times``
    are the predictions' times. Only gaps with the region seen on both sides,
    at most ``max_gap`` (a timedelta) apart, are bridged (earlier side on a tie).
    """
    before = max((index for index in present if index < position), default=None)
    after = min((index for index in present if index > position), default=None)
    if before is None or after is None or times[after] - times[before] > max_gap:
        return None
    nearest = before if times[position] - times[before] <= times[after] - times[position] else after
    return present[nearest]


def _is_nrt(region: Mapping[str, Any]) -> bool:
    """Whether a HARP region came from JSOC's provisional near-real-time series."""
    return str(region.get("SHARP_SERIES", "")).endswith("_nrt")


def _noaa_value(region: Mapping[str, Any]) -> Any:
    """A region's raw NOAA active-region value: JSOC's ``NOAA_ARS`` key, or ``noaa_ars``."""
    return region.get("NOAA_ARS", region.get("noaa_ars"))


def _parse_noaa_ars(value: Any) -> list[int]:
    """NOAA active-region numbers from a ``NOAA_ARS`` value (``"14477,14480"``, or a list of numbers).

    Missing values give ``[]``; zeros (JSOC's "no region") and repeats are dropped.
    """
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return []
    numbers = []
    for text in re.findall(r"\d+", str(value)):
        number = int(text)
        if number > 0 and number not in numbers:
            numbers.append(number)
    return numbers


def _goes_class(flux: float | None) -> str | None:
    """GOES class for a 1–8 Å flux in W/m², e.g. ``"M2.3"``; ``None`` if unknown.

    The number is truncated rather than rounded, so 9.97e-6 is C9.9, not C10.0.
    """
    if flux is None or not np.isfinite(flux) or flux <= 0:
        return None
    # Drop floating-point noise before truncating: a sum meant to be 2e-7 can come out 1.9999999999999998e-7,
    # which would truncate to B1.9 (and 1e-4 to M9.9).
    flux = float(f"{flux:.12g}")
    for letter, floor in (("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7), ("A", 1e-8)):
        if flux >= floor or letter == "A":
            return f"{letter}{np.floor(flux / floor * 10) / 10:.1f}"
