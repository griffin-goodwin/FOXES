"""The FOXES MCP server's notebook, kept running: the package calls behind every tool.

Each tool runs the same FOXES API code a notebook would. A notebook keeps
its model and fetcher in variables between cells; a server answers calls for
hours, so :class:`Service` keeps them instead:

=======================================  ===============================================================
:class:`Service` method                  The notebook code it runs
=======================================  ===============================================================
``model(name)``                          ``model = FOXESModel(name)``, once per model
``observation(time)``                    ``fetcher.fetch(time, save_dir=folder)``
``predict(time)``                        ``model.predict(fetcher.fetch(time, save_dir=folder))``
``curve(times, step)``                   ``model.predict_time_series(fetcher.fetch_range(..., save_dir=folder))``
``light_curve(start, end, cadence)``     ``curve`` for a tool's ``start``/``end``, choosing the times
``with_snapshot(series, time)``          ``series.with_snapshot(fetcher.fetch(time, save_dir=folder))``
=======================================  ===============================================================

Every method that takes a time also takes the text a tool was given
(``"2024-05-14 16:51"``, ``"latest"``), so the tools pass their arguments
straight through.

Saving and reusing observations, progress messages, retrying when JSOC
drops the connection, and redrawing HARP boxes saved with other settings are
all the package's own (:class:`~helio_foxes.ObservationFetcher`). On top of
that, the server only adds what a long-running process needs:

- ``"latest"`` as a time: the newest complete AIA record;
- predictions and the last few light curves kept in memory, because every
  image link is a separate request that would otherwise predict again;
- asking JSOC again for the HARPs of an observation saved with none (JSOC
  hadn't published them yet when it was fetched);
- printed output sent to stderr: on the stdio transport, stdout carries the
  conversation with the client;
- one lock, so calls take turns with JSOC, the model and Matplotlib.

Settings come from environment variables, read when the server starts:

``JSOC_EMAIL`` (or ``FOXES_JSOC_EMAIL``)
    Registered JSOC email for AIA, HARP, and "latest" lookups. Without it,
    the server asks the user for one the first time a tool needs it (see
    ``server._with_jsoc_email``).
``HELIO_FOXES_CACHE``
    Cache root, shared with the checkpoints (default ``~/.cache/helio_foxes``).
    The server keeps its files in an ``mcp`` folder inside it.
``FOXES_MODEL``
    Default model name (default ``uncertainty``).
``FOXES_MODELS``
    Extra models as comma-separated ``name=/path/to/model.ckpt`` pairs.
``FOXES_HARP_BBOX_EXPANSION``, ``FOXES_HARP_LIMB_HEIGHT``
    The fetcher's ``harp_bbox_expansion`` and ``harp_limb_height`` (defaults
    0 and 0.1, as in the package).
``FOXES_JSOC_WORKERS``
    Parallel AIA downloads per time, the fetcher's ``n_workers`` (default 4).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import sys
import threading
from collections import OrderedDict
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, SupportsFloat

from ..api import (
    PRETRAINED_CHECKPOINTS,
    FOXESModel,
    JSOCEmailRequired,
    Observation,
    ObservationFetcher,
    PredictionTimeSeries,
    _cache_root,
    _full_disk_std,
    _goes_class,
    _is_nrt,
    _noaa_value,
    _parse_noaa_ars,
    _report,
    _saved_observation_path,
    _timestamp_of,
    _utc_text,
    parse_timestamp,
)
from . import _lookups

if TYPE_CHECKING:
    from .._typing import ProgressCallback, TimeLike
    from ..api import Prediction

logger = logging.getLogger(__name__)

#: Pass this instead of a time to use the newest complete AIA record.
LATEST = "latest"
#: Light curves sample at most this many times per call, however fine the
#: requested cadence: each uncached time is a full AIA download.
MAX_CURVE_POINTS = 200
#: Without a cadence, a light curve samples at most this many times.
DEFAULT_CURVE_POINTS = 48
#: Cadences, in seconds, a light curve rounds up to; longer ones are whole days.
ROUND_CADENCES = (12, 24, 36, 60, 120, 180, 300, 600, 900, 1200, 1800, 3600, 7200, 10800, 21600, 43200, 86400)
#: How many predictions, and how many finished light curves, to keep in memory.
PREDICTION_CACHE_SIZE = 512
CURVE_CACHE_SIZE = 16

UNCERTAINTY_WARNING = (
    "The prediction intervals and flux_std values are model-derived: treat them with caution."
)
_MODEL_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_HAS_CLOCK_TIME = re.compile(r"\d:\d\d")


@dataclass
class Settings:
    """Server settings; see the module docstring for the environment variables."""

    email: str | None = None
    cache_dir: Path = Path("~/.cache/helio_foxes/mcp")
    default_model: str = "uncertainty"
    extra_models: dict[str, str] = field(default_factory=dict)
    harp_bbox_expansion: float = 0.0
    harp_limb_height: float = 0.1
    jsoc_workers: int = 4

    @classmethod
    def from_environment(cls) -> Settings:
        root = _cache_root()  # Shared with the model checkpoints.
        extra = {}
        for entry in filter(None, (part.strip() for part in os.environ.get("FOXES_MODELS", "").split(","))):
            name, _, path = (piece.strip() for piece in entry.partition("="))
            name = name.lower()
            if not path or not _MODEL_NAME.match(name) or name in PRETRAINED_CHECKPOINTS or name in extra:
                raise ValueError(f"FOXES_MODELS entry {entry!r} must be a new name=path pair")
            extra[name] = path
        settings = cls(
            email=os.environ.get("JSOC_EMAIL") or os.environ.get("FOXES_JSOC_EMAIL") or None,
            cache_dir=root / "mcp",
            default_model=os.environ.get("FOXES_MODEL", "uncertainty").strip().lower(),
            extra_models=extra,
            harp_bbox_expansion=float(os.environ.get("FOXES_HARP_BBOX_EXPANSION", 0)),
            harp_limb_height=float(os.environ.get("FOXES_HARP_LIMB_HEIGHT", 0.1)),
            jsoc_workers=int(os.environ.get("FOXES_JSOC_WORKERS", 4)),
        )
        if settings.jsoc_workers < 1:
            raise ValueError("FOXES_JSOC_WORKERS must be at least 1")
        if settings.default_model not in settings.model_checkpoints():
            raise ValueError(f"FOXES_MODEL {settings.default_model!r} is not an available model")
        return settings

    def model_checkpoints(self) -> dict[str, str]:
        """``{model name: checkpoint}``: released names map to themselves."""
        return {**{name: name for name in PRETRAINED_CHECKPOINTS}, **self.extra_models}


class Service:
    """The models, the fetcher and recent results, kept between tool calls (see the module docstring)."""

    def __init__(self, settings: Settings | None = None, *, fetcher: ObservationFetcher | None = None) -> None:
        self.settings = settings or Settings.from_environment()
        self.fetcher = fetcher or ObservationFetcher(
            email=self.settings.email, harp_bbox_expansion=self.settings.harp_bbox_expansion,
            harp_limb_height=self.settings.harp_limb_height, n_workers=self.settings.jsoc_workers,
        )
        self.lock = threading.RLock()
        self._models: dict[str, FOXESModel] = {}
        self._predictions: OrderedDict[tuple[str, str], Prediction] = OrderedDict()
        self._curves: OrderedDict[tuple[str, str, str, int], PredictionTimeSeries] = OrderedDict()

    @property
    def observation_dir(self) -> Path:
        """The ``save_dir`` every fetch uses."""
        return self.settings.cache_dir / "observations"

    # Times
    #
    # Tools take times as text. These turn that text into timezone-aware UTC
    # datetimes ("latest" means asking JSOC for its newest complete AIA record),
    # and choose the sample times of a light curve.

    def resolve_time(self, value: TimeLike) -> datetime:
        """A timezone-aware UTC time from any format ``parse_timestamp`` takes, or ``"latest"``."""
        if isinstance(value, str) and value.strip().lower() == LATEST:
            return _lookups.latest_aia_time(self.require_email())
        return parse_timestamp(value)

    def resolve_range(self, start: TimeLike, end: TimeLike) -> tuple[datetime, datetime]:
        """``(start, end)`` UTC times; a date-only ``end`` covers that whole day."""
        start_time, end_time = self.resolve_time(start), self.resolve_time(end)
        if isinstance(end, str) and end.strip().lower() != LATEST and not _HAS_CLOCK_TIME.search(end):
            end_time += timedelta(days=1, seconds=-1)
        if start_time > end_time:
            raise ValueError("start must be at or before end")
        return start_time, end_time

    def curve_times(self, start: datetime, end: datetime,
                    cadence_seconds: float | None = None) -> tuple[list[datetime], int]:
        """``(times, cadence in seconds)`` for a light curve: start, then every step to ``end``.

        Without ``cadence_seconds``, the cadence is the shortest round one
        (12 s, 1 min, 2 min, 5 min, ... 1 day) giving at most
        :data:`DEFAULT_CURVE_POINTS` times, so repeated calls share saved
        times. A cadence giving more than :data:`MAX_CURVE_POINTS` times is
        widened to the shortest round one that doesn't. Cadences are whole
        seconds, as ``fetch_range`` requires.
        """
        if cadence_seconds is not None and not cadence_seconds > 0:
            raise ValueError("cadence_seconds must be positive")
        span = (end - start).total_seconds()
        if cadence_seconds is None:
            step = _round_cadence(span / (DEFAULT_CURVE_POINTS - 1))
        else:
            step = max(math.ceil(cadence_seconds), 1)
        if span // step + 1 > MAX_CURVE_POINTS:
            step = _round_cadence(span / (MAX_CURVE_POINTS - 1))
        return [start + timedelta(seconds=index * step) for index in range(int(span // step) + 1)], step

    def require_email(self) -> str:
        """The JSOC email, which "latest" and the HARP lookups need (the fetcher checks its own)."""
        if not self.settings.email:
            raise JSOCEmailRequired("Set JSOC_EMAIL to an email registered at "
                                    "http://jsoc.stanford.edu/ajax/register_email.html")
        return self.settings.email

    def set_email(self, email: str) -> None:
        """Use ``email`` for JSOC from now on, as if the server had started with ``JSOC_EMAIL`` set to it."""
        with self.lock:
            self.settings.email = email
            self.fetcher.aia_processor.email = email
            self.fetcher.harp_processor.email = email

    # Models
    #
    # A model is loaded the first time it's asked for (downloading its weights
    # the very first time) and kept for the life of the server.

    def resolve_model_name(self, name: str | None) -> str:
        name = (name or self.settings.default_model).strip().lower()
        if name not in self.settings.model_checkpoints():
            raise ValueError(f"Unknown model {name!r}; available: {', '.join(self.settings.model_checkpoints())}")
        return name

    def model(self, name: str | None = None,
              on_progress: ProgressCallback | None = None) -> tuple[str, FOXESModel]:
        """``(name, FOXESModel)``, loading the model the first time it's used."""
        name = self.resolve_model_name(name)
        with self.lock:
            if name not in self._models:
                _report(on_progress, 0, 1, f"Loading the {name} model (the first time downloads its weights)")
                with _stdout_to_stderr():
                    self._models[name] = FOXESModel(self.settings.model_checkpoints()[name])
            return name, self._models[name]

    def checkpoint_label(self, name: str) -> str:
        """The checkpoint file behind a model name, as reported to clients."""
        return PRETRAINED_CHECKPOINTS.get(name) or Path(self.settings.model_checkpoints()[name]).name

    # Observations and predictions
    #
    # Three layers, each reusing the one below:
    #
    # - observations are saved to disk by the fetcher (save_dir), so a time is
    #   downloaded from JSOC once, ever;
    # - predictions are kept in memory (_predictions, up to
    #   PREDICTION_CACHE_SIZE), so a tool call and the image link it returns
    #   share one model run;
    # - finished light curves are kept in memory too (_curves, up to
    #   CURVE_CACHE_SIZE), keyed by model, first and last time, and cadence.
    #
    # Both in-memory caches drop the least recently used entry when full.

    def observation(self, when: datetime, on_progress: ProgressCallback | None = None) -> Observation:
        """``fetcher.fetch(when, save_dir=...)``: the saved file if there is one, else downloaded and saved."""
        with self.lock, _stdout_to_stderr():
            return self.fetcher.fetch(when, save_dir=self.observation_dir, on_progress=on_progress)

    def predict(self, when: TimeLike, model: str | None = None, *,
                on_progress: ProgressCallback | None = None) -> tuple[str, Prediction, Observation]:
        """``(model name, Prediction, Observation)``: ``model.predict(observation(when))``, remembered.

        ``when`` is anything :meth:`resolve_time` takes. A remembered
        prediction is returned as it is. Otherwise, an observation saved with
        no HARPs gets one more HARP lookup before the model runs (see
        :meth:`_add_late_regions`).
        """
        when = self.resolve_time(when)
        name, foxes = self.model(model, on_progress)
        key = (name, _utc_text(when))
        with self.lock:
            was_saved = self.observation_path(when).exists()
            observation = self.observation(when, on_progress)
            if key in self._predictions:
                self._predictions.move_to_end(key)
                return name, self._predictions[key], observation
            if was_saved and observation.harp_regions == []:
                observation = self._add_late_regions(when, observation)
            _report(on_progress, 2, 3, f"Running the FOXES {name} model")
            with _stdout_to_stderr():
                self._remember(key, foxes.predict(observation))
            return name, self._predictions[key], observation

    def _add_late_regions(self, when: datetime, observation: Observation) -> Observation:
        """``observation`` with any HARPs JSOC has published since it was saved, saved again with them.

        HARPs can be published weeks after the AIA images, so a saved
        observation with none may just predate them.
        """
        with _stdout_to_stderr():
            regions = self.fetcher.fetch(when, include_aia=False, include_sxr=False).harp_regions
        if not regions:
            return observation
        observation = replace(observation, harp_regions=regions)
        observation.save(self.observation_path(when), overwrite=True)
        return observation

    def curve(self, times: Sequence[datetime], step: int, model: str | None = None,
              on_progress: ProgressCallback | None = None) -> tuple[str, PredictionTimeSeries]:
        """``(model name, PredictionTimeSeries)``: ``predict_time_series(fetch_range(...))``, remembered.

        Times with no AIA data are skipped. Each prediction is also kept for
        :meth:`predict`, so asking about one of the curve's times is quick.
        """
        name, foxes = self.model(model, on_progress)
        key = (name, _utc_text(times[0]), _utc_text(times[-1]), step)
        with self.lock:
            if key in self._curves:
                self._curves.move_to_end(key)
                return name, self._curves[key]
            with _stdout_to_stderr():
                observations = self.fetcher.fetch_range(
                    times[0], times[-1], cadence=step, on_error="skip", save_dir=self.observation_dir,
                    on_progress=on_progress,
                )
                series = foxes.predict_time_series(observations)
            for prediction in series.predictions:
                self._remember((name, stamp(prediction)), prediction)
            self._curves[key] = series
            while len(self._curves) > CURVE_CACHE_SIZE:
                self._curves.popitem(last=False)
            return name, series

    def light_curve(self, start: TimeLike, end: TimeLike, cadence_seconds: float | None = None,
                    model: str | None = None, on_progress: ProgressCallback | None = None,
                    ) -> tuple[str, PredictionTimeSeries, list[datetime], int]:
        """``(model name, series, sample times, cadence)`` from ``start`` to ``end``, as the tools ask for them.

        :meth:`resolve_range`, then :meth:`curve_times`, then :meth:`curve`.
        Raises ValueError if no time in the range has AIA data.
        """
        times, step = self.curve_times(*self.resolve_range(start, end), cadence_seconds)
        name, series = self.curve(times, step, model, on_progress)
        if not series.predictions:
            raise ValueError("No AIA data in this range; try other times")
        return name, series, times, step

    def with_snapshot(self, series: PredictionTimeSeries, when: TimeLike,
                      wavelength: int = 193) -> PredictionTimeSeries:
        """``series.with_snapshot(...)`` at the prediction time nearest ``when`` (the earlier on a tie)."""
        chosen = nearest_time(series, self.resolve_time(when))
        return series.with_snapshot(self.observation(chosen), wavelength=wavelength)

    def _remember(self, key: tuple[str, str], prediction: Prediction) -> None:
        # Without its AIA stack (about 7 MB): 512 of them would hold gigabytes, and the images are
        # drawn from the observation, which is reloaded from disk when needed.
        self._predictions[key] = replace(prediction, aia_data=None)
        while len(self._predictions) > PREDICTION_CACHE_SIZE:
            self._predictions.popitem(last=False)

    def observation_path(self, when: datetime) -> Path:
        """Where the fetcher saves ``when`` in :attr:`observation_dir`."""
        return _saved_observation_path(self.observation_dir, when)


# Times within results.


def stamp(prediction: Prediction) -> str:
    """The prediction's time as UTC text, ``2024-05-14T16:51:00``: how tools, links and caches name it."""
    return _utc_text(_timestamp_of(prediction))


def peak_time(series: PredictionTimeSeries) -> datetime:
    """When the series' full-disk prediction is highest."""
    return _timestamp_of(max(series.predictions, key=lambda prediction: prediction.total_flux))


def nearest_time(series: PredictionTimeSeries, when: datetime) -> datetime:
    """The series' prediction time nearest ``when``; the earlier one on a tie."""
    times = [_timestamp_of(prediction) for prediction in series.predictions]
    return min(times, key=lambda moment: (abs(moment - when), moment))


# Turning results into JSON for the tools.
#
# MCP results must be plain JSON: no NumPy numbers, NaN or infinity. These
# build the dicts predict_flux returns and save_results writes, with every
# number passed through _number (a float, or None for missing or non-finite).


def summarize(model_name: str, prediction: Prediction, observation: Observation | None = None) -> dict[str, Any]:
    """One prediction's headline numbers and active regions, JSON-ready, as ``predict_flux`` returns them.

    ``harp_regions`` (from :func:`active_regions`) is ``None`` when HARPs
    weren't looked up, and ``[]`` when they were and there were none.
    """
    regions = active_regions(prediction) if prediction.harp_contributions is not None else None
    sxr = observation.sxr_data if observation is not None else None
    return {
        "timestamp": stamp(prediction),
        "model": model_name,
        "total_flux": _number(prediction.total_flux),
        "goes_class": _goes_class(prediction.total_flux),
        "prediction_intervals": (
            {level: [_number(low), _number(high)] for level, (low, high) in prediction.prediction_intervals.items()}
            if prediction.prediction_intervals else None
        ),
        "flux_std": _number(_full_disk_std(prediction.flux_std_map)),  # None without a flux_std_map.
        "ground_truth": _number(prediction.ground_truth),
        "ground_truth_goes_class": _goes_class(prediction.ground_truth),
        "goes_satellites": list(sxr.get("satellites") or []) if sxr else None,
        "flux_scale_factor": _number(prediction.flux_scale_factor),
        "harp_region_count": len(regions) if regions is not None else None,
        "top_region": regions[0]["label"] if regions else None,
        "top_region_flux": regions[0]["total_flux"] if regions else None,
        "harp_regions": regions,
    }


def active_regions(prediction: Prediction) -> list[dict[str, Any]]:
    """``Prediction.harp_contributions`` as JSON-ready dicts, strongest first.

    ``total_flux`` and ``flux_std`` are the package's own region sums.
    ``share_of_total_pct`` divides by the prediction's ``total_flux``.
    """
    total = prediction.total_flux
    rows = []
    for region in prediction.harp_contributions or []:
        noaa = _parse_noaa_ars(_noaa_value(region))
        flux = _number(region["total_flux"])
        provisional = _is_nrt(region)
        rows.append({
            "harpnum": int(region["harpnum"]),
            "noaa_ars": noaa,
            "label": _region_label(int(region["harpnum"]), noaa) + (" [NRT]" if provisional else ""),
            "provisional": provisional,
            "total_flux": flux,
            "flux_std": _number(region.get("flux_std")),
            "goes_class": _goes_class(flux),
            "share_of_total_pct": round(100 * flux / total, 2) if flux is not None and total and total > 0 else None,
            **{key: _number(region[key]) for key in ("top_pct", "left_pct", "width_pct", "height_pct")},
        })
    return sorted(rows, key=lambda row: (-(row["total_flux"] or 0), row["harpnum"]))


def _region_label(harpnum: int, noaa: Sequence[int]) -> str:
    """``HARP 14867 (AR14482)``, ``HARP 14825 (AR14477/AR14480)``, or ``HARP 14843`` with no NOAA number."""
    names = "/".join(f"AR{number}" for number in noaa)
    return f"HARP {harpnum} ({names})" if names else f"HARP {harpnum}"


def helio_foxes_version() -> str:
    try:
        return metadata.version("helio-foxes")
    except metadata.PackageNotFoundError:
        return "unknown"


# Small helpers.


def _round_cadence(minimum: float) -> int:
    """The shortest of :data:`ROUND_CADENCES` (or whole days) at least ``minimum`` seconds."""
    for step in ROUND_CADENCES:
        if step >= minimum:
            return step
    return math.ceil(minimum / 86400) * 86400


def _number(value: SupportsFloat | None) -> float | None:
    """A finite float, or ``None`` for missing or non-finite values."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


@contextlib.contextmanager
def _stdout_to_stderr() -> Generator[None, None, None]:
    """Send anything the package prints to stderr: on the stdio transport, stdout is the conversation."""
    with contextlib.redirect_stdout(sys.stderr):
        yield
