"""The FOXES MCP server: FOXES predictions as Model Context Protocol tools.

Start it with::

    export JSOC_EMAIL=you@example.com    # optional: without it, the server asks the user
    helio-foxes-mcp                      # http://127.0.0.1:8123/mcp/

Five tools, each matching a piece of the FOXES API:

- ``predict_flux``: :meth:`~helio_foxes.FOXESModel.predict`, with its
  active-region fluxes (``Prediction.harp_contributions``).
- ``plot_flux_map``: :meth:`~helio_foxes.Prediction.plot_flux_map` (over an
  AIA channel or on its own) or :meth:`~helio_foxes.Prediction.plot_uncertainty_map`.
- ``plot_light_curve``: :meth:`~helio_foxes.PredictionTimeSeries.plot_light_curves`, in
  either layout.
- ``find_flares``: NOAA SWPC flares, for finding times worth predicting.
- ``save_results``: the numbers and figures as CSV, JSON, and PNG files in a folder.

How the package is laid out:

- this module: the tools the AI sees, the image links they return, and the
  command line;
- :mod:`~helio_foxes.mcp._service`: the FOXES API calls behind them, the same
  as a notebook's, with what a long-running server keeps between calls;
- :mod:`~helio_foxes.mcp._render`: the package's own plots, as PNG bytes, and
  the text map;
- :mod:`~helio_foxes.mcp._lookups`: SWPC flares, and JSOC's newest records;
- :mod:`~helio_foxes.mcp._clients`: ``--register``, adding the server to the
  MCP clients installed on this computer.

This module, top to bottom (each section opens with a note on how it works):

1. The server: the FastMCP object and the shared :class:`Service`.
2. Argument types shared by several tools.
3. The five tools, each followed by the helpers only it uses.
4. Image links: the routes that draw the PNGs the plot tools link to.
5. Helpers shared by several tools.
6. The command line.

Every number comes from the FOXES API, so a tool and a notebook running the
same model at the same time agree.

``predict_flux`` and ``find_flares`` return ``structured_content={"result":
...}``. The plot tools return a link (``image_url``) to a PNG this server
draws on request, rather than the image itself, which would be far too large
for an LLM client's context. The links work only while the server is running
with the HTTP transport. Errors come back with ``is_error`` set and the
message in ``content[0].text``.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar
from urllib.parse import urlencode

import anyio
import numpy as np
import pandas as pd
from fastmcp import Context, FastMCP
from fastmcp.server.elicitation import AcceptedElicitation, get_elicitation_schema
from fastmcp.tools import ToolResult
from mcp.types import TextContent, ToolAnnotations
from mcp_types import ElicitRequest, ElicitRequestFormParams, InputRequiredResult
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import BaseModel, Field
from starlette.responses import PlainTextResponse, Response

from ..api import (
    JSOCEmailRequired,
    _goes_class,
    _metadata_of,
    _report,
    _timestamp_of,
    _utc_text,
)
from . import _lookups, _render
from ._service import (
    UNCERTAINTY_WARNING,
    Service,
    active_regions,
    helio_foxes_version,
    nearest_time,
    peak_time,
    stamp,
    summarize,
)

if TYPE_CHECKING:
    from starlette.requests import Request

    from .._typing import ProgressCallback
    from ..api import Observation, Prediction, PredictionTimeSeries

logger = logging.getLogger(__name__)

T = TypeVar("T")


# =============================================================================
# 1. The server
#
# ``mcp`` is the FastMCP server. A client receives its ``instructions`` once,
# when it connects, as an overview of how the tools fit together. Each tool's
# own description is built from its signature and docstring (section 3).
#
# Every tool is a plain ``def``. FastMCP runs plain
# functions in a worker thread, so a call that spends minutes downloading AIA
# data doesn't freeze the server: it still answers /ping, lists its tools, and
# accepts other calls, which take turns with it under ``Service.lock``. The
# worker thread is also what lets ``_progress_to`` send progress messages
# back to the client while the tool runs.
#
# ``service()`` is the one :class:`Service` the whole process shares: the
# loaded models, the observation fetcher and the in-memory caches (see
# _service).
# =============================================================================

DEFAULT_PORT = 8123

mcp = FastMCP(
    "FOXES",
    instructions=(
        "FOXES estimates the Sun's full-disk soft X-ray flux (GOES XRS-B, 1-8 Å, in W/m², "
        "the quantity flare classes A/B/C/M/X are defined on) from SDO/AIA images, and "
        "splits it among the active regions (HARPs) on the disk. A typical session: "
        "find_flares to pick a time (use an event's peak_time), predict_flux for the "
        "numbers and the regions behind them, then plot_flux_map to see where the flux "
        "comes from and plot_light_curve to see how it evolves; save_results writes them to "
        "files when the user wants to keep them. Times are UTC. The first "
        "call for a new time downloads AIA data and can take a minute; repeats are fast. "
        "Plot tools return a link to a PNG, not the image."
    ),
)

#: Every tool only reads data (and caches it), except save_results, which writes new files.
_READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)
_WRITES_FILES = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                                open_world_hint=True)

_service = None


def service() -> Service:
    """The process-wide :class:`Service`, created on first use."""
    global _service
    if _service is None:
        _service = Service()
    return _service


# =============================================================================
# 2. Argument types shared by several tools
#
# A tool's input schema, which is what the AI reads to decide what to pass,
# comes straight from its Python signature: ``Annotated[type, Field(...)]``
# gives an argument its type, its description, and any limits (``gt=0``,
# ``le=24``), and FastMCP rejects calls that break them before the tool runs.
#
# Arguments several tools share are defined once, here. Arguments only one
# tool takes are defined just above that tool. Either way, the signatures
# read one argument per line.
# =============================================================================

Time = Annotated[str, Field(description=(
    "UTC date/time, e.g. '2024-05-14T16:51:00' or '2024-05-14 16:51' (an explicit offset "
    "such as '-04:00' is also accepted), or 'latest' for the newest complete AIA record."))]
End = Annotated[str, Field(description=(
    "End of the range, same formats as start; a date with no time (e.g. '2024-05-14') "
    "means the end of that day."))]
Model = Annotated[str | None, Field(description=(
    "Which FOXES model to run. Omit for the default, 'uncertainty', which also reports "
    "prediction intervals and per-patch standard deviations. 'inverted-attention-mask', "
    "'localized-attention-mask' and 'no-attention-mask' are the deterministic models from "
    "the FOXES paper (no uncertainty)."))]
Wavelength = Literal[94, 131, 171, 193, 211, 304, 335]


# =============================================================================
# 3a. predict_flux
#
# The numbers behind every other tool: total flux, flare class, the GOES
# measurement to compare with, and the active regions the flux comes from.
#
#   Service.predict      run the model (or reuse a remembered prediction)
#   summarize            the JSON ``result``: flux, class, GOES, regions
#   _check_prediction    ``_meta``'s validation status and warnings
#   _prediction_text     the few lines of text a client shows
#
# Unlike the other tools, a failure here doesn't raise. It comes back as a
# result with ``is_error`` set and ``_meta.errors`` and ``error_type`` filled
# in, so a client that reads ``_meta`` gets it in the same shape either way.
# =============================================================================

#: Shown when HARPs come from JSOC's near-real-time series.
NRT_WARNING = ("Active regions marked [NRT] come from JSOC's near-real-time HARP series (hmi.sharp_720s_nrt), "
               "because the definitive series hasn't been published for this time yet. Their boxes are "
               "provisional, and NRT HARP numbers differ from the definitive numbers for the same region.")

IncludeFluxMap = Annotated[bool, Field(description=(
    "Return the 64×64 per-patch flux map (and, for the uncertainty model, its standard-deviation map): "
    "over 8,000 values, so only request them when you need to calculate with the values. To see where "
    "the flux is, use plot_flux_map instead."))]


@mcp.tool(title="Predict X-ray flux", annotations=_READ_ONLY)
def predict_flux(
    timestamp: Time,
    model: Model = None,
    include_flux_map: IncludeFluxMap = False,
    ctx: Context | None = None,
) -> ToolResult | InputRequiredResult:
    """Predict the Sun's soft X-ray flux at a given time, which active regions it comes from, and compare with GOES.

    Use this for any question about how bright the Sun is in X-rays at a
    time, what flare class that is, or which active region is responsible.

    ``result`` has:

    - ``total_flux``: predicted full-disk GOES XRS-B flux in W/m², and its
      ``goes_class`` (e.g. ``"M2.3"``).
    - ``prediction_intervals``: ``{"68": [low, high], "95": [low, high]}``
      in W/m², and ``flux_std``; ``uncertainty`` model only, and not
      calibrated, so treat them as indicative.
    - ``ground_truth`` / ``ground_truth_goes_class``: what GOES actually
      measured, and ``goes_satellites``; ``null`` if not published yet.
    - ``harp_regions``: the active regions (HARPs) on the disk, strongest
      first, each with ``label`` (e.g. ``HARP 14867 (AR14482)``; the NOAA part only when assigned),
      ``total_flux`` and ``goes_class`` (the flux from patches in its box),
      ``flux_std``, ``share_of_total_pct`` and its box in percent of the
      image. Boxes can overlap, so shares can add up to over 100%.
      ``provisional`` is true (and the label ends in ``[NRT]``) for regions
      from JSOC's near-real-time series, used for recent times the
      definitive series hasn't reached; their HARP numbers differ from the
      definitive ones. An empty list means no HARPs: see the warnings for
      whether JSOC hasn't published that far yet.

    ``_meta`` has ``validation_status`` (``validated`` when predicted and
    measured flare-class letters match, ``discrepant`` when not, ``pending``
    with no measurement), ``attribution_reference`` (the strongest region),
    ``warnings`` (e.g. no regions because JSOC hasn't published HARPs that
    far yet), the ``model`` and ``checkpoint``, and on failure
    ``errors`` and ``error_type``.
    """
    started = time.perf_counter()
    svc = service()
    meta: dict[str, Any] = {"tool_name": "predict_flux", "input_timestamp": timestamp,
                            "helio_foxes_version": helio_foxes_version()}
    # Try to call the model's predict() (or reuse a remembered prediction). If it fails, return a result with is_error set and the error in _meta.
    try:
        outcome = _with_jsoc_email(ctx, lambda: svc.predict(timestamp, model, on_progress=_progress_to(ctx)))
    except Exception as exc:
        meta.update(
            status="error", model=model or svc.settings.default_model, validation_status="unvalidated",
            errors=[str(exc)], error_type=_error_type(exc), execution_time_s=time.perf_counter() - started,
        )
        return ToolResult(content=[_text(f"{type(exc).__name__}: {exc}")], structured_content={"result": None},
                          meta=meta, is_error=True)
    if isinstance(outcome, InputRequiredResult):  # Asking the user for a JSOC email.
        return outcome
    name, prediction, observation = outcome

    result = summarize(name, prediction, observation)
    if include_flux_map:
        result["flux_map"] = np.asarray(prediction.flux_map).tolist()
        result["flux_std_map"] = (np.asarray(prediction.flux_std_map).tolist()
                                  if prediction.flux_std_map is not None else None)
    validation, warnings = _check_prediction(svc, prediction, result)
    meta.update(
        status="success", model=name, checkpoint=svc.checkpoint_label(name),
        device=str(svc.model(name)[1].device), timestamp=result["timestamp"], validation_status=validation,
        attribution_reference=result["top_region"], warnings=warnings,
        execution_time_s=time.perf_counter() - started,
    )
    return ToolResult(content=[_text(_prediction_text(result))], structured_content={"result": result}, meta=meta)

# Add warnings for the prediction's validation status and for whether JSOC has published HARPs that far yet.
def _check_prediction(svc: Service, prediction: Prediction, result: Mapping[str, Any]) -> tuple[str, list[str]]:
    """``(validation status, warnings)`` for ``predict_flux``'s ``_meta``.

    The status compares the first letter of the predicted and measured flare
    classes: ``validated`` when they match, ``discrepant`` when they don't,
    ``pending`` when GOES hasn't published a measurement yet.
    """
    warnings = []
    if prediction.prediction_intervals is not None:
        warnings.append(UNCERTAINTY_WARNING)
    if prediction.flux_scale_factor != 1.0:
        warnings.append(f"Legacy correction applied: flux multiplied by {prediction.flux_scale_factor:g}.")

    if result["ground_truth"] is None:
        status = "pending"
        warnings.append("No GOES XRS-B measurement for this time yet.")
    elif (result["goes_class"] or "")[:1] == (result["ground_truth_goes_class"] or "")[:1]:
        status = "validated"
    else:
        status = "discrepant"
        warnings.append(f"Predicted class {result['goes_class']} differs from measured "
                        f"{result['ground_truth_goes_class']}.")

    regions = result["harp_regions"]
    if not regions:
        warnings.append(_missing_regions_warning(svc, _timestamp_of(prediction)))
    elif any(region["provisional"] for region in regions):
        warnings.append(NRT_WARNING)
    return status, warnings


def _prediction_text(result: Mapping[str, Any]) -> str:
    """The text a client shows: predicted (and measured) flux, then the five strongest regions."""
    headline = f"{result['timestamp']} UTC, {result['model']}: predicted {_flux_text(result['total_flux'])}"
    if result["ground_truth"] is not None:
        headline += f"; GOES measured {_flux_text(result['ground_truth'])}"
    regions = [f"  {region['label']}: {_flux_text(region['total_flux'])}, {region['share_of_total_pct']}% of the disk"
               for region in (result["harp_regions"] or [])[:5]]
    return "\n".join([headline, *regions])


def _flux_text(flux: float | None) -> str:
    return f"{flux:.2e} W/m² ({_goes_class(flux)})" if flux is not None else "unknown"


def _missing_regions_warning(svc: Service, when: datetime) -> str:
    """Why there are no regions: JSOC may not have published HARPs this far yet."""
    try:
        latest = _lookups.latest_harp_time(svc.require_email())
    except Exception as exc:  # Only an explanation; the prediction stands without it.
        logger.warning("Could not look up the newest HARP sweep: %s", exc)
        return "No active regions (HARPs) for this time."
    if when > latest:
        return (f"No active regions: JSOC has only published definitive HARPs up to {_utc_text(latest)} UTC, "
                "and its near-real-time series had none for this time either.")
    return f"No active regions (HARPs) for this time, although JSOC has published up to {_utc_text(latest)} UTC."


def _error_type(exc: BaseException) -> str:
    """``_meta.error_type`` for a failed prediction, so a client can tell retryable failures apart."""
    if isinstance(exc, ConnectionError):  # The fetcher's retries ran out.
        return "upstream_unavailable"  # Worth retrying later.
    if isinstance(exc, (ValueError, TypeError)):
        return "invalid_input"
    if isinstance(exc, JSOCEmailRequired):
        return "configuration_error"
    if isinstance(exc, FileNotFoundError):
        return "data_unavailable"
    return "internal_error"


# =============================================================================
# 3b. plot_flux_map
#
# Where on the disk the flux comes from. The tool runs (or reuses) the
# prediction, then returns two things:
#
# - a text map (_render.ascii_map), so the AI can read the picture without
#   opening anything;
# - a link to the PNG (section 4). The link carries the prediction's exact
#   time and model, so opening it reuses the prediction this call just made.
#
# The PNG itself isn't drawn here: it's drawn when the link is opened.
# =============================================================================

AIAUnderlay = Annotated[Wavelength | None, Field(description=(
    "Draw the flux map over this AIA channel (Å), as the model saw it, with the same "
    "labelled active-region boxes, as plot_flux_map(aia_wavelength=...) does; 171 or 193 show "
    "the corona's structure, 131 and 94 flaring plasma. Omit for the patch flux map alone."))]
FluxMapLayer = Annotated[Literal["flux", "uncertainty"], Field(description=(
    "'flux' (default): each patch's predicted flux. 'uncertainty': each patch's standard "
    "deviation (uncertainty model only; not calibrated; can't be drawn over AIA)."))]


@mcp.tool(title="Plot the flux map", annotations=_READ_ONLY)
def plot_flux_map(
    timestamp: Time,
    aia_wavelength: AIAUnderlay = None,
    layer: FluxMapLayer = "flux",
    model: Model = None,
    ctx: Context | None = None,
) -> ToolResult | InputRequiredResult:
    """Show where on the Sun the predicted X-ray flux comes from, as an image and as text.

    Use this to see which parts of the disk the model attributes flux to, or
    which active regions those are on the AIA image. Returns a link
    (``image_url``) to a PNG drawn by FOXES' own ``Prediction.plot_flux_map``
    (the patch map with labelled active-region boxes, drawn over the AIA
    image with ``aia_wavelength``) or
    ``plot_uncertainty_map``, and in the text the 64x64 map as text art
    (north up, denser characters for higher values, ``o`` on the solar
    limb), with the strongest active regions outlined by letter and a key
    giving each one's HARP number (with NOAA numbers when assigned), flux, class and share of the disk,
    readable without opening the link. The PNG doesn't label regions under
    1e-7 W/m²; ``predict_flux`` lists them all.
    """
    if layer == "uncertainty" and aia_wavelength is not None:
        raise ValueError("The uncertainty layer is drawn on its own; omit aia_wavelength")
    outcome = _with_jsoc_email(ctx, lambda: service().predict(timestamp, model, on_progress=_progress_to(ctx)))
    if isinstance(outcome, InputRequiredResult):
        return outcome
    name, prediction, _ = outcome
    values = prediction.flux_std_map if layer == "uncertainty" else prediction.flux_map
    if values is None:
        raise ValueError(f"Model {name!r} reports no per-patch uncertainty; use the 'uncertainty' model")

    when = stamp(prediction)
    quantity = "Per-patch flux standard deviation" if layer == "uncertainty" else "Per-patch flux"
    art = _render.ascii_map(values, padding_factor=_metadata_of(prediction).padding_factor,
                            title=f"{quantity}, {when} UTC", regions=active_regions(prediction))
    params = {"timestamp": when, "model": name, "aia_wavelength": aia_wavelength,
              "layer": None if layer == "flux" else layer}
    return _image_result("/api/flux_map.png", params, text=f"```text\n{art}\n```", structured={"ascii_art": art},
                         meta={"timestamp": when, "model": name})


# =============================================================================
# 3c. plot_light_curve
#
# How the flux evolves over a time range, per active region. The tool does
# the slow part: Service.light_curve picks the sample times, downloads any
# AIA data not yet on disk, and predicts every time. Then it returns a link
# whose query string holds the exact times, cadence and drawing options, so
# opening the link finds the finished series in Service's cache and only
# draws it.
#
# The snapshot (the flux map over AIA, beside the curves) is chosen here too,
# by _snapshot_moment: the peak by default, the sample nearest a given time,
# or none.
# =============================================================================

LightCurveCadence = Annotated[float | None, Field(description=(
    "Seconds between samples. Omit to pick a round cadence giving at most 48 samples "
    "(e.g. 2 minutes for an hour). At most 200 samples: a finer cadence is coarsened."
), gt=0)]
Theme = Annotated[Literal["light", "dark"], Field(description="Chart background.")]
SnapshotTime = Annotated[str | None, Field(description=(
    "Also show the flux map over the AIA image at one moment, beside the curves, as "
    "plot_light_curves(show_snapshot=True) does. 'peak' (default): the time of the highest "
    "predicted full-disk flux. A time: the nearest sample. 'none': the curves alone. If the "
    "user cares about a particular moment, ask them which."))]
SnapshotWavelength = Annotated[Wavelength, Field(description=(
    "AIA channel (Å) for the snapshot image: 193 (default) shows the corona, 131 and 94 "
    "show flaring plasma."))]
Layout = Annotated[Literal["grid", "overlay"], Field(description=(
    "'grid' (default): a small panel per active region, each against the full disk and GOES; "
    "easiest to read. 'overlay': all regions on one chart (the five strongest in colour, the "
    "rest grey) with a table, for comparing regions directly."))]
MaxRegions = Annotated[int, Field(description=(
    "How many active regions to plot, strongest peak first."), ge=1, le=24)]
Interval = Annotated[float, Field(description=(
    "Confidence level of the shaded uncertainty bands, in percent: 68 (default, ±1σ), 95, "
    "or any level between."), gt=0, lt=100)]


@mcp.tool(title="Plot a light curve", annotations=_READ_ONLY)
def plot_light_curve(
    start: Time,
    end: End,
    cadence_seconds: LightCurveCadence = None,
    theme: Theme = "light",
    model: Model = None,
    snapshot_time: SnapshotTime = "peak",
    snapshot_wavelength: SnapshotWavelength = 193,
    layout: Layout = "grid",
    max_regions: MaxRegions = 8,
    interval: Interval = 68,
    ctx: Context | None = None,
) -> ToolResult | InputRequiredResult:
    """Plot predicted X-ray flux over a time range, per active region, against the full disk and GOES.

    Use this to see how a flare or an active region evolves. The chart is
    ``PredictionTimeSeries.plot_light_curves`` (in the ``layout`` asked for):
    the strongest active regions' predicted flux (see
    ``max_regions``), the
    full-disk prediction, the measured GOES XRS-B flux, and by default the
    flux map over the AIA image at the peak (see ``snapshot_time``).
    Returns a link (``image_url``) to the PNG. ``_meta`` has the ``start``,
    ``end`` and ``cadence_seconds`` actually used, ``point_count``,
    ``region_count`` and ``snapshot_time``.

    Each new time is a full AIA download, so a first call over a long range
    can take minutes; times are kept, so repeats are fast. Times with no
    AIA data are skipped.
    """
    svc = service()
    outcome = _with_jsoc_email(ctx, lambda: svc.light_curve(start, end, cadence_seconds, model, _progress_to(ctx)))
    if isinstance(outcome, InputRequiredResult):
        return outcome
    name, series, times, step = outcome
    snapshot = _snapshot_moment(svc, series, snapshot_time)
    regions = _region_count(series)

    params = {"start": _utc_text(times[0]), "end": _utc_text(times[-1]), "cadence_seconds": step,
              "theme": theme, "model": name, "layout": layout, "max_regions": max_regions, "interval": interval,
              "snapshot_time": snapshot, "snapshot_wavelength": snapshot_wavelength if snapshot else None}
    meta = {"start": stamp(series.predictions[0]), "end": stamp(series.predictions[-1]), "cadence_seconds": step,
            "point_count": len(series.predictions), "requested_point_count": len(times), "region_count": regions,
            "model": name, "snapshot_time": snapshot}
    note = None if regions else "No active regions in this range: the chart shows the full disk and GOES only."
    return _image_result("/api/light_curve.png", params, text=note, meta=meta)


def _snapshot_moment(svc: Service, series: PredictionTimeSeries, choice: str | None) -> str | None:
    """The prediction time a light curve's snapshot shows, as text, or ``None`` for no snapshot."""
    if choice is None:
        return None
    keyword = choice.strip().lower()
    if keyword == "none":
        return None
    if keyword == "peak":
        return _utc_text(peak_time(series))
    return _utc_text(nearest_time(series, svc.resolve_time(choice)))


def _region_count(series: PredictionTimeSeries) -> int:
    """How many active regions appear anywhere in the series (each gets its own light curve)."""
    return len({region["harpnum"] for prediction in series.predictions
                for region in prediction.harp_contributions or []})


# =============================================================================
# 3d. find_flares
#
# The way in for most sessions: which flares happened, and when they peaked.
# The search itself is _lookups.flare_events (the HEK, filtered to SWPC's own
# list). The one subtlety is an outage: an unreachable catalogue returns
# ``[]`` like a quiet range would, so the result's ``_meta.status`` and
# warning say which it was.
# =============================================================================


@mcp.tool(title="Find flares", annotations=_READ_ONLY)
def find_flares(start: Time, end: End, ctx: Context | None = None) -> ToolResult | InputRequiredResult:
    """Find solar flares NOAA SWPC recorded between two times, to pick times worth predicting.

    Each flare is ``{start_time, peak_time, end_time, goes_class,
    noaa_ar}`` (UTC; ``noaa_ar`` is ``null`` when no region was assigned),
    sorted by peak time. Pass a ``peak_time`` to ``predict_flux`` or
    ``plot_flux_map``, or a flare's start and end to ``plot_light_curve``.
    Returns ``[]`` if there were none. If the catalogue (the HEK) can't be
    reached it also returns ``[]``, but ``_meta.status`` is ``unavailable``
    and ``_meta.warnings`` says so: that is not evidence of no flares.
    """
    times = _with_jsoc_email(ctx, lambda: service().resolve_range(start, end))  # "latest" asks JSOC.
    if isinstance(times, InputRequiredResult):
        return times
    first, last = times
    try:
        events = _lookups.flare_events(first, last)
    except _lookups.FlareCatalogueUnavailable as exc:
        logger.warning("HEK flare search failed: %s", exc)
        warning = (f"Couldn't search the flare catalogue (the HEK at lmsal.com, which serves NOAA SWPC's "
                   f"flare list): {exc}. The empty list doesn't mean there were no flares; try again later.")
        return ToolResult(content=[_text(warning)], structured_content={"result": []},
                          meta={"status": "unavailable", "warnings": [warning]})
    text = "\n".join(f"{event['goes_class']} peaking {event['peak_time']} UTC"
                     + (f" (AR{event['noaa_ar']})" if event["noaa_ar"] else "") for event in events)
    return ToolResult(content=[_text(text or "No SWPC flares in this range.")],
                      structured_content={"result": events}, meta={"status": "success", "warnings": []})


# =============================================================================
# 3e. save_results
#
# Writes what the other tools show to files the user keeps. Without ``end``
# it saves one prediction (_save_prediction); with ``end``, a light curve
# (_save_light_curve). Either way it makes a new folder that never
# overwrites an old one (_new_folder), and finishes with ``about.json``:
# the package version, the HARP settings, and what was saved.
#
# The PNGs are drawn by the same functions as the image links (section 4),
# so a saved figure matches the linked one.
# =============================================================================

SaveEnd = Annotated[str | None, Field(description=(
    "End of a range to save as light curves, same formats as start (a date with no time "
    "means the end of that day). Omit to save the single prediction at start."))]
SaveDirectory = Annotated[str | None, Field(description=(
    "Folder to save into, on the machine running this server; '~' and paths relative to the "
    "home folder work. Omit for ~/Desktop/FOXES (or FOXES_SAVE_DIR). Each call makes a new "
    "subfolder there and never overwrites."))]
SaveCadence = Annotated[float | None, Field(description=(
    "For a range: seconds between samples, as in plot_light_curve."), gt=0)]


@mcp.tool(title="Save results to files", annotations=_WRITES_FILES)
def save_results(
    start: Time,
    end: SaveEnd = None,
    directory: SaveDirectory = None,
    cadence_seconds: SaveCadence = None,
    model: Model = None,
    ctx: Context | None = None,
) -> ToolResult | InputRequiredResult:
    """Save prediction results to files (CSV, JSON, PNG) in a folder, for the user to keep or analyse.

    Use this when the user wants the numbers or figures on disk. For one
    time (``start`` only): ``prediction.json`` (everything ``predict_flux``
    returns, plus provenance), ``regions.csv`` (one row per active region),
    ``flux_map.csv`` and ``flux_std_map.csv`` (the 64x64 patch maps, row 0
    at the south), and ``flux_map.png`` and ``flux_map_aia193.png``. For a
    range (``start`` and ``end``): ``light_curve.csv`` (full disk, from
    ``PredictionTimeSeries.full_disk_light_curve``), ``region_light_curves.csv``
    (one row per region per time, from ``harp_light_curves``),
    ``predictions.json`` and ``light_curve.png`` (with the snapshot at the
    peak). Every folder also has ``about.json`` saying what made the files.
    Returns the folder and file paths.
    """
    svc = service()
    on_progress = _progress_to(ctx)
    root = Path(directory or os.environ.get("FOXES_SAVE_DIR") or "~/Desktop/FOXES").expanduser()
    if not root.is_absolute():
        root = Path.home() / root

    if end is None:
        outcome = _with_jsoc_email(ctx, lambda: _save_prediction(svc, root, start, model, on_progress))
    else:
        outcome = _with_jsoc_email(
            ctx, lambda: _save_light_curve(svc, root, start, end, cadence_seconds, model, on_progress))
    if isinstance(outcome, InputRequiredResult):
        return outcome
    folder, saved = outcome

    about = {"helio_foxes_version": helio_foxes_version(), "harp_bbox_expansion": svc.settings.harp_bbox_expansion,
             "harp_limb_height": svc.settings.harp_limb_height,
             "saved_at": _utc_text(datetime.now(timezone.utc)) + "Z", "times": "UTC", **saved}
    (folder / "about.json").write_text(json.dumps(about, indent=2))
    files = sorted(str(path) for path in folder.iterdir())
    text = f"Saved {len(files)} files to {folder}:\n" + "\n".join(f"  {Path(path).name}" for path in files)
    return ToolResult(content=[_text(text)], structured_content={"directory": str(folder), "files": files})


def _save_prediction(svc: Service, root: Path, timestamp: str, model: str | None,
                     on_progress: ProgressCallback | None) -> tuple[Path, dict[str, Any]]:
    """One time's files, in a new folder under ``root``: ``(folder, what about.json adds)``."""
    name, prediction, observation = svc.predict(timestamp, model, on_progress=on_progress)
    when = stamp(prediction)
    folder = _new_folder(root, f"foxes_{_compact(when)}_{name}")
    _report(on_progress, 1, 1, f"Writing files to {folder}")

    result = summarize(name, prediction, observation)
    (folder / "prediction.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(result["harp_regions"] or []).to_csv(folder / "regions.csv", index=False)
    np.savetxt(folder / "flux_map.csv", np.asarray(prediction.flux_map), delimiter=",", fmt="%.6e")
    if prediction.flux_std_map is not None:
        np.savetxt(folder / "flux_std_map.csv", np.asarray(prediction.flux_std_map), delimiter=",", fmt="%.6e")
    (folder / "flux_map.png").write_bytes(_flux_map_image(svc, name, prediction))
    (folder / "flux_map_aia193.png").write_bytes(
        _flux_map_image(svc, name, prediction, observation=observation, wavelength=193))
    return folder, {"model": name, "checkpoint": svc.checkpoint_label(name), "timestamp": when}


def _save_light_curve(svc: Service, root: Path, start: str, end: str, cadence_seconds: float | None,
                      model: str | None, on_progress: ProgressCallback | None) -> tuple[Path, dict[str, Any]]:
    """A light curve's files, in a new folder under ``root``: ``(folder, what about.json adds)``."""
    name, series, times, step = svc.light_curve(start, end, cadence_seconds, model, on_progress)
    first, last = _utc_text(times[0]), _utc_text(times[-1])
    folder = _new_folder(root, f"foxes_{_compact(first)}_to_{_compact(last)}_{name}")
    _report(on_progress, 1, 1, f"Writing files to {folder}")

    series.full_disk_light_curve().to_csv(folder / "light_curve.csv")
    summaries = [summarize(name, prediction) for prediction in series.predictions]
    (folder / "predictions.json").write_text(json.dumps(summaries, indent=2))
    # One row per region per time, labelled as predict_flux labels them.
    labels = {region["harpnum"]: region["label"] for summary in summaries
              for region in summary["harp_regions"] or []}
    curves = [frame.assign(harpnum=harpnum, label=labels.get(harpnum, f"HARP {harpnum}"))
              for harpnum, frame in series.harp_light_curves().items()]
    if curves:
        regions = pd.concat(curves).dropna(subset=["total_flux"]).reset_index()
        regions.sort_values(["timestamp", "harpnum"]).to_csv(folder / "region_light_curves.csv", index=False)
    pictured = svc.with_snapshot(series, peak_time(series))
    (folder / "light_curve.png").write_bytes(_light_curve_image(svc, name, pictured, times))
    return folder, {"model": name, "checkpoint": svc.checkpoint_label(name), "start": first, "end": last,
                    "cadence_seconds": step, "point_count": len(series.predictions)}


def _new_folder(root: Path, name: str) -> Path:
    """A new folder ``root/name``, or ``name_2``, ``name_3``... if that exists."""
    folder, number = root / name, 1
    while folder.exists():
        number += 1
        folder = root / f"{name}_{number}"
    folder.mkdir(parents=True)
    return folder


def _compact(utc_text: str) -> str:
    """``2024-05-14T16:51:00`` as ``20240514T165100``, for folder names."""
    return utc_text.replace("-", "").replace(":", "")


# =============================================================================
# 4. Image links
#
# The plot tools don't return images: a PNG is far too large for an AI's
# context. They return a link (_image_result, section 5) with every setting in
# its query string, and these routes draw the PNG when someone opens it:
#
#   GET /api/flux_map.png?timestamp=...&model=...
#     -> _png_response     runs the drawing in a worker thread; turns a bad
#                          or missing parameter into a 400, JSOC being
#                          unreachable into a 503
#     -> _draw_flux_map    reads the query string, gets the prediction from
#                          the Service (already cached by the tool call)
#     -> _flux_map_image   adds the title, takes the lock, calls _render
#
# /api/light_curve.png works the same way through _draw_light_curve and
# _light_curve_image. save_results calls the _*_image functions directly.
#
# Matplotlib's pyplot and its settings are global, so _*_image draw one at a
# time under ``Service.lock``. These routes share the HTTP server with
# /mcp/, so they exist only with the HTTP transport.
# =============================================================================


@mcp.custom_route("/ping", methods=["GET"])
async def ping(request: Request) -> Response:
    """Health check: 200 when the server is up."""
    return PlainTextResponse("ok")


@mcp.custom_route("/api/flux_map.png", methods=["GET"])
async def flux_map_png(request: Request) -> Response:
    return await _png_response(_draw_flux_map, dict(request.query_params))


@mcp.custom_route("/api/light_curve.png", methods=["GET"])
async def light_curve_png(request: Request) -> Response:
    return await _png_response(_draw_light_curve, dict(request.query_params))


async def _png_response(draw: Callable[[Mapping[str, str]], bytes], params: Mapping[str, str]) -> Response:
    try:
        png = await anyio.to_thread.run_sync(draw, params)
    except KeyError as exc:
        return PlainTextResponse(f"Missing query parameter {exc}", status_code=400)
    except ConnectionError as exc:  # The fetcher's retries ran out: JSOC is down or busy.
        return PlainTextResponse(str(exc), status_code=503)
    except (ValueError, RuntimeError, OSError) as exc:
        return PlainTextResponse(f"{type(exc).__name__}: {exc}", status_code=400)
    return Response(png, media_type="image/png")


def _draw_flux_map(params: Mapping[str, str]) -> bytes:
    svc = service()
    layer = params.get("layer", "flux")
    if layer not in {"flux", "uncertainty"}:
        raise ValueError("layer must be 'flux' or 'uncertainty'")
    wavelength = int(params["aia_wavelength"]) if params.get("aia_wavelength") else None
    name, prediction, observation = svc.predict(params["timestamp"], params.get("model"))
    return _flux_map_image(svc, name, prediction, layer=layer, observation=observation, wavelength=wavelength)


def _draw_light_curve(params: Mapping[str, str]) -> bytes:
    svc = service()
    cadence = float(params["cadence_seconds"]) if params.get("cadence_seconds") else None
    name, series, times, _ = svc.light_curve(params["start"], params["end"], cadence, params.get("model"))
    if params.get("snapshot_time"):
        series = svc.with_snapshot(series, params["snapshot_time"], int(params.get("snapshot_wavelength", 193)))
    # theme and layout aren't checked here: plot_light_curves raises ValueError (a 400) for any other value.
    return _light_curve_image(svc, name, series, times, theme=params.get("theme", "light"),
                              layout=params.get("layout", "grid"), max_regions=int(params.get("max_regions", 8)),
                              interval=float(params.get("interval", 68)))


def _flux_map_image(svc: Service, name: str, prediction: Prediction, *, layer: str = "flux",
                    observation: Observation | None = None, wavelength: int | None = None) -> bytes:
    """The flux map (or its uncertainty layer), alone or over AIA ``wavelength``, as PNG bytes."""
    title = f"{stamp(prediction)} UTC · FOXES {name}"
    if wavelength is not None:
        title += f" · over AIA {wavelength} Å"  # The plot's own title gives the prediction and GOES.
    elif layer == "uncertainty":
        title += " · per-patch standard deviation"
    with svc.lock:
        return _render.flux_map_png(prediction, layer=layer, observation=observation, wavelength=wavelength,
                                    title=title)


def _light_curve_image(svc: Service, name: str, series: PredictionTimeSeries, times: Sequence[datetime],
                       **options: Any) -> bytes:
    """``series``' light curves, as PNG bytes; ``options`` go to :func:`_render.light_curve_png`."""
    title = f"FOXES {name}: {_utc_text(times[0])} to {_utc_text(times[-1])} UTC"
    with svc.lock:
        return _render.light_curve_png(series, title=title, **options)


# =============================================================================
# 5. Helpers shared by several tools
#
# _progress_to   turns the tool's Context into a progress callback the
#                package's long-running calls (fetch, fetch_range, model
#                loading) can report through, from the worker thread.
# _with_jsoc_email  runs a step that may download from JSOC; if the server
#                has no JSOC email, asks the user for one and runs it again.
# _image_result  a plot tool's result: the link in the text and in
#                ``image_url``, plus ``browser_url`` on a workshop VM.
# _link          the link itself, from the base URL and query parameters.
# =============================================================================


def _progress_to(ctx: Context | None) -> ProgressCallback | None:
    """A callback, for worker threads, that sends ``(done, total, message)`` to the client.

    Clients show these while the tool runs (Claude Code does; so can any
    ``progress_handler``). The model itself only sees the final result.
    """
    if ctx is None:
        return None

    def report(done: int, total: int, message: str) -> None:
        logger.info("%s (%s/%s)", message, done, total)
        try:
            anyio.from_thread.run(ctx.report_progress, done, total, message)
        except Exception as exc:  # Progress is a courtesy; never fail the tool over it.
            logger.debug("Could not send progress: %s", exc)
    return report


JSOC_REGISTER_URL = "http://jsoc.stanford.edu/ajax/register_email.html"
#: The key of the email question in an ``InputRequiredResult``, and of its answer in ``ctx.input_responses``.
_EMAIL_REQUEST = "jsoc_email"
_EMAIL_QUESTION = (
    "FOXES downloads SDO/AIA images from JSOC (Stanford's Joint Science Operations Center), which "
    f"needs an email address registered with it; register one at {JSOC_REGISTER_URL}. The server "
    "keeps it until it stops. Set JSOC_EMAIL before starting the server to skip this question."
)
_SET_JSOC_EMAIL = f"or restart the server with JSOC_EMAIL set to an email registered at {JSOC_REGISTER_URL}."
_CANT_ASK = ("The server has no JSOC email, and this client can't be asked for one, so AIA data can't be "
             "downloaded (times already saved still work). Use a client that supports MCP elicitation, "
             + _SET_JSOC_EMAIL)


class _JSOCEmail(BaseModel):
    """The form a client shows for :data:`_EMAIL_QUESTION`."""

    email: str = Field(title="JSOC email", description=f"An email address registered at {JSOC_REGISTER_URL}",
                       json_schema_extra={"format": "email"})


def _with_jsoc_email(ctx: Context | None, run: Callable[[], T]) -> T | InputRequiredResult:
    """``run()``; if it needs a JSOC email the server doesn't have, asks the user for one and runs it again.

    Only a step that has to reach JSOC asks, so times already saved work
    without an email. How the question reaches the user depends on the MCP
    version the client speaks:

    - 2026-07-28: this returns an ``InputRequiredResult``, which the tool
      returns. The client asks the user, then calls the tool again with the
      answer in ``ctx.input_responses``, which is used here before ``run()``.
    - Earlier versions: ``ctx.elicit`` asks while the tool waits. Over
      stateless HTTP (how :func:`main` serves) these versions can't send
      the server's question, so nothing is asked.

    The answer is checked with JSOC before it's kept. Without one (the user
    declined, or the client can't ask), raises :class:`JSOCEmailRequired`
    saying how to set ``JSOC_EMAIL`` instead.
    """
    answer = _email_answer(ctx)
    if answer is not None:  # The client called again with the user's answer (2026-07-28).
        _use_email(answer.content.get("email") if answer.action == "accept" and answer.content else None)
    try:
        return run()
    except JSOCEmailRequired as exc:
        if answer is not None:  # Asked already, and the answer is in use.
            raise
        if not _can_ask_for_email(ctx):
            raise JSOCEmailRequired(_CANT_ASK) from exc
        assert ctx is not None  # _can_ask_for_email checked.
        if ctx.session.protocol_version in MODERN_PROTOCOL_VERSIONS:
            question = ElicitRequestFormParams(message=_EMAIL_QUESTION,
                                               requested_schema=get_elicitation_schema(_JSOCEmail))
            return InputRequiredResult(input_requests={_EMAIL_REQUEST: ElicitRequest(params=question)})
        try:
            reply = anyio.from_thread.run(functools.partial(ctx.elicit, _EMAIL_QUESTION, _JSOCEmail))
        except Exception as error:
            logger.warning("Could not ask the user for a JSOC email: %s", error)
            raise JSOCEmailRequired(_CANT_ASK) from error
        _use_email(reply.data.email if isinstance(reply, AcceptedElicitation) else None)
    return run()


def _email_answer(ctx: Context | None) -> Any:
    """The user's answer to :data:`_EMAIL_QUESTION` (an ``ElicitResult``) when the client sent one, else ``None``."""
    responses = ctx.input_responses if ctx is not None else None
    return (responses or {}).get(_EMAIL_REQUEST)


def _can_ask_for_email(ctx: Context | None) -> bool:
    """Whether the client can show the user a form, and this connection can carry the question to it."""
    if ctx is None:
        return False
    try:
        session = ctx.session
    except RuntimeError:  # No request to ask through.
        return False
    capabilities = session.client_capabilities
    elicitation = capabilities.elicitation if capabilities is not None else None
    if elicitation is None or (elicitation.form is None and elicitation.url is not None):  # No forms.
        return False
    return session.protocol_version in MODERN_PROTOCOL_VERSIONS or session.can_send_request


def _use_email(email: str | None) -> None:
    """Use ``email`` for JSOC until the server stops, unless JSOC says it isn't registered."""
    email = (email or "").strip()
    if not email:
        raise JSOCEmailRequired("No JSOC email was given, so AIA data can't be downloaded. Run the tool again "
                                "to be asked again, " + _SET_JSOC_EMAIL)
    if _lookups.jsoc_email_registered(email) is False:
        raise JSOCEmailRequired(f"JSOC has no registration for that email. Register it at {JSOC_REGISTER_URL} "
                                "(JSOC sends a link to confirm), then run the tool again to be asked again.")
    service().set_email(email)
    logger.info("Using the JSOC email the user gave, until the server stops")


def _image_result(path: str, params: Mapping[str, Any], *, text: str | None = None,
                  structured: dict[str, Any] | None = None, meta: dict[str, Any] | None = None) -> ToolResult:
    """A plot tool's result: the link in the text and in ``image_url``.

    With ``FOXES_PUBLIC_BASE_URL`` set (e.g. a workshop VM's address), also a
    ``browser_url`` for opening the image from another machine.
    """
    url = _link(path, **params)
    structured = {**(structured or {}), "image_url": url}
    lines = [part for part in (text, url) if part]
    public = os.environ.get("FOXES_PUBLIC_BASE_URL")
    if public:
        structured["browser_url"] = public.rstrip("/") + url.removeprefix(_base_url())
        lines.append(f"Open in a browser: {structured['browser_url']}")
    return ToolResult(content=[_text("\n".join(lines))], structured_content=structured, meta=meta)


def _link(path: str, **params: Any) -> str:
    """``base URL + path + ?query``, leaving out parameters that are ``None``."""
    query = urlencode({key: value for key, value in params.items() if value is not None})
    return f"{_base_url()}{path}?{query}"


def _base_url() -> str:
    return os.environ.get("FOXES_MCP_BASE_URL", f"http://localhost:{DEFAULT_PORT}").rstrip("/")


def _text(text: str) -> TextContent:
    return TextContent(type="text", text=text)


# =============================================================================
# 6. The command line
#
# ``helio-foxes-mcp`` either registers the server with the MCP clients on
# this computer (``--register``, see _clients) and exits, or runs it. Before
# running, it switches Matplotlib to Agg (figures are drawn off the main
# thread and only saved), sets the base URL the image links use, and creates
# the Service, so wrong settings fail at startup rather than on the first
# call.
# =============================================================================


def main(argv: Sequence[str] | None = None) -> None:
    """Run the server: ``helio-foxes-mcp [--transport http|stdio] [--host H] [--port P] [--register]``."""
    parser = argparse.ArgumentParser(prog="helio-foxes-mcp", description="Serve FOXES predictions over MCP.")
    parser.add_argument("--transport", choices=("http", "stdio"), default="http",
                        help="http (default) also serves the image links; stdio serves tools only")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (default 127.0.0.1; 0.0.0.0 to accept other machines)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    parser.add_argument("--path", default="/mcp/", help="MCP endpoint path (default /mcp/)")
    parser.add_argument("--register", action="store_true",
                        help="add the server at --port and --path to the MCP clients installed here (Claude Code, "
                             "Codex, Gemini CLI, Cursor, VS Code), then exit without starting it")
    args = parser.parse_args(argv)

    if args.register:
        from ._clients import register, report

        url = f"http://127.0.0.1:{args.port}/{args.path.strip('/')}/"
        print(report(url, register(url)))
        return

    # Images are drawn in worker threads and only ever saved, never shown. Agg is Matplotlib's
    # non-GUI backend; a GUI one (macOS's default, for one) can't open a figure off the main thread.
    import matplotlib

    matplotlib.use("Agg")
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    os.environ.setdefault("FOXES_MCP_BASE_URL", f"http://localhost:{args.port}")
    svc = service()  # Fails now, not on the first call, if the settings are wrong.
    if not svc.settings.email:
        logger.warning("JSOC_EMAIL is not set: the server will ask the user for one when a tool needs it "
                       "(a client that can't be asked can only use times already saved)")
    if args.transport == "stdio":
        mcp.run(transport="stdio", show_banner=False)
    else:
        mcp.run(transport="http", host=args.host, port=args.port, path=args.path, stateless_http=True,
                show_banner=False)


if __name__ == "__main__":
    main()
