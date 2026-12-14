"""HARP light curves against the full disk and GOES, in a grid or overlaid.

:meth:`PredictionTimeSeries.plot_light_curves
<helio_foxes.PredictionTimeSeries.plot_light_curves>` documents what the
plots show and every option. :func:`plot_light_curves` checks the options
that only one layout takes, then :func:`_plot_grid` or :func:`_plot_overlay`
draws it, in two steps:

1. :func:`_plan` works out *what* to draw, before anything is drawn: each
   region's curve and uncertainty band, ready for a log axis; which regions
   to show; and each one's number, color, name and peak. It returns a
   :class:`_Plan`. Both layouts share this step.
2. :func:`_draw_grid` (one panel per region) or :func:`_draw_overlay`
   (every region on one axes) draws that plan. Both draw each line with
   :func:`_draw_curve`, and the snapshot maps with :func:`_draw_snapshot`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num, num2date
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogFormatterSciNotation

from ..api import _goes_class, _interval_band, _interval_z, _noaa_value, _parse_gap, _timestamp_of, parse_timestamp
from .common import draw_region_table, harp_name, new_figure, table_inches
from .style import BAND_EDGE_WIDTH, Style, band_edge, ink_on, themed

if TYPE_CHECKING:
    from .._typing import ArrayLike, Axes, ColorType
    from ..api import PredictionTimeSeries

#: The most NOAA numbers a grid panel's header lists; a region with more shows two and a count,
#: "14830 (AR14481/14483 +3)", so its name fits over the panel.
HEADER_MAX_ARS = 3


def plot_light_curves(series: PredictionTimeSeries, *, layout: str, columns: int | None, highlight: int | None,
                      show_table: bool | None, legend: bool | str, ax: Axes | None, snapshot_ax: Axes | None,
                      **shared: Any) -> Axes:
    """:meth:`helio_foxes.PredictionTimeSeries.plot_light_curves`; see there for every option.

    ``shared`` holds the options both layouts take. The others belong to one layout, and passing
    one to the other layout is an error rather than being ignored. The overlay-only options
    default to None here so that "not passed" can be told apart from "passed the default".
    """
    if legend not in (True, False, "full", "compact"):
        raise ValueError("legend must be True, False, 'full', or 'compact'")
    if layout == "grid":
        overlay_only = {"highlight": highlight, "show_table": show_table, "ax": ax, "snapshot_ax": snapshot_ax}
        passed = [name for name, value in overlay_only.items() if value is not None]
        if isinstance(legend, str):
            passed.append(f"legend={legend!r}")
        if passed:
            raise ValueError(f"Only layout='overlay' takes {', '.join(passed)}")
        return _plot_grid(series, columns=columns, legend=bool(legend), **shared)
    if layout == "overlay":
        if columns is not None:
            raise ValueError("Only layout='grid' takes columns")
        overlay_legend = legend if isinstance(legend, str) else ("auto" if legend else "none")
        return _plot_overlay(series, highlight=5 if highlight is None else highlight,
                             show_table=True if show_table is None else show_table, legend=overlay_legend,
                             ax=ax, snapshot_ax=snapshot_ax, **shared)
    raise ValueError("layout must be 'grid' or 'overlay'")


@themed
def _plot_grid(series: PredictionTimeSeries, *, harpnums: Iterable[int] | None, max_regions: int | None,
               columns: int | None, show_full_disk: bool, show_observed: bool, show_snapshot: bool,
               show_uncertainty: bool | Literal["harps", "full_disk"], interval: float, min_peak_flux: float,
               fill_gaps: bool, max_gap: str | timedelta | None, legend: bool, theme: str | None) -> Axes:
    """The grid layout of :func:`plot_light_curves`: one panel per region."""
    _check_count("max_regions", max_regions, 1, allow_none=True)
    _check_count("columns", columns, 1, allow_none=True)
    if not isinstance(legend, (bool, np.bool_)):
        raise ValueError("legend must be True or False")
    plan = _plan(series, harpnums=harpnums, max_regions=max_regions, min_peak_flux=min_peak_flux,
                 show_full_disk=show_full_disk, show_observed=show_observed, show_snapshot=show_snapshot,
                 show_uncertainty=show_uncertainty, interval=interval, fill_gaps=fill_gaps, max_gap=max_gap)
    if not plan.shown:
        # No regions means no panels, so draw the full disk and GOES on one axes, as the overlay does.
        # (With no regions, the overlay's highlight and table have nothing to act on.)
        return _draw_overlay(series, plan, ax=None, snapshot_ax=None,
                             highlight=0, show_table=False, legend="auto" if legend else "none")
    return _draw_grid(series, plan, columns=columns, legend=bool(legend))


@themed
def _plot_overlay(series: PredictionTimeSeries, *, harpnums: Iterable[int] | None, max_regions: int | None,
                  highlight: int, show_full_disk: bool, show_observed: bool, show_snapshot: bool,
                  show_uncertainty: bool | Literal["harps", "full_disk"], interval: float, min_peak_flux: float,
                  fill_gaps: bool, max_gap: str | timedelta | None, show_table: bool,
                  legend: Literal["auto", "full", "compact", "none"], ax: Axes | None, snapshot_ax: Axes | None,
                  theme: str | None) -> Axes:
    """The overlay layout of :func:`plot_light_curves`: every region on one axes."""
    if legend not in {"auto", "full", "compact", "none"}:
        raise ValueError("legend must be 'auto', 'full', 'compact', or 'none'")
    _check_count("max_regions", max_regions, 1, allow_none=True)
    _check_count("highlight", highlight, 0, allow_none=False)
    plan = _plan(series, harpnums=harpnums, max_regions=max_regions, min_peak_flux=min_peak_flux,
                 show_full_disk=show_full_disk, show_observed=show_observed, show_snapshot=show_snapshot,
                 show_uncertainty=show_uncertainty, interval=interval, fill_gaps=fill_gaps, max_gap=max_gap)
    return _draw_overlay(series, plan, ax=ax, snapshot_ax=snapshot_ax,
                         highlight=highlight, show_table=show_table, legend=legend)


# ---------------------------------------------------------------------------------------------------------
# Step 1: what to draw.
# ---------------------------------------------------------------------------------------------------------

@dataclass
class _Plan:
    """Everything a light-curve plot draws, worked out before any drawing."""

    #: Each region's light curve, ready to plot (see :func:`_ready_to_plot`), with its uncertainty band
    #: in ``lower_band`` and ``upper_band``.
    curves: dict[int, pd.DataFrame]
    #: The full-disk prediction (``total_flux``) and GOES (``ground_truth``), ready to plot, with the
    #: full disk's band in ``lower_band`` and ``upper_band`` when ``disk_band``.
    totals: pd.DataFrame
    #: The regions to draw, strongest first, and how many were asked for in all ("Top 8 of 13").
    shown: list[int]
    considered: int
    #: Each region's number (1 peaks highest) and color, by rank among all the regions asked for, so
    #: hiding the weaker ones doesn't change the others'.
    numbers: dict[int, int]
    colors: dict[int, ColorType]
    #: Each shown region's name ("14867 (AR14482)"), the same with a long NOAA list cut short to fit
    #: over a grid panel ("14830 (AR14481/14483 +3)"), and the time and flux of its peak.
    names: dict[int, str]
    headers: dict[int, str]
    peaks: dict[int, tuple[pd.Timestamp, float]]
    #: What else to draw.
    show_full_disk: bool
    show_goes: bool
    show_snapshot: bool
    harp_bands: bool
    disk_band: bool
    band_label: str  # The bands' legend key, e.g. "68% Interval".
    #: The longest gap a region's box is borrowed across, for the snapshot's boxes (None: none are).
    fill_limit: timedelta | None
    #: The event title, and how to write peak times: "%H:%M", with the date too if the series spans days.
    title: str
    time_format: str
    style: Style


def _plan(series: PredictionTimeSeries, *, harpnums: Iterable[int] | None, max_regions: int | None,
          min_peak_flux: float, show_full_disk: bool, show_observed: bool, show_snapshot: bool,
          show_uncertainty: bool | str, interval: float, fill_gaps: bool,
          max_gap: str | timedelta | None) -> _Plan:
    """Work out what :func:`_plot_grid` or :func:`_plot_overlay` draws, checking the shared options on the way."""
    harp_bands, disk_bands = _which_bands(show_uncertainty)
    z = _interval_z(interval)
    totals = series.full_disk_light_curve()
    # Lines break across gaps in the observations longer than max_gap (1h without one).
    breaks = _break_limit(totals.index, _parse_gap("1h" if max_gap is None else max_gap))
    fill_limit = _parse_gap(max_gap) if fill_gaps else None  # None: no gaps are filled.
    threshold = _check_min_peak_flux(min_peak_flux)

    # Every region's curve and the totals, each with its band at the chosen interval, ready to plot.
    curves = {}
    for harpnum, curve in series.harp_light_curves(fill_gaps=fill_gaps, max_gap=fill_limit).items():
        band = _interval_band(curve, z)
        assert band is not None  # Every region curve has flux_std and the stored bounds.
        curves[harpnum] = _ready_to_plot(curve.assign(lower_band=band[0], upper_band=band[1]), breaks)
    disk_band = _interval_band(totals, z) if disk_bands and show_full_disk else None
    if disk_band is not None:
        totals = totals.assign(lower_band=disk_band[0], upper_band=disk_band[1])
    totals = _ready_to_plot(totals, breaks)

    # Rank the regions asked for by their peak over the series, so each keeps its number and color
    # however many of them are then hidden. Regions that are never positive rank last.
    requested = list(curves) if harpnums is None else list(dict.fromkeys(harpnums))
    unknown = set(requested) - curves.keys()
    if unknown:
        raise ValueError(f"No predictions for HARP numbers {sorted(unknown)}")
    if show_snapshot and series.snapshot is None:
        raise ValueError("No AIA snapshot retained; use predict_time_series(..., snapshot_time=...)")
    peaks = {harpnum: _peak(curves[harpnum]) for harpnum in requested}
    peak_flux = {harpnum: peak[1] if peak else -np.inf for harpnum, peak in peaks.items()}
    ranked = sorted(requested, key=lambda harpnum: (-peak_flux[harpnum], harpnum))
    shown = [harpnum for harpnum in ranked if peak_flux[harpnum] >= threshold][:max_regions]

    style = Style.of()
    noaa = _noaa_numbers(series)
    index = totals.index
    time_format = "%H:%M" if len(index) and index[0].date() == index[-1].date() else "%m-%d %H:%M"
    return _Plan(
        curves=curves, totals=totals, shown=shown, considered=len(requested),
        numbers={harpnum: rank + 1 for rank, harpnum in enumerate(ranked)},
        colors={harpnum: style.region(rank) for rank, harpnum in enumerate(ranked)},
        names={harpnum: harp_name(harpnum, noaa.get(harpnum)) for harpnum in shown},
        headers={harpnum: harp_name(harpnum, noaa.get(harpnum), max_ars=HEADER_MAX_ARS) for harpnum in shown},
        peaks={harpnum: cast("tuple[pd.Timestamp, float]", peaks[harpnum]) for harpnum in shown},
        show_full_disk=show_full_disk, show_goes=show_observed and bool(totals["ground_truth"].notna().any()),
        show_snapshot=show_snapshot, harp_bands=harp_bands, disk_band=disk_band is not None,
        band_label=f"{float(interval):g}% Interval", fill_limit=fill_limit,
        title=_event_title(totals, time_format), time_format=time_format, style=style,
    )


def _check_count(name: str, value: Any, smallest: int, *, allow_none: bool) -> None:
    """Raise ValueError unless ``value`` is an integer of at least ``smallest`` (or None, if allowed)."""
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < smallest:
        raise ValueError(f"{name} must be an integer of at least {smallest}" + (", or None" if allow_none else ""))


def _which_bands(show_uncertainty: bool | str) -> tuple[bool, bool]:
    """``show_uncertainty`` as (draw the regions' bands, draw the full disk's)."""
    if isinstance(show_uncertainty, (bool, np.bool_)):
        return bool(show_uncertainty), bool(show_uncertainty)
    if show_uncertainty in ("harps", "full_disk"):
        return show_uncertainty == "harps", show_uncertainty == "full_disk"
    raise ValueError("show_uncertainty must be True, False, 'harps' or 'full_disk'")


def _check_min_peak_flux(min_peak_flux: Any) -> float:
    """``min_peak_flux`` as a float, or ValueError unless it's one finite, nonnegative number."""
    try:
        if not np.isscalar(min_peak_flux):
            raise ValueError("not scalar")
        threshold = float(min_peak_flux)
    except (ValueError, TypeError) as exc:
        raise ValueError("min_peak_flux must be finite and nonnegative (W/m²)") from exc
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("min_peak_flux must be finite and nonnegative (W/m²)")
    return threshold


def _break_limit(index: pd.Index, max_gap: timedelta) -> timedelta:
    """The longest step between observations (a UTC time ``index``) a plotted line crosses.

    ``max_gap``, or twice the usual step if that's longer, so a sparse
    cadence (say every 2 hours) still draws lines between its observations.
    """
    if len(index) < 2:
        return max_gap
    usual = pd.Timedelta(pd.Series(index).diff().dropna().median()).to_pytimedelta()  # Whatever the index's unit.
    return max(max_gap, 2 * usual)


def _ready_to_plot(frame: pd.DataFrame, breaks: timedelta | None) -> pd.DataFrame:
    """``frame``'s fluxes ready for a log axis: zero, negative and missing values become gaps (NaN).

    So do steps between observations longer than ``breaks`` (see
    :func:`_break_gaps`), so lines and bands stop there instead of drawing
    straight across time with no data.
    """
    frame = _break_gaps(frame, breaks)
    fluxes = [column for column in ("total_flux", "ground_truth", "lower_band", "upper_band") if column in frame]
    return frame.assign(**{column: _positive_flux(frame[column]) for column in fluxes})


def _break_gaps(frame: pd.DataFrame, limit: timedelta | None) -> pd.DataFrame:
    """``frame`` with an all-NaN row midway through each step between rows longer than ``limit``."""
    if limit is None or len(frame) < 2:
        return frame
    steps = frame.index[1:] - frame.index[:-1]
    long = np.flatnonzero(steps > limit)
    if not len(long):
        return frame
    return frame.reindex(frame.index.union(frame.index[long] + steps[long] / 2))


def _positive_flux(values: ArrayLike) -> np.ndarray:
    """``values`` as floats, with nonpositive and unknown values NaN, so a log axis leaves a gap."""
    values = np.asarray(values, dtype=float)
    return np.where(np.isfinite(values) & (values > 0), values, np.nan)


def _peak(frame: pd.DataFrame, column: str = "total_flux") -> tuple[pd.Timestamp, float] | None:
    """The time and value of ``frame[column]``'s highest point (the first, on a tie), or None if it has none."""
    values = frame[column].dropna()
    if values.empty:
        return None
    when = cast(pd.Timestamp, values.idxmax())  # The index is UTC times.
    return when, values[when]


def _noaa_numbers(series: PredictionTimeSeries) -> dict[int, Any]:
    """``{harpnum: NOAA_ARS}`` from the regions in the series' predictions."""
    return {region["harpnum"]: _noaa_value(region)
            for prediction in series.predictions for region in prediction.harp_contributions or []}


def _event_title(totals: pd.DataFrame, time_format: str) -> str:
    """The event in one line: the peak integrated FOXES prediction, then the peak measured GOES flux."""
    parts = []
    for name, column in (("Integrated FOXES Prediction", "total_flux"), ("GOES XRS-B", "ground_truth")):
        peak = _peak(totals, column)
        if peak is not None:
            when, flux = peak
            parts.append(f"{name} Peak: {_goes_class(flux)} at {when:{time_format}}")
    return "  ·  ".join(parts)


# ---------------------------------------------------------------------------------------------------------
# Step 2: drawing it, in a grid or overlaid.
# ---------------------------------------------------------------------------------------------------------

def _draw_grid(series: PredictionTimeSeries, plan: _Plan, *, columns: int | None, legend: bool) -> Axes:
    """The grid layout: one panel per region, plus the snapshot map; returns the first panel."""
    panels, snapshot_ax = _grid_axes(len(plan.shown), plan.show_snapshot, columns, _time_label(plan.totals))
    style = plan.style
    # Bottom to top: the full disk (band, then line), GOES, then the panel's region (band, then line).
    disk_layer, goes_layer, region_layer = _layers(3)
    banded = False
    for panel, harpnum in zip(panels, plan.shown):
        _log_flux_axis(panel)
        if plan.show_full_disk:
            banded |= _draw_curve(panel, plan.totals, style.ink, width=1.2, label="FOXES Full Disk",
                                  layer=disk_layer, band=plan.disk_band)
        if plan.show_goes:
            _draw_curve(panel, plan.totals, style.goes, width=1.4, label="GOES XRS-B", layer=goes_layer,
                        column="ground_truth")
        banded |= _draw_curve(panel, plan.curves[harpnum], plan.colors[harpnum], width=2, label=f"HARP {harpnum}",
                              layer=region_layer, band=plan.harp_bands)
        panel.grid(axis="y", color="0.5", alpha=0.15, linewidth=0.8)
        panel.set_axisbelow(True)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        _format_time_axis(panel, plan.totals, max_ticks=4)
        _panel_header(panel, plan, harpnum)
    if plan.show_snapshot:
        _draw_snapshot(series, plan, panels, snapshot_ax, plan.colors)

    figure = panels[0].figure
    regions = "HARPs by Peak Flux"
    if len(plan.shown) < plan.considered:
        regions = f"Top {len(plan.shown)} of {plan.considered} {regions}"
    _fit_title(figure.suptitle("\n".join(line for line in (plan.title, regions) if line)))
    if legend:  # A key to the full disk and GOES; each panel's header names its region.
        handles, labels = panels[0].get_legend_handles_labels()
        keys = [(_legend_line(handle), label) for handle, label in zip(handles, labels)
                if not label.startswith("HARP ")]
        if banded:
            keys.append(_interval_key(plan.band_label))
        if keys:
            figure.legend([handle for handle, _ in keys], [label for _, label in keys],
                          loc="outside lower center", ncol=len(keys), frameon=False, fontsize=9)
    return panels[0]


def _draw_overlay(series: PredictionTimeSeries, plan: _Plan, *, ax: Axes | None, snapshot_ax: Axes | None,
                  highlight: int, show_table: bool, legend: str) -> Axes:
    """The overlay layout: every region on one axes, with the table and the snapshot map."""
    ax, snapshot_ax, table_ax = _overlay_axes(ax, snapshot_ax, plan.show_snapshot,
                                              table_rows=len(plan.shown) if show_table else 0)
    # Only the strongest few keep their colors and bands; the rest are thin grey lines for context.
    focus, context = plan.shown[:highlight], plan.shown[highlight:]
    colors = {harpnum: plan.colors[harpnum] if harpnum in focus else plan.style.context for harpnum in plan.shown}

    _log_flux_axis(ax)
    # Each curve's band sits directly under its own line, so another curve is above both or below both.
    # Bottom to top: the context lines, the focus regions from weakest to strongest, the full disk, and GOES.
    *region_layers, disk_layer, goes_layer = _layers(len(focus) + 2)
    layers = dict(zip(reversed(focus), region_layers))
    banded = False
    for harpnum in context:
        _draw_curve(ax, plan.curves[harpnum], colors[harpnum], width=1, label=f"HARP {harpnum}",
                    layer=(2, 2))  # Under every layer (see _layers).
    for harpnum in focus:
        banded |= _draw_curve(ax, plan.curves[harpnum], colors[harpnum], width=1.6, label=f"HARP {harpnum}",
                              layer=layers[harpnum], band=plan.harp_bands)
    if plan.show_full_disk:
        banded |= _draw_curve(ax, plan.totals, plan.style.ink, width=1.6, label="FOXES Full Disk",
                              layer=disk_layer, band=plan.disk_band)
    if plan.show_goes:
        _draw_curve(ax, plan.totals, plan.style.goes, width=1.4, label="GOES XRS-B", layer=goes_layer,
                    column="ground_truth")
    ax.set(xlabel=_time_label(plan.totals), ylabel="SXR Flux (W/m²)")
    _format_time_axis(ax, plan.totals)
    _fit_title(ax.set_title(plan.title))

    _number_curve_ends(ax, plan, colors)
    if plan.show_snapshot:
        _draw_snapshot(series, plan, [ax], snapshot_ax, colors)
    if table_ax is not None and plan.shown:
        _draw_peak_table(table_ax, plan, colors)
    _overlay_legend(ax, plan.shown, legend, regions_named_elsewhere=plan.show_snapshot or table_ax is not None,
                    table_below=table_ax is not None, greyed=bool(context),
                    band_label=plan.band_label if banded else None)
    return ax


def _draw_curve(ax: Axes, frame: pd.DataFrame, color: ColorType, *, width: float, label: str,
                layer: tuple[float, float], band: bool = False, column: str = "total_flux") -> bool:
    """Draw ``frame[column]`` as a line, and with ``band`` its uncertainty band directly under it.

    ``layer`` is the curve's (band, line) zorder pair from :func:`_layers`.
    A sample with no neighbor to join gets a dot (see :func:`_lone_dots`).
    Returns whether a band was drawn.
    """
    band_zorder, line_zorder = layer
    banded = band and _draw_band(ax, frame, color, zorder=band_zorder)
    values = frame[column].to_numpy(float)
    ax.plot(frame.index, values, color=color, linewidth=width, label=label, zorder=line_zorder,
            **_lone_dots(values))
    return banded


def _draw_band(ax: Axes, frame: pd.DataFrame, color: ColorType, *, zorder: float) -> bool:
    """Shade ``frame``'s ``lower_band``–``upper_band`` (W/m²) where both bounds and the flux are there, in order.

    A light tint (:meth:`.style.Style.band`) outlined by a thin line in
    ``color``, so even a grey band stands out. Returns whether anything was shaded.
    """
    flux, lower, upper = (frame[column].to_numpy(float) for column in ("total_flux", "lower_band", "upper_band"))
    valid = np.isfinite(flux) & np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    if not valid.any():
        return False
    ax.fill_between(
        frame.index, np.where(valid, lower, np.nan), np.where(valid, upper, np.nan),
        # matplotlib takes a bool array for where; its type stub says Sequence[bool].
        where=valid,  # type: ignore[arg-type]
        facecolor=Style.of(ax).band(color), edgecolor=band_edge(color), linewidth=BAND_EDGE_WIDTH, zorder=zorder,
    )
    return True


def _layers(count: int) -> list[tuple[float, float]]:
    """``count`` (band, line) zorder pairs, bottom to top, between plain lines (2) and text (3).

    A curve's band takes the first of its pair and its line the second, so
    each band sits directly under its own line and another curve is never
    between them: above both, or below both.
    """
    levels = np.linspace(2, 3, 2 * count + 2)[1:-1]
    return [(float(levels[2 * index]), float(levels[2 * index + 1])) for index in range(count)]


def _lone_dots(values: ArrayLike) -> dict[str, Any]:
    """Line options marking each sample with no plotted neighbor: ``{}`` when there is none.

    Curves are plain lines, but a line needs two neighboring samples, so a
    lone one (a one-observation series, or a region seen once) would draw
    nothing. It gets a dot, centered on its point (``snap=False``: snapped to
    whole pixels, small dots sit visibly off their line).
    """
    finite = np.isfinite(np.asarray(values, dtype=float))
    lone = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
    if not lone.any():
        return {}
    return {"marker": "o", "markersize": 3.5, "markeredgewidth": 0, "snap": False,
            "markevery": np.flatnonzero(lone).tolist()}


def _log_flux_axis(ax: Axes) -> None:
    """A log flux axis that labels some minor ticks (2×10⁻⁷, 5×10⁻⁷, …) when it spans under two decades.

    matplotlib labels only the powers of ten above one decade, which can leave
    a single labeled tick on a narrow axis.
    """
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(2, 0.4)))


def _format_time_axis(ax: Axes, totals: pd.DataFrame, *, max_ticks: int | None = None) -> None:
    """Concise UTC date ticks, spanning the series (a single sample gets ten minutes around it).

    Ten minutes, not less, so the ticks are whole minutes: seconds ticks
    read oddly ("30 40 50 00:00"). The date isn't written at the end of the
    axis, where it would collide with the axis label on a narrow panel:
    :func:`_time_label` puts it in the label instead. Within one UTC day, a
    tick at midnight reads 00:00; across midnight it reads as the date,
    marking the change of day.
    """
    locator = AutoDateLocator() if max_ticks is None else AutoDateLocator(minticks=2, maxticks=max_ticks)
    ax.xaxis.set_major_locator(locator)
    one_day = False
    if len(totals.index):
        start, end = (float(date2num(stamp.to_pydatetime())) for stamp in (totals.index[0], totals.index[-1]))
        if start == end:
            start, end = start - 5 / 1440, end + 5 / 1440
        ax.set_xlim(start, end)
        one_day = num2date(start, tz=timezone.utc).date() == num2date(end, tz=timezone.utc).date()
    # matplotlib's defaults, except that hour ticks label midnight with the date (Mar-23) only across days.
    # (For minute ticks every whole hour counts as a "zero", so they keep the default 00:00.)
    zero_formats = ["", "%Y", "%b", "%H:%M" if one_day else "%b-%d", "%H:%M", "%H:%M"]
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator, tz=timezone.utc, zero_formats=zero_formats,
                                                      show_offset=False))


def _time_label(totals: pd.DataFrame) -> str:
    """The time axis' label, with the series' UTC date: ``Time (UTC), 2024-05-14``, or a range of dates."""
    if not len(totals.index):
        return "Time (UTC)"
    first, last = (f"{stamp:%Y-%m-%d}" for stamp in (totals.index[0], totals.index[-1]))
    return f"Time (UTC), {first}" if first == last else f"Time (UTC), {first} to {last}"


def _fit_title(title: Any) -> None:
    """Give each part of an event title (``A  ·  B``) its own line when it's wider than its figure."""
    if title.get_window_extent().width > 0.96 * title.figure.bbox.width:
        title.set_text(title.get_text().replace("  ·  ", "\n"))


# ---------------------------------------------------------------------------------------------------------
# The grid's figure and panel headers.
# ---------------------------------------------------------------------------------------------------------

def _grid_axes(count: int, show_snapshot: bool, columns: int | None,
               time_label: str) -> tuple[list[Axes], Axes | None]:
    """One panel per region in a grid; with the snapshot, its map to the right.

    Returns the panels (in reading order) and the snapshot map's axes (or None).
    ``time_label`` labels the x-axis of each panel with nothing below it.
    """
    if columns is None and show_snapshot:
        columns = 1 if count <= 2 else 2  # The map takes the right side.
    elif columns is None:
        columns = min(4, count)
    columns = min(columns, count)
    rows = math.ceil(count / columns)
    panel_size = (3.8, 3.1)  # Inches per panel, header and ticks included.
    if show_snapshot:
        # At least two rows, so a single panel isn't stretched to the height of the map.
        height = panel_size[1] * max(rows, 2) + 1.4
        fig = new_figure((panel_size[0] * columns + _map_width(height - 1.4), height))
        outer = fig.add_gridspec(1, 2, width_ratios=[panel_size[0] * columns, _map_width(height - 1.4)])
        panel_grid = outer[0].subgridspec(max(rows, 2), columns)
        snapshot_ax: Axes | None = fig.add_subplot(outer[1])
    else:
        fig = new_figure((panel_size[0] * columns + 0.6, panel_size[1] * rows + 1.4))
        panel_grid = fig.add_gridspec(rows, columns)
        snapshot_ax = None
    panels = []
    for index in range(count):
        share = {"sharex": panels[0], "sharey": panels[0]} if panels else {}
        panels.append(fig.add_subplot(panel_grid[index // columns, index % columns], **share))
    for index, panel in enumerate(panels):
        bottom = index + columns >= count  # Nothing below it.
        panel.tick_params(axis="x", labelbottom=bottom)
        if index % columns:
            panel.tick_params(axis="y", labelleft=False)
        else:
            panel.set_ylabel("SXR Flux (W/m²)")
        if bottom:
            panel.set_xlabel(time_label)
    return panels, snapshot_ax


def _panel_header(ax: Axes, plan: _Plan, harpnum: int) -> None:
    """Above a grid panel: the number in a tag of the region's color, the region's name, and its peak."""
    when, flux = plan.peaks[harpnum]
    ax.set_title(f"Peak {_goes_class(flux)} at {when:{plan.time_format}}", loc="left", fontsize=9, alpha=0.75)
    color = plan.colors[harpnum]
    tag = ax.annotate(
        str(plan.numbers[harpnum]), xy=(0, 1), xycoords="axes fraction", xytext=(3, 19), textcoords="offset points",
        ha="left", va="bottom", fontsize=10, fontweight="bold", color=ink_on(color),
        bbox={"boxstyle": "round,pad=0.3", "facecolor": color, "edgecolor": "none"},
    )
    name = ax.annotate(plan.headers[harpnum], xy=(1, 0), xycoords=tag, xytext=(6, 0),
                       textcoords="offset points", ha="left", va="bottom", fontsize=10, fontweight="bold")
    # Constrained layout would otherwise shrink the panel (and every panel in its column) until the
    # name fits beside it. The tag, on the same line, still reserves the height.
    name.set_in_layout(False)


# ---------------------------------------------------------------------------------------------------------
# The overlay's figure, curve numbers, table and legend.
# ---------------------------------------------------------------------------------------------------------

def _map_width(height: float) -> float:
    """The width, in inches, of a column that fits the square snapshot map ``height`` inches tall.

    The map's title, axis labels and the colorbar under it take about 1.9 inches of that height,
    and its tick labels about 0.9 inches of width; the rest is the square image.
    """
    return height - 1.9 + 0.9


def _overlay_axes(ax: Axes | None, snapshot_ax: Axes | None, show_snapshot: bool,
                  table_rows: int) -> tuple[Axes, Axes | None, Axes | None]:
    """Make the overlay layout, or check the axes you passed: ``(ax, snapshot_ax, table_ax)``.

    Made here: the curves alone, or the curves over the region table;
    with the snapshot, its map to the right, as tall as both. Axes you pass
    are used as they are, with no table (``table_ax`` is None).
    """
    if ax is not None and show_snapshot and snapshot_ax is None:
        raise ValueError("Supply snapshot_ax with ax, or omit ax to create both panels")
    if snapshot_ax is not None and (ax is None or snapshot_ax is ax or snapshot_ax.figure is not ax.figure):
        raise ValueError("ax and snapshot_ax must be different Axes in the same figure")
    if ax is not None:
        return ax, snapshot_ax, None
    table_ax: Axes | None = None
    if show_snapshot:
        # The curves (and table) on the left, the map on the right as tall as both. Each side has
        # its own grid, so the space under the map for its colorbar doesn't squeeze the table.
        height = 5.5 + (table_inches(table_rows) if table_rows else 0)
        fig = new_figure((9.5 + _map_width(height), height))
        outer = fig.add_gridspec(1, 2, width_ratios=[9.5, _map_width(height)])
        left = outer[0].subgridspec(2 if table_rows else 1, 1,
                                    height_ratios=[5.5, table_inches(table_rows)] if table_rows else None)
        ax = fig.add_subplot(left[0])
        snapshot_ax = fig.add_subplot(outer[1])
        table_ax = fig.add_subplot(left[1]) if table_rows else None
    elif table_rows:
        fig = new_figure((11, 5.5 + table_inches(table_rows)))
        ax, table_ax = cast("tuple[Axes, Axes]", fig.subplots(
            2, 1, height_ratios=[5.5, table_inches(table_rows)]))
    else:
        ax = new_figure((8, 5)).add_subplot()
    return ax, snapshot_ax, table_ax


def _number_curve_ends(ax: Axes, plan: _Plan, colors: Mapping[int, ColorType]) -> None:
    """Write each region's number just right of the plot, at the height its curve ends.

    Numbers that would touch are spread apart around their group's
    middle, keeping their order, and kept within the plot's height.
    """
    ends = []
    for harpnum in plan.shown:
        flux = plan.curves[harpnum]["total_flux"].dropna()
        if len(flux):
            ends.append((np.log10(flux.iloc[-1]), harpnum))
    if not ends:
        return
    ax.set_ylim(ax.get_ylim())  # Fix the limits, so the positions below stay right.
    low, high = np.log10(ax.get_ylim())
    heights = _spread([(value - low) / (high - low) for value, _ in sorted(ends)], gap=0.035)
    halo = [patheffects.withStroke(linewidth=2.5, foreground=ax.get_facecolor())]
    for (_, harpnum), height in zip(sorted(ends), heights):
        ax.annotate(str(plan.numbers[harpnum]), xy=(1, height), xycoords="axes fraction", xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center", color=colors[harpnum],
                    fontsize=8, fontweight="bold", path_effects=halo, annotation_clip=False)


def _spread(heights: Sequence[float], gap: float) -> list[float]:
    """Positions for sorted ``heights`` (0–1) at least ``gap`` apart, each group centred where it was.

    Heights that would come closer than ``gap`` are grouped and spaced
    ``gap`` apart around the group's mean; groups that then touch merge.
    Everything is kept within 0–1 where it fits.
    """
    def first(count: int, total: float) -> float:
        """Where a group of ``count`` heights summing to ``total`` starts, spaced ``gap`` around their mean."""
        return total / count - gap * (count - 1) / 2

    groups: list[tuple[int, float]] = []  # (how many heights, their sum), lowest group first.
    for height in heights:
        groups.append((1, height))
        # Merge the newest group into the one below while they'd come closer than gap.
        while len(groups) > 1:
            (count_a, total_a), (count_b, total_b) = groups[-2], groups[-1]
            top_of_a = first(count_a, total_a) + gap * (count_a - 1)
            if first(count_b, total_b) - top_of_a >= gap:
                break
            groups[-2:] = [(count_a + count_b, total_a + total_b)]
    positions = []
    for count, total in groups:
        start = min(max(first(count, total), 0.0), max(0.0, 1 - gap * (count - 1)))
        positions += [start + gap * index for index in range(count)]
    return positions


def _draw_peak_table(ax: Axes, plan: _Plan, colors: Mapping[int, ColorType]) -> None:
    """The overlay's table: each region's peak, ± its uncertainty there, class and time."""
    with_std = plan.harp_bands and any(plan.curves[harpnum]["flux_std"].notna().any() for harpnum in plan.shown)
    header = ["#", "HARP (NOAA AR)", "Peak Flux (W/m²)", "Class", "Peak (UTC)"]
    if with_std:
        header.insert(3, "± std")
    rows = []
    for harpnum in plan.shown:
        when, flux = plan.peaks[harpnum]
        row = [str(plan.numbers[harpnum]), plan.names[harpnum], f"{flux:.2e}", _goes_class(flux) or "",
               f"{when:{plan.time_format}}"]
        if with_std:
            std = cast(float, plan.curves[harpnum].loc[when, "flux_std"])
            row.insert(3, f"{std:.1e}" if np.isfinite(std) else "")
        rows.append(row)
    title = "Active Regions by Peak Predicted Flux"
    if len(plan.shown) < plan.considered:
        title += f" (Top {len(plan.shown)} of {plan.considered})"
    draw_region_table(ax, header, rows, [colors[harpnum] for harpnum in plan.shown], title)


def _overlay_legend(ax: Axes, shown: Sequence[int], legend: str, regions_named_elsewhere: bool,
                    table_below: bool, *, greyed: bool = False, band_label: str | None = None) -> None:
    """The overlay's legend: inside the plot when a table sits below, otherwise below the plot."""
    mode = ("compact" if regions_named_elsewhere else "full") if legend == "auto" else legend
    if mode == "none":
        return
    entries = list(zip(*ax.get_legend_handles_labels()))  # [(handle, label), ...]
    if mode == "compact":
        entries = [(handle, label) for handle, label in entries if not label.startswith("HARP ")]
        if shown:
            entries.insert(0, (Line2D([], [], color="0.4"), f"HARP Regions ({len(shown)})"))
            if greyed:
                entries.insert(1, (Line2D([], [], color=Style.of(ax).context, linewidth=1), "Weaker Regions"))
    else:  # Regions by rank (they're drawn weakest first), then the full disk and GOES.
        rank = {f"HARP {harpnum}": index for index, harpnum in enumerate(shown)}
        regions = sorted((entry for entry in entries if entry[1] in rank), key=lambda entry: rank[entry[1]])
        entries = regions + [entry for entry in entries if entry[1] not in rank]
    entries = [(_legend_line(handle), label) for handle, label in entries]
    if band_label:
        entries.append(_interval_key(band_label))
    if not entries:
        return
    handles, labels = [handle for handle, _ in entries], [label for _, label in entries]
    if table_below:
        ax.legend(handles, labels, loc="best", frameon=False, fontsize=8)
    else:
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=min(3, len(handles)), frameon=False, fontsize=8)


def _legend_line(handle: Any) -> Any:
    """A legend key for ``handle``: a plain line in its color, style and width; anything else as is."""
    if not isinstance(handle, Line2D):
        return handle
    return Line2D([], [], color=handle.get_color(), linestyle=handle.get_linestyle(),
                  linewidth=handle.get_linewidth(), alpha=handle.get_alpha())


def _interval_key(label: str) -> tuple[Patch, str]:
    """A legend entry, ``label``, for the shaded uncertainty bands: a neutral band in the text color."""
    style = Style.of()
    return Patch(facecolor=style.band(style.ink), edgecolor=band_edge(style.ink), linewidth=BAND_EDGE_WIDTH), label


# ---------------------------------------------------------------------------------------------------------
# The snapshot maps, in both layouts.
# ---------------------------------------------------------------------------------------------------------

def _draw_snapshot(series: PredictionTimeSeries, plan: _Plan, curve_axes: Sequence[Axes], snapshot_ax: Axes | None,
                   colors: Mapping[int, ColorType]) -> None:
    """The flux map at the snapshot over its AIA image, through plot_flux_map, numbered as the curves.

    A dotted line marks the snapshot time on each of ``curve_axes``. A
    region whose box was filled from a nearby time is boxed too (dashed),
    as on its curve.
    """
    snapshot = series.snapshot
    assert snapshot is not None and snapshot.aia_data is not None
    assert snapshot_ax is not None
    position = next(index for index, prediction in enumerate(series.predictions)
                    if _timestamp_of(prediction) == snapshot.metadata.timestamp)
    prediction = series.predictions[position]
    # The shown regions with positive flux at the snapshot's prediction.
    regions = []
    for harpnum, row in series._harp_regions(plan.fill_limit).items():
        region = row[position]
        if harpnum in plan.shown and region is not None and np.isfinite(region["total_flux"]) \
                and region["total_flux"] > 0:
            regions.append(region)
    when = float(date2num(parse_timestamp(snapshot.metadata.timestamp)))
    for ax in curve_axes:
        ax.axvline(when, color="0.5", linestyle=":", label="AIA Snapshot")
    boxes: dict[str, Any] = {"harp_regions": regions, "harp_colors": colors, "harp_numbers": plan.numbers,
                             "min_harp_flux": 0}
    # The series' predictions don't keep their AIA images, so hand this one the snapshot's: a
    # single channel, which the snapshot's metadata names.
    wavelength = snapshot.metadata.wavelengths[0]
    with_image = replace(prediction, aia_data=snapshot.aia_data, metadata=snapshot.metadata)
    with_image.plot_flux_map(ax=snapshot_ax, aia_wavelength=wavelength, **boxes)
    # The figure's title already names the event, so this says what the map shows and when.
    snapshot_ax.set_title(f"FOXES Flux over AIA {wavelength} Å, "
                          f"{snapshot.metadata.timestamp:%Y-%m-%d %H:%M:%S} UTC")
