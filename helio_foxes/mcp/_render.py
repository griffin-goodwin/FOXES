"""Pictures and text renderings of FOXES predictions for the MCP server.

Every figure is one of the FOXES API's own plots, called with its defaults:
:meth:`~helio_foxes.Prediction.plot_flux_map` (alone, or over an AIA
channel), :meth:`~helio_foxes.Prediction.plot_uncertainty_map`, and
:meth:`~helio_foxes.PredictionTimeSeries.plot_light_curves` (either layout).
A change to those methods shows up in the server's images unchanged. Only a title is
added on top.

Each plot makes its own pyplot figure, exactly as in a notebook, and is
closed once it's saved. The server runs Matplotlib's Agg backend (see
:func:`.server.main`), so figures can be made off the main thread, and
draws one at a time under its lock, since pyplot and ``rcParams`` are
global.
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike

    from helio_foxes.api import Observation, Prediction, PredictionTimeSeries

#: Shading characters for the text map, dimmest first. None of them is a
#: space, so trimming trailing whitespace can't shift a row.
ASCII_RAMP = ".:-=+*#%@"
#: Marks the solar limb on the text map; not one of the shading characters.
DISK_EDGE = "o"
_DISK_EDGE_TOLERANCE = 0.05
#: Letters marking active regions on text maps and curves, strongest first.
#: No ``O``, which would read like the limb.
_REGION_LETTERS = "ABCDEFGHJKLMN"
#: Text cells are about twice as tall as wide, so rows are averaged in pairs.
_ROW_ASPECT = 2
_FLOOR = 1e-15
_DPI = 110


# ---------------------------------------------------------------------------
# The text map
#
# plot_flux_map returns this alongside its image link, so the AI can "see" the
# map without opening the PNG. The 64x64 patch map becomes 32 rows of 64
# characters (text cells are about twice as tall as wide): log-scaled shading
# from ASCII_RAMP, the solar limb drawn as DISK_EDGE, and the strongest active
# regions outlined with a letter each, keyed below the map.
# ---------------------------------------------------------------------------


def ascii_map(values: ArrayLike, *, padding_factor: float = 0.1, title: str = "Per-patch flux",
              regions: Sequence[Mapping[str, Any]] = (), max_regions: int = 8) -> str:
    """A patch map as plain-text art: north up, log-scaled, limb ``o``, regions outlined.

    ``values`` is a 2D patch map with row 0 at the south, as FOXES stores
    them. Shading spans the map's 5th to 99th percentile in log space. The
    limb sits ``1 / (1 + padding_factor)`` of the way from the centre to the
    edge, since the FOXES crop extends past it by ``padding_factor`` solar
    radii.

    ``regions`` are dicts from :func:`._service.active_regions` (strongest
    first). The strongest ``max_regions`` with positive flux are outlined
    with a letter each (``A`` strongest), and a key below the map gives each
    letter's HARP, NOAA label, flux, class and share of the disk.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("The patch map must be a finite, nonempty 2D array")
    logs = np.log10(np.maximum(values, _FLOOR))[::-1]  # North up.
    low, high = np.percentile(logs, [5, 99])
    high = max(high, low + 1e-6)
    rows = max(1, round(logs.shape[0] / _ROW_ASPECT))
    edges = [index * logs.shape[0] // rows for index in range(rows + 1)]
    logs = np.array([logs[start:max(stop, start + 1)].mean(axis=0) for start, stop in zip(edges, edges[1:])])
    levels = np.clip(((logs - low) / (high - low) * len(ASCII_RAMP)).astype(int), 0, len(ASCII_RAMP) - 1)
    cols = logs.shape[1]

    y = (np.arange(rows) + 0.5) / rows * 2 - 1
    x = (np.arange(cols) + 0.5) / cols * 2 - 1
    radius = np.hypot(*np.meshgrid(x, y)) * (1 + padding_factor)
    edge = np.abs(radius - 1) < _DISK_EDGE_TOLERANCE * (1 + padding_factor)
    grid = [[DISK_EDGE if edge[r, c] else ASCII_RAMP[levels[r, c]] for c in range(cols)] for r in range(rows)]

    shown = [region for region in regions if (region.get("total_flux") or 0) > 0][:max_regions]
    for letter, region in reversed(list(zip(_REGION_LETTERS, shown))):  # Strongest drawn last, on top.
        top, left = region["top_pct"] / 100, region["left_pct"] / 100
        bottom, right = top + region["height_pct"] / 100, left + region["width_pct"] / 100
        r0 = _cell(top, rows)
        r1 = max(r0, _cell(bottom, rows, end=True))
        c0 = _cell(left, cols)
        c1 = max(c0, _cell(right, cols, end=True))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if r in (r0, r1) or c in (c0, c1):
                    grid[r][c] = letter

    notes = f"log scale, north up, denser characters = higher values; '{DISK_EDGE}' marks the solar limb"
    if shown:
        notes += "; letters outline active regions"
    lines = [f"{title}, {values.shape[0]}x{values.shape[1]} patches ({notes})", *("".join(row) for row in grid)]
    if shown:
        lines.append("")
        lines += [f"{letter}  {_region_text(region)}" for letter, region in zip(_REGION_LETTERS, shown)]
        hidden = len(regions) - len(shown)  # shown is a subset of regions, which are distinct.
        if hidden:
            lines.append(f"   ...and {hidden} weaker region{'s' if hidden > 1 else ''} (see predict_flux)")
    return "\n".join(lines)


def _cell(fraction: float, count: int, *, end: bool = False) -> int:
    """The grid cell a fraction of the image falls in; ``end`` for a box's far edge."""
    index = int(np.ceil(fraction * count)) - 1 if end else int(np.floor(fraction * count))
    return int(min(max(index, 0), count - 1))


def _region_text(region: Mapping[str, Any]) -> str:
    text = f"{region['label']}: {region['total_flux']:.2e} W/m²"
    if region.get("flux_std") is not None:
        text += f" ± {region['flux_std']:.1e}"
    text += f" ({region['goes_class']})"
    if region.get("share_of_total_pct") is not None:
        text += f", {region['share_of_total_pct']}% of the disk"
    return text


# ---------------------------------------------------------------------------
# PNG images
#
# Each function calls one of the package's own plots, adds a title, and returns
# the figure as PNG bytes (closing it, so a long-running server doesn't keep
# figures around). The server's image links and save_results both draw through
# these, so a saved PNG matches the linked one.
# ---------------------------------------------------------------------------


def flux_map_png(prediction: Prediction, *, layer: str = "flux", observation: Observation | None = None,
                 wavelength: int | None = None, title: str | None = None) -> bytes:
    """A flux-map plot as PNG bytes, one of:

    - with ``wavelength``: ``plot_flux_map(aia_wavelength=...)``, the flux map
      over that processed AIA channel (the one the model saw), with the HARP
      boxes numbered as on the plain map. The channel comes from
      ``observation``, since the service's predictions don't keep their images;
    - with ``layer="uncertainty"``: ``plot_uncertainty_map()``;
    - otherwise: ``plot_flux_map()`` (map, boxes, region table).
    """
    if wavelength is not None:
        if observation is None:
            raise ValueError("Drawing over AIA needs the observation the prediction was made from")
        prediction = replace(prediction, aia_data=observation.aia_data, metadata=observation.metadata)
        ax = prediction.plot_flux_map(aia_wavelength=wavelength)
    elif layer == "uncertainty":
        ax = prediction.plot_uncertainty_map()
    else:
        ax = prediction.plot_flux_map()
    if title:
        ax.figure.suptitle(title)
    return _png(ax.figure)


def light_curve_png(series: PredictionTimeSeries, *, title: str | None = None,
                    theme: Literal["light", "dark"] = "light", layout: Literal["grid", "overlay"] = "grid",
                    max_regions: int = 8, interval: float = 68) -> bytes:
    """``plot_light_curves`` (HARPs, full disk, GOES) as PNG bytes.

    ``layout`` (``"grid"``, one panel per region, or ``"overlay"``, one chart
    and a table), ``max_regions``, ``interval`` and ``theme`` (``"dark"`` for
    a black background) go to it; it raises ValueError for any other layout
    or theme. With a snapshot on the series (see
    :meth:`Service.with_snapshot`), the flux map over the AIA image is added
    on the right. ``title`` is used only when the plot has none of its own (the
    grid's title already names the event).
    """
    from matplotlib import style

    # The package plot applies the theme itself; the style here also colours the title added below.
    with style.context("dark_background" if theme == "dark" else "default"):
        figure = series.plot_light_curves(layout=layout, max_regions=max_regions, theme=theme, interval=interval,
                                          show_snapshot=series.snapshot is not None).figure
        if title and not figure.get_suptitle():
            figure.suptitle(title)
        return _png(figure)


def _png(figure: Figure) -> bytes:
    """``figure`` as PNG bytes. It's closed afterwards, so a long-running server doesn't keep it."""
    from matplotlib import pyplot as plt

    try:
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=_DPI, bbox_inches="tight")
        return buffer.getvalue()
    finally:
        plt.close(figure)
