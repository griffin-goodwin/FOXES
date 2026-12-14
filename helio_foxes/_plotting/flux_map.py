"""Prediction.plot_flux_map and Prediction.plot_uncertainty_map.

:meth:`helio_foxes.Prediction.plot_flux_map` documents what the plot shows
and every option. :func:`plot_flux_map` draws it in four steps:

1. Check the map and work out its color scale, and get the AIA channel to
   draw underneath, if one was asked for (:func:`_aia_underlay`).
2. Pick the HARP regions to box (those with at least ``min_harp_flux``,
   strongest first) and give each a number and a color.
3. Get the axes (:func:`_flux_map_axes`): your ``ax`` as is, or a new
   figure with the map and the region table under it.
4. Draw the map (over the AIA image, with :func:`_draw_over_aia`), then
   each region's box, then the table.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LogNorm
from matplotlib.offsetbox import AnchoredText
from matplotlib.patches import Rectangle

from ..api import AIAProcessor, _full_disk_std, _goes_class, _harp_region_fluxes, _is_nrt, _noaa_value
from .common import draw_region_table, harp_name, new_figure, table_inches
from .style import Style, on_image, themed

if TYPE_CHECKING:
    from matplotlib.image import AxesImage

    from .._typing import Axes, Colormap, ColorType
    from ..api import Prediction


@themed
def plot_flux_map(prediction: Prediction, *, ax: Axes | None, cmap: str | Colormap, vmin: float | None,
                  vmax: float | None, show_harp_boxes: bool, harp_regions: Iterable[Mapping[str, Any]] | None,
                  min_harp_flux: float, harp_label_fontsize: float, show_harp_uncertainty: bool,
                  aia_wavelength: int | None, flux_opacity: float | None,
                  harp_colors: Mapping[int, ColorType] | None, show_table: bool,
                  harp_numbers: Mapping[int, int] | None, theme: str | None) -> Axes:
    """:meth:`helio_foxes.Prediction.plot_flux_map`; see there for every option."""
    # Three groups of options decide what ends up on the plot:
    #
    # - What's underneath: ``aia_wavelength``. None (the default) draws the flux map alone, in
    #   patches. A wavelength draws that AIA channel in grey first, in pixels, with the flux map
    #   over it, as opaque as ``flux_opacity`` (which needs the underlay). The colorbar, title,
    #   boxes and table are the same either way.
    # - Which regions get a box and a table row: ``show_harp_boxes``, ``harp_regions`` and
    #   ``min_harp_flux``. Every check below narrows ``regions``; if it ends up empty, there
    #   are no boxes and no table, and the figure is just the map.
    # - Whether there's a table: ``ax`` and ``show_table``. The table only comes with a figure
    #   this function makes (no ``ax``), when ``show_table`` is on and there's a region to list.
    #   With your own ``ax`` you get just the map, so it fits whatever layout you made.

    # 1. The map, its logarithmic color scale, and the AIA image to draw under it, if any.
    # These checks only reject bad input; they don't change what's drawn.
    flux_map = np.asarray(prediction.flux_map)
    if flux_map.ndim != 2 or not np.isfinite(flux_map).all():
        raise ValueError("flux_map must be a finite 2D array")
    # A log scale needs at least one positive value to set its limits. Zero and negative
    # patches are left blank in step 4, and region sums skip them too.
    positive = flux_map[flux_map > 0]
    if positive.size == 0:
        raise ValueError("flux_map must contain positive contributions")
    low, high = _log_limits(positive, vmin, vmax)
    aia_image = _aia_underlay(prediction, aia_wavelength)  # None without aia_wavelength.
    if flux_opacity is not None and aia_image is None:
        raise ValueError("flux_opacity only applies over an AIA image: pass aia_wavelength too")
    opacity = 0.9 if flux_opacity is None else float(flux_opacity)
    if not 0 <= opacity <= 1:
        raise ValueError("flux_opacity must be between 0 and 1")
    if not np.isfinite(min_harp_flux) or min_harp_flux < 0:
        raise ValueError("min_harp_flux must be finite and nonnegative (W/m²)")
    if not np.isfinite(harp_label_fontsize) or harp_label_fontsize <= 0:
        raise ValueError("harp_label_fontsize must be finite and positive")

    # 2. The regions to box. Three filters, in order:
    #    a. Source: the caller's ``harp_regions`` if given, otherwise the prediction's own
    #       ``harp_contributions``. Only None falls back; an explicit empty list means "no regions".
    #       ``harp_contributions`` can itself be None or empty (no HARPs on the disk, or none
    #       fetched), and then there's nothing to box.
    #    b. ``show_harp_boxes=False`` skips regions entirely, so ``every_region`` stays empty.
    #    c. ``min_harp_flux``: regions whose summed predicted flux is below it are dropped.
    #       ``every_region`` keeps them all, so the table title can say how many were hidden.
    # What's left is sorted by flux, then HARP number for a stable order, so the strongest
    # get the first numbers and colors.
    if harp_regions is None:
        harp_regions = prediction.harp_contributions
    every_region: list[dict[str, Any]] = []
    if show_harp_boxes and harp_regions:
        # For each box, sums the positive flux of the patches whose centers fall inside it
        # (and its ± std, if the prediction has an uncertainty map).
        every_region = _harp_region_fluxes(flux_map, harp_regions, prediction.flux_std_map)
    regions = sorted((region for region in every_region if region["total_flux"] >= min_harp_flux),
                     key=lambda region: (-region["total_flux"], region["harpnum"]))
    # Each region's number and color: by its rank here, unless the caller chose them (to match
    # another plot). The boxes and the table both read these, so they always agree.
    style = Style.of()
    chosen_numbers, chosen_colors = harp_numbers or {}, harp_colors or {}
    numbers = {region["harpnum"]: chosen_numbers.get(region["harpnum"], rank + 1)
               for rank, region in enumerate(regions)}
    colors = {region["harpnum"]: chosen_colors.get(region["harpnum"], style.region(rank))
              for rank, region in enumerate(regions)}

    # 3. The axes. ``table_ax`` is None unless a table is drawn, so step 4 checks only that.
    ax, table_ax = _flux_map_axes(ax, table_rows=len(regions) if show_table else 0)

    # 4. The map, the boxes, and the table.
    # Patches with zero or negative flux are masked, so they're left blank (or show the AIA
    # image) rather than taking the bottom color of the log scale.
    masked = np.ma.masked_less_equal(flux_map, 0)
    norm = LogNorm(vmin=low, vmax=high)
    if aia_image is None:
        artist = ax.imshow(masked, origin="lower", cmap=cmap, norm=norm)
        ax.set(xlabel="X (Patches)", ylabel="Y (Patches)")
    else:
        artist = _draw_over_aia(ax, aia_image, cast(int, aia_wavelength), masked, cmap, norm, opacity)
    # The colorbar goes under the map: it lines up with the table, and in a tall panel (the light
    # curves' snapshot) it stays the map's width instead of stretching to the panel's height.
    ax.figure.colorbar(artist, ax=ax, label="Flux Contribution (W m$^{-2}$)", location="bottom", shrink=0.9)
    # The title has a line for each value that's available; see _title.
    ax.set_title(_title(prediction))
    # Boxes are stored in percent of the crop, so they're scaled to the axes' units: patches
    # for the flux map alone, pixels over the AIA image.
    rows, cols = flux_map.shape if aia_image is None else aia_image.shape
    for region in regions:
        harpnum = region["harpnum"]
        # ``filled_box`` is set when the region's box was borrowed from a nearby time because
        # this one had none (see PredictionTimeSeries.harp_light_curves); it's drawn dashed.
        _draw_harp_box(ax, _harp_box_in_data(region, rows, cols), colors[harpnum], numbers[harpnum],
                       harp_label_fontsize, dashed=bool(region.get("filled_box")))
    if table_ax is not None:
        _draw_table(table_ax, prediction, regions, numbers, colors, show_harp_uncertainty,
                    hidden=len(every_region) - len(regions))
    return ax


def _flux_map_axes(ax: Axes | None, *, table_rows: int) -> tuple[Axes, Axes | None]:
    """The axes to draw on, as ``(map_ax, table_ax)``; ``table_ax`` is None when there's no table.

    - Your own ``ax``: used as is, with no table.
    - No ``table_rows`` (0 when the table is off or there are no regions): a
      new figure with just the map and its colorbar underneath.
    - Otherwise: the same, over a table that many rows tall.
    """
    if ax is not None:
        return ax, None
    map_height = 6.6  # The square map, its title, and the colorbar under it.
    if not table_rows:
        return new_figure((6.6, map_height)).add_subplot(), None
    figure = new_figure((6.6, map_height + table_inches(table_rows)))
    map_ax, table_ax = cast("tuple[Axes, Axes]", figure.subplots(
        2, 1, height_ratios=[map_height, table_inches(table_rows)]))
    return map_ax, table_ax


@themed
def plot_uncertainty_map(prediction: Prediction, *, ax: Axes | None, cmap: str | Colormap, vmin: float | None,
                         vmax: float | None, theme: str | None) -> Axes:
    """:meth:`helio_foxes.Prediction.plot_uncertainty_map`; see there for every option."""
    if prediction.flux_std_map is None:
        raise ValueError("This prediction has no patch uncertainty map (deterministic checkpoint)")
    flux_std_map = np.asarray(prediction.flux_std_map)
    if flux_std_map.ndim != 2 or not np.isfinite(flux_std_map).all():
        raise ValueError("flux_std_map must be a finite 2D array")
    positive = flux_std_map[flux_std_map > 0]
    if positive.size == 0:
        raise ValueError("flux_std_map must contain positive contributions")
    low, high = _log_limits(positive, vmin, vmax)
    if ax is None:
        from matplotlib import pyplot as plt
        _, ax = plt.subplots()
    artist = ax.imshow(np.ma.masked_less_equal(flux_std_map, 0), origin="lower", cmap=cmap,
                       norm=LogNorm(vmin=low, vmax=high))
    ax.set(xlabel="X (Patches)", ylabel="Y (Patches)")
    ax.figure.colorbar(artist, ax=ax, label="Flux Standard Deviation (W m$^{-2}$)")
    return ax


def _log_limits(positive: np.ndarray, vmin: float | None, vmax: float | None) -> tuple[float, float]:
    """Log color limits: ``vmin``/``vmax``, or the smallest and largest positive values (a decade apart
    at least, if they're equal)."""
    low = float(positive.min()) if vmin is None else float(vmin)
    high = float(positive.max()) if vmax is None else float(vmax)
    if vmin is None and vmax is None and low == high:
        low, high = low / 10, high * 10
    if not np.isfinite(low) or not np.isfinite(high) or low <= 0 or low >= high:
        raise ValueError("vmin and vmax must be finite, positive, and vmin < vmax")
    return low, high


def _aia_underlay(prediction: Prediction, wavelength: int | None) -> np.ndarray | None:
    """The AIA channel to draw under the flux map, from the prediction's ``aia_data``; None for no wavelength."""
    if wavelength is None:
        return None
    if isinstance(wavelength, bool) or wavelength not in AIAProcessor.WAVELENGTHS:
        raise ValueError(f"aia_wavelength must be one of {AIAProcessor.WAVELENGTHS} Å, not {wavelength!r}")
    if prediction.aia_data is None:
        raise ValueError("This prediction has no AIA images to draw under the flux map. Predictions from "
                         "FOXESModel.predict keep them; the ones in a PredictionTimeSeries don't (predict "
                         "that observation on its own, or use plot_light_curves(show_snapshot=True)).")
    # The stack's channels are in metadata.wavelengths order (FOXES's seven, for a model input).
    wavelengths = list(prediction.metadata.wavelengths if prediction.metadata else AIAProcessor.WAVELENGTHS)
    if wavelength not in wavelengths:
        raise ValueError(f"This prediction's AIA images are {wavelengths} Å, without {wavelength} Å")
    image = np.asarray(prediction.aia_data)[wavelengths.index(wavelength)]
    if image.ndim != 2 or image.size == 0 or not np.isfinite(image).all():
        raise ValueError("The AIA image must be a finite, nonempty 2D array")
    return image


def _draw_over_aia(ax: Axes, aia_image: np.ndarray, wavelength: int, flux: np.ma.MaskedArray,
                   cmap: str | Colormap, norm: LogNorm, opacity: float) -> AxesImage:
    """The AIA image in grey, then the flux map over it, stretched to the image's pixels.

    The image gets a linear stretch between its 1st and 99th percentiles, so
    a few extreme pixels don't wash it out. Each patch's opacity follows its
    place on the flux color scale, squared, up to ``opacity`` at the top: the
    faintest are see-through, so the image shows wherever the flux is weak.
    Returns the flux image, for the colorbar.
    """
    low, high = (float(value) for value in np.percentile(aia_image, [1, 99]))
    if low == high:
        low, high = low - 0.5, high + 0.5
    ax.imshow(aia_image, origin="lower", cmap="gray", vmin=low, vmax=high)
    rows, cols = aia_image.shape
    alpha = np.clip(norm(flux).filled(0), 0, 1) ** 2 * opacity
    artist = ax.imshow(flux, origin="lower", cmap=cmap, norm=norm, alpha=alpha, interpolation="nearest",
                       extent=(-0.5, cols - 0.5, -0.5, rows - 0.5))  # Patch grid stretched over the pixels.
    ax.set(xlabel="X (AIA Pixels)", ylabel="Y (AIA Pixels)")
    # The channel's name in the corner. An anchored label, not axes text, so ``ax.texts`` stays
    # just the box numbers.
    label = AnchoredText(f"AIA {wavelength} Å", loc="lower left", frameon=False, borderpad=0.3,
                         prop={"color": "white", "fontsize": 9,
                               "path_effects": [patheffects.withStroke(linewidth=2, foreground="black")]})
    ax.add_artist(label)
    return artist


def _title(prediction: Prediction) -> str:
    """The integrated FOXES prediction and the measured GOES flux, each with its flare class."""
    # Each line is added only when its value exists, so the title can have two lines, one,
    # or none (an empty string, which draws no title).
    title = []
    # Line 1, the prediction: skipped if there's no finite full-disk total.
    if prediction.total_flux is not None and np.isfinite(prediction.total_flux):
        predicted = f"{prediction.total_flux:.2e}"
        # "± std" only for Gaussian checkpoints; without an uncertainty map this is NaN.
        uncertainty = _full_disk_std(prediction.flux_std_map)
        if np.isfinite(uncertainty):
            predicted += f" ± {uncertainty:.1e}"
        title.append(f"Integrated FOXES Prediction: {_goes_class(prediction.total_flux)} ({predicted} W/m²)")
    # Line 2, the GOES measurement: skipped if no XRS-B reading was matched to this time.
    observed = prediction.ground_truth
    if observed is not None and np.isfinite(observed):
        title.append(f"GOES XRS-B: {_goes_class(observed)} ({observed:.2e} W/m²)")
    return "\n".join(title)


def _harp_box_in_data(region: Mapping[str, Any], rows: int, cols: int) -> tuple[float, float, float, float]:
    """A HARP box as ``(x, y, width, height)`` in image data coordinates (origin lower left)."""
    top, left, width, height = (float(region[key]) for key in ("top_pct", "left_pct", "width_pct", "height_pct"))
    x = -0.5 + left / 100 * cols
    y = -0.5 + (100 - top - height) / 100 * rows  # top_pct is measured down from the image top.
    return x, y, width / 100 * cols, height / 100 * rows


def _draw_harp_box(ax: Axes, box: tuple[float, float, float, float], color: ColorType, number: int,
                   fontsize: float, dashed: bool = False) -> Rectangle:
    """Outline a HARP box in its color and number it in its top-left corner.

    The color is lightened a little (:func:`~.style.on_image`) so dark hues
    read on the dark flux map. Box and number get a black halo so they read
    on any background; the number's is thinner, to keep small digits crisp.
    ``dashed`` marks a box borrowed from a nearby time (see
    :meth:`~helio_foxes.PredictionTimeSeries.harp_light_curves`).
    """
    x, y, width, height = box
    color = on_image(color)
    outline = Rectangle((x, y), width, height, fill=False, edgecolor=color, linewidth=1.8,
                        linestyle=(0, (4, 2)) if dashed else "-")
    outline.set_path_effects([patheffects.Stroke(linewidth=3.5, foreground="black"), patheffects.Normal()])
    ax.add_patch(outline)
    ax.annotate(
        str(number), xy=(x, y + height), xytext=(1.5, -1.5), textcoords="offset points", ha="left", va="top",
        color=color, fontsize=fontsize, fontweight="bold",
        path_effects=[patheffects.Stroke(linewidth=1.5, foreground="black"), patheffects.Normal()],
    )
    return outline


def _draw_table(ax: Axes, prediction: Prediction, regions: Sequence[dict[str, Any]], numbers: Mapping[int, int],
                colors: Mapping[int, ColorType], show_uncertainty: bool, *, hidden: int) -> None:
    """The region table: one row per boxed region, by number; ``hidden`` regions were left off."""
    # The "± std" column appears only if it was asked for and there's something to put in it.
    # ``flux_std`` is None for every region when the prediction has no uncertainty map
    # (a deterministic checkpoint).
    with_std = show_uncertainty and any(region["flux_std"] is not None for region in regions)
    header = ["#", "HARP (NOAA AR)", "Flux (W/m²)", "Class", "Share"]
    if with_std:
        header.insert(3, "± std")
    # "Share" is each region's percent of the full-disk prediction. It can't be computed
    # without a positive, finite total, so those cells are left blank (the column stays).
    total = prediction.total_flux
    has_total = bool(total and np.isfinite(total) and total > 0)
    # Rows go by box number, not flux, so they match the labels even when the caller
    # chose the numbers with ``harp_numbers``.
    ordered = sorted(regions, key=lambda region: numbers[region["harpnum"]])
    rows = []
    for region in ordered:
        share = f"{100 * region['total_flux'] / total:.1f}%" if has_total else ""
        row = [str(numbers[region["harpnum"]]), harp_name(region["harpnum"], _noaa_value(region)),
               f"{region['total_flux']:.2e}", _goes_class(region["total_flux"]) or "", share]
        if with_std:
            row.insert(3, f"{region['flux_std']:.1e}" if region["flux_std"] is not None else "")
        rows.append(row)
    title = "HARPs by Predicted Flux"
    # Near-real-time HARP boxes are provisional, so the title says so if any are used.
    if any(_is_nrt(region) for region in regions):
        title = "Near-Real-Time HARPs by Predicted Flux"
    # Regions dropped by ``min_harp_flux`` are counted, e.g. "(Top 5 of 8)".
    if hidden:
        title += f" (Top {len(regions)} of {len(regions) + hidden})"
    draw_region_table(ax, header, rows, [colors[region["harpnum"]] for region in ordered], title)
