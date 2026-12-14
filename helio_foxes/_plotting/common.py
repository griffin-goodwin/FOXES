"""Pieces both kinds of plot use: a new figure, the region table, and a region's name."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ..api import _parse_noaa_ars
from .style import Style, mix

if TYPE_CHECKING:
    from .._typing import Axes, ColorType, Figure, Table

#: Height of one region-table row (and its header), in inches.
TABLE_ROW_INCHES = 0.3


def new_figure(size: tuple[float, float]) -> Figure:
    """A new pyplot figure, ``size`` inches, with constrained layout."""
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=size)
    fig.set_layout_engine("constrained", w_pad=0.15, h_pad=0.1)  # Room at the edges, in inches.
    return fig


def table_inches(rows: int) -> float:
    """Figure height a region table with ``rows`` rows needs, title included."""
    return TABLE_ROW_INCHES * (rows + 1) + 0.4


def draw_region_table(ax: Axes, header: Sequence[str], rows: Sequence[Sequence[str]],
                      colors: Sequence[ColorType], title: str) -> Table:
    """A table of regions: a color swatch, then ``header`` columns, one row per region.

    ``rows`` are lists of cell text matching ``header``; ``colors`` gives each
    row's swatch color. The table spans the axes width and as much of its
    height as its rows need, centred vertically, with the title just above it.
    """
    ax.set_axis_off()
    widths = {"#": 0.06, "± std": 0.13, "Class": 0.1, "Share": 0.11, "Peak (UTC)": 0.15}
    col_widths = [0.035] + [widths.get(name, 0.36 if "HARP" in name else 0.17) for name in header]
    available = ax.get_position().height * ax.figure.bbox.height / ax.figure.dpi  # Inches.
    height = min(1.0, TABLE_ROW_INCHES * (len(rows) + 1) / available) if available > 0 else 1.0
    # matplotlib takes [left, bottom, width, height] for bbox; its type stub only says Bbox.
    table = ax.table(cellText=[[""] + list(row) for row in rows], colLabels=[""] + list(header),
                     colWidths=col_widths, bbox=[0, (1 - height) / 2, 1, height],  # type: ignore[arg-type]
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    style = Style.of(ax)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(mix(style.background, style.ink, 0.18))
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor(mix(style.background, style.ink, 0.05))
        elif column == 0:
            cell.set_facecolor(colors[row - 1])
        else:
            cell.set_facecolor(style.background)
    ax.set_title(title, loc="left", fontsize=10, y=(1 + height) / 2)  # The table's top edge.
    return table


def harp_name(harpnum: int, noaa_value: Any = None, *, max_ars: int | None = None) -> str:
    """``14867 (AR14482)``, ``14825 (AR14477/14480)``, or ``14843`` without a NOAA number.

    ``noaa_value`` is JSOC's ``NOAA_ARS`` (``"14477,14480"``) or a list of numbers. With
    ``max_ars``, a region with more NOAA numbers than that shows the first few and how many
    more there are, ``14830 (AR14481/14483 +3)``, in the room ``max_ars`` numbers would take.
    """
    numbers = _parse_noaa_ars(noaa_value)
    if not numbers:
        return str(harpnum)
    more = ""
    if max_ars is not None and len(numbers) > max_ars:
        # One number fewer, so the count never stands in for just one number ("+1").
        numbers, more = numbers[:max(max_ars - 1, 1)], f" +{len(numbers) - max(max_ars - 1, 1)}"
    return f"{harpnum} (AR{'/'.join(str(number) for number in numbers)}{more})"
