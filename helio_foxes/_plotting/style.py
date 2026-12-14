"""Colors and themes for every FOXES plot.

A plot gets its colors from a :class:`Style`: ``Style.of()`` reads them from
matplotlib's current settings, before any axes exist, and ``Style.of(ax)``
uses the background of the axes being drawn on. A plot's ``theme=`` option
changes those settings for that one plot (see :func:`themed`), so a style
read inside the plot already has the theme's colors.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

import matplotlib
import matplotlib.style
import numpy as np
from matplotlib.colors import to_rgb, to_rgba

if TYPE_CHECKING:
    from .._typing import Axes, ColorType

RGB = tuple[float, float, float]
RGBA = tuple[float, float, float, float]

#: Region colors, strongest region first. Eight hues that stay distinct for
#: color-blind readers in this order, with no pale yellow; on white, the
#: lighter ones (aqua, amber, pink) always come with a number or a label.
HARP_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
#: The same hues, stepped for dark backgrounds (and checked the same way there).
HARP_COLORS_DARK = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767")
#: Regions past the eight colors, and the overlay's weaker regions, on white and on black.
CONTEXT_COLOR = "#a3a3a3"
CONTEXT_COLOR_DARK = "#6b6b6b"
#: Measured GOES XRS-B, on white and on black: a magenta-violet (hue ~292°) midway between the region
#: palette's purple and pink, so it reads as neither a region nor the FOXES full disk (drawn in ink).
GOES_COLOR = "#a21caf"
GOES_COLOR_DARK = "#d946ef"
#: The thin outline around every uncertainty band: its opacity and width (points).
BAND_EDGE_ALPHA = 0.8
BAND_EDGE_WIDTH = 0.7
#: How light (relative luminance) every band looks over a dark background.
_DARK_BAND_LUMINANCE = 0.04


@dataclass(frozen=True)
class Style:
    """The colors to draw with, on a light or a dark background."""

    #: The color behind the plot.
    background: RGB
    #: The text color, also used for the FOXES full-disk line: black on light, white on dark.
    ink: RGB

    @classmethod
    def of(cls, ax: Axes | None = None) -> Style:
        """The style for drawing on ``ax``, or, without one, for matplotlib's current settings.

        The background is the axes' color, or its figure's if the axes are
        transparent; fully transparent counts as white.
        """
        if ax is not None:
            candidates = (ax.get_facecolor(), ax.figure.get_facecolor())
        else:
            candidates = (matplotlib.rcParams["axes.facecolor"], matplotlib.rcParams["figure.facecolor"])
        background: RGB = (1.0, 1.0, 1.0)
        for color in candidates:
            rgba = to_rgba(color)
            if rgba[3] > 0:
                background = rgba[:3]
                break
        return cls(background=background, ink=to_rgb(matplotlib.rcParams["text.color"]))

    @property
    def dark(self) -> bool:
        return luminance(self.background) < 0.2

    @property
    def goes(self) -> str:
        """The measured GOES curve's color."""
        return GOES_COLOR_DARK if self.dark else GOES_COLOR

    @property
    def context(self) -> str:
        """Grey, for regions past the eight colors and for the overlay's weaker regions."""
        return CONTEXT_COLOR_DARK if self.dark else CONTEXT_COLOR

    def region(self, rank: int) -> RGB:
        """The color for a zero-based rank (0 is the strongest region): one of eight colors, then grey."""
        palette = HARP_COLORS_DARK if self.dark else HARP_COLORS
        return to_rgb(palette[rank] if rank < len(palette) else self.context)

    def band(self, color: ColorType) -> RGBA:
        """The fill for an uncertainty band of ``color`` (see :func:`band_alpha`)."""
        return to_rgba(color, band_alpha(color, self.background))


def band_alpha(color: ColorType, background: ColorType) -> float:
    """The opacity for an uncertainty band of ``color`` drawn on ``background``.

    On a light background, an 18% tint. On a dark one, each hue gets the
    opacity that makes its band equally light over the background, so dark
    hues (green, blue) don't sink into the black while bright ones (amber)
    don't glare.
    """
    if luminance(background) >= 0.2:
        return 0.18
    low, high = 0.0, 1.0
    for _ in range(30):  # Bisect for the opacity giving the target lightness.
        middle = (low + high) / 2
        if luminance(mix(background, color, middle)) < _DARK_BAND_LUMINANCE:
            low = middle
        else:
            high = middle
    return float(np.clip(high, 0.25, 0.6))


def band_edge(color: ColorType) -> RGBA:
    """The color of the thin line around a band of ``color``."""
    return to_rgba(color, BAND_EDGE_ALPHA)


def on_image(color: ColorType, amount: float = 0.3) -> RGB:
    """``color`` mixed ``amount`` of the way to white, so a dark hue still reads on a dark image."""
    return mix(color, "white", amount)


def ink_on(color: ColorType) -> str:
    """Black or white, whichever reads better as text on ``color``."""
    return "black" if luminance(color) > 0.3 else "white"


def mix(color: ColorType, other: ColorType, amount: float) -> RGB:
    """``color`` moved ``amount`` (0–1) of the way to ``other``, as RGB."""
    start, end = np.asarray(to_rgb(color)), np.asarray(to_rgb(other))
    return tuple(start + (end - start) * amount)


def luminance(color: ColorType) -> float:
    """Relative luminance (0 black, 1 white) of a matplotlib color."""
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


#: Any plot function. Typing themed as (_Plot) -> _Plot keeps each function's own signature.
_Plot = TypeVar("_Plot", bound=Callable[..., Any])


def themed(plot: _Plot) -> _Plot:
    """Run a plot function under its ``theme=`` keyword: ``"dark"``, ``"light"``, or None.

    ``"dark"`` uses matplotlib's ``dark_background`` colors, ``"light"`` its
    defaults, and None leaves the current settings as they are. Only colors
    change, so font sizes and other settings you've made stay.

    With a theme, the figure is laid out once before the theme ends:
    matplotlib makes some artists (tick labels) only when a figure is drawn,
    from the colors set at that moment. A figure the function made gets the
    theme's background; axes you pass keep theirs.
    """
    @functools.wraps(plot)
    def draw(*args: Any, **kwargs: Any) -> Any:
        theme = kwargs.get("theme")
        with _theme_colors(theme):
            ax = plot(*args, **kwargs)
            if theme is not None:
                if kwargs.get("ax") is None:
                    ax.figure.set_facecolor(matplotlib.rcParams["figure.facecolor"])
                ax.figure.draw_without_rendering()
        return ax
    return cast(_Plot, draw)


def _theme_colors(theme: Literal["light", "dark"] | None) -> contextlib.AbstractContextManager[None]:
    """matplotlib's colors for ``theme`` (see :func:`themed`), set until the ``with`` block ends."""
    if theme is None:
        return contextlib.nullcontext()
    if theme not in ("light", "dark"):
        raise ValueError("theme must be 'light', 'dark', or None")
    dark = matplotlib.style.library["dark_background"]
    colors = dict(dark) if theme == "dark" else {key: matplotlib.rcParamsDefault[key] for key in dark}
    return matplotlib.rc_context(colors)
