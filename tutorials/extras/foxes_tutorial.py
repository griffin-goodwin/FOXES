"""Small helpers shared by the FOXES workshop notebooks.

Every notebook talks to the FOXES MCP server directly (no LLM agent in
the loop): it calls a tool by name, reads the structured result, and
displays it as a table or an image. These helpers keep that to one line
per call, so the notebooks can focus on the science.

The server must already be running (see tutorials/extras/README.md):

    foxes mcp --transport http --port 8123

and, for any tool that returns an image link, the Reflex dashboard too
(``uv run reflex run``, which serves the PNGs on port 8000).
"""

import asyncio
import logging
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from IPython.display import Image, display
from tqdm.auto import tqdm

MCP_URL = os.environ.get(
    "FOXES_TUTORIAL_MCP_URL", "http://127.0.0.1:8123/mcp/"
)

# Generous enough for a cold model load (~1 min the first time) or one
# uncached live prediction (JSOC download + inference).
DEFAULT_TIMEOUT_SECONDS = 300

# A cached call returns well within this, so it never shows a bar; only
# slower calls (live downloads, a cold model load) do.
PROGRESS_DELAY_SECONDS = 1.0

# Status bar color: any CSS color name or hex code. Default is the coral
# of the dashboard's "FOXES:" title.
BAR_COLOUR = "#d46c62"

GOES_CLASS_ORDER = ["A", "B", "C", "M", "X"]

# Tool descriptions and region labels (e.g. "AR13673/AR13674/AR13676")
# are longer than pandas' default 50-character column width.
pd.set_option("display.max_colwidth", 200)

# The flares every notebook uses. All of them are already cached in
# foxes.db, so each call returns in well under a second. Any other
# timestamp triggers a live JSOC download plus model inference (from
# ~30 s to a few minutes); fine to try, just not for the whole room at
# once. Instructors: if you change this list, run every notebook once
# beforehand so the new timestamps are cached too.
WORKSHOP_FLARES = {
    "2024-05-10T06:54:00": "X3.9 during the May 2024 (Gannon) storm",
    "2024-10-03T12:18:00": "X8.8, the largest flare in the cache",
    "2026-02-01T12:00:00": "M1.8 with many active regions on the disk",
    "2024-01-14T12:15:00": "C8.1 on a quieter day",
}


class FoxesToolError(RuntimeError):
    """A tool call reached the server but the tool itself failed."""


class StatusBar:
    """A tqdm bar showing elapsed time while something slow is awaited.

    Nothing is drawn until ``start()``. The FOXES tools don't report
    progress today, so the bar normally just counts elapsed time with a
    status message; ``progress()`` turns it into a real filling bar if a
    tool ever does report it (MCP progress notifications).
    """

    def __init__(self, label: str, colour: str | None = None) -> None:
        self.label = label
        self.colour = colour or BAR_COLOUR
        self._bar: Any = None
        self._ticker: asyncio.Task | None = None

    def start(self) -> None:
        """Draw the bar and keep its elapsed time ticking."""
        if self._bar is not None:
            return
        self._bar = tqdm(
            total=None,
            desc=self.label,
            bar_format="{desc}: {elapsed}{postfix}",
            leave=True,
            colour=self.colour,
        )
        # With no total, the notebook widget is a small block whose fill
        # tracks the count, which would stay at 0 (an empty grey box).
        # The count isn't shown in this bar_format, so set it to fill the
        # block in self.colour.
        self._bar.n = 1
        self._bar.refresh()
        self._ticker = asyncio.ensure_future(self._tick())

    async def _tick(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            self._bar.refresh()

    def status(self, text: str) -> None:
        """Show ``text`` after the elapsed time."""
        if self._bar is not None:
            self._bar.set_postfix_str(text)

    def progress(self, done: float, total: float) -> None:
        """Fill the bar to ``done`` out of ``total``."""
        if self._bar is None or not total:
            return
        if self._bar.total != total:
            self._bar.bar_format = None  # tqdm's default, with a bar
            self._bar.reset(total=total)
        self._bar.n = done
        self._bar.refresh()

    def close(self, final_status: str | None = None) -> None:
        """Stop ticking; leave the bar showing its final time."""
        if self._ticker is not None:
            self._ticker.cancel()
        if self._bar is not None:
            if final_status:
                self._bar.set_postfix_str(final_status)
            self._bar.close()


def _not_running() -> ConnectionError:
    return ConnectionError(
        f"Could not reach the FOXES MCP server at {MCP_URL}. Is it "
        "running? See tutorials/extras/README.md, step 3."
    )


async def call(
    tool: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    progress: bool = True,
    **arguments: Any,
) -> CallToolResult:
    """Call one FOXES MCP tool and return the raw ``CallToolResult``.

    If the call takes longer than ``PROGRESS_DELAY_SECONDS``, a status
    bar shows how long it has been running (``progress=False`` hides
    it). Raises ``FoxesToolError`` with the server's own message if the
    tool fails, and ``ConnectionError`` with a setup hint if the server
    isn't reachable at all.
    """
    bar = StatusBar(tool)

    async def on_progress(
        done: float, total: float | None, message: str | None
    ) -> None:
        if not progress:
            return
        bar.start()
        bar.progress(done, total or 0)
        if message:
            bar.status(message)

    outcome = "failed"
    try:
        async with Client(MCP_URL) as client:
            pending = asyncio.ensure_future(
                client.call_tool(
                    tool,
                    arguments,
                    timeout=timeout,
                    raise_on_error=False,
                    progress_handler=on_progress,
                )
            )
            try:
                if progress:
                    finished, _ = await asyncio.wait(
                        {pending}, timeout=PROGRESS_DELAY_SECONDS
                    )
                    if not finished:
                        bar.start()
                        bar.status("waiting for the server")
                result = await pending
            finally:
                if not pending.done():
                    pending.cancel()  # e.g. the kernel was interrupted
        outcome = "error" if result.is_error else "done"
    except RuntimeError as exc:
        if "failed to connect" in str(exc):
            raise _not_running() from exc
        raise
    finally:
        bar.close(outcome)
    if result.is_error:
        message = result.content[0].text if result.content else "unknown"
        raise FoxesToolError(f"{tool} failed: {message}")
    return result


async def list_tools() -> pd.DataFrame:
    """Every tool the server exposes, with its docs' first paragraph."""
    try:
        async with Client(MCP_URL) as client:
            tools = await client.list_tools()
    except RuntimeError as exc:
        if "failed to connect" in str(exc):
            raise _not_running() from exc
        raise
    rows = []
    for tool in tools:
        first_paragraph = (tool.description or "").strip().split("\n\n")[0]
        summary = " ".join(first_paragraph.split())
        rows.append({"tool": tool.name, "what it does": summary})
    return pd.DataFrame(rows)


def data(result: CallToolResult) -> Any:
    """The tool's data: ``structuredContent.result`` for data tools."""
    return (result.structured_content or {}).get("result")


async def cached_predictions(start: str, end: str) -> list[dict[str, Any]]:
    """Every cached prediction between ``start`` and ``end``.

    ``query_predictions`` returns at most 1000 rows per call, oldest
    first, so this pages forward from the last timestamp received until
    a call comes back short. Rows are de-duplicated by timestamp, since
    each page starts at (and repeats) the previous page's last row.
    """
    page_size = 1000
    rows: dict[str, dict[str, Any]] = {}
    while True:
        page = data(
            await call(
                "query_predictions", start=start, end=end, limit=page_size
            )
        )
        for row in page:
            rows[row["timestamp"]] = row
        if len(page) < page_size:
            return list(rows.values())
        start = page[-1]["timestamp"]


def table(rows: list[dict[str, Any]], columns: list[str] | None = None):
    """A list of result rows as a DataFrame, optionally column-filtered."""
    frame = pd.DataFrame(rows)
    if columns is not None and not frame.empty:
        frame = frame[[c for c in columns if c in frame.columns]]
    return frame


def show_image(result: CallToolResult, width: int | None = 700) -> None:
    """Fetch and display the PNG behind an image tool's ``image_url``.

    The bytes are embedded in the notebook output, so the saved notebook
    still shows the picture after the servers are stopped.
    """
    url = (result.structured_content or {}).get("image_url")
    if not url:
        raise ValueError("This tool result has no image_url to show.")
    show_image_url(url, width=width)


def fetch_image_url(url: str) -> bytes:
    """The PNG bytes at an image tool's ``image_url``."""
    try:
        with urllib.request.urlopen(
            url, timeout=DEFAULT_TIMEOUT_SECONDS
        ) as response:
            return response.read()
    except (urllib.error.URLError, ConnectionError) as exc:
        raise ConnectionError(
            f"Could not load {url}. Image links are served by the Reflex "
            "dashboard: is `uv run reflex run` running? See "
            "tutorials/extras/README.md, step 3."
        ) from exc


def show_image_url(url: str, width: int | None = 700) -> None:
    """Fetch and display the PNG at ``url`` (see ``show_image``)."""
    display(Image(data=fetch_image_url(url), width=width))


def show_images_row(
    images: list[tuple[bytes, str]],
    width: int | None = 380,
    fit: bool = False,
) -> None:
    """Show PNGs side by side in one row, each with a caption below.

    ``images`` is a list of ``(png_bytes, caption)``. By default each is
    ``width`` pixels wide and the row wraps onto a new line when they
    don't fit. ``fit=True`` keeps them all on one line instead, sharing
    the output's width equally (``width`` then caps each image). Embedded
    as data URIs, so the saved notebook keeps them.
    """
    # pylint: disable=import-outside-toplevel
    import base64
    import html

    from IPython.display import HTML

    if fit:
        # A fixed-layout table with HTML width attributes, not flexbox:
        # it keeps every image on one row even where a notebook front end
        # strips inline CSS from outputs (JupyterLab does for untrusted
        # notebooks).
        share = f"{100 / max(len(images), 1):.4f}%"
        cap = f' style="max-width:{width}px"' if width else ""
        cells = "".join(
            f'<td width="{share}" align="center" valign="top">'
            f'<img src="data:image/png;base64,{base64.b64encode(png).decode()}"'
            f' width="100%"{cap}><br>'
            f'<span style="font-size:12px">{html.escape(caption)}</span>'
            "</td>"
            for png, caption in images
        )
        display(
            HTML(
                '<table width="100%" cellspacing="4" cellpadding="0" '
                'style="table-layout:fixed;border:0">'
                f"<tr>{cells}</tr></table>"
            )
        )
        return
    img_attrs = f' width="{width}"' if width else ""
    cells = "".join(
        '<figure style="margin:0;text-align:center">'
        f'<img src="data:image/png;base64,{base64.b64encode(png).decode()}"'
        f"{img_attrs}>"
        f'<figcaption style="font-size:12px">{html.escape(caption)}'
        "</figcaption></figure>"
        for png, caption in images
    )
    display(
        HTML(
            '<div style="display:flex;flex-wrap:wrap;gap:12px;'
            f'align-items:flex-start">{cells}</div>'
        )
    )


AIA_WAVELENGTHS = (94, 131, 171, 193, 211, 304, 335)

# Same opacity ceiling the server's own flux-map overlay uses
# (foxes.imaging._MAX_OVERLAY_ALPHA).
_MAX_OVERLAY_ALPHA = 0.85


async def composite_png(  # pylint: disable=too-many-arguments,too-many-locals
    timestamp: str,
    red: int = 211,
    green: int = 193,
    blue: int = 171,
    *,
    flux: bool = True,
    regions: bool = True,
) -> tuple[bytes, str]:
    """Build an RGB composite of any three AIA channels you choose.

    Returns ``(png_bytes, caption)``; ``show_composite`` displays it.

    The server's own composite is fixed at 211/193/171 as R/G/B; this
    builds one from whichever channels you pass, using the raw channel
    images ``predict_with_envelope`` returns with ``include_image=True``.
    ``flux=True`` blends the model's patch flux map on top, on the same
    log scale and colors as ``get_flux_map_overlay``; ``regions=True``
    draws each HARP box with its number.

    Needs only the MCP server, not the Reflex dashboard: the images
    come back inside the tool result rather than as a link.
    """
    # Local imports: only this helper needs them.
    # pylint: disable=import-outside-toplevel
    import base64
    from io import BytesIO

    import numpy as np
    from PIL import Image as PILImage
    from PIL import ImageDraw

    from foxes.flux_grid import prepare_patch_flux_grid

    for wavelength in (red, green, blue):
        if wavelength not in AIA_WAVELENGTHS:
            raise ValueError(
                f"{wavelength} isn't an AIA channel; choose from "
                f"{AIA_WAVELENGTHS}."
            )
    prediction = data(
        await call(
            "predict_with_envelope",
            timestamp=timestamp,
            include_image=True,
            include_flux_map=flux,
        )
    )
    images = prediction.get("aia_images") or {}
    channels = []
    for wavelength in (red, green, blue):
        png = base64.b64decode(images[str(wavelength)])
        gray = PILImage.open(BytesIO(png)).convert("L")
        channels.append(np.asarray(gray, dtype=np.float32) / 255)
    rgb = np.stack(channels, axis=-1)  # already north-up

    grid = prepare_patch_flux_grid(prediction.get("patch_flux_map"))
    if flux and grid is not None:
        # The model's grid is array-space (row 0 = solar south): flip it
        # north-up to match the channel images, then upsample to pixels.
        heat = np.flipud(np.asarray(grid.normalized_rows, dtype=np.float32))
        scale = rgb.shape[0] // heat.shape[0]
        heat = np.kron(heat, np.ones((scale, scale), dtype=np.float32))
        hot = np.stack(
            [
                np.clip(heat * 3, 0, 1),
                np.clip(heat * 3 - 1, 0, 1),
                np.clip(heat * 3 - 2, 0, 1),
            ],
            axis=-1,
        )
        alpha = (heat * _MAX_OVERLAY_ALPHA)[..., np.newaxis]
        rgb = rgb * (1 - alpha) + hot * alpha

    image = PILImage.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    if regions:
        draw = ImageDraw.Draw(image)
        size_x, size_y = image.size
        for region in prediction.get("harp_regions") or []:
            left = region["left_pct"] / 100 * size_x
            top = region["top_pct"] / 100 * size_y
            right = left + region["width_pct"] / 100 * size_x
            bottom = top + region["height_pct"] / 100 * size_y
            draw.rectangle(
                [left, top, right, bottom], outline=(90, 220, 90), width=1
            )
            draw.text(
                (left, bottom + 1),
                f"HARP{region['harpnum']}",
                fill=(90, 220, 90),
            )

    caption = (
        f"{timestamp}   R={red} G={green} B={blue}   FOXES "
        f"{prediction['goes_class']} / GOES "
        f"{prediction.get('actual_goes_class') or 'not reported'}"
    )
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), caption


async def show_composite(  # pylint: disable=too-many-arguments
    timestamp: str,
    red: int = 211,
    green: int = 193,
    blue: int = 171,
    *,
    flux: bool = True,
    regions: bool = True,
    width: int | None = 600,
) -> None:
    """Show an RGB composite of any three AIA channels you choose.

    See ``composite_png`` for what's drawn.
    """
    png, caption = await composite_png(
        timestamp, red, green, blue, flux=flux, regions=regions
    )
    print(caption)
    display(Image(data=png, width=width))


# What each FOXES input channel shows (Lemen et al. 2012, Solar Physics
# 275, 17, Table 1): main emitting ions, characteristic temperature, and
# region of the solar atmosphere.
AIA_CHANNEL_INFO = {
    94: ("Fe XVIII", "6.3 MK", "flaring corona"),
    131: ("Fe VIII, Fe XXI", "0.4 MK, 10 MK", "transition region, flares"),
    171: ("Fe IX", "0.6 MK", "quiet corona, upper transition region"),
    193: ("Fe XII, Fe XXIV", "1.2 MK, 20 MK", "corona, hot flare plasma"),
    211: ("Fe XIV", "2 MK", "active-region corona"),
    304: ("He II", "0.05 MK", "chromosphere, transition region"),
    335: ("Fe XVI", "2.5 MK", "active-region corona"),
}


def aia_color_png(png_b64: str, wavelength: int) -> bytes:
    """Recolour one grayscale AIA channel in its SDO/AIA colour table.

    ``png_b64`` is a channel image as ``predict_with_envelope`` returns it
    with ``include_image=True``. The colour is for people only: FOXES
    itself sees the grayscale values.
    """
    # pylint: disable=import-outside-toplevel,unused-import
    import base64
    from io import BytesIO

    import numpy as np
    import sunpy.visualization.colormaps  # noqa: F401  registers sdoaia*
    from matplotlib import colormaps
    from PIL import Image as PILImage

    png = BytesIO(base64.b64decode(png_b64))
    gray = np.asarray(PILImage.open(png).convert("L"), dtype=np.float32)
    rgb = colormaps[f"sdoaia{wavelength}"](gray / 255)[..., :3]
    out = BytesIO()
    PILImage.fromarray((rgb * 255).astype(np.uint8)).save(out, format="PNG")
    return out.getvalue()


async def show_aia_channels(
    timestamp: str, color: bool = True, width: int | None = None
) -> None:
    """Show all seven AIA channels FOXES uses, side by side in one row.

    These are the same calibrated 512 x 512 images the model receives,
    with no flux map or region boxes. ``color=True`` shows each in its
    SDO/AIA colour table, ``False`` in grayscale. The images shrink to
    fit one row; ``width`` caps each one's size in pixels. Needs only
    the MCP server.
    """
    # pylint: disable=import-outside-toplevel
    import base64

    prediction = data(
        await call(
            "predict_with_envelope", timestamp=timestamp, include_image=True
        )
    )
    images = prediction["aia_images"]
    row = []
    for wavelength in AIA_WAVELENGTHS:
        raw = images[str(wavelength)]
        png = (
            aia_color_png(raw, wavelength) if color else base64.b64decode(raw)
        )
        temperature = AIA_CHANNEL_INFO[wavelength][1]
        row.append((png, f"{wavelength} A ({temperature})"))
    print(timestamp)
    show_images_row(row, width=width, fit=True)


# HMI line-of-sight magnetograms by JSOC record time, so repeated calls
# for the same moment don't download again.
_HMI_CACHE: dict[str, Any] = {}

# Field strength (gauss) shown as full white/black; weaker fields fade to
# mid-gray. Strong sunspots reach a few thousand gauss, but most active-
# region field is a few hundred, so this keeps both visible.
HMI_DISPLAY_GAUSS = 500


def _fetch_hmi_magnetogram(timestamp: str):
    """Blocking part of ``hmi_magnetogram`` (run in a thread)."""
    # pylint: disable=import-outside-toplevel,too-many-locals
    import tempfile
    from datetime import datetime, timedelta
    from pathlib import Path

    import drms
    import numpy as np
    from astropy.io import fits
    from dotenv import load_dotenv
    from itipy.data.editor import (
        LoadMapEditor,
        MapToDataEditor,
        NanEditor,
        NormalizeRadiusEditor,
        PaddingEditor,
        RemoveOffLimbEditor,
    )
    from sunpy.io._fits import header_to_fits
    from sunpy.util import MetaDict

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    email = os.environ.get("FOXES_JSOC_EMAIL", "").strip()
    if not email:
        raise RuntimeError(
            "HMI data comes straight from JSOC and needs FOXES_JSOC_EMAIL "
            "in foxes-reflex/.env (see tutorials/extras/README.md, step 2)."
        )
    client = drms.Client(email=email)
    center = datetime.fromisoformat(timestamp)
    start = (center - timedelta(seconds=90)).strftime("%Y.%m.%d_%H:%M:%S")
    header, segment = client.query(
        f"hmi.M_45s[{start}_TAI/3m]", key="T_REC,QUALITY", seg="magnetogram"
    )
    good = header["QUALITY"].astype(int) == 0
    if not good.any():
        raise FileNotFoundError(f"No good HMI magnetogram near {timestamp}")
    record = header[good].iloc[0]["T_REC"]
    if record in _HMI_CACHE:
        return _HMI_CACHE[record]
    # The raw file lacks the coordinate keywords sunpy needs, so copy the
    # record's full keyword set from JSOC into its header (the same thing
    # CORE's SDODownloader does for AIA).
    keywords = client.query(
        f"hmi.M_45s[{record}]", key=",".join(client.keys("hmi.M_45s"))
    ).iloc[0]
    meta = {
        k: v
        for k, v in keywords.to_dict().items()
        if v is not None and not (isinstance(v, float) and np.isnan(v))
    }
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.fits"
        fixed = Path(tmp) / "fixed.fits"
        url = "http://jsoc.stanford.edu" + segment[good].iloc[0, 0]
        with urllib.request.urlopen(
            url, timeout=DEFAULT_TIMEOUT_SECONDS
        ) as response:
            raw.write_bytes(response.read())
        with fits.open(raw) as hdul:
            data, hdr = hdul[1].data, hdul[1].header.copy()
        for key, value in header_to_fits(MetaDict(meta)).items():
            try:
                hdr[key] = value
            except (ValueError, KeyError):
                continue
        fits.HDUList(
            [fits.PrimaryHDU(), fits.ImageHDU(data=data, header=hdr)]
        ).writeto(fixed, output_verify="silentfix")
        # itipy's HMI chain: the same disk crop and north-up rotation as
        # FOXES's AIA preprocessing, so the result lines up with it.
        result, kwargs = str(fixed), {}
        for editor in [
            LoadMapEditor(),
            NormalizeRadiusEditor(512),
            RemoveOffLimbEditor(),
            MapToDataEditor(),
            PaddingEditor((512, 512)),
            NanEditor(),
        ]:
            result, kwargs = editor.convert(result, **kwargs)
    # itipy's array is south-up; the AIA images FOXES returns are north-up.
    magnetogram = np.flipud(result)
    _HMI_CACHE[record] = magnetogram
    return magnetogram


async def hmi_magnetogram(timestamp: str):
    """SDO/HMI line-of-sight magnetogram nearest ``timestamp``.

    A 512 x 512 north-up array in gauss (positive = field toward us),
    NaN off the disk, aligned pixel for pixel with the AIA images FOXES
    uses. Comes straight from JSOC (the 45 s ``hmi.M_45s`` series), not
    from the FOXES server, so it needs ``FOXES_JSOC_EMAIL`` and takes a
    few seconds the first time.
    """
    return await asyncio.to_thread(_fetch_hmi_magnetogram, timestamp)


def _png(rgb) -> bytes:
    # pylint: disable=import-outside-toplevel
    from io import BytesIO

    import numpy as np
    from PIL import Image as PILImage

    out = BytesIO()
    PILImage.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(
        out, format="PNG"
    )
    return out.getvalue()


async def show_sdo_composites(
    timestamp: str, width: int | None = None
) -> None:
    """Show SDO's standard composite set for one time, in one row.

    211/193/171, 094/335/193 and 304/211/171 as R/G/B, then 171 A with
    the HMI magnetogram (HMI-B) blended on the disk: white is field
    pointing toward us, black away. No FOXES flux map or region boxes.
    """
    # pylint: disable=import-outside-toplevel
    import base64
    from io import BytesIO

    import numpy as np
    import sunpy.visualization.colormaps  # noqa: F401  registers sdoaia*
    from matplotlib import colormaps
    from PIL import Image as PILImage

    panels = []
    for red, green, blue in [(211, 193, 171), (94, 335, 193), (304, 211, 171)]:
        png, _ = await composite_png(
            timestamp, red, green, blue, flux=False, regions=False
        )
        panels.append((png, f"{red}/{green}/{blue}"))
    images = data(
        await call(
            "predict_with_envelope", timestamp=timestamp, include_image=True
        )
    )["aia_images"]
    gray171 = (
        np.asarray(
            PILImage.open(BytesIO(base64.b64decode(images["171"]))).convert(
                "L"
            ),
            dtype=np.float32,
        )
        / 255
    )
    magnetogram = await hmi_magnetogram(timestamp)
    on_disk = np.isfinite(magnetogram)
    field = 0.5 + 0.5 * np.clip(
        np.nan_to_num(magnetogram) / HMI_DISPLAY_GAUSS, -1, 1
    )
    alpha = np.where(on_disk, 0.6, 0.0)[..., np.newaxis]
    base = colormaps["sdoaia171"](gray171)[..., :3]
    blend = base * (1 - alpha) + field[..., np.newaxis] * alpha
    panels.append((_png(blend), "171/HMI-B"))
    print(timestamp)
    show_images_row(panels, width=width, fit=True)


# Seven red/green/blue composites, each stressing a different
# temperature range; together they use all seven channels. The first
# three are SDO's own standard composites.
AIA_COMPOSITES = [
    ((211, 193, 171), "Corona (SDO standard)"),
    ((94, 335, 193), "Hot active-region corona (SDO)"),
    ((304, 211, 171), "Chromosphere and corona (SDO)"),
    ((94, 131, 171), "Hot flare plasma"),
    ((335, 211, 193), "Active-region corona"),
    ((131, 171, 304), "Transition region"),
    ((193, 171, 304), "Corona down to chromosphere"),
]


async def show_aia_composites(
    timestamp: str, width: int | None = None
) -> None:
    """Show the seven ``AIA_COMPOSITES`` for one time, side by side.

    Plain AIA composites (no flux map or region boxes) built from the
    same calibrated images as ``show_aia_channels``. The images shrink to
    fit one row; ``width`` caps each one's size in pixels.
    """
    row = []
    for (red, green, blue), label in AIA_COMPOSITES:
        png, _ = await composite_png(
            timestamp, red, green, blue, flux=False, regions=False
        )
        row.append((png, f"{red}/{green}/{blue}: {label}"))
    print(timestamp)
    show_images_row(row, width=width, fit=True)


def class_letter(goes_class: str | None) -> str | None:
    """``"M1.8"`` -> ``"M"``; anything unparseable -> ``None``."""
    if not goes_class or goes_class[0] not in GOES_CLASS_ORDER:
        return None
    return goes_class[0]


# Lower edge of each GOES class, in W/m², largest first.
_GOES_CLASS_BASES = (
    ("X", 1e-4),
    ("M", 1e-5),
    ("C", 1e-6),
    ("B", 1e-7),
    ("A", 1e-8),
)


def flux_class(flux: float | None) -> str | None:
    """``1.7e-4`` -> ``"X1.7"``: a flux in W/m² as a GOES class, for
    reading uncertainty intervals at a glance. ``None`` passes through."""
    if flux is None:
        return None
    # Round first, so e.g. 9.99e-6 reads M1.0 rather than C10.0.
    flux = float(f"{flux:.1e}")
    for letter, base in _GOES_CLASS_BASES:
        if flux >= base:
            return f"{letter}{flux / base:.1f}"
    return f"A{flux / 1e-8:.1f}"


# ---------------------------------------------------------------------------
# helio_foxes: the FOXES package, the same code the MCP server runs.
# The optional "with helio_foxes" sections use the checkpoints and saved
# observations from a 2026-HL-FOXES-CORE checkout (after `git lfs pull`):
# the CORE repository these notebooks sit in, or one cloned next to the
# UI repository. Set FOXES_CORE_DIR to use another checkout.
# ---------------------------------------------------------------------------


def _default_core_dir() -> Path:
    here = Path(__file__).resolve()
    # Inside CORE itself (tutorials/extras/foxes_tutorial.py).
    for parent in here.parents:
        if (parent / "forecasting").is_dir() and (
            parent / "helio_foxes"
        ).is_dir():
            return parent
    # The UI repository (foxes-reflex/tutorials/), with CORE next to it.
    return here.parents[3] / "2026-HL-FOXES-CORE"


CORE_DIR = Path(os.environ.get("FOXES_CORE_DIR") or _default_core_dir())
_WEIGHTS_DIR = "forecasting/trained_weights_and_normalization"
# Model name on the MCP server -> checkpoint in CORE. "foxes" is the file
# the CORE demo notebook calls "Deterministic".
HELIO_FOXES_CHECKPOINTS = {
    "foxes": f"{_WEIGHTS_DIR}/inverted-attention-mask.ckpt",
    "complex": f"{_WEIGHTS_DIR}/updated_architecture_checkpoints/ComplexModel.ckpt",
    "lighter": f"{_WEIGHTS_DIR}/updated_architecture_checkpoints/SlightlyLighterModel.ckpt",
}
# The CORE repository's saved observations: 2024-03-23 00:45 to 02:45 UTC,
# every minute, which covers the X1.1 flare peak at 01:33. Current CORE
# keeps them under tutorials/extras/; older checkouts under tutorials/.
SAVED_OBSERVATIONS_DIRS = (
    "tutorials/extras/heliofoxes_demo/saved_observations",
    "tutorials/heliofoxes_demo/saved_observations",
)
# A real checkpoint is hundreds of MB; a Git LFS pointer is ~130 bytes.
_LFS_POINTER_MAX_BYTES = 1024


def _core_file(*candidates: str) -> Path:
    """The first of ``candidates`` (paths inside CORE) that exists."""
    # Importing helio_foxes runs logging.basicConfig(level=INFO) (in its
    # download_sxr dependency), which floods cell output with every HTTP
    # request; put the default WARNING level back.
    logging.getLogger().setLevel(logging.WARNING)
    path = next(
        (CORE_DIR / c for c in candidates if (CORE_DIR / c).is_file()),
        CORE_DIR / candidates[0],
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Clone 2026-HL-FOXES-CORE next to this "
            "repository (or set FOXES_CORE_DIR to where it is), then run "
            "`git lfs pull` inside it."
        )
    if path.stat().st_size < _LFS_POINTER_MAX_BYTES:
        raise FileNotFoundError(
            f"{path} is a Git LFS pointer, not the real file. Run "
            "`git lfs pull` inside 2026-HL-FOXES-CORE."
        )
    return path


def heliofoxes_checkpoint(model: str) -> Path:
    """The CORE checkpoint for an MCP model name (foxes, complex, lighter)."""
    return _core_file(HELIO_FOXES_CHECKPOINTS[model])


def saved_observation(timestamp: str) -> Path:
    """The saved observation archive for ``timestamp`` (whole minutes)."""
    stamp = datetime.fromisoformat(timestamp).strftime("%Y%m%dT%H%M%S")
    name = f"observation_{stamp}.000000Z.npz"
    return _core_file(*(f"{d}/{name}" for d in SAVED_OBSERVATIONS_DIRS))


def heliofoxes_status():
    """A table of the CORE files the helio_foxes sections need, and
    whether each one is ready."""
    checks = {
        f"checkpoint: {name}": lambda name=name: heliofoxes_checkpoint(name)
        for name in HELIO_FOXES_CHECKPOINTS
    }
    checks["saved observation: 2024-03-23T01:33"] = lambda: saved_observation(
        "2024-03-23T01:33:00"
    )
    rows = []
    for label, find in checks.items():
        try:
            find()
            status = "ready"
        except FileNotFoundError as exc:
            status = str(exc)
        rows.append({"file": label, "status": status})
    return table(rows)
