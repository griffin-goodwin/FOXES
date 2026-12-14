"""Make the documentation gallery: FOXES's own plots of the workshop's flare of 2024-03-23.

Each gallery entry is a short snippet of package code. This script runs every
snippet, saves its figure to ``docs/_static/gallery/``, and writes
``docs/gallery.md`` with the same snippet beside the picture, so the page shows
exactly the code that drew it. Rerun it after changing the plotting code:

    python scripts/make_gallery.py

The data are the 121 processed observations in ``tutorials/saved_observations/``
(fetch them with Git LFS), so no download or preprocessing is needed.
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

import helio_foxes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "_static" / "gallery"
PAGE = ROOT / "docs" / "gallery.md"
DATA = ROOT / "tutorials" / "saved_observations"
SNAPSHOT = "2024-03-23T01:33"  # The GOES peak.
PEAK_FILE = "observation_20240323T013300.000000Z.npz"  # The observation at SNAPSHOT.
DPI = 130

#: How the gallery's ``series`` and ``peak`` were made, shown at the top of the page.
SETUP = '''
import helio_foxes

model = helio_foxes.FOXESModel("uncertainty")

# The workshop's 121 prepared observations (tutorials/saved_observations in the repository).
observations = helio_foxes.load_observations("tutorials/saved_observations")
series = model.predict_time_series(observations, snapshot_time="2024-03-23T01:33")

# The GOES peak on its own: a single prediction keeps its AIA images, for plot_flux_map(aia_wavelength=...).
peak = model.predict(helio_foxes.Observation.load(
    "tutorials/saved_observations/observation_20240323T013300.000000Z.npz"))
'''

#: (anchor, title, what it shows, snippet). Each snippet leaves the plot's axes in ``ax``.
ENTRIES = [
    ("flux-map", "Flux Map", """
The per-patch flux map at the flare peak. Each active region is boxed and
numbered by its share of the flux, and the table lists its HARP and NOAA
numbers, flux ± its uncertainty, flare class and share of the full disk. The
title gives the integrated FOXES prediction and the GOES measurement.
""", """
ax = peak.plot_flux_map()
"""),
    ("flux-map-aia", "Flux over the AIA Image", """
``aia_wavelength`` draws the flux map over the AIA image the model saw, here
193 Å, in grey. The stronger a patch, the more opaque, so the image shows
through where the flux is weak and the flaring regions stand out. The boxes,
table and colorbar are the same as above.
""", """
ax = peak.plot_flux_map(aia_wavelength=193)
"""),
    ("flux-opacity", "Another Channel, Lighter Flux", """
Any of the seven channels works. ``flux_opacity`` (0.9 by default) sets how
opaque the strongest patches are, so a lower value shows more of the image:
here the hot flaring plasma at 131 Å.
""", """
ax = peak.plot_flux_map(aia_wavelength=131, flux_opacity=0.6)
"""),
    ("uncertainty-map", "Uncertainty Map", """
The uncertainty model's per-patch standard deviation, on the same grid.
""", """
ax = peak.plot_uncertainty_map()
"""),
    ("light-curves", "Light Curves, One Panel per Region", """
The eight regions with the highest peak, each in its own panel against the
full-disk prediction (black) and GOES (magenta). Panels share both axes, so
their heights compare directly; the shading is the 68% interval of each
region and of the full disk.
""", """
ax = series.plot_light_curves()
"""),
    ("light-curves-snapshot", "Light Curves with the Snapshot", """
Add the snapshot: the flux map at that time over its AIA image, as tall as
the panels. The boxes keep the panels' numbers and colours, and a dotted line
marks the time on each panel.
At 01:33 the HARP records skip region 8 (10957, at the west limb), so its box
is borrowed from a minute earlier and drawn dashed, and its curve has no gap.
""", """
ax = series.plot_light_curves(show_snapshot=True)
"""),
    ("fewer-regions", "Fewer Regions, a Wider Interval", """
``max_regions`` sets how many regions get a panel, and ``interval`` the
band's confidence level (any percentage).
""", """
ax = series.plot_light_curves(max_regions=4, interval=90)
"""),
    ("overlay", "Regions on One Chart", """
``plot_light_curves(layout="overlay")`` puts the regions on one axes: the five strongest in
colour, the rest in grey for context, each numbered at its end, with a table
of their peaks below. ``min_peak_flux=1e-7`` leaves out the regions that
never reach B1, which would otherwise stretch the axis down to 10⁻¹⁰ W/m².
""", """
ax = series.plot_light_curves(layout="overlay", min_peak_flux=1e-7)
"""),
    ("overlay-snapshot", "Overlay with the Snapshot, 95% Bands", """
The overlay works with the snapshot too; here with just the five strongest
regions, and 95% intervals for the bands.
""", """
ax = series.plot_light_curves(layout="overlay", show_snapshot=True, max_regions=5, interval=95)
"""),
    ("dark", "Dark Theme", """
Every plot takes ``theme="dark"``, or follows ``plt.style.use("dark_background")``.
Region colours switch to steps made for dark backgrounds.
""", """
ax = series.plot_light_curves(show_snapshot=True, theme="dark")
"""),
    ("dark-flux-map", "Dark Flux Map", """
""", """
ax = peak.plot_flux_map(theme="dark")
"""),
    ("own-plot", "Your Own Plot from the Tables", """
The numbers behind every plot are DataFrames, for plots of your own: here the
ratio of the FOXES prediction to GOES over the flare.
""", """
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

curve = series.full_disk_light_curve()
fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
ax.plot(curve.index, curve["total_flux"] / curve["ground_truth"], marker=".")
ax.axhline(1, color="0.6", linestyle="--")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.set(ylabel="FOXES / GOES", xlabel="Time (UTC)", title="FOXES Prediction Over GOES Measurement")
"""),
]


def flare(data):
    """The flare's predictions, with the 193 Å snapshot at :data:`SNAPSHOT`, and the peak on its own."""
    model = helio_foxes.FOXESModel("uncertainty")
    series = model.predict_time_series(helio_foxes.load_observations(data), snapshot_time=SNAPSHOT)
    peak = model.predict(helio_foxes.Observation.load(data / PEAK_FILE))
    return series, peak


def render(series, peak):
    IMAGES.mkdir(parents=True, exist_ok=True)
    for anchor, title, _, code in ENTRIES:
        namespace = {"helio_foxes": helio_foxes, "series": series, "peak": peak}
        exec(textwrap.dedent(code), namespace)
        figure = namespace["ax"].figure
        path = IMAGES / f"{anchor}.png"
        figure.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
        plt.close("all")
        print(f"{title}: {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} kB)")


def page():
    """The gallery page: a grid of thumbnails, then each figure with its code."""
    lines = [
        "<!-- Generated by scripts/make_gallery.py: edit that script, not this page. -->",
        "",
        "# Gallery",
        "",
        "Every figure here is one call to a FOXES plotting method, on the X1.1",
        "sympathetic flare of 23 March 2024: the workshop's 121 prepared",
        "observations (00:45–02:45 UTC, one a minute) and the uncertainty model.",
        "Click a picture to see the code that drew it.",
        "",
        "````{container} foxes-gallery",  # Four backticks, so the figures' fences nest inside.
    ]
    for anchor, title, _, _ in ENTRIES:
        lines += ["", f"```{{figure}} _static/gallery/{anchor}.png", f':target: "#gallery-{anchor}"',
                  f":alt: {title}", "", title, "```"]
    lines += [
        "````",
        "",
        "## Making the Series",
        "",
        "All examples start from the same `series` (the light curves) and `peak`",
        "(the prediction at 01:33, the GOES peak):",
        "",
        "```python",
        SETUP.strip(),
        "```",
    ]
    for anchor, title, description, code in ENTRIES:
        lines += ["", f"(gallery-{anchor})=", f"## {title}", ""]
        if description.strip():
            lines += [description.strip(), ""]
        lines += ["```python", textwrap.dedent(code).strip(), "```", "",
                  f"```{{image}} _static/gallery/{anchor}.png", f":alt: {title}", "```"]
    PAGE.write_text("\n".join(lines) + "\n")
    print(f"Wrote {PAGE.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=DATA, help="Folder of processed observations.")
    parser.add_argument("--page-only", action="store_true", help="Rewrite docs/gallery.md without plotting.")
    args = parser.parse_args()
    if not args.page_only:
        render(*flare(args.data))
    page()


if __name__ == "__main__":
    main()
