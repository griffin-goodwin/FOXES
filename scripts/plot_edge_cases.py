"""Render the light-curve plots for edge cases, to check by eye that nothing breaks or looks odd.

    python scripts/plot_edge_cases.py              # Writes build/plot_edge_cases/
    python scripts/plot_edge_cases.py --out DIR

Every case is synthetic (no data or model needed), so each one controls exactly
what the plot is given: HARP records that skip a region for 30 minutes or for
over an hour, missing or nonpositive GOES samples, deterministic and mixed
checkpoints, a single observation, twenty regions, and so on.

``index.md`` in the output folder lists every image with what it tests and
what it should look like, plus any warning or error the plot raised. Open it in
VS Code's Markdown preview to see them all. Rerun after changing plotting code.
"""

import argparse
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import helio_foxes as foxes  # noqa: E402
from helio_foxes import api  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "plot_edge_cases"
DPI = 80

#: Regions sit in a SLOTS × SLOTS grid of HARP boxes over the flux map, each box covering 2 × 2 patches.
SLOTS = 5
PATCHES = 2 * SLOTS
IMAGE = 128  # AIA snapshot size, in pixels.
START = "2024-03-23 00:00"


def box(slot: int) -> dict[str, float]:
    """The HARP box (in percent of the image) for a slot."""
    row, column = divmod(slot, SLOTS)
    size = 100 / SLOTS
    return {"top_pct": row * size, "left_pct": column * size, "width_pct": size, "height_pct": size}


def box_weights(slot: int) -> np.ndarray:
    """Each patch's weight in the slot's box sum, found with one-hot maps so it follows the package's geometry."""
    weights = np.zeros((PATCHES, PATCHES))
    for index in np.ndindex(weights.shape):
        onehot = np.zeros_like(weights)
        onehot[index] = 1
        weights[index] = api._harp_box_patch_sum(
            onehot, top=box(slot)["top_pct"], left=box(slot)["left_pct"],
            width=box(slot)["width_pct"], height=box(slot)["height_pct"],
        )
    return weights


WEIGHTS = [box_weights(slot) for slot in range(SLOTS * SLOTS)]


# ---------------------------------------------------------------- Building series.

def times(periods: int = 41, freq: str = "6min", start: str = START) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=periods, freq=freq, tz="UTC")


def flare(n: int, peak: float, at: int, *, rise: float = 3, decay: float = 8, base: float = 1e-7) -> np.ndarray:
    """A flare: a Gaussian rise to ``peak`` (W/m²) at sample ``at``, then an exponential decay, over ``base``."""
    t = np.arange(n, dtype=float)
    shape = np.where(t < at, np.exp(-0.5 * ((t - at) / rise) ** 2), np.exp(-(t - at) / decay))
    return base + peak * shape


def steady(n: int, level: float, *, wobble: float = 0.15, phase: float = 0.0) -> np.ndarray:
    return level * (1 + wobble * np.sin(np.arange(n) / 4 + phase))


def region(harpnum: int, flux: np.ndarray, *, seen: Any = True, noaa: str | None = None,
           std_frac: float = 0.5) -> dict[str, Any]:
    """A region: its flux in the map at each time, and whether the HARP record lists it (``seen``)."""
    flux = np.asarray(flux, dtype=float)
    seen = np.broadcast_to(np.asarray(seen, dtype=bool), flux.shape).copy()
    return {"harpnum": harpnum, "flux": flux, "seen": seen, "noaa": noaa, "std_frac": std_frac}


def disk_image(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1:1:IMAGE * 1j, -1:1:IMAGE * 1j]
    return np.where(np.hypot(x, y) < 0.9, 1 + 0.15 * rng.standard_normal((IMAGE, IMAGE)), 0.05)


def build(stamps: pd.DatetimeIndex, regions: list[dict[str, Any]], *, goes: Any = "auto",
          uncertain: Any = True, snapshot_at: int | None = None, background: float = 2e-7
          ) -> foxes.PredictionTimeSeries:
    """A series whose flux maps hold exactly these regions (each in its own box) plus a background.

    ``goes`` is ``"auto"`` (the total, 10% high, with a little noise), None
    (no GOES at all), or one value per time (None or NaN for a missing sample).
    ``uncertain`` is a bool, or one per time: False gives a deterministic
    prediction (no uncertainty map or intervals).
    """
    n = len(stamps)
    rng = np.random.default_rng(1)
    used = np.zeros((PATCHES, PATCHES), dtype=bool)
    for slot in range(len(regions)):
        used |= WEIGHTS[slot] > 0
    free = ~used
    uncertain = np.broadcast_to(np.asarray(uncertain, dtype=bool), (n,))
    predictions = []
    for k, when in enumerate(stamps.to_pydatetime()):
        flux_map = np.zeros((PATCHES, PATCHES))
        std_map = np.zeros_like(flux_map)
        boxes = []
        for slot, entry in enumerate(regions):
            weights = WEIGHTS[slot]
            part = entry["flux"][k] * weights / np.square(weights).sum()  # Sums to the flux over the box.
            flux_map += part
            std_map += np.abs(part) * entry["std_frac"]
            if entry["seen"][k]:
                boxes.append({"HARPNUM": entry["harpnum"], **box(slot),
                              **({"NOAA_ARS": entry["noaa"]} if entry["noaa"] else {})})
        flux_map[free] += background / free.sum()
        std_map[free] += 0.5 * background / free.sum()
        total = float(flux_map.sum())
        intervals = None
        if uncertain[k]:  # As the model does: log-normal in log10(flux + 1e-8), from the summed variance.
            bounds = api._lognormal_flux_intervals(total, float(np.square(std_map).sum()))
            intervals = {level: (float(bounds[f"lower_{level}"]), float(bounds[f"upper_{level}"]))
                         for level in ("68", "95")}
        if isinstance(goes, str):
            measured = total * (1.1 + 0.05 * rng.standard_normal())
        elif goes is None:
            measured = None
        else:
            value = goes[k]
            measured = None if value is None or not np.isfinite(value) else float(value)
        predictions.append(foxes.Prediction(
            metadata=api.ObservationMetadata(when, (7, IMAGE, IMAGE)), total_flux=total, flux_map=flux_map,
            flux_std_map=std_map if uncertain[k] else None, prediction_intervals=intervals,
            harp_contributions=boxes, ground_truth=measured,
        ))
    snapshot = None
    if snapshot_at is not None:
        snapshot = foxes.Observation.snapshot(disk_image(), timestamp=stamps[snapshot_at], wavelength=193)
    return foxes.PredictionTimeSeries(tuple(predictions), snapshot=snapshot)


def two_regions(n: int, **second: Any) -> list[dict[str, Any]]:
    """An M flare in HARP 1001 and a steady B region, HARP 1002 (its keywords go to ``region``)."""
    return [region(1001, flare(n, 5e-5, n // 3), noaa="13614"),
            region(1002, steady(n, 3e-7), noaa="13615", **second)]


def seen_except(n: int, missing: range) -> np.ndarray:
    seen = np.ones(n, dtype=bool)
    seen[list(missing)] = False
    return seen


# ---------------------------------------------------------------- The cases.

@dataclass
class Case:
    name: str
    tests: str
    expect: str
    build: Callable[[], foxes.PredictionTimeSeries]
    variants: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


GRID_SNAP = ("grid + snapshot", {"show_snapshot": True})
OVERLAY_SNAP = ("overlay + snapshot", {"layout": "overlay", "show_snapshot": True})
GRID = ("grid", {})
OVERLAY = ("overlay", {"layout": "overlay"})

N = 41  # Samples in the standard 4-hour, 6-minute series.

CASES = [
    # HARP record gaps.
    Case("gap_bridged", "HARP 1002 is missing from the records for 30 minutes (5 samples); snapshot inside the gap.",
         "Its curve is continuous (the box is borrowed); on the maps its box is dashed.",
         lambda: build(times(), two_regions(N, seen=seen_except(N, range(15, 20))), snapshot_at=17),
         [GRID_SNAP, OVERLAY_SNAP]),
    Case("gap_bridged_fill_off", "The same 30-minute gap with fill_gaps=False.",
         "HARP 1002's curve and band break for the gap; no box for it on the maps.",
         lambda: build(times(), two_regions(N, seen=seen_except(N, range(15, 20))), snapshot_at=17),
         [("overlay + snapshot, fill_gaps=False", {"layout": "overlay", "show_snapshot": True,
                                                   "fill_gaps": False})]),
    Case("gap_over_1h", "HARP 1002 is missing for 96 minutes (sightings 102 minutes apart); snapshot in the gap.",
         "Its curve and band break for the gap (too long to bridge); no box for it on the maps.",
         lambda: build(times(), two_regions(N, seen=seen_except(N, range(12, 28))), snapshot_at=20),
         [GRID_SNAP, OVERLAY_SNAP]),
    Case("gap_exactly_1h", "Sightings exactly 60 minutes apart (max_gap is 1h).",
         "Bridged (the limit is inclusive): a continuous curve. The facts line shows 9 filled rows.",
         lambda: build(times(), two_regions(N, seen=seen_except(N, range(11, 20)))),
         [OVERLAY]),
    Case("limb_entry_exit", "HARP 1003 rotates on at 1 h; HARP 1004 rotates off after 3 h (zero flux off disk).",
         "Curves start and end where the regions are on the disk, with no lines to zero.",
         lambda: build(times(), [
             *two_regions(N),
             region(1003, np.where(np.arange(N) >= 10, steady(N, 1e-6), 0.0), seen=np.arange(N) >= 10),
             region(1004, np.where(np.arange(N) <= 30, steady(N, 6e-7, phase=1), 0.0), seen=np.arange(N) <= 30),
         ]),
         [GRID, OVERLAY]),
    Case("lone_sighting", "HARP 1003 appears in one record only (flux only then).",
         "A single centered dot for it (a line needs two samples); no stray lines.",
         lambda: build(times(), [*two_regions(N), region(1003, np.where(np.arange(N) == 20, 2e-6, 0.0),
                                                         seen=np.arange(N) == 20)]),
         [GRID, OVERLAY]),
    Case("observation_outage", "No observations at all for 3 hours in the middle of the series.",
         "Every line and band stops at the outage and restarts after it (it's longer than max_gap, 1h).",
         lambda: build(times(20).append(times(21, start="2024-03-23 05:00")), two_regions(N)),
         [GRID, OVERLAY]),
    Case("sparse_cadence", "One observation every 2 hours for two days.",
         "Lines between every pair of observations: steps up to twice the usual spacing don't break.",
         lambda: build(times(25, "2h"), [region(1001, flare(25, 5e-5, 8, rise=1, decay=3), noaa="13614"),
                                         region(1002, steady(25, 3e-7))]),
         [OVERLAY]),
    # GOES.
    Case("no_goes", "No GOES data at all.",
         "No magenta line, no GOES in the legend or title.",
         lambda: build(times(), two_regions(N), goes=None),
         [GRID, OVERLAY]),
    Case("goes_gaps", "GOES missing for 48 minutes, plus one GOES sample alone between missing ones.",
         "The magenta line breaks for the gap; the lone sample is a dot.",
         lambda: build(times(), two_regions(N), goes=[None if 15 <= k <= 22 or k in (29, 31) else 1.1 * value
                                                      for k, value in enumerate(flare(N, 5e-5, N // 3) + 7e-7)]),
         [OVERLAY]),
    Case("goes_nonpositive", "GOES has zero and negative (fill-value) samples.",
         "Gaps in the magenta line at those samples, not plunges to the bottom.",
         lambda: build(times(), two_regions(N), goes=[(-9999.0 if k in (10, 11) else 0.0 if k == 25 else
                                                       1.1 * value) for k, value in
                                                      enumerate(flare(N, 5e-5, N // 3) + 7e-7)]),
         [OVERLAY]),
    # Uncertainty.
    Case("deterministic", "A deterministic checkpoint: no uncertainty at all.",
         "No bands, no ± column in the table, no interval in the legend.",
         lambda: build(times(), two_regions(N), uncertain=False),
         [GRID, OVERLAY]),
    Case("mixed_uncertainty", "Uncertainty for only some predictions (blocks of 5).",
         "Bands only over those blocks; no band bridging the others.",
         lambda: build(times(), two_regions(N), uncertain=(np.arange(N) // 5) % 2 == 0),
         [GRID, OVERLAY]),
    Case("huge_uncertainty", "HARP 1002's uncertainty is 5× its flux (the lower bound clips to 0).",
         "Check: on a log axis a lower bound of 0 can't be drawn; how does its band look?",
         lambda: build(times(), [region(1001, flare(N, 5e-5, N // 3), noaa="13614"),
                                 region(1002, steady(N, 3e-7), std_frac=10)]),
         [GRID, ("overlay, 95%", {"layout": "overlay", "interval": 95})]),
    Case("interval_extremes", "Bands at 99.9% and at 5%.",
         "99.9% wide but sane; 5% a thin sliver around each line.",
         lambda: build(times(), two_regions(N)),
         [("overlay, 99.9%", {"layout": "overlay", "interval": 99.9}), ("grid, 5%", {"interval": 5})]),
    Case("uncertainty_subsets", "show_uncertainty='harps' and 'full_disk'.",
         "Only the regions' bands (with ±) or only the full disk's.",
         lambda: build(times(), two_regions(N)),
         [("overlay, harps", {"layout": "overlay", "show_uncertainty": "harps"}),
          ("grid, full_disk", {"show_uncertainty": "full_disk"})]),
    # Sizes and counts.
    Case("single_observation", "A series of one observation.",
         "Every curve is a single centered dot with its band as a sliver; the time axis spans a minute.",
         lambda: build(times(1), two_regions(1), snapshot_at=0),
         [GRID_SNAP, OVERLAY]),
    Case("two_observations", "A series of two observations.",
         "Short lines with bands; nothing missing.",
         lambda: build(times(2), two_regions(2)),
         [OVERLAY]),
    Case("no_regions", "No HARP regions at all.",
         "The grid falls back to the overlay with the full disk and GOES only; no table.",
         lambda: build(times(), []),
         [GRID, OVERLAY]),
    Case("one_region", "A single region.",
         "One panel (grid); table of one row (overlay).",
         lambda: build(times(), two_regions(N)[:1], snapshot_at=13),
         [GRID, GRID_SNAP, OVERLAY]),
    Case("many_regions", "Twenty regions, from X1 down to A1.",
         "Grid: 8 panels, 'Top 8 of 20'. Overlay: 5 coloured, the rest grey. All: 20 panels, ranks past 8 grey.",
         lambda: build(times(), [region(2000 + i, flare(N, 1e-4 / 1.9 ** i, 8 + i, base=2e-8 * (20 - i)))
                                 for i in range(20)], snapshot_at=20),
         [GRID, OVERLAY, ("grid, max_regions=None", {"max_regions": None}),
          ("overlay, max_regions=None, highlight=10", {"layout": "overlay", "max_regions": None, "highlight": 10}),
          ("overlay + snapshot, dark", {"layout": "overlay", "show_snapshot": True, "theme": "dark"}),
          ("overlay, legend='full'", {"layout": "overlay", "legend": "full", "show_table": False}),
          ("overlay, legend=False", {"layout": "overlay", "legend": False})]),
    Case("long_noaa_names", "A region with four NOAA numbers, one with none.",
         "Headers and table cells fit; nothing overlaps the next panel.",
         lambda: build(times(), [region(1001, flare(N, 5e-5, 13), noaa="13614,13615,13616,13617"),
                                 region(1002, steady(N, 3e-7))]),
         [GRID, OVERLAY]),
    Case("filter_all", "min_peak_flux above every region.",
         "The grid falls back to the overlay with the totals only.",
         lambda: build(times(), two_regions(N)),
         [("grid, min_peak_flux=1e-2", {"min_peak_flux": 1e-2})]),
    # Flux ranges and times.
    Case("huge_dynamic_range", "Regions from 1e-12 to an X10 flare.",
         "Everything visible on a tall log axis; nothing clipped.",
         lambda: build(times(), [region(1001, flare(N, 1e-3, 13), noaa="13614"),
                                 region(1002, steady(N, 1e-9)), region(1003, steady(N, 1e-12))], background=1e-9),
         [GRID, OVERLAY]),
    Case("flat_constant", "Every value constant (no variation at all).",
         "Flat lines with bands; sensible y limits.",
         lambda: build(times(), [region(1001, np.full(N, 1e-6)), region(1002, np.full(N, 2e-7))],
                       goes=np.full(N, 1.5e-6)),
         [GRID, OVERLAY]),
    Case("zero_flux_region", "HARP 1003 has zero flux throughout; HARP 1004 is zero for half the series.",
         "1003 is hidden (never positive); 1004 has a gap where it is zero, not a plunge.",
         lambda: build(times(), [*two_regions(N), region(1003, np.zeros(N)),
                                 region(1004, np.where(np.arange(N) < 20, 0.0, steady(N, 5e-7)))]),
         [GRID, OVERLAY]),
    Case("crosses_midnight", "From 22:00 to 02:00.",
         "Peak times include the date; the axis shows both days.",
         lambda: build(times(start="2024-03-22 22:00"), two_regions(N)),
         [GRID, OVERLAY]),
    Case("multi_day", "Three days at a 30-minute cadence.",
         "Readable date ticks; curves not cramped.",
         lambda: build(times(145, "30min"), [region(1001, flare(145, 5e-5, 60, rise=6, decay=20), noaa="13614"),
                                             region(1002, steady(145, 3e-7))]),
         [GRID, OVERLAY]),
    Case("dark_theme_gaps", "The bridged gap and the long gap in the dark theme.",
         "Same as gap_bridged / gap_over_1h, in dark colours.",
         lambda: build(times(), [*two_regions(N, seen=seen_except(N, range(15, 20))),
                                 region(1003, steady(N, 1e-6), seen=seen_except(N, range(12, 28)))],
                       snapshot_at=17),
         [("grid + snapshot, dark", {"show_snapshot": True, "theme": "dark"})]),
]


# ---------------------------------------------------------------- Rendering.

def facts(series: foxes.PredictionTimeSeries) -> str:
    """The light-curve tables' key numbers, to check the pictures against."""
    curves = series.harp_light_curves()
    filled = {harpnum: int(curve["filled_box"].sum()) for harpnum, curve in curves.items()
              if curve["filled_box"].any()}
    return (f"{len(series.predictions)} predictions, {len(curves)} regions"
            + (f"; filled rows {filled}" if filled else "; no filled rows"))


def render(case: Case, number: int, out: Path) -> list[str]:
    lines = [f"## {number:02d} {case.name}", "", f"**Tests:** {case.tests}", "",
             f"**Should look like:** {case.expect}", ""]
    try:
        series = case.build()
        lines += [f"*{facts(series)}*", ""]
    except Exception:  # A crash is a finding too.
        return [*lines, "**Building the series raised:**", "", "```", traceback.format_exc().strip(), "```", ""]
    for label, options in case.variants:
        name = f"{number:02d}_{case.name}__{label.replace(' ', '_').replace(',', '').replace('=', '-')}.png"
        name = "".join(ch for ch in name if ch.isalnum() or ch in "._-+")
        lines.append(f"### {label}  `{options}`" if options else f"### {label}")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                ax = series.plot_light_curves(**options)
                figure = ax.figure
                figure.savefig(out / name, dpi=DPI, facecolor=figure.get_facecolor())
                plt.close(figure)
            except Exception:
                lines += ["", "**Raised:**", "", "```", traceback.format_exc().strip(), "```", ""]
                plt.close("all")
                continue
        noted = {f"{w.category.__name__}: {w.message}" for w in caught if not issubclass(w.category, DeprecationWarning)}
        lines += [""] + [f"> ⚠️ {text}" for text in sorted(noted)] + ([""] if noted else [])
        lines += [f"![{case.name} {label}]({name})", ""]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT, help=f"output folder (default {OUT})")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    lines = ["# Light-Curve Edge Cases", "",
             "Made by `scripts/plot_edge_cases.py`; every series is synthetic. Each section says what it tests",
             "and what the plot should look like. ⚠️ lines are warnings the plot raised.", ""]
    for number, case in enumerate(CASES, 1):
        lines += render(case, number, out)
        print(f"{number:02d} {case.name}")
    (out / "index.md").write_text("\n".join(lines))
    print(f"Wrote {out / 'index.md'}")


if __name__ == "__main__":
    main()
