# Changelog

What changed in each version of the `helio-foxes` package, newest first.
Changes that aren't in a release yet are under **Unreleased**. Entries marked
**Breaking** need a change to code written for an earlier version.

<!--
Keeping this file up to date:
- Add each change under "Unreleased" as you make it, in the section that fits:
  Added, Changed, Removed, or Fixed. Write it for someone using the package:
  what they can do now, or what they have to change.
- When you release, rename "Unreleased" to the version and date, for example
  "## 2.1.0 (2026-12-20)", and start a new empty "## Unreleased" above it.
-->

## Unreleased

## 2.0.6 (2026-12-14)

### Added

- **MCP server.** FOXES runs as a [Model Context Protocol](https://modelcontextprotocol.io)
  server, so an AI assistant can make predictions and draw FOXES's plots:
  `helio-foxes-mcp` (or `python -m helio_foxes.mcp`). Its tools are
  `predict_flux`, `plot_flux_map`, `plot_light_curve`, `find_flares` and
  `save_results`. `helio-foxes-mcp --register` adds it to the MCP clients
  installed on your machine (Claude Code, Codex, Gemini CLI, Cursor, VS Code),
  and `scripts/run_foxes_mcp.sh` (macOS and Linux) installs and starts it
  in one step, in a conda environment you name (offering to install
  Miniforge if you have no conda) or in uv's cache. Started without `JSOC_EMAIL`, the server asks the user for a
  JSOC email the first time a tool needs to download data, checks it with
  JSOC and keeps it until it stops (clients speaking MCP 2026-07-28 that
  support elicitation). See the MCP server guide in the documentation.
- **Flux map over an AIA image.** `Prediction.plot_flux_map(aia_wavelength=193)`
  draws the flux map over that AIA channel, in grey: the stronger a patch, the
  more opaque, so the image shows through where the flux is weak.
  `flux_opacity` (0.9 by default) sets how opaque the strongest patches are.
  Predictions from `FOXESModel.predict` keep their AIA stack for this, as
  `Prediction.aia_data`.
- **Region table under the flux map**, with each region's number, HARP and
  NOAA numbers, flux ± its uncertainty, flare class and share of the full
  disk (`show_table`). `harp_numbers` numbers regions to match another plot.
- **Light-curve layouts.** `PredictionTimeSeries.plot_light_curves(layout=...)`
  draws a panel per region (`"grid"`, the default) or every region on one chart
  with a table of their peaks (`"overlay"`). New options: `max_regions`,
  `interval` (the uncertainty bands' confidence level), `columns` (grid),
  `highlight` and `show_table` (overlay). A grid panel's header lists at most
  three NOAA regions (`11192 (AR13673/13674 +3)` for more), and the date goes
  in the time axis' label (`Time (UTC), 2024-05-14`) rather than at its end.
- **Light and dark themes**: `theme="light"` or `"dark"` on every plot.
- **Bridging gaps in the HARP records.** `harp_light_curves(fill_gaps=True, max_gap="1h")`
  fills a region's short gaps with its nearest box; those rows have
  `filled_box` set, and their boxes are drawn dashed.
- **Choosing the snapshot afterwards**: `PredictionTimeSeries.with_snapshot(observation)`,
  and `Observation.snapshot(image, timestamp=...)` to use an image of your own.
- **HARP boxes that reach the limb.** `HARPProcessor(limb_height=0.1)` and
  `ObservationFetcher(harp_limb_height=0.1)` extend each box outward to take in
  coronal loops seen in projection; `Observation.with_harp_boxes()` redraws
  the boxes of saved observations without fetching again.
- **Near-real-time HARPs** when the definitive series has none for a time
  (`HARPProcessor(nrt_fallback=True)`, the default).
- **Fetching:** `ObservationFetcher.fetch()` can save what it fetches
  (`save_dir`, `overwrite`), both fetch methods report progress
  (`on_progress`), and AIA downloads that can't reach JSOC are retried
  (`retries=2`).
- `JSOCEmailRequired`, raised when JSOC needs a registered email and none was
  given.
- A gallery page in the documentation, with the code for every figure.

### Changed

- **Breaking:** `PredictionTimeSeries.plot_light_curves` takes the options
  listed above. `show_full_disk` and `show_observed` now default to `True`.
  An option that only one layout uses (`columns`; `highlight`, `show_table`,
  `ax`, `snapshot_ax`) raises `ValueError` with the other layout instead of
  being ignored.
- **Breaking:** the light-curve snapshot is one panel, the flux map over the
  AIA image, as tall as the curves beside it. `aia_ax` is gone; pass only
  `snapshot_ax` with your own `ax`.
- **Breaking:** `plot_flux_map(aia_image=...)` is replaced by
  `aia_wavelength=...` (see Added).
- **Breaking:** `Observation.from_array` no longer takes `wavelengths`: a
  stack is always FOXES's seven channels, in order.
- **Breaking:** predictions in a `PredictionTimeSeries` don't keep their AIA
  images, to save memory (about 7 MB each). Draw one over AIA by predicting
  that observation on its own, or use `plot_light_curves(show_snapshot=True)`.
- Box numbers sit in each box's top-left corner, and the colorbar under the
  map.
- The MCP server needs `fastmcp`, now a dependency.

### Removed

- **Breaking:** `plot_flux_map`'s `harp_label_offsets` and
  `harp_label_max_shift`, which placed the old box labels.

### Fixed

- AIA downloads on Windows: temporary file names no longer contain the colons
  of a timestamp.

## 2.0.5 (2026-11-24)

### Changed

- Needs Python 3.11 to 3.14 (was 3.10 or newer). Dependencies are pinned to
  versions with wheels on every supported platform, including the last
  PyTorch wheels for Intel Macs (which need NumPy 1.x), and Matplotlib to
  3.10.

### Fixed

- SunPy downloads close their event loops when they finish, which stops
  errors in notebooks and in AIA download threads.

## 2.0.4 (2026-11-12)

### Added

- The ITI AIA calibration table is bundled with the package, so AIA
  preprocessing doesn't fail when ITI can't find it. A valid existing
  `~/.iti/sdo_autocal_table.csv` is still used first.

## 2.0.3 (2026-11-08)

### Changed

- The uncertainty model's intervals convert exactly between the model's
  normalized log-flux space and W/m².
- `full_disk_light_curve()` has the 68% and 95% interval columns
  (`lower_68`, `upper_68`, `lower_95`, `upper_95`), and each region's bands
  come from a log-normal built from its summed flux and variance.

## 2.0.2 (2026-11-02)

### Changed

- **Breaking:** an observation's AIA stack is `aia_data` (was `data`), and
  `Observation.from_array` takes `aia_data=` and `sxr_data=` (were `data=`
  and `sxr=`).

## 2.0.1 (2026-11-02)

### Changed

- **Breaking:** `FOXESModel(legacy_model=...)` is now
  `legacy_correction_enabled=...`.

### Removed

- **Breaking:** `Prediction.observed_flux()`.

## 2.0.0 (2026-11-02)

A new, smaller API. **Breaking** throughout:

- `FOXESModel(checkpoint)` loads a model from a path or a name such as
  `"uncertainty"`. It replaces `Predictor` and `load_model`.
- `FOXESModel.predict(observation)` and
  `FOXESModel.predict_time_series(observations, snapshot_time=...)` replace
  `predict()`, `Predictor.predict()` and `Predictor.predict_series()`.
- `ObservationFetcher` replaces `ObservationProcessor`: `fetch(time)` for one
  time and `fetch_range(start, end, cadence)` for a range. `AIAProcessor`,
  `HARPProcessor` and `SXRProcessor` use `fetch(time)` instead of
  `fetch_date()`.
- The plots are methods of the results: `Prediction.plot_flux_map()` and
  `Prediction.plot_uncertainty_map()`, and `PredictionTimeSeries` (which
  replaces `PredictionSeries`) has `plot_light_curves()`,
  `full_disk_light_curve()` and `harp_light_curves()`.
- `Observation.from_npy()` is removed.
- Sphinx documentation, with an API reference.

## 1.0.5 to 1.0.7 (2026-10-29)

- Packaging and README updates only.

## 1.0.4 (2026-10-29)

- Project links (source, issues, releases, demo, dataset) on PyPI.

## 1.0.3 (2026-10-29)

- Save and reload observations: `Observation.save()`, `Observation.load()`
  and `load_observations()`. Build one from your own array with
  `Observation.from_array()` or `Observation.from_npy()`.
- Predict a time range: `ObservationProcessor.iter_observations()` and
  `Predictor.predict_series()`, giving a `PredictionSeries` with light curves,
  `harp_light_curves()`, `to_dataframe()`, and `plot()` (with an optional AIA
  snapshot).
- `AIAProcessor.process_files()` for AIA files you already have, and
  `parse_timestamp()`.
- `plot_flux_map` can draw on an AIA image (`aia_image`) and take region
  colours (`harp_colors`).

## 1.0.2 (2026-10-19)

- Version number only.

## 1.0.1 (2026-10-19)

- The package is `helio-foxes` on PyPI, imported as `helio_foxes`.
- Fetch everything for a time: `AIAProcessor` (AIA images), `HARPProcessor`
  (active-region boxes), `SXRProcessor` (the GOES X-ray measurement), and
  `ObservationProcessor` for all three.
- `plot_flux_map` with HARP boxes and their summed flux, and
  `plot_uncertainty_map`.

## 0.1.0 (2026-10-16)

- First version: `import foxes`, download the AIA stack for a time, and
  predict its flux map and uncertainty map.
