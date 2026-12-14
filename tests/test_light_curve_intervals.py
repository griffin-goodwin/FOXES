"""Raw-flux intervals are exported before plotting, with gaps preserved."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import helio_foxes as foxes
from helio_foxes.api import _lognormal_flux_intervals


BOUND_COLUMNS = ["lower_68", "upper_68", "lower_95", "upper_95"]


def plot(series, layout, **options):
    """``series.plot_light_curves(layout=layout, ...)``, for tests of both layouts."""
    return series.plot_light_curves(layout=layout, **options)


def test_regional_intervals_preserve_median_variance_and_nominal_levels():
    flux = np.array([2e-7, 3e-6, 2e-4])
    variance = np.array([1e-14, 4e-12, 4e-8])
    bounds = _lognormal_flux_intervals(flux, variance)
    # Everything is log-normal in the model's flux + 1e-8, so check the relations there.
    shifted = {name: values + 1e-8 for name, values in bounds.items()}
    median = flux + 1e-8
    lower, upper = shifted["lower_68"], shifted["upper_68"]
    np.testing.assert_allclose(lower * upper, median**2, rtol=1e-12)
    log_variance = np.log(upper / median)**2
    recovered_variance = median**2 * np.exp(log_variance) * np.expm1(log_variance)
    np.testing.assert_allclose(recovered_variance, variance, rtol=1e-12)
    np.testing.assert_allclose(
        np.log(shifted["upper_95"] / median),
        1.96 * np.log(upper / median), rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.log(shifted["lower_95"] / median),
        1.96 * np.log(lower / median), rtol=1e-12,
    )


def test_raw_intervals_preserve_gaps_and_zero_variance():
    with np.errstate(all="raise"):
        bounds = _lognormal_flux_intervals(
            [1e-6, 0, np.nan, 1e-6, -1e-6, 1e-6],
            [0, 1e-12, 1e-12, np.nan, 1e-12, -1e-12],
        )
    for values in bounds.values():
        assert values[0] == pytest.approx(1e-6, rel=1e-12)  # Zero variance: the flux itself.
        assert np.isnan(values[1:]).all()


def make_series():
    predictions = []
    for minute in range(3):
        predictions.append(foxes.Prediction(
            metadata=foxes.api.ObservationMetadata(f"2023-08-01 00:0{minute}", (7, 1, 2)),
            total_flux=4e-6, flux_map=np.array([[1e-6, 3e-6]]),
            flux_std_map=np.array([[1e-6, 2e-6]]) if minute == 0 else None,
            prediction_intervals={"68": (0.5e-6, 9e-6), "95": (0.1e-6, 12e-6)} if minute == 0 else None,
            harp_contributions=[{
                "HARPNUM": 100, "top_pct": 0, "left_pct": 0,
                "width_pct": 50, "height_pct": 100,
            }] if minute != 2 else [],
        ))
    return foxes.PredictionTimeSeries(tuple(predictions))


def test_light_curve_tables_export_raw_bounds_and_preserve_missing_values():
    series = make_series()
    curve = series.harp_light_curves()[100]
    assert list(curve.columns) == ["total_flux", "flux_std", *BOUND_COLUMNS, "filled_box"]
    assert curve.total_flux.iloc[0] == 1e-6
    assert curve.flux_std.iloc[0] == 1e-6
    assert np.isfinite(curve[BOUND_COLUMNS].iloc[0]).all()
    assert curve[BOUND_COLUMNS].iloc[1].isna().all()  # Deterministic prediction.
    assert curve.drop(columns="filled_box").iloc[2].isna().all()  # Region absent (at the end: not bridged).
    assert not curve["filled_box"].any()
    assert str(curve.index.tz) == "UTC"

    totals = series.full_disk_light_curve()
    assert list(totals.columns) == ["total_flux", "ground_truth", "flux_std", *BOUND_COLUMNS]
    assert totals.flux_std.iloc[0] == pytest.approx(np.sqrt(1e-12 + 4e-12))  # The summed variance map.
    assert totals.flux_std.iloc[1:].isna().all()
    for level in ("68", "95"):
        assert tuple(totals.iloc[0][[f"lower_{level}", f"upper_{level}"]]) == series.predictions[0].prediction_intervals[level]
    assert totals.iloc[1:][BOUND_COLUMNS].isna().all().all()


def test_regional_plot_uses_table_bounds_without_recalculating(monkeypatch):
    series = make_series()
    curve = pd.DataFrame({
        "total_flux": [1e-6, 1e-6, 1e-6], "flux_std": [np.nan] * 3,
        "lower_68": [2e-7, 3e-7, 4e-7], "upper_68": [2e-6, 3e-6, 4e-6],
    }, index=series.full_disk_light_curve().index)
    monkeypatch.setattr(foxes.PredictionTimeSeries, "harp_light_curves", lambda self, **options: {100: curve})
    monkeypatch.setattr(
        "helio_foxes.api._lognormal_flux_intervals",
        lambda *args, **kwargs: pytest.fail("Plotting must read precomputed bounds"),
    )
    ax = series.plot_light_curves(show_uncertainty="harps")
    assert len(ax.collections) == 1
    vertices = ax.collections[0].get_paths()[0].vertices[:, 1]
    assert vertices.min() == 2e-7
    assert vertices.max() == 4e-6
    plt.close(ax.figure)


def test_full_disk_plot_uses_saved_intervals_and_respects_toggle():
    series = make_series()
    ax = series.plot_light_curves(harpnums=[], show_full_disk=True)
    assert len(ax.collections) == 1
    vertices = ax.collections[0].get_paths()[0].vertices
    assert vertices[:, 1].min() == 0.5e-6
    assert vertices[:, 1].max() == 9e-6
    assert np.ptp(vertices[:, 0]) == 0  # Unknown intervals leave gaps.
    plt.close(ax.figure)
    ax = series.plot_light_curves(harpnums=[], show_full_disk=True, show_uncertainty=False)
    assert not ax.collections
    plt.close(ax.figure)


@pytest.mark.parametrize("layout", ["grid", "overlay"])
@pytest.mark.parametrize("mode, harp_band, disk_band", [
    (True, True, True), (False, False, False), ("harps", True, False), ("full_disk", False, True),
])
def test_show_uncertainty_picks_the_regions_or_the_full_disk(layout, mode, harp_band, disk_band):
    ax = plot(make_series(), layout, show_uncertainty=mode)
    tops = [collection.get_paths()[0].vertices[:, 1].max() for collection in ax.collections]
    full_disk = [top for top in tops if top == pytest.approx(9e-6)]  # The stored 68% upper bound.
    assert len(full_disk) == disk_band
    assert len(tops) - len(full_disk) == harp_band
    if layout == "overlay":  # The table's ± column goes with the regions' bands.
        table = next(panel.tables[0] for panel in ax.figure.axes if panel.tables)
        cells = [cell.get_text().get_text() for cell in table.get_celld().values()]
        assert ("± std" in cells) is harp_band
    plt.close(ax.figure)


@pytest.mark.parametrize("layout", ["grid", "overlay"])
def test_curves_are_plain_lines_with_a_dot_only_at_a_lone_sample(layout):
    from matplotlib.lines import Line2D

    def legend_of(ax):
        return ax.get_legend() if layout == "overlay" else ax.figure.legends[0]

    ax = plot(make_series(), layout)
    assert all(line.get_marker() == "None" for line in ax.lines)
    keys = [handle for handle in legend_of(ax).legend_handles if isinstance(handle, Line2D)]
    assert keys and all(key.get_marker() == "None" for key in keys)  # Plain lines, whatever the curves.
    plt.close(ax.figure)

    single = foxes.PredictionTimeSeries(make_series().predictions[:1])  # One sample: no line to draw.
    ax = plot(single, layout)
    for line in ax.lines:
        assert line.get_marker() == "o" and line.get_markevery() == [0], line.get_label()
    assert all(key.get_marker() == "None" for key in legend_of(ax).legend_handles if isinstance(key, Line2D))
    plt.close(ax.figure)


@pytest.mark.parametrize("layout", ["grid", "overlay"])
def test_each_band_sits_directly_under_its_own_line(layout):
    from matplotlib.colors import to_rgb

    ax = plot(make_series(), layout)
    curves = sorted([*ax.lines, *ax.collections], key=lambda artist: artist.get_zorder())
    bands = [index for index, artist in enumerate(curves) if artist in ax.collections]
    assert len(bands) == 2  # The region's and the full disk's.
    for index in bands:  # Next up is the line of the band's color: no other curve between them.
        line = curves[index + 1]
        assert line in ax.lines
        assert to_rgb(line.get_color()) == to_rgb(curves[index].get_edgecolor()[0])
    # The top layer: the panel's region in the grid; the full disk in the overlay (this series has no GOES).
    assert curves[-1].get_label() == ("HARP 100" if layout == "grid" else "FOXES Full Disk")
    plt.close(ax.figure)


def test_flare_class_truncates_the_value_not_floating_point_noise():
    from helio_foxes.api import _goes_class

    assert _goes_class(2e-7 * (1 - 1e-15)) == "B2.0"  # A sum meant to be 2e-7, not B1.9.
    assert _goes_class(1e-4 * (1 - 1e-15)) == "X1.0"  # Not M9.9.
    assert _goes_class(9.97e-6) == "C9.9" and _goes_class(1.99e-7) == "B1.9"  # Real values still truncate.


@pytest.mark.parametrize("regions, one_line", [(1, False), (3, True)])
def test_grid_title_takes_two_lines_only_when_too_wide(regions, one_line):
    from test_light_curve_layouts import many_regions

    ax = many_regions(regions).plot_light_curves()  # One region: a 4.4-inch figure.
    title = ax.figure.get_suptitle()
    assert ("  ·  " in title) is one_line
    assert "GOES XRS-B Peak" in title
    plt.close(ax.figure)


def test_full_legend_lists_regions_by_rank():
    from test_light_curve_layouts import many_regions

    ax = many_regions(8).plot_light_curves(layout="overlay", legend="full", show_table=False, highlight=3)
    labels = [text.get_text() for text in ax.get_legend().texts]
    assert labels[:8] == [f"HARP {1000 + rank}" for rank in range(8)]  # The grey ones last, not first.
    plt.close(ax.figure)


def test_single_sample_axis_spans_whole_minutes():
    from matplotlib.dates import num2date

    single = foxes.PredictionTimeSeries(make_series().predictions[:1])
    ax = single.plot_light_curves(layout="overlay")
    start, end = (num2date(limit) for limit in ax.get_xlim())
    assert (end - start).total_seconds() == pytest.approx(600)
    plt.close(ax.figure)


def series_at(minutes, region_flux=1e-6):
    """A deterministic series at these minutes from 2023-08-01 00:00: HARP 100 in a total of 4e-6 W/m²."""
    from datetime import datetime, timedelta

    return foxes.PredictionTimeSeries(tuple(
        foxes.Prediction(
            metadata=foxes.api.ObservationMetadata(datetime(2023, 8, 1) + timedelta(minutes=minute), (7, 1, 2)),
            total_flux=4e-6, flux_map=np.array([[region_flux, 4e-6 - region_flux]]),
            harp_contributions=[{"HARPNUM": 100, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 100}],
        ) for minute in minutes
    ))


@pytest.mark.parametrize("layout", ["grid", "overlay"])
def test_lines_break_across_long_gaps_between_observations(layout):
    minutes = [*range(0, 60, 6), *range(240, 300, 6)]  # Three hours with no observations at all.
    series = series_at(minutes)
    ax = plot(series, layout)
    assert {line.get_label() for line in ax.lines} == {"FOXES Full Disk", "HARP 100"}
    for line in ax.lines:  # One break, in the outage.
        assert np.isnan(np.asarray(line.get_ydata(), dtype=float)).sum() == 1, line.get_label()
    assert len(series.harp_light_curves()[100]) == len(minutes)  # The tables are unchanged.
    plt.close(ax.figure)

    ax = plot(series_at(range(0, 24 * 60, 120)), layout)  # Every 2 hours: still lines.
    assert not any(np.isnan(np.asarray(line.get_ydata(), dtype=float)).any() for line in ax.lines)
    plt.close(ax.figure)


@pytest.mark.parametrize("minutes, midnight", [(range(0, 240, 6), "00:00"), (range(-360, 360, 6), "Aug-01")])
def test_midnight_tick_is_a_time_within_a_day_and_the_date_across_days(minutes, midnight):
    ax = series_at(minutes).plot_light_curves(layout="overlay")  # Hourly ticks.
    ax.figure.canvas.draw()
    labels = [label.get_text() for label in ax.get_xticklabels()]
    assert midnight in labels
    assert sum("Aug" in label for label in labels) == (midnight != "00:00")  # The date at midnight only.
    plt.close(ax.figure)


def test_narrow_flux_axis_labels_some_minor_ticks():
    ax = series_at(range(0, 60, 6), region_flux=1e-7).plot_light_curves(layout="overlay")  # About 1.6 decades.
    ax.figure.canvas.draw()
    assert [label.get_text() for label in ax.yaxis.get_minorticklabels() if label.get_text()]
    plt.close(ax.figure)


def test_show_uncertainty_rejects_other_values():
    for bad in ("regions", "both", None, 1):
        with pytest.raises(ValueError, match="show_uncertainty"):
            make_series().plot_light_curves(show_uncertainty=bad)
    plt.close("all")


def test_interval_level_picks_z():
    from helio_foxes.api import _interval_z

    assert _interval_z(68) == 1.0 and _interval_z(95.0) == 1.96  # FOXES's nominal stored levels.
    assert _interval_z(90) == pytest.approx(1.644854, abs=1e-6)
    assert _interval_z(99.7) == pytest.approx(2.967738, abs=1e-6)
    for bad in (0, 100, -5, float("nan"), "wide", True, None):
        with pytest.raises(ValueError, match="interval"):
            _interval_z(bad)


@pytest.mark.parametrize("level", [50, 80, 90, 99])
def test_full_disk_band_at_any_level_matches_the_model_gaussian(level):
    """From the flux and summed patch variance, a band equals the model's own Gaussian at that z."""
    import math
    import torch
    from forecasting.inference import uncertainty_from_prediction
    from forecasting.model import SXR_LOG_OFFSET, lognormal_log_variance, normalize_sxr, unnormalize_sxr
    from helio_foxes.api import _interval_band, _interval_z

    sxr_norm = torch.tensor([-5.6, 1.3])
    raw = torch.tensor([3e-6, 8e-5, 2e-8], dtype=torch.float64)
    variance = torch.tensor([1e-12, 4e-9, 5e-16], dtype=torch.float64)  # Summed patch variances, in (W/m²)².
    # As in the model's forward pass: the log-normal with this raw variance gives the normalized variance.
    variance_normalized = (lognormal_log_variance(raw + SXR_LOG_OFFSET, variance)
                           / (math.log(10.0) * float(sxr_norm[1])) ** 2)
    stored = uncertainty_from_prediction(raw[:, None], variance_normalized, sxr_norm)
    totals = pd.DataFrame({"total_flux": raw.numpy(), "flux_std": variance.sqrt().numpy(),
                           **{f"{side}_{column}": stored[f"{side}_{column}"].numpy()
                              for side in ("lower", "upper") for column in ("68", "95")}})
    z = _interval_z(level)
    lower, upper = _interval_band(totals, z)
    centre, sigma = normalize_sxr(raw, sxr_norm), variance_normalized.sqrt()
    np.testing.assert_allclose(upper, unnormalize_sxr(centre + z * sigma, sxr_norm).numpy(), rtol=1e-4)
    np.testing.assert_allclose(lower, unnormalize_sxr(centre - z * sigma, sxr_norm).clamp_min(0).numpy(),
                               rtol=1e-4, atol=1e-12)
    # The stored levels come back exactly.
    for column, nominal in (("68", 1.0), ("95", 1.96)):
        np.testing.assert_array_equal(_interval_band(totals, nominal)[0], totals[f"lower_{column}"])
