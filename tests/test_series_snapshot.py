"""Retain the AIA image nearest a target time and reuse HARP overlays beside light curves."""

from datetime import timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import pytest

import helio_foxes as foxes
from helio_foxes._plotting.style import on_image


class SnapshotModel:
    def predict(self, observation):
        # Reverse ID/flux rank order to ensure colors are keyed by identity.
        return foxes.Prediction(
            metadata=observation.metadata, total_flux=10e-6,
            flux_map=np.array([[1, 4], [2, 3]]) * 1e-6,
            harp_contributions=observation.harp_regions,
            ground_truth=observation.sxr_data.get("xrsb_flux") if observation.sxr_data else None,
        )


class UncertainSnapshotModel(SnapshotModel):
    def predict(self, observation):
        result = super().predict(observation)
        return foxes.Prediction(
            metadata=result.metadata, total_flux=result.total_flux, flux_map=result.flux_map,
            harp_contributions=result.harp_contributions, flux_std_map=np.full((2, 2), 0.2e-6),
            ground_truth=result.ground_truth,
        )


def observations(minutes=(0, 4, 10)):
    start = foxes.parse_timestamp("2023-08-01")
    for minute in minutes:
        image = np.arange(32 * 32).reshape(32, 32) + minute
        stack = np.stack([image + channel * 1000 for channel in range(7)])
        yield foxes.Observation.from_array(
            stack, timestamp=start + timedelta(minutes=minute),
            harp_regions=[
                {"HARPNUM": 100, "top_pct": 15, "left_pct": 10, "width_pct": 25, "height_pct": 25},
                {"HARPNUM": 200, "top_pct": 55, "left_pct": 60, "width_pct": 25, "height_pct": 25},
            ],
        )


def make_series(**kwargs):
    return foxes.FOXESModel.predict_time_series(SnapshotModel(), observations(), **kwargs)


def test_target_retains_one_channel_without_temporary_files(monkeypatch):
    monkeypatch.setattr("helio_foxes.api.TemporaryDirectory", lambda **kw: pytest.fail("No spool needed"))
    series = make_series(snapshot_time="2023-08-01 00:05")
    snapshot = series.snapshot
    assert snapshot.metadata.timestamp.minute == 4
    assert snapshot.metadata.wavelengths == (193,)
    assert snapshot.aia_data.shape == (1, 32, 32)
    np.testing.assert_array_equal(snapshot.aia_data[0], list(observations())[1].aia_data[3])


def test_target_ties_choose_earlier_and_channel_can_be_changed():
    series = foxes.FOXESModel.predict_time_series(
        SnapshotModel(), observations((10, 4, 0)),
        snapshot_time="2023-08-01 00:07", snapshot_wavelength=171,
    )
    assert series.snapshot.metadata.timestamp.minute == 4
    assert series.snapshot.metadata.wavelengths == (171,)
    with pytest.raises(ValueError, match="snapshot_wavelength must be one of"):
        make_series(snapshot_time="2023-08-01", snapshot_wavelength=999)


def test_snapshot_keeps_goes_metadata_with_scalar_prediction_groundtruth():
    original = next(observations())
    sxr = {"xrsb_flux": 1e-6, "xrsa_flux": 1e-8, "satellite": "GOES-18"}
    observation = foxes.Observation(
        metadata=original.metadata, aia_data=original.aia_data,
        harp_regions=original.harp_regions, sxr_data=sxr,
    )
    series = foxes.FOXESModel.predict_time_series(
        SnapshotModel(), [observation], snapshot_time=observation.metadata.timestamp,
    )
    assert series.predictions[0].ground_truth == 1e-6
    assert series.snapshot.sxr_data is sxr
    assert series.snapshot.harp_regions is observation.harp_regions
    assert list(series.full_disk_light_curve().columns) == ["total_flux", "ground_truth"]


def test_no_target_retains_no_image(monkeypatch):
    monkeypatch.setattr("helio_foxes.api.TemporaryDirectory", lambda **kw: pytest.fail("No spool needed"))
    assert make_series().snapshot is None


def test_empty_series_has_no_snapshot():
    with pytest.warns(UserWarning, match="can only be used once"):
        series = foxes.FOXESModel.predict_time_series(
            SnapshotModel(), iter(()), snapshot_time="2023-08-01",
        )
    assert series.predictions == ()
    assert series.snapshot is None


@pytest.mark.parametrize("target, expected_minute", [
    ("2023-07-31", 0), ("2023-08-02", 10), ("2023-08-01 00:10", 10),
])
def test_target_selects_nearest_available_observation(target, expected_minute):
    assert make_series(snapshot_time=target).snapshot.metadata.timestamp.minute == expected_minute


def test_snapshot_reuses_overlay_and_matches_colors(monkeypatch):
    series = make_series(snapshot_time="2023-08-01 00:05")
    original = foxes.Prediction.plot_flux_map
    calls = []

    def plot(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(foxes.Prediction, "plot_flux_map", plot)
    ax = series.plot_light_curves(layout="overlay", show_snapshot=True)
    assert len(calls) == 1 and calls[0]["aia_wavelength"] == 193  # One panel: the flux map over the AIA image.
    snapshot_ax = ax.figure.axes[1]
    assert snapshot_ax.get_position().x0 > ax.get_position().x0
    aia_image, flux_image = snapshot_ax.images
    assert aia_image.origin == flux_image.origin == "lower"
    from matplotlib.colors import LogNorm
    assert isinstance(flux_image.norm, LogNorm)
    np.testing.assert_array_equal(flux_image.get_array(), series.predictions[1].flux_map)
    np.testing.assert_array_equal(aia_image.get_array(), series.snapshot.aia_data[0])
    # The event is in the curves' title, so the panel says what it shows and when.
    assert snapshot_ax.get_title() == "FOXES Flux over AIA 193 Å, 2023-08-01 00:04:00 UTC"
    curve_colors = {_rgba(on_image(line.get_color())) for line in ax.lines if line.get_label().startswith("HARP ")}
    assert len(snapshot_ax.patches) == 2
    assert {_rgba(patch.get_edgecolor()) for patch in snapshot_ax.patches} == curve_colors
    assert sorted(number.get_text() for number in snapshot_ax.texts) == ["1", "2"]
    assert all(prediction.aia_data is None for prediction in series.predictions)  # Only the snapshot is kept.
    assert any(line.get_label() == "AIA Snapshot" for line in ax.lines)
    assert [row[1] for row in table_rows(ax)[1:]] == ["200", "100"]  # Ranked by peak flux.
    plt.close(ax.figure)


def test_toggle_and_selected_regions_keep_colors_stable():
    series = make_series(snapshot_time="2023-08-01 00:05")
    plain_ax = series.plot_light_curves(layout="overlay")
    assert len(plain_ax.figure.axes) == 2  # The curves and the region table.
    color = next(line.get_color() for line in plain_ax.lines if line.get_label() == "HARP 200")
    ax = series.plot_light_curves(layout="overlay", show_snapshot=True, harpnums=[200], show_full_disk=False)
    assert len(ax.figure.axes[1].patches) == 1
    assert ax.lines[0].get_color() == color
    number = next(row[0] for row in table_rows(ax)[1:] if row[1] == "200")
    assert ax.figure.axes[1].texts[0].get_text() == number
    plt.close(plain_ax.figure)
    plt.close(ax.figure)
    with pytest.raises(ValueError, match="No AIA snapshot"):
        make_series().plot_light_curves(show_snapshot=True)


def test_existing_axes_and_no_snapshot_harps_do_not_query(monkeypatch):
    series = make_series(snapshot_time="2023-08-01 00:05")
    monkeypatch.setattr(foxes.HARPProcessor, "fetch", lambda *args: pytest.fail("No query"))
    fig, (left, right) = plt.subplots(1, 2)
    assert series.plot_light_curves(layout="overlay", ax=left, snapshot_ax=right, show_snapshot=True,
                                    harpnums=[]) is left
    assert not right.patches
    with pytest.raises(ValueError, match="snapshot_ax"):
        series.plot_light_curves(layout="overlay", ax=left, show_snapshot=True)
    plt.close(fig)


def test_failed_prediction_raises():
    class FailingModel(SnapshotModel):
        def predict(self, observation):
            if observation.metadata.timestamp.minute == 4:
                raise RuntimeError("model failure")
            return super().predict(observation)

    with pytest.raises(RuntimeError, match="model failure"):
        foxes.FOXESModel.predict_time_series(
            FailingModel(), observations(), snapshot_time="2023-08-01 00:05",
        )


def test_snapshot_is_independent_of_source_and_input_order():
    source = list(observations((10, 4, 0)))
    series = foxes.FOXESModel.predict_time_series(SnapshotModel(), iter(source), snapshot_time="2023-08-01 00:05")
    expected = source[1].aia_data[3].copy()
    source[1].aia_data[:] = -99
    assert series.snapshot.metadata.timestamp.minute == 4
    np.testing.assert_array_equal(series.snapshot.aia_data[0], expected)
    assert [p.metadata.timestamp.minute for p in series.predictions] == [0, 4, 10]


def test_uncertainties_on_bands_and_snapshot_labels_and_toggle():
    series = foxes.FOXESModel.predict_time_series(UncertainSnapshotModel(), observations(), snapshot_time="2023-08-01 00:05")
    ax = series.plot_light_curves(layout="overlay", show_snapshot=True, show_full_disk=False)
    assert len(ax.collections) == 2
    assert "68% Interval" in [text.get_text() for text in ax.get_legend().texts]
    # A flat 1e-5 prediction peaks (first) at the start; this series has no GOES.
    assert ax.get_title() == "Integrated FOXES Prediction Peak: M1.0 at 00:00"
    assert "± std" in table_rows(ax)[0]
    curves = series.harp_light_curves()
    drawn = [int(line.get_label().split()[1]) for line in ax.lines if line.get_label().startswith("HARP ")]
    assert drawn == [200, 100]  # Highest peak first; each band is drawn with its curve.
    for polygon, harpnum in zip(ax.collections, drawn):
        sigma = curves[harpnum].flux_std.iloc[0]
        median = curves[harpnum].total_flux.iloc[0] + 1e-8  # Log-normal in the model's flux + 1e-8.
        ys = np.concatenate([path.vertices[:, 1] for path in polygon.get_paths()])
        log_sigma = np.sqrt(np.log((1 + np.sqrt(1 + 4 * (sigma / median) ** 2)) / 2))
        assert min(ys) == pytest.approx(median * np.exp(-log_sigma) - 1e-8)
        assert max(ys) == pytest.approx(median * np.exp(log_sigma) - 1e-8)
    plt.close(ax.figure)
    ax = series.plot_light_curves(layout="overlay", show_snapshot=True, show_uncertainty=False)
    assert not ax.collections
    assert "± std" not in table_rows(ax)[0]
    plt.close(ax.figure)


def test_deterministic_model_never_fabricates_uncertainty():
    series = make_series(snapshot_time="2023-08-01 00:05")
    ax = series.plot_light_curves(layout="overlay", show_snapshot=True, show_uncertainty=True)
    assert not ax.collections
    assert "± std" not in table_rows(ax)[0]
    assert "68% Interval" not in [text.get_text() for text in ax.get_legend().texts]
    plt.close(ax.figure)


def test_mixed_models_do_not_bridge_unknown_uncertainties():
    images = list(observations())
    uncertain = UncertainSnapshotModel()
    deterministic = SnapshotModel()
    series = foxes.PredictionTimeSeries((uncertain.predict(images[0]), deterministic.predict(images[1]),
                                     uncertain.predict(images[2])))
    ax = series.plot_light_curves()
    for collection in ax.collections:
        for path in collection.get_paths():
            # Isolated known uncertainties must not shade across the middle sample.
            assert np.ptp(path.vertices[:, 0]) == 0
    plt.close(ax.figure)


def table_rows(ax):
    """The region table's text, header row first, without the colour-swatch column."""
    table = next(panel.tables[0] for panel in ax.figure.axes if panel.tables)
    cells = table.get_celld()
    rows, columns = (1 + max(key[i] for key in cells) for i in (0, 1))
    return [[cells[(row, column)].get_text().get_text() for column in range(1, columns)] for row in range(rows)]


def _rgba(color):
    return tuple(np.round(to_rgba(color), 6))
