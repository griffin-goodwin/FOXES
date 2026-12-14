"""Checks for the importable UI-facing API."""

import numpy as np
from datetime import datetime, timezone
import sys
import types
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytorch_lightning as pl
import pytest
import torch

import helio_foxes
from download import download_sdo
from forecasting.model import SXR_LOG_OFFSET, CoupledGaussianViTLocal, ViTLocal


def _prediction(flux_map):
    """Wrap a bare flux map so it can be plotted."""
    flux_map = np.asarray(flux_map)
    return helio_foxes.Prediction(total_flux=float(flux_map.sum()), flux_map=flux_map)


def test_aia_processor_uses_temporary_files_and_returns_stack(monkeypatch):
    staged = []

    class Downloader:
        def __init__(self, base_path, **kwargs):
            self.base_path = base_path
            self.wavelengths = kwargs["wavelengths"]
            staged.append(base_path)

        def downloadDate(self, date):
            from pathlib import Path
            for wavelength in self.wavelengths:
                path = Path(self.base_path) / wavelength
                path.mkdir()
                (path / download_sdo.aia_fits_filename(date)).touch()

    class Stacker:
        def __init__(self, data, wavelengths, resolution, **kwargs):
            assert all(len(files) == 1 for files in data)
            assert wavelengths == helio_foxes.AIAProcessor.WAVELENGTHS
            self.resolution = resolution

        def __getitem__(self, index):
            assert index == 0
            return np.ones((7, self.resolution, self.resolution), dtype=np.float32)

    monkeypatch.setattr(download_sdo, "SDODownloader", Downloader)
    monkeypatch.setitem(sys.modules, "data.convert_aia", types.SimpleNamespace(AIAStackDataset=Stacker))
    stack = helio_foxes.AIAProcessor(resolution=2, email="test@example.com").fetch("2023-08-01T00:00:00Z")
    assert stack.shape == (7, 2, 2)
    assert stack.dtype == np.float32
    assert not __import__("os").path.exists(staged[0])
    observation = helio_foxes.ObservationFetcher(resolution=2, include_harps=False, include_sxr=False,
                                                 email="test@example.com").fetch("2023-07-31T20:00:00-04:00")
    assert isinstance(observation, helio_foxes.Observation)
    assert observation.aia_data.shape == (7, 2, 2)
    assert observation.metadata.timestamp == datetime(2023, 8, 1, tzinfo=timezone.utc)
    assert observation.metadata.wavelengths == helio_foxes.AIAProcessor.WAVELENGTHS
    assert observation.metadata.image_shape == observation.aia_data.shape
    assert observation.metadata.padding_factor == 0.1
    assert observation.harp_regions is None
    assert not __import__("os").path.exists(staged[1])


def test_aia_processor_rejects_partial_download_and_cleans_up(monkeypatch):
    staged = []

    class Downloader:
        def __init__(self, base_path, **kwargs):
            staged.append(base_path)

        def downloadDate(self, date):
            pass

    monkeypatch.setattr(download_sdo, "SDODownloader", Downloader)
    monkeypatch.setitem(sys.modules, "data.convert_aia", types.SimpleNamespace(AIAStackDataset=object))
    with pytest.raises(FileNotFoundError, match="wavelengths"):
        helio_foxes.AIAProcessor(resolution=2, email="test@example.com").fetch("2023-08-01T00:00:00")
    assert not __import__("os").path.exists(staged[0])


@pytest.mark.parametrize("model_class,uncertainty_input", [
    pytest.param(ViTLocal, None, id="deterministic"),
    pytest.param(CoupledGaussianViTLocal, "logit", id="gaussian-logit"),
    pytest.param(CoupledGaussianViTLocal, "context", id="gaussian-context"),
])
def test_predict_matches_model_outputs(model_class, uncertainty_input, monkeypatch, tmp_path):
    kwargs = dict(
        embed_dim=8, hidden_dim=16, num_channels=7,
        num_heads=2, num_layers=1, patch_size=1,
        num_patches=4, dropout=0.0, mask_mode="local", local_window=3,
    )
    model = model_class(
        model_kwargs=kwargs, sxr_norm=np.array([-6.0, 1.0], dtype=np.float32),
        **({"uncertainty_kwargs": {"enabled": True, "uncertainty_input": uncertainty_input}}
           if model_class is CoupledGaussianViTLocal else {}),
    ).eval()
    checkpoint = tmp_path / "model.ckpt"
    torch.save({
        "pytorch-lightning_version": pl.__version__,
        "hyper_parameters": dict(model.hparams),
        "state_dict": model.state_dict(),
    }, checkpoint)
    predictor = helio_foxes.FOXESModel(checkpoint, device="cpu")
    assert predictor.model_kwargs == kwargs

    image = np.zeros((7, 2, 2), dtype=np.float32)
    regions = [{"HARPNUM": 1234, "top_pct": 0, "left_pct": 0,
                "width_pct": 50, "height_pct": 50}]
    sxr = {"xrsb_flux": 1e-6, "xrsa_flux": 1e-8, "satellite": "GOES-18"}
    metadata = helio_foxes.api.ObservationMetadata(
        timestamp="2023-08-01T00:00:00Z", image_shape=image.shape, padding_factor=0.2,
    )
    observation = helio_foxes.Observation(aia_data=image, metadata=metadata, harp_regions=regions, sxr_data=sxr)
    result = predictor.predict(observation)
    assert set(vars(result)) == {
        "metadata", "total_flux", "flux_map", "prediction_intervals", "flux_std_map",
        "harp_contributions", "ground_truth", "legacy_correction_enabled", "flux_scale_factor", "aia_data",
    }
    assert result.metadata is metadata
    assert result.aia_data is image  # Kept for plot_flux_map(aia_wavelength=...), not copied.
    assert result.ground_truth == 1e-6
    assert isinstance(result.ground_truth, float)
    assert not hasattr(result, "observed_flux")
    assert result.harp_contributions is not regions
    assert result.harp_contributions[0]["harpnum"] == 1234
    assert result.harp_contributions[0]["total_flux"] == pytest.approx(float(max(result.flux_map[1, 0], 0)))
    assert result.harp_contributions[0]["top_pct"] == regions[0]["top_pct"]
    assert "total_flux" not in regions[0]
    assert result.flux_map.shape == (2, 2)
    assert np.isclose(result.flux_map.sum(), result.total_flux, rtol=1e-5)
    if model_class is CoupledGaussianViTLocal:
        assert predictor.model.model.uncertainty_input == uncertainty_input
        assert set(result.prediction_intervals) == {"68", "95"}
        assert result.flux_std_map.shape == (2, 2)
        assert result.harp_contributions[0]["flux_std"] == pytest.approx(
            float(result.flux_std_map[1, 0]),
        )
        with torch.inference_mode():
            tensor = torch.as_tensor(image).permute(1, 2, 0).unsqueeze(0)
            for level, z in (("68", 1.0), ("95", 1.96)):
                flux, lower, upper = model.predict_interval(tensor, z=z)
                assert result.total_flux == pytest.approx(flux.item())
                np.testing.assert_allclose(
                    result.prediction_intervals[level], [lower.item(), upper.item()],
                    rtol=1e-5,
                )
        # The public map and interval must describe the same raw variance,
        # including the flux offset and median convention.
        median = result.total_flux + SXR_LOG_OFFSET
        log_variance = np.log((result.prediction_intervals["68"][1] + SXR_LOG_OFFSET) / median)**2
        interval_variance = median**2 * np.exp(log_variance) * np.expm1(log_variance)
        map_variance = np.square(result.flux_std_map.astype(float)).sum()
        assert interval_variance == pytest.approx(map_variance, rel=1e-4, abs=0)
    else:
        assert result.prediction_intervals is None
        assert result.flux_std_map is None
        assert result.harp_contributions[0]["flux_std"] is None

    monkeypatch.setattr(
        helio_foxes.HARPProcessor, "fetch",
        lambda *args, **kwargs: pytest.fail("Plot must reuse observation HARPs"),
    )
    ax = result.plot_flux_map(min_harp_flux=0)
    assert ax.images[0].origin == "lower"
    predicted = f"{result.total_flux:.2e}"
    if result.flux_std_map is not None:
        predicted += f" ± {np.sqrt(np.sum(np.square(result.flux_std_map))):.1e}"
    # The integrated prediction first, then the GOES ground truth, each with its class.
    assert ax.get_title().split("\n") == [
        f"Integrated FOXES Prediction: {helio_foxes.api._goes_class(result.total_flux)} ({predicted} W/m²)",
        "GOES XRS-B: C1.0 (1.00e-06 W/m²)"]
    assert len(ax.patches) == 1 and ax.texts[0].get_text() == "1"
    header, row = _table_rows(ax)
    assert row[header.index("HARP (NOAA AR)")] == "1234"
    assert row[header.index("Flux (W/m²)")] == f'{result.harp_contributions[0]["total_flux"]:.2e}'
    assert ("± std" in header) is (result.flux_std_map is not None)
    plt.close(ax.figure)

    wrapped = predictor.predict(helio_foxes.Observation.from_array(image, timestamp="2023-08-01"))
    assert wrapped.metadata.timestamp == datetime(2023, 8, 1, tzinfo=timezone.utc)
    assert wrapped.harp_contributions is None and wrapped.ground_truth is None
    with pytest.raises(TypeError, match="Observation.from_array"):
        predictor.predict(image)
    with pytest.raises(ValueError, match="Observation has no AIA data"):
        predictor.predict(helio_foxes.Observation(aia_data=None, metadata=metadata))
    with pytest.raises(ValueError, match="shape"):
        predictor.predict(helio_foxes.Observation.from_array(np.zeros((7, 4, 4)), timestamp="2023-08-01"))


@pytest.mark.parametrize("method", ["plot_flux_map", "plot_uncertainty_map"])
def test_plot_map_color_limits(method):
    values = np.array([[1e-9, 1e-8], [0, 1e-7]])
    result = helio_foxes.Prediction(total_flux=float(values.sum()), flux_map=values, flux_std_map=values)
    plotter = getattr(result, method)
    ax = plotter()
    assert ax.images[0].norm.vmin == 1e-9
    assert ax.images[0].norm.vmax == 1e-7
    plt.close(ax.figure)

    ax = plotter(vmin=1e-10, vmax=1e-6)
    assert ax.images[0].norm.vmin == 1e-10
    assert ax.images[0].norm.vmax == 1e-6
    plt.close(ax.figure)

    with pytest.raises(ValueError, match="vmin and vmax"):
        plotter(vmin=0)


def test_plot_flux_map_harp_toggle_draws_boxes_and_patch_sums():
    flux_map = np.array([[1e-9, 2e-9], [3e-9, 4e-9]])
    regions = [{
        "HARPNUM": 1234, "top_pct": 0, "left_pct": 0,
        "width_pct": 50, "height_pct": 50,
    }]

    ax = _prediction(flux_map).plot_flux_map(show_harp_boxes=False, harp_regions=regions)
    assert not ax.patches and not ax.texts
    assert not any(panel.tables for panel in ax.figure.axes)
    plt.close(ax.figure)

    ax = _prediction(flux_map).plot_flux_map(
        show_harp_boxes=True, harp_regions=regions, min_harp_flux=0,
    )
    assert len(ax.patches) == 1
    assert np.allclose(ax.patches[0].get_bbox().bounds, (-0.5, 0.5, 1, 1))
    assert ax.texts[0].get_text() == "1"
    assert _table_rows(ax)[1][1:3] == ["1234", "3.00e-09"]
    plt.close(ax.figure)

    ax = _prediction(flux_map).plot_flux_map()
    assert not ax.patches and not ax.texts
    plt.close(ax.figure)


def test_plot_flux_map_never_queries_jsoc(monkeypatch):
    monkeypatch.setattr(helio_foxes.HARPProcessor, "fetch", lambda *a, **kw: pytest.fail("Plot must not query"))
    metadata = helio_foxes.api.ObservationMetadata(timestamp="2023-08-01", image_shape=(7, 2, 2))
    result = helio_foxes.Prediction(
        total_flux=1e-8, flux_map=np.array([[1e-9, 2e-9], [3e-9, 4e-9]]), metadata=metadata,
    )
    ax = result.plot_flux_map(show_harp_boxes=True)
    assert not ax.patches
    plt.close(ax.figure)


def test_observation_rejects_metadata_with_wrong_image_shape():
    metadata = helio_foxes.api.ObservationMetadata(timestamp="2023-08-01", image_shape=(7, 2, 2))
    with pytest.raises(ValueError, match="shape does not match"):
        helio_foxes.Observation(aia_data=np.zeros((7, 4, 4)), metadata=metadata)


@pytest.mark.parametrize("include_aia,include_harps", [
    (True, True), (True, False), (False, True), (False, False),
])
@pytest.mark.parametrize("per_call", [False, True])
@pytest.mark.parametrize("include_sxr", [False, True])
def test_observation_processor_source_toggles(monkeypatch, include_aia, include_harps, include_sxr, per_call):
    calls = []
    stack = np.zeros((7, 2, 2), dtype=np.float32)
    regions = [{"HARPNUM": 1234, "top_pct": 0, "left_pct": 0,
                "width_pct": 50, "height_pct": 50}]

    def fetch_aia(self, timestamp):
        calls.append(("aia", timestamp, self.email, self.resolution))
        return stack

    def fetch_harp(self, timestamp):
        calls.append(("harp", timestamp, self.email, self.resolution))
        assert self.padding_factor == 0.1
        return regions

    sxr = {"xrsb_flux": 1e-6}

    def fetch_sxr(self, timestamp):
        calls.append(("sxr", timestamp, self.tolerance, self.satellite))
        return sxr

    monkeypatch.setattr(helio_foxes.AIAProcessor, "fetch", fetch_aia)
    monkeypatch.setattr(helio_foxes.HARPProcessor, "fetch", fetch_harp)
    monkeypatch.setattr(helio_foxes.SXRProcessor, "fetch", fetch_sxr)
    toggles = {"include_aia": include_aia, "include_harps": include_harps, "include_sxr": include_sxr}
    # Per-call values override the opposite configuration without changing it.
    configured = {key: not value for key, value in toggles.items()} if per_call else toggles
    processor = helio_foxes.ObservationFetcher(
        email="test@example.com", resolution=2, sxr_tolerance=90, sxr_satellite=16, **configured,
    )
    observation = processor.fetch(
        "2023-07-31T20:00:00-04:00", **(toggles if per_call else {}),
    )
    timestamp = datetime(2023, 8, 1, tzinfo=timezone.utc)
    expected = []
    if include_aia:
        expected.append(("aia", timestamp, "test@example.com", 2))
    if include_harps:
        expected.append(("harp", timestamp, "test@example.com", 2))
    if include_sxr:
        expected.append(("sxr", timestamp, 90, 16))
    assert calls == expected
    assert observation.aia_data is (stack if include_aia else None)
    assert observation.harp_regions is (regions if include_harps else None)
    assert observation.sxr_data is (sxr if include_sxr else None)
    assert observation.metadata.timestamp == timestamp
    assert observation.metadata.image_shape == (7, 2, 2)
    assert processor.include_aia == configured["include_aia"]
    assert processor.include_harps == configured["include_harps"]
    assert processor.include_sxr == configured["include_sxr"]


def test_observation_processor_defaults_to_all_and_keeps_aia_when_supplements_missing(monkeypatch):
    calls = []
    stack = np.zeros((7, 2, 2), dtype=np.float32)

    def fetch_aia(self, timestamp):
        calls.append("aia")
        return stack

    def fetch_harp(self, timestamp):
        calls.append("harp")
        return []

    def fetch_sxr(self, timestamp):
        calls.append("sxr")
        return None

    monkeypatch.setattr(helio_foxes.AIAProcessor, "fetch", fetch_aia)
    monkeypatch.setattr(helio_foxes.HARPProcessor, "fetch", fetch_harp)
    monkeypatch.setattr(helio_foxes.SXRProcessor, "fetch", fetch_sxr)
    observation = helio_foxes.ObservationFetcher(resolution=2).fetch("2023-08-01")
    assert calls == ["aia", "harp", "sxr"]
    assert observation.aia_data is stack
    assert observation.harp_regions == []
    assert observation.sxr_data is None


def test_observation_records_harp_expansion(monkeypatch):
    monkeypatch.setattr(
        helio_foxes.AIAProcessor, "fetch", lambda self, timestamp: np.zeros((7, 2, 2), dtype=np.float32),
    )
    calls = []

    def fetch(self, timestamp):
        calls.append((self.bbox_expansion, timestamp))
        return []

    monkeypatch.setattr(helio_foxes.HARPProcessor, "fetch", fetch)
    processor = helio_foxes.ObservationFetcher(resolution=2, harp_bbox_expansion=0.1, include_sxr=False)
    observation = processor.fetch("2023-08-01", include_harps=False)
    assert calls == []
    assert observation.metadata.harp_bbox_expansion == 0.1
    result = helio_foxes.Prediction(total_flux=4e-9, flux_map=np.full((2, 2), 1e-9), metadata=observation.metadata)
    ax = result.plot_flux_map()
    assert calls == []
    plt.close(ax.figure)
    processor.fetch("2023-08-01")
    assert calls == [(0.1, observation.metadata.timestamp)]


@pytest.mark.parametrize("regions", [[], [
    {"HARPNUM": 1234, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 50},
]])
def test_plot_does_not_repeat_fetched_harp_queries(monkeypatch, regions):
    monkeypatch.setattr(
        helio_foxes.HARPProcessor, "fetch",
        lambda *args, **kwargs: pytest.fail("Already-fetched HARPs must not be queried again"),
    )
    result = helio_foxes.Prediction(
        total_flux=1e-8, flux_map=np.array([[1e-9, 2e-9], [3e-9, 4e-9]]),
        harp_contributions=regions,
    )
    for _ in range(2):
        ax = result.plot_flux_map(show_harp_boxes=True, min_harp_flux=0)
        assert len(ax.patches) == len(regions)
        plt.close(ax.figure)
    ax = result.plot_flux_map(show_harp_boxes=True, harp_regions=[])
    assert not ax.patches
    plt.close(ax.figure)


def test_prediction_reports_harp_ids_locations_and_flux_sums():
    regions = [
        {"HARPNUM": 1234, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 50,
         "LON_MIN": -30.0, "LON_MAX": -10.0, "LAT_MIN": 10.0, "LAT_MAX": 30.0},
        {"harpnum": 5678, "top_pct": 50, "left_pct": 50, "width_pct": 50, "height_pct": 50},
        {"HARPNUM": 9012, "top_pct": 0, "left_pct": 0, "width_pct": 100, "height_pct": 100},
        {"HARPNUM": 3456, "top_pct": 0, "left_pct": 0, "width_pct": 10, "height_pct": 10},
    ]
    result = helio_foxes.Prediction(
        total_flux=1e-8, flux_map=np.array([[1e-9, 2e-9], [3e-9, 4e-9]]), harp_contributions=regions,
    )
    assert [harp["harpnum"] for harp in result.harp_contributions] == [1234, 5678, 9012, 3456]
    assert [harp["total_flux"] for harp in result.harp_contributions] == pytest.approx([3e-9, 2e-9, 1e-8, 0])
    assert result.harp_contributions[0]["LON_MIN"] == -30.0
    assert result.harp_contributions[0]["LON_MAX"] == -10.0
    assert result.harp_contributions[0]["LAT_MIN"] == 10.0
    assert result.harp_contributions[0]["LAT_MAX"] == 30.0
    assert result.harp_contributions[0]["top_pct"] == 0
    assert result.harp_contributions[0]["width_pct"] == 50
    assert all("total_flux" not in region for region in regions)


def test_harp_labels_include_sorted_fluxes_and_match_fixed_rank_colors():
    from matplotlib.colors import to_rgba

    flux_map = np.array([[1e-9, 2e-9], [3e-9, 4e-9]])
    regions = [
        {"HARPNUM": 1001, "top_pct": 50, "left_pct": 0, "width_pct": 50, "height_pct": 50},
        {"HARPNUM": 2002, "top_pct": 0, "left_pct": 50, "width_pct": 50, "height_pct": 50},
        {"HARPNUM": 3003, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 50},
    ]
    ax = _prediction(flux_map).plot_flux_map(show_harp_boxes=True, harp_regions=regions, min_harp_flux=0)
    assert [text.get_text() for text in ax.texts] == ["1", "2", "3"]
    assert [row[1:3] for row in _table_rows(ax)[1:]] == [["2002", "4.00e-09"], ["3003", "3.00e-09"],
                                                          ["1001", "1.00e-09"]]
    from helio_foxes._plotting.style import HARP_COLORS, on_image

    swatches = next(panel.tables[0] for panel in ax.figure.axes if panel.tables).get_celld()
    for index, color in enumerate(HARP_COLORS[:3]):
        # Boxes and numbers in a lighter shade of the rank color; the table swatch in the color itself.
        assert np.allclose(ax.patches[index].get_edgecolor(), to_rgba(on_image(color)))
        assert np.allclose(to_rgba(ax.texts[index].get_color()), to_rgba(on_image(color)))
        assert np.allclose(swatches[(index + 1, 0)].get_facecolor(), to_rgba(color))
    plt.close(ax.figure)

    # Removing the weakest HARP does not change the colors of ranks 1 and 2.
    ax = _prediction(flux_map).plot_flux_map(show_harp_boxes=True, harp_regions=regions[1:], min_harp_flux=0)
    assert np.allclose(ax.patches[0].get_edgecolor(), to_rgba(on_image(HARP_COLORS[0])))
    assert np.allclose(ax.patches[1].get_edgecolor(), to_rgba(on_image(HARP_COLORS[1])))
    plt.close(ax.figure)


def test_harp_labels_use_caller_supplied_axes():
    _, ax = plt.subplots()
    regions = [{"HARPNUM": 1234, "top_pct": 0, "left_pct": 0,
                "width_pct": 50, "height_pct": 50}]
    returned = _prediction(np.array([[1e-9, 2e-9], [3e-9, 4e-9]])).plot_flux_map(
        ax=ax,
        show_harp_boxes=True, harp_regions=regions, min_harp_flux=0,
    )
    assert returned is ax
    ax.figure.canvas.draw()
    assert len(ax.figure.axes) == 2  # Map and colorbar only.
    assert not any(panel.tables for panel in ax.figure.axes)
    plt.close(ax.figure)


def _with_aia(flux_map, stack=None):
    """A bare prediction that kept a seven-channel AIA stack, as FOXESModel.predict does."""
    from dataclasses import replace

    stack = np.ones((7, 16, 16)) if stack is None else stack
    return replace(_prediction(flux_map), aia_data=stack)


def test_plot_flux_map_draws_the_flux_over_an_aia_channel():
    flux_map = np.full((4, 4), 1e-9)
    flux_map[1, 2] = 1e-6
    stack = np.arange(7 * 16 * 16, dtype=float).reshape(7, 16, 16)
    regions = [{"HARPNUM": 1, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 50}]
    prediction = _with_aia(flux_map, stack)
    ax = prediction.plot_flux_map(aia_wavelength=171, harp_regions=regions, min_harp_flux=0)
    aia_image, flux_image = ax.images
    np.testing.assert_array_equal(aia_image.get_array(), stack[2])  # 171 Å is FOXES's third channel.
    assert aia_image.get_cmap().name == "gray"
    assert tuple(flux_image.get_extent()) == (-0.5, 15.5, -0.5, 15.5)  # The patch grid over the pixels.
    alpha = flux_image.get_alpha()
    assert alpha.max() == pytest.approx(0.9) and alpha.min() == 0  # Strongest nearly opaque, faintest clear.
    assert ax.get_xlabel() == "X (AIA Pixels)" and ax.get_title().startswith("Integrated FOXES Prediction")
    assert [text.get_text() for text in ax.texts] == ["1"]  # The box number; the channel label isn't text.
    assert ax.patches[0].get_width() == 8  # Half of the 16-pixel image.
    assert any(panel.tables for panel in ax.figure.axes)
    plt.close(ax.figure)

    ax = prediction.plot_flux_map(aia_wavelength=171, flux_opacity=0.5)
    assert ax.images[1].get_alpha().max() == pytest.approx(0.5)
    plt.close(ax.figure)


@pytest.mark.parametrize("options, match", [
    ({"aia_wavelength": 170}, "aia_wavelength must be one of"),
    ({"aia_wavelength": True}, "aia_wavelength must be one of"),
    ({"flux_opacity": 0.5}, "pass aia_wavelength too"),
    ({"aia_wavelength": 193, "flux_opacity": 1.5}, "between 0 and 1"),
])
def test_plot_flux_map_rejects_bad_underlay_options(options, match):
    with pytest.raises(ValueError, match=match):
        _with_aia(np.full((4, 4), 1e-9)).plot_flux_map(**options)


def test_plot_flux_map_underlay_needs_the_aia_images():
    with pytest.raises(ValueError, match="no AIA images"):
        _prediction(np.full((4, 4), 1e-9)).plot_flux_map(aia_wavelength=193)


@pytest.mark.parametrize("supplied_axes", [False, True])
def test_harp_numbers_keep_their_size_and_a_table_only_comes_with_a_made_figure(supplied_axes):
    regions = [
        {"HARPNUM": 12345, "top_pct": 0, "left_pct": 0, "width_pct": 1, "height_pct": 1},
        {"HARPNUM": 23456, "top_pct": 0, "left_pct": 99, "width_pct": 1, "height_pct": 1},
        {"HARPNUM": 34567, "top_pct": 99, "left_pct": 99, "width_pct": 1, "height_pct": 1},
        {"HARPNUM": 45678, "top_pct": 99, "left_pct": 0, "width_pct": 1, "height_pct": 1},
    ]
    ax = plt.subplots()[1] if supplied_axes else None
    ax = _prediction(np.ones((32, 32)) * 1e-9).plot_flux_map(
        ax=ax, show_harp_boxes=True, harp_regions=regions, min_harp_flux=0, harp_label_fontsize=10,
    )
    for size, dpi in [((7, 6), 100), ((4.2, 4.2), 150)]:
        ax.figure.set_size_inches(*size)
        ax.figure.set_dpi(dpi)
        ax.figure.canvas.draw()
        assert len(ax.texts) == 4
        assert all(label.get_fontsize() == 10 for label in ax.texts)
    assert any(panel.tables for panel in ax.figure.axes) is not supplied_axes
    plt.close(ax.figure)


@pytest.mark.parametrize("threshold,visible", [(0, 3), (3e-9, 2), (4e-9, 1), (5e-9, 0)])
def test_harp_flux_threshold_filters_only_plot(threshold, visible):
    regions = [
        {"HARPNUM": 1001, "top_pct": 50, "left_pct": 0, "width_pct": 50, "height_pct": 50},
        {"HARPNUM": 2002, "top_pct": 0, "left_pct": 50, "width_pct": 50, "height_pct": 50},
        {"HARPNUM": 3003, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 50},
    ]
    result = helio_foxes.Prediction(
        total_flux=1e-8, flux_map=np.array([[1e-9, 2e-9], [3e-9, 4e-9]]), harp_contributions=regions,
    )
    ax = result.plot_flux_map(show_harp_boxes=True, min_harp_flux=threshold)
    assert len(ax.patches) == visible
    assert len(ax.texts) == visible
    assert len(result.harp_contributions) == 3
    assert any(panel.tables for panel in ax.figure.axes) is (visible > 0)
    plt.close(ax.figure)


@pytest.mark.parametrize("threshold", [-1, np.nan, np.inf])
def test_plot_rejects_invalid_harp_flux_threshold(monkeypatch, threshold):
    monkeypatch.setattr(helio_foxes.HARPProcessor, "fetch", lambda *a, **kw: pytest.fail("Unexpected query"))
    with pytest.raises(ValueError, match="min_harp_flux must be finite and nonnegative"):
        _prediction(np.ones((2, 2))).plot_flux_map(
            show_harp_boxes=True, min_harp_flux=threshold,
        )


class _Response:
    def __init__(self, payload, headers=None):
        self.payload = payload
        self.headers = {"Content-Length": str(len(payload)), **(headers or {})}

    def read(self, size):
        chunk, self.payload = self.payload[:size], self.payload[size:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_named_checkpoint_downloads_once_into_cache(monkeypatch, tmp_path):
    from urllib.error import HTTPError

    urls = []

    def urlopen(request, timeout):
        url = request if isinstance(request, str) else request.full_url
        urls.append(url)
        if not isinstance(request, str):
            assert dict((k.lower(), v) for k, v in request.header_items())["if-none-match"] == '"version-1"'
            raise HTTPError(url, 304, "Not Modified", {}, None)
        return _Response(b"weights", {"ETag": '"version-1"'})

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setenv("HELIO_FOXES_CACHE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    path = helio_foxes.api._resolve_checkpoint("uncertainty")
    assert path == tmp_path / "UncertaintyModel.ckpt"
    assert path.read_bytes() == b"weights"
    assert helio_foxes.api._resolve_checkpoint("no-attention-mask").parent == tmp_path / "LegacyModels"
    assert helio_foxes.api._resolve_checkpoint("no-attention-mask").parent == tmp_path / "LegacyModels"
    assert helio_foxes.api._resolve_checkpoint("uncertainty") == path
    assert urls == [
        helio_foxes.api._CHECKPOINT_URL + "UncertaintyModel.ckpt",
        helio_foxes.api._CHECKPOINT_URL + "LegacyModels/no-attention-mask.ckpt",
        helio_foxes.api._CHECKPOINT_URL + "UncertaintyModel.ckpt",
    ]


def test_checkpoint_paths_win_and_bad_downloads_leave_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("HELIO_FOXES_CACHE", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "uncertainty").write_bytes(b"local")
    assert helio_foxes.api._resolve_checkpoint("uncertainty") == tmp_path / "uncertainty"
    (tmp_path / "uncertainty").unlink()
    with pytest.raises(FileNotFoundError, match="released checkpoint name"):
        helio_foxes.api._resolve_checkpoint("missing.ckpt")
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: _Response(b"version https://git-lfs.github.com/spec/v1\n"))
    with pytest.raises(RuntimeError, match="LFS pointer"):
        helio_foxes.api._resolve_checkpoint("uncertainty")
    assert not any((tmp_path / "cache").iterdir())


def test_jsoc_email_defaults_to_environment(monkeypatch):
    monkeypatch.setenv("JSOC_EMAIL", "env@example.com")
    fetcher = helio_foxes.ObservationFetcher()
    assert fetcher.aia_processor.email == fetcher.harp_processor.email == "env@example.com"
    assert helio_foxes.ObservationFetcher(email="given@example.com").aia_processor.email == "given@example.com"
    monkeypatch.delenv("JSOC_EMAIL")
    assert helio_foxes.HARPProcessor().email is None


def _table_rows(ax):
    """The region table's text, header row first, without the colour-swatch column."""
    table = next(panel.tables[0] for panel in ax.figure.axes if panel.tables)
    cells = table.get_celld()
    rows, columns = (1 + max(key[i] for key in cells) for i in (0, 1))
    return [[cells[(row, column)].get_text().get_text() for column in range(1, columns)] for row in range(rows)]
