"""The MCP server reports exactly what the FOXES API computes, offline."""

import asyncio
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import URLError

import matplotlib

matplotlib.use("Agg")  # As the server's main() does: images are drawn in worker threads.
import numpy as np
import pandas as pd
import pytest

from helio_foxes import api
from helio_foxes.api import (FOXESModel, Observation, ObservationFetcher, ObservationMetadata, Prediction,
                             PredictionTimeSeries, _goes_class, _parse_noaa_ars)
from helio_foxes.mcp import _lookups, _render
from helio_foxes.mcp import server as mcp_server
from helio_foxes.mcp._service import UNCERTAINTY_WARNING, Service, Settings, active_regions

PNG = b"\x89PNG\r\n\x1a\n"
FLARE = datetime(2024, 5, 14, 16, 51, tzinfo=timezone.utc)
REGIONS = [
    {"HARPNUM": 101, "NOAA_ARS": "13664,13665", "top_pct": 20.0, "left_pct": 10.0, "width_pct": 30.0, "height_pct": 30.0},
    {"HARPNUM": 102, "NOAA_ARS": "", "top_pct": 60.0, "left_pct": 60.0, "width_pct": 25.0, "height_pct": 25.0},
]


def aia_stack(when):
    seed = int(when.timestamp()) % 1000
    return np.random.default_rng(seed).uniform(-1, 1, (7, 16, 16)).astype(np.float32)


def goes(when):
    return {"xrsb_flux": 2.5e-6, "xrsa_flux": None, "timestamp": when.isoformat(), "satellites": [16]}


def make_observation(when, regions=REGIONS):
    """What the fetcher below returns for ``when``."""
    return Observation(
        metadata=ObservationMetadata(when, (7, 16, 16), harp_bbox_expansion=0.0, harp_limb_height=0.1),
        aia_data=aia_stack(when), harp_regions=[dict(region) for region in regions], sxr_data=goes(when),
    )


class FakeSources:
    """Offline stand-ins for the fetcher's three sources, so the server runs the real ObservationFetcher."""

    def __init__(self):
        self.downloads = []  # One per single-time AIA download.
        self.queries = []  # The times of each bulk AIA query (fetch_range).
        self.harp_lookups = []  # One per HARP lookup.
        self.regions = REGIONS
        self.failures = []  # Raised, one per single-time AIA download, before it succeeds.
        self.drop_range_after = None  # A bulk query's connection drops after this many times, once.

    def plug_into(self, fetcher, monkeypatch):
        monkeypatch.setattr(fetcher.aia_processor, "fetch", self.aia)
        monkeypatch.setattr(fetcher.aia_processor, "_iter_range", self.aia_range)
        monkeypatch.setattr(fetcher.harp_processor, "fetch", self.harps)
        monkeypatch.setattr(fetcher.sxr_processor, "fetch", goes)

    def harps(self, when):
        self.harp_lookups.append(when)
        return [dict(region) for region in self.regions]

    def aia(self, when):
        self.downloads.append(when)
        if self.failures:
            raise self.failures.pop(0)
        return aia_stack(when)

    def aia_range(self, times, *, on_error, progress):
        self.queries.append(list(times))
        for count, when in enumerate(times):
            if count == self.drop_range_after:
                self.drop_range_after = None
                raise URLError(ConnectionResetError("Connection reset by peer"))
            yield when, aia_stack(when)


class FakeModel:
    """Stands in for FOXESModel: returns a real Prediction from the AIA stack."""

    device = "cpu"
    predict_time_series = FOXESModel.predict_time_series  # The package's own loop, over predict below.

    def __init__(self, uncertainty=True):
        self.calls = 0
        self.model = type("Net", (), {"predicts_uncertainty": uncertainty})()
        self.uncertainty = uncertainty

    def predict(self, observation):
        self.calls += 1
        blocks = np.asarray(observation.aia_data[0]).reshape(4, 4, 4, 4).mean(axis=(1, 3))
        flux_map = (blocks - blocks.min() + 0.1) * 1e-6  # C class in total, like the GOES value below.
        total = float(flux_map.sum())
        return Prediction(
            metadata=observation.metadata, total_flux=total, flux_map=flux_map,
            prediction_intervals={"68": (0.8 * total, 1.2 * total), "95": (0.6 * total, 1.5 * total)}
            if self.uncertainty else None,
            flux_std_map=flux_map * 0.1 if self.uncertainty else None,
            harp_contributions=observation.harp_regions, ground_truth=observation.sxr_data["xrsb_flux"],
        )


@pytest.fixture
def sources():
    return FakeSources()


@pytest.fixture
def service(tmp_path, sources, monkeypatch):
    fetcher = ObservationFetcher(resolution=16, email="test@example.com")
    sources.plug_into(fetcher, monkeypatch)
    svc = Service(Settings(email="test@example.com", cache_dir=tmp_path), fetcher=fetcher)
    svc._models = {"uncertainty": FakeModel(), "inverted-attention-mask": FakeModel(uncertainty=False)}
    return svc


@pytest.fixture
def server(service, monkeypatch):
    monkeypatch.setattr(mcp_server, "_service", service)
    monkeypatch.setenv("FOXES_MCP_BASE_URL", "http://localhost:8123")
    monkeypatch.delenv("FOXES_PUBLIC_BASE_URL", raising=False)
    monkeypatch.setattr(_lookups, "flare_events", lambda start, end: [])
    return mcp_server


def call(server, tool, progress=None, elicitation=None, protocol="auto", **arguments):
    from fastmcp import Client

    async def handler(done, total, message):
        progress.append((done, total, message))

    async def run():
        async with Client(server.mcp, elicitation_handler=elicitation, mode=protocol) as client:
            return await client.call_tool(tool, arguments, raise_on_error=False,
                                          progress_handler=handler if progress is not None else None)
    return asyncio.run(run())


def fetch(server, url):
    from starlette.testclient import TestClient

    with TestClient(server.mcp.http_app(path="/mcp/", stateless_http=True)) as http:
        return http.get(url.removeprefix("http://localhost:8123"))


def test_four_tools_with_described_arguments(server):
    from fastmcp import Client

    async def run():
        async with Client(server.mcp) as client:
            return await client.list_tools()
    tools = {tool.name: tool for tool in asyncio.run(run())}

    assert set(tools) == {"predict_flux", "plot_flux_map", "plot_light_curve", "find_flares", "save_results"}
    for tool in tools.values():
        assert tool.description and tool.annotations.read_only_hint == (tool.name != "save_results")
        for name, schema in tool.input_schema["properties"].items():
            assert schema.get("description"), f"{tool.name}.{name} has no description"


def test_prediction_is_the_package_prediction(server, service, sources):
    result = call(server, "predict_flux", timestamp="2024-05-14 16:51", include_flux_map=True)
    expected = FakeModel().predict(make_observation(FLARE))

    assert not result.is_error
    data = result.structured_content["result"]
    assert data["timestamp"] == "2024-05-14T16:51:00"
    assert data["total_flux"] == expected.total_flux
    assert data["goes_class"] == _goes_class(expected.total_flux)
    assert np.array_equal(data["flux_map"], expected.flux_map)
    assert data["prediction_intervals"]["95"] == list(expected.prediction_intervals["95"])
    assert data["ground_truth"] == 2.5e-6 and data["goes_satellites"] == [16]
    assert result.meta["status"] == "success" and result.meta["model"] == "uncertainty"
    assert result.meta["validation_status"] == "validated"  # Both are C class.
    assert UNCERTAINTY_WARNING in result.meta["warnings"]

    # The second call reuses the saved observation and the cached prediction.
    call(server, "predict_flux", timestamp="2024-05-14T16:51:00Z")
    assert sources.downloads == [FLARE] and service._models["uncertainty"].calls == 1


def test_progress_messages_say_what_is_happening(server):
    steps = []
    call(server, "predict_flux", progress=steps, timestamp="2024-05-14T16:51:00")
    messages = [message for _, _, message in steps]
    assert any("Downloading the 7 AIA channels" in message for message in messages)
    assert any("HARP" in message for message in messages)
    assert messages[-1] == "Running the FOXES uncertainty model"

    curve_steps = []
    call(server, "plot_light_curve", progress=curve_steps, start="2024-05-14T16:45:00",
         end="2024-05-14T17:00:00", cadence_seconds=300)
    assert curve_steps[0][2] == "0 of 4 times already saved; asking JSOC for the other 4"
    assert curve_steps[-1] == (4, 4, "2024-05-14T17:00:00 UTC: downloaded")


def test_regions_are_harp_contributions(server):
    data = call(server, "predict_flux", timestamp="2024-05-14T16:51:00").structured_content["result"]
    regions = data["harp_regions"]
    expected = FakeModel().predict(make_observation(FLARE))
    by_harp = {r["harpnum"]: r for r in expected.harp_contributions}

    assert [region["harpnum"] for region in regions] == [
        region["harpnum"] for region in sorted(expected.harp_contributions, key=lambda r: -r["total_flux"])]
    for region in regions:
        assert region["total_flux"] == by_harp[region["harpnum"]]["total_flux"]
        assert region["flux_std"] == by_harp[region["harpnum"]]["flux_std"]
        assert region["share_of_total_pct"] == round(100 * region["total_flux"] / expected.total_flux, 2)
    labels = {region["harpnum"]: (region["noaa_ars"], region["label"]) for region in regions}
    assert labels == {101: ([13664, 13665], "HARP 101 (AR13664/AR13665)"), 102: ([], "HARP 102")}


def test_missing_regions_explain_the_jsoc_lag(server, sources, monkeypatch):
    sources.regions = []
    monkeypatch.setattr(_lookups, "latest_harp_time", lambda email: datetime(2024, 5, 1, tzinfo=timezone.utc))
    result = call(server, "predict_flux", timestamp="2024-05-14T16:51:00")

    assert result.structured_content["result"]["harp_regions"] == []
    assert any("only published definitive HARPs up to 2024-05-01T00:00:00" in w for w in result.meta["warnings"])


def test_near_real_time_regions_are_marked_provisional(server, sources):
    sources.regions = [{**region, "SHARP_SERIES": "hmi.sharp_720s_nrt"} for region in REGIONS]
    result = call(server, "predict_flux", timestamp="2024-05-14T16:51:00")
    regions = result.structured_content["result"]["harp_regions"]

    assert {region["label"] for region in regions} == {"HARP 101 (AR13664/AR13665) [NRT]", "HARP 102 [NRT]"}
    assert all(region["provisional"] for region in regions)
    assert mcp_server.NRT_WARNING in result.meta["warnings"]


def test_definitive_regions_are_not_provisional(server):
    result = call(server, "predict_flux", timestamp="2024-05-14T16:51:00")
    assert not any(region["provisional"] for region in result.structured_content["result"]["harp_regions"])
    assert mcp_server.NRT_WARNING not in result.meta["warnings"]


def test_observations_saved_without_regions_ask_jsoc_again(service, sources):
    make_observation(FLARE, regions=[]).save(service.observation_path(FLARE))

    _, prediction, observation = service.predict(FLARE)
    assert len(prediction.harp_contributions) == 2  # Found before the model ran...
    assert sources.downloads == []  # ...without downloading AIA again...
    assert len(Observation.load(service.observation_path(FLARE)).harp_regions) == 2  # ...and saved.

    sources.regions = []
    later = FLARE + timedelta(hours=1)
    make_observation(later, regions=[]).save(service.observation_path(later))
    assert service.predict(later)[1].harp_contributions == []  # Still none: the saved file is used as it is.


def test_remembered_predictions_do_not_ask_jsoc_again(service, sources):
    sources.regions = []
    make_observation(FLARE, regions=[]).save(service.observation_path(FLARE))
    service.predict(FLARE)
    lookups = len(sources.harp_lookups)

    service.predict(FLARE)
    service.with_snapshot(service.curve([FLARE], 60)[1], FLARE)
    assert len(sources.harp_lookups) == lookups  # The prediction is remembered, so nothing could change it.


def test_flux_map_links_are_served_by_the_server(server, monkeypatch):
    monkeypatch.setenv("FOXES_PUBLIC_BASE_URL", "http://203.0.113.7:8123/")
    over_aia = call(server, "plot_flux_map", timestamp="2024-05-14T16:51:00", aia_wavelength=171)
    plain = call(server, "plot_flux_map", timestamp="2024-05-14T16:51:00")
    spread = call(server, "plot_flux_map", timestamp="2024-05-14T16:51:00", layer="uncertainty")

    assert over_aia.structured_content["browser_url"].startswith("http://203.0.113.7:8123/api/flux_map.png?")
    assert "Open in a browser" in over_aia.content[0].text
    assert "o" in plain.structured_content["ascii_art"]
    assert "A  HARP 101 (AR13664/AR13665): " in plain.structured_content["ascii_art"]
    assert "standard deviation" in spread.structured_content["ascii_art"]
    for result in (over_aia, plain, spread):
        response = fetch(server, result.structured_content["image_url"])
        assert response.status_code == 200 and response.content.startswith(PNG), response.text
    assert fetch(server, "/api/flux_map.png").status_code == 400  # No timestamp.
    assert fetch(server, "/ping").text == "ok"


def test_light_curve_samples_the_range(server, sources):
    result = call(server, "plot_light_curve", start="2024-05-14T16:00:00",
                  end="2024-05-14T17:00:00", cadence_seconds=900, theme="dark")

    assert not result.is_error, result.content[0].text
    assert {key: result.meta[key] for key in ("start", "end", "cadence_seconds", "point_count", "region_count")} == {
        "start": "2024-05-14T16:00:00", "end": "2024-05-14T17:00:00", "cadence_seconds": 900,
        "point_count": 5, "region_count": 2}
    response = fetch(server, result.structured_content["image_url"])
    assert response.status_code == 200 and response.content.startswith(PNG)
    assert len(sources.queries) == 1  # Drawing the link reused the tool's curve.


def test_light_curve_shows_the_peak_snapshot(server):
    result = call(server, "plot_light_curve", start="2024-05-14T16:00:00", end="2024-05-14T17:00:00",
                  cadence_seconds=900, snapshot_wavelength=171)
    curve = [call(server, "predict_flux", timestamp=f"2024-05-14T{hour}:00").structured_content["result"]
             for hour in ("16:00", "16:15", "16:30", "16:45", "17:00")]
    peak = max(curve, key=lambda row: row["total_flux"])["timestamp"]

    assert result.meta["snapshot_time"] == peak
    assert "snapshot_wavelength=171" in result.structured_content["image_url"]
    response = fetch(server, result.structured_content["image_url"])
    assert response.status_code == 200 and response.content.startswith(PNG)
    plain = call(server, "plot_light_curve", start="2024-05-14T16:00:00", end="2024-05-14T17:00:00",
                 cadence_seconds=900, snapshot_time="none")
    assert plain.meta.get("snapshot_time") is None and "snapshot" not in plain.structured_content["image_url"]



def test_light_curve_layout_and_region_count_reach_the_picture(server, monkeypatch):
    drawn = {}
    original = PredictionTimeSeries.plot_light_curves

    def plot(self, **kwargs):
        drawn.update(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(PredictionTimeSeries, "plot_light_curves", plot)
    result = call(server, "plot_light_curve", start="2024-05-14T16:00:00", end="2024-05-14T17:00:00",
                  cadence_seconds=900, layout="overlay", max_regions=1, interval=90, snapshot_time="none")
    assert "layout=overlay" in result.structured_content["image_url"]
    response = fetch(server, result.structured_content["image_url"])
    assert response.status_code == 200 and response.content.startswith(PNG)
    assert drawn["layout"] == "overlay" and drawn["max_regions"] == 1 and drawn["interval"] == 90


def test_save_one_prediction(server, tmp_path):
    result = call(server, "save_results", start="2024-05-14T16:51:00", directory=str(tmp_path / "out"))
    folder = Path(result.structured_content["directory"])

    assert folder.parent == tmp_path / "out" and folder.name == "foxes_20240514T165100_uncertainty"
    assert sorted(path.name for path in folder.iterdir()) == [
        "about.json", "flux_map.csv", "flux_map.png", "flux_map_aia193.png", "flux_std_map.csv",
        "prediction.json", "regions.csv"]
    expected = FakeModel().predict(make_observation(FLARE))
    assert np.allclose(np.loadtxt(folder / "flux_map.csv", delimiter=","), expected.flux_map, rtol=1e-6)
    assert json.loads((folder / "prediction.json").read_text())["total_flux"] == expected.total_flux
    again = call(server, "save_results", start="2024-05-14T16:51:00", directory=str(tmp_path / "out"))
    assert again.structured_content["directory"].endswith("_uncertainty_2")  # Never overwrites.


def test_save_a_light_curve(server, tmp_path):
    result = call(server, "save_results", start="2024-05-14T16:00:00", end="2024-05-14T17:00:00",
                  cadence_seconds=900, directory=str(tmp_path))
    folder = Path(result.structured_content["directory"])

    assert sorted(path.name for path in folder.iterdir()) == [
        "about.json", "light_curve.csv", "light_curve.png", "predictions.json", "region_light_curves.csv"]
    curve = pd.read_csv(folder / "light_curve.csv")
    regions = pd.read_csv(folder / "region_light_curves.csv")
    assert len(curve) == 5 and {"total_flux", "ground_truth", "lower_95", "upper_95"} <= set(curve.columns)
    assert len(regions) == 10 and set(regions["label"]) == {"HARP 101 (AR13664/AR13665)", "HARP 102"}


def test_find_flares(server, monkeypatch):
    event = {"start_time": "2024-05-14T16:46:00", "peak_time": "2024-05-14T16:51:00",
             "end_time": "2024-05-14T17:02:00", "goes_class": "X8.7", "noaa_ar": 13664}
    seen = []
    monkeypatch.setattr(_lookups, "flare_events", lambda start, end: seen.append((start, end)) or [event])
    result = call(server, "find_flares", start="2024-05-14", end="2024-05-14")

    assert result.structured_content["result"] == [event]
    assert "X8.7 peaking 2024-05-14T16:51:00 UTC (AR13664)" in result.content[0].text
    assert seen[0][1] - seen[0][0] == timedelta(days=1, seconds=-1)  # A date-only end covers the day.


@pytest.fixture
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(api, "_RETRY_DELAYS", (0,))


def test_network_failures_are_retried(server, sources, no_retry_wait):
    sources.failures = [URLError(TimeoutError("timed out")), ConnectionRefusedError("refused")]
    result = call(server, "predict_flux", timestamp="2024-05-14T16:51:00")

    assert not result.is_error and len(sources.downloads) == 3


def test_jsoc_down_is_reported_plainly(server, sources, no_retry_wait):
    sources.failures = [URLError(TimeoutError("timed out"))] * 3
    result = call(server, "predict_flux", timestamp="2024-05-14T16:51:00")

    assert result.is_error and result.meta["error_type"] == "upstream_unavailable"
    assert "Couldn't reach JSOC (timed out) after 3 tries" in result.content[0].text
    sources.failures = [URLError(TimeoutError("timed out"))] * 3
    image = fetch(server, "/api/flux_map.png?timestamp=2024-05-15T00:00:00")
    assert image.status_code == 503 and "Couldn't reach JSOC" in image.text


def test_missing_data_is_not_retried(server, sources, no_retry_wait):
    sources.failures = [FileNotFoundError("AIA frames missing within 120s")]
    result = call(server, "predict_flux", timestamp="2024-05-14T16:51:00")

    assert result.is_error and result.meta["error_type"] == "data_unavailable"
    assert len(sources.downloads) == 1


def test_light_curve_resumes_after_a_dropped_connection(server, sources, no_retry_wait):
    sources.drop_range_after = 2
    result = call(server, "plot_light_curve", start="2024-05-14T16:00:00", end="2024-05-14T17:00:00",
                  cadence_seconds=900)

    assert not result.is_error, result.content[0].text
    assert result.meta["point_count"] == 5 and len(sources.queries) == 2


@pytest.fixture
def redraw_boxes(monkeypatch):
    """Stand in for with_harp_boxes (the fake regions have no JSOC coordinates): widen every box."""
    def with_harp_boxes(self, *, bbox_expansion=None, limb_height=None):
        metadata = replace(self.metadata, harp_bbox_expansion=bbox_expansion, harp_limb_height=limb_height)
        regions = [{**region, "width_pct": region["width_pct"] + 5} for region in self.harp_regions]
        return replace(self, metadata=metadata, harp_regions=regions)
    monkeypatch.setattr(Observation, "with_harp_boxes", with_harp_boxes)


def stale(observation):
    """The observation as saved by a server with other box settings."""
    return replace(observation, metadata=replace(observation.metadata, harp_limb_height=0.0))


def test_light_curve_redraws_boxes_saved_with_other_settings(service, sources, redraw_boxes):
    # Files saved by a server with other box settings: the fetcher redraws their boxes as it loads them.
    times, step = service.curve_times(FLARE, FLARE + timedelta(minutes=30), 600)
    for when in times:
        stale(make_observation(when)).save(service.observation_path(when))

    _, series = service.curve(times, step)

    assert [p.metadata.harp_limb_height for p in series.predictions] == [0.1] * len(times)
    assert all(p.harp_contributions[0]["width_pct"] == REGIONS[0]["width_pct"] + 5 for p in series.predictions)
    assert sources.queries == [] and sources.downloads == []  # Redrawn, not downloaded again.


def test_a_prediction_uses_boxes_redrawn_for_the_servers_settings(service, sources, redraw_boxes):
    stale(make_observation(FLARE)).save(service.observation_path(FLARE))

    _, prediction, _ = service.predict(FLARE)

    assert prediction.metadata.harp_limb_height == 0.1
    assert prediction.harp_contributions[0]["width_pct"] == REGIONS[0]["width_pct"] + 5
    assert sources.downloads == []


def test_failures_come_back_as_tool_errors(server):
    bad_time = call(server, "predict_flux", timestamp="not a time")
    assert bad_time.is_error and bad_time.structured_content["result"] is None
    assert bad_time.meta["error_type"] == "invalid_input"
    assert call(server, "predict_flux", timestamp="2024-05-14", model="nope").is_error
    no_std = call(server, "plot_flux_map", timestamp="2024-05-14", model="inverted-attention-mask",
                  layer="uncertainty")
    assert no_std.is_error and "no per-patch uncertainty" in no_std.content[0].text
    assert call(server, "plot_flux_map", timestamp="2024-05-14", layer="uncertainty", aia_wavelength=171).is_error


def test_a_missing_jsoc_email_is_a_configuration_error(server, service):
    service.settings.email = None
    result = call(server, "predict_flux", timestamp="latest")
    assert result.is_error and result.meta["error_type"] == "configuration_error"
    assert "JSOC_EMAIL" in result.content[0].text


@pytest.fixture
def no_email(service, sources, monkeypatch):
    """A server started without JSOC_EMAIL. Returns the emails checked with JSOC, which registers every one."""
    service.settings.email = service.fetcher.aia_processor.email = service.fetcher.harp_processor.email = None
    aia = service.fetcher.aia_processor

    def download(when):  # The real AIAProcessor.fetch and _iter_range check for an email first.
        api._require_jsoc_email(aia.email)
        return sources.aia(when)

    def download_range(times, **options):
        api._require_jsoc_email(aia.email)
        yield from sources.aia_range(times, **options)
    monkeypatch.setattr(aia, "fetch", download)
    monkeypatch.setattr(aia, "_iter_range", download_range)
    checked = []
    monkeypatch.setattr(_lookups, "jsoc_email_registered", lambda email: checked.append(email) or True)
    return checked


def answer_with(email, questions=None):
    """A client's elicitation handler: the user types ``email`` into the form."""
    async def answer(message, response_type, params, context):
        if questions is not None:
            questions.append((message, params.requested_schema))
        return {"email": email}
    return answer


@pytest.mark.parametrize("protocol", ["legacy", "2026-07-28"])
def test_without_a_jsoc_email_the_server_asks_for_one(server, service, sources, no_email, protocol):
    questions = []
    result = call(server, "predict_flux", elicitation=answer_with(" you@example.com ", questions), protocol=protocol,
                  timestamp="2024-05-14 16:51")

    assert not result.is_error and result.meta["status"] == "success" and sources.downloads == [FLARE]
    [(message, schema)] = questions
    assert mcp_server.JSOC_REGISTER_URL in message and schema["properties"]["email"]["format"] == "email"
    assert no_email == ["you@example.com"]  # Checked with JSOC before it was kept.
    assert (service.settings.email == service.fetcher.aia_processor.email == service.fetcher.harp_processor.email
            == "you@example.com")
    assert "you@example.com" not in result.content[0].text + json.dumps(result.structured_content)

    # Kept until the server stops: the next new time doesn't ask again.
    later = call(server, "plot_flux_map", elicitation=answer_with("other@example.com", questions), protocol=protocol,
                 timestamp="2024-05-14 17:00")
    assert not later.is_error and len(questions) == 1 and service.settings.email == "you@example.com"


def test_times_already_saved_need_no_jsoc_email(server, service, sources, no_email):
    make_observation(FLARE).save(service.observation_path(FLARE))
    questions = []
    assert not call(server, "predict_flux", elicitation=answer_with("you@example.com", questions),
                    timestamp="2024-05-14 16:51").is_error
    assert questions == [] and service.settings.email is None


def test_declining_to_give_a_jsoc_email_is_a_configuration_error(server, service, no_email):
    from fastmcp.client.elicitation import ElicitResult

    async def decline(message, response_type, params, context):
        return ElicitResult(action="decline")
    result = call(server, "predict_flux", elicitation=decline, timestamp="2024-05-14 16:51")

    assert result.is_error and result.meta["error_type"] == "configuration_error"
    assert "No JSOC email was given" in result.content[0].text
    assert service.settings.email is None and no_email == []


def test_an_email_jsoc_has_not_registered_is_not_kept(server, service, no_email, monkeypatch):
    monkeypatch.setattr(_lookups, "jsoc_email_registered", lambda email: False)
    result = call(server, "plot_light_curve", elicitation=answer_with("typo@example.com"),
                  start="2024-05-14 16:46", end="2024-05-14 17:02")

    assert result.is_error and mcp_server.JSOC_REGISTER_URL in result.content[0].text
    assert service.settings.email is None and service.fetcher.aia_processor.email is None


def test_curve_times_widen_the_cadence_to_the_cap(service):
    start = datetime(2024, 5, 1, tzinfo=timezone.utc)
    times, step = service.curve_times(start, start + timedelta(days=10), cadence_seconds=60)
    assert (len(times), step) == (121, 7200)  # 60 s would be 14,401 times; 2 h is the first round cadence under 200.
    hourly, step = service.curve_times(start, start + timedelta(hours=1))
    assert (len(hourly), step, hourly[-1]) == (31, 120, start + timedelta(hours=1))
    assert service.curve_times(start, start + timedelta(hours=1), cadence_seconds=900)[1] == 900
    with pytest.raises(ValueError):
        service.curve_times(start, start, cadence_seconds=-5)


def test_date_only_end_covers_the_whole_day(service):
    start, end = service.resolve_range("2024-05-14", "2024-05-14")
    assert (start.hour, end.hour, end.minute, end.second) == (0, 23, 59, 59)
    with pytest.raises(ValueError):
        service.resolve_range("2024-05-15", "2024-05-14T12:00")


def test_ascii_map_is_north_up_with_the_limb_marked():
    values = np.full((8, 8), 1e-9)
    values[-1, 0] = 1e-5  # North-east corner (row 0 is south).
    lines = _render.ascii_map(values, padding_factor=0.1).splitlines()
    assert lines[1][0] == "@" and lines[-1][0] == "."
    assert "o" in "".join(lines[1:])
    assert all(" " not in line for line in lines[1:])


def test_ascii_map_outlines_regions_with_a_key():
    values = np.full((8, 8), 1e-9)
    regions = [
        {"harpnum": 101, "label": "HARP 101 (AR13664)", "noaa_ars": [13664], "total_flux": 2e-6, "flux_std": 1e-7, "goes_class": "C2.0",
         "share_of_total_pct": 80.0, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 50},
        {"harpnum": 102, "label": "HARP 102", "noaa_ars": [], "total_flux": 5e-7, "flux_std": None, "goes_class": "B5.0",
         "share_of_total_pct": 20.0, "top_pct": 50, "left_pct": 50, "width_pct": 50, "height_pct": 50},
    ]
    lines = _render.ascii_map(values, padding_factor=0.1, regions=regions).splitlines()
    grid = lines[1:5]  # 8 patch rows become 4 text rows.

    assert grid[0][:4] == "AAAA" and grid[1][0] == "A" and grid[1][3] == "A"  # North-west quarter.
    assert grid[3][4:] == "BBBB"  # South-east quarter.
    assert "A  HARP 101 (AR13664): 2.00e-06 W/m² ± 1.0e-07 (C2.0), 80.0% of the disk" in lines
    assert "B  HARP 102: 5.00e-07 W/m² (B5.0), 20.0% of the disk" in lines


def test_small_helpers():
    assert _goes_class(2.34e-5) == "M2.3" and _goes_class(9.97e-6) == "C9.9" and _goes_class(None) is None
    assert _parse_noaa_ars("13664,13665") == [13664, 13665] and _parse_noaa_ars(float("nan")) == []
    assert _parse_noaa_ars(0) == []
    prediction = FakeModel().predict(make_observation(FLARE))
    assert active_regions(prediction)[0]["goes_class"] == _goes_class(active_regions(prediction)[0]["total_flux"])


def test_flare_events_keep_only_swpc(monkeypatch):
    from types import SimpleNamespace

    def time(text):
        return SimpleNamespace(to_datetime=lambda: datetime.fromisoformat(text))

    rows = [
        {"frm_name": "SWPC", "fl_goescls": "X8.7", "ar_noaanum": 13664, "event_starttime": time("2024-05-14T16:46"),
         "event_peaktime": time("2024-05-14T16:51"), "event_endtime": time("2024-05-14T17:02")},
        {"frm_name": "Flare Detective", "fl_goescls": "X8.7", "ar_noaanum": 13664,
         "event_starttime": time("2024-05-14T16:46"), "event_peaktime": time("2024-05-14T16:51"),
         "event_endtime": time("2024-05-14T17:02")},
        {"frm_name": "SWPC", "fl_goescls": "M4.4", "ar_noaanum": 0, "event_starttime": time("2024-05-14T17:25"),
         "event_peaktime": time("2024-05-14T17:38"), "event_endtime": time("2024-05-14T18:18")},
    ]
    class Table(list):
        colnames = ["frm_name"]

    class Result:
        def __len__(self):
            return 1

        def __getitem__(self, key):
            return Table(rows)

    import sunpy.net
    monkeypatch.setattr(sunpy.net.Fido, "search", lambda *args: Result())
    events = _lookups.flare_events(FLARE - timedelta(hours=1), FLARE + timedelta(hours=2))
    assert [(event["goes_class"], event["noaa_ar"]) for event in events] == [("X8.7", 13664), ("M4.4", None)]
    assert events[0]["peak_time"] == "2024-05-14T16:51:00"


def test_flare_search_reports_an_unreachable_catalogue(monkeypatch):
    class Result:  # What Fido returns when the HEK resets the connection: no rows, the error kept aside.
        errors = [ConnectionResetError(54, "Connection reset by peer")]

        def __len__(self):
            return 1

    import sunpy.net
    monkeypatch.setattr(sunpy.net.Fido, "search", lambda *args: Result())
    with pytest.raises(_lookups.FlareCatalogueUnavailable, match="ConnectionResetError.*reset by peer"):
        _lookups.flare_events(FLARE, FLARE + timedelta(hours=1))

    def refuse(*args):
        raise OSError("no route to host")

    monkeypatch.setattr(sunpy.net.Fido, "search", refuse)
    with pytest.raises(_lookups.FlareCatalogueUnavailable, match="OSError: no route to host"):
        _lookups.flare_events(FLARE, FLARE + timedelta(hours=1))


def test_find_flares_warns_when_the_catalogue_is_down(server, monkeypatch):
    def down(start, end):
        raise _lookups.FlareCatalogueUnavailable("ConnectionResetError: reset by peer")

    monkeypatch.setattr(_lookups, "flare_events", down)
    result = call(server, "find_flares", start="2024-05-14", end="2024-05-15")

    assert result.structured_content["result"] == []
    assert result.meta["status"] == "unavailable"
    assert "doesn't mean there were no flares" in result.meta["warnings"][0]
    assert "reset by peer" in result.content[0].text


def test_find_flares_reports_success_and_quiet_ranges(server, monkeypatch):
    result = call(server, "find_flares", start="2024-05-14", end="2024-05-15")  # The fixture's flare list is empty.
    assert result.structured_content["result"] == []
    assert (result.meta["status"], result.meta["warnings"]) == ("success", [])
    assert result.content[0].text == "No SWPC flares in this range."


def test_light_curve_images_do_not_search_the_flare_catalogue(server, monkeypatch):
    def search(start, end):
        raise AssertionError("only find_flares searches the flare catalogue")

    monkeypatch.setattr(_lookups, "flare_events", search)
    result = call(server, "plot_light_curve", start="2024-05-14T16:00:00", end="2024-05-14T17:00:00",
                  cadence_seconds=900)
    response = fetch(server, result.structured_content["image_url"])
    assert response.status_code == 200 and response.content.startswith(PNG)
