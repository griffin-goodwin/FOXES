"""ObservationFetcher saves and reuses single times, reports progress, and retries dropped JSOC connections."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from urllib.error import URLError

import numpy as np
import pytest

import helio_foxes as foxes
from helio_foxes import api

T0 = datetime(2024, 5, 14, 16, 0, tzinfo=timezone.utc)
REGION = {"HARPNUM": 101, "top_pct": 10.0, "left_pct": 10.0, "width_pct": 20.0, "height_pct": 20.0}


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(api, "_RETRY_DELAYS", (0,))


@pytest.fixture
def fetcher(monkeypatch):
    """A real fetcher whose three sources are stand-ins: AIA stacks of the hour, one region, a GOES value."""
    fetcher = foxes.ObservationFetcher(resolution=2, email="test@example.com")
    fetcher.downloads = []
    fetcher.failures = []  # Raised one per AIA download before it succeeds.

    def aia(when):
        fetcher.downloads.append(when)
        if fetcher.failures:
            raise fetcher.failures.pop(0)
        return np.full((7, 2, 2), when.minute, dtype=np.float32)

    monkeypatch.setattr(fetcher.aia_processor, "fetch", aia)
    monkeypatch.setattr(fetcher.harp_processor, "fetch", lambda when: [dict(REGION)])
    monkeypatch.setattr(fetcher.sxr_processor, "fetch", lambda when: {"xrsb_flux": 1e-6})
    return fetcher


def test_fetch_saves_and_then_reuses_one_time(fetcher, tmp_path):
    first = fetcher.fetch(T0, save_dir=tmp_path)
    again = fetcher.fetch(T0, save_dir=tmp_path)
    assert fetcher.downloads == [T0]  # The second came from the file.
    assert [path.name for path in tmp_path.iterdir()] == ["observation_20240514T160000.000000Z.npz"]
    np.testing.assert_array_equal(again.aia_data, first.aia_data)
    assert again.harp_regions[0]["HARPNUM"] == 101 and again.sxr_data == {"xrsb_flux": 1e-6}

    fetcher.fetch(T0, save_dir=tmp_path, overwrite=True)
    assert fetcher.downloads == [T0, T0]
    # fetch_range reads the same file.
    assert len(list(fetcher.fetch_range(T0, T0, save_dir=tmp_path))) == 1 and fetcher.downloads == [T0, T0]


def test_fetch_reports_each_step(fetcher):
    steps = []
    fetcher.fetch(T0, on_progress=lambda *step: steps.append(step))
    assert steps == [
        (0, 2, "Downloading the 7 AIA channels nearest 2024-05-14T16:00:00 UTC from JSOC (about 70 MB) "
                "and processing them"),
        (1, 2, "Fetching HARP active regions (JSOC) and GOES XRS (NOAA) for 2024-05-14T16:00:00 UTC"),
    ]
    steps.clear()
    fetcher.fetch(T0, include_aia=False, include_sxr=False, on_progress=lambda *step: steps.append(step))
    assert steps == [(0, 1, "Fetching HARP active regions (JSOC) for 2024-05-14T16:00:00 UTC")]


def test_fetch_retries_a_dropped_connection(fetcher):
    fetcher.failures = [URLError(TimeoutError("timed out")), ConnectionResetError("reset by peer")]
    observation = fetcher.fetch(T0)
    assert len(fetcher.downloads) == 3 and observation.aia_data is not None


def test_jsoc_down_is_said_plainly(fetcher):
    fetcher.failures = [URLError(TimeoutError("timed out"))] * 3
    with pytest.raises(ConnectionError, match=r"Couldn't reach JSOC \(timed out\) after 3 tries"):
        fetcher.fetch(T0)
    fetcher.retries, fetcher.downloads = 0, []
    fetcher.failures = [ConnectionRefusedError("refused")]
    with pytest.raises(ConnectionError, match="after 1 tries"):
        fetcher.fetch(T0)
    assert len(fetcher.downloads) == 1


def test_other_failures_are_not_retried(fetcher):
    fetcher.failures = [FileNotFoundError("AIA frames missing within 120s")]
    with pytest.raises(FileNotFoundError):
        fetcher.fetch(T0)
    assert len(fetcher.downloads) == 1


@pytest.mark.parametrize("retries", [-1, 1.5, True, "2"])
def test_retries_must_be_a_whole_number(retries):
    with pytest.raises(ValueError, match="retries"):
        foxes.ObservationFetcher(retries=retries)


def test_aia_downloads_need_a_jsoc_email(monkeypatch):
    monkeypatch.delenv("JSOC_EMAIL", raising=False)
    with pytest.raises(foxes.JSOCEmailRequired, match="JSOC_EMAIL"):
        foxes.AIAProcessor(resolution=2).fetch(T0)


def range_samples(fetcher, monkeypatch, *, drop_after=None, skip=()):
    """Stand in for the bulk AIA download; records each query's times, drops once after ``drop_after`` samples."""
    fetcher.queries = []

    def samples(times, *, on_error, progress):
        fetcher.queries.append(list(times))
        for count, when in enumerate(times):
            if count == drop_after and len(fetcher.queries) == 1:
                raise URLError(ConnectionResetError("Connection reset by peer"))
            if when not in skip:
                yield when, np.full((7, 2, 2), when.minute, dtype=np.float32)

    monkeypatch.setattr(fetcher.aia_processor, "_iter_range", samples)


def test_fetch_range_resumes_where_the_connection_dropped(fetcher, monkeypatch, tmp_path):
    range_samples(fetcher, monkeypatch, drop_after=2)
    times = [T0 + timedelta(minutes=15 * step) for step in range(5)]
    observations = list(fetcher.fetch_range(T0, times[-1], cadence="15min", save_dir=tmp_path))
    assert [o.metadata.timestamp for o in observations] == times
    assert fetcher.queries == [times, times[2:]]  # Asked again from the time it stopped at.


def test_fetch_range_gives_up_after_its_retries(fetcher, monkeypatch):
    def samples(times, **kwargs):
        raise URLError(TimeoutError("timed out"))
        yield  # pragma: no cover  (a generator)

    monkeypatch.setattr(fetcher.aia_processor, "_iter_range", samples)
    with pytest.raises(ConnectionError, match="after 3 tries"):
        list(fetcher.fetch_range(T0, T0 + timedelta(hours=1), cadence="30min"))


def test_fetch_range_reports_each_time(fetcher, monkeypatch, tmp_path):
    times = [T0 + timedelta(minutes=15 * step) for step in range(4)]
    fetcher.fetch(times[0], save_dir=tmp_path)
    range_samples(fetcher, monkeypatch, skip={times[2]})
    steps = []
    list(fetcher.fetch_range(T0, times[-1], cadence="15min", save_dir=tmp_path, on_error="skip",
                             on_progress=lambda *step: steps.append(step)))
    assert steps == [
        (0, 4, "1 of 4 times already saved; asking JSOC for the other 3"),
        (1, 4, "2024-05-14T16:00:00 UTC: already saved"),
        (2, 4, "2024-05-14T16:15:00 UTC: downloaded"),
        (3, 4, "2024-05-14T16:30:00 UTC: skipped, no AIA data"),
        (4, 4, "2024-05-14T16:45:00 UTC: downloaded"),
    ]


def test_saved_boxes_are_redrawn_for_the_fetchers_settings(fetcher, monkeypatch, tmp_path):
    def with_harp_boxes(self, *, bbox_expansion=None, limb_height=None):  # The stand-in regions have no JSOC coordinates.
        metadata = replace(self.metadata, harp_bbox_expansion=bbox_expansion, harp_limb_height=limb_height)
        return replace(self, metadata=metadata, harp_regions=[{**r, "width_pct": 99.0} for r in self.harp_regions])

    monkeypatch.setattr(foxes.Observation, "with_harp_boxes", with_harp_boxes)
    old = fetcher.fetch(T0)
    replace(old, metadata=replace(old.metadata, harp_limb_height=0.0)).save(api._saved_observation_path(tmp_path, T0))

    for observation in (fetcher.fetch(T0, save_dir=tmp_path), next(fetcher.fetch_range(T0, T0, save_dir=tmp_path))):
        assert observation.metadata.harp_limb_height == 0.1
        assert observation.harp_regions[0]["width_pct"] == 99.0
    assert fetcher.downloads == [T0]  # Redrawn, not fetched again.


def test_with_snapshot_keeps_one_channel_of_an_observation(fetcher):
    observations = [fetcher.fetch(T0 + timedelta(minutes=minute)) for minute in (0, 10)]
    series = foxes.PredictionTimeSeries(tuple(
        foxes.Prediction(metadata=o.metadata, total_flux=1e-6, flux_map=np.ones((1, 1))) for o in observations))

    pictured = series.with_snapshot(observations[1], wavelength=171)
    assert pictured.predictions == series.predictions and series.snapshot is None
    assert pictured.snapshot.metadata.wavelengths == (171,)
    np.testing.assert_array_equal(pictured.snapshot.aia_data[0], observations[1].aia_data[2])
    assert pictured.snapshot.harp_regions == observations[1].harp_regions
    with pytest.raises(ValueError, match="wavelength"):
        series.with_snapshot(observations[1], wavelength=999)
    with pytest.raises(ValueError, match="Snapshot timestamp"):
        series.with_snapshot(fetcher.fetch(T0 + timedelta(hours=1)))
