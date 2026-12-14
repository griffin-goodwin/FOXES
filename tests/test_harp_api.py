"""Focused checks for HARP query construction and sweep selection."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from helio_foxes.api import HARPProcessor, Prediction


def test_query_sharp_uses_drms_and_requested_email(monkeypatch):
    seen = {}
    expected = pd.DataFrame({"T_REC": ["2023.08.01_00:00:00_TAI"]})

    class Client:
        def __init__(self, email):
            seen["email"] = email

        def query(self, ds, key):
            seen["ds"] = ds
            seen["key"] = key
            return expected

    monkeypatch.setattr("helio_foxes.api.drms.Client", Client)
    processor = HARPProcessor(email="test@example.com")
    result = processor._query_sharp(datetime(2023, 8, 1, tzinfo=timezone.utc), processor.email)

    assert result is expected
    assert seen["email"] == "test@example.com"
    assert seen["ds"] == "hmi.sharp_720s[][2023.07.31_23:45:00_TAI/1800s]"
    assert "NOAA_ARS" in seen["key"]


def test_query_sharp_makes_one_drms_client_per_email(monkeypatch):
    made = []

    class Client:  # Making a real one checks the email with JSOC.
        def __init__(self, email):
            made.append(email)

        def query(self, ds, key):
            return pd.DataFrame()

    monkeypatch.setattr("helio_foxes.api.drms.Client", Client)
    processor = HARPProcessor(email="test@example.com")
    for series in ("hmi.sharp_720s", "hmi.sharp_720s_nrt"):
        processor._query_sharp(datetime(2023, 8, 1), processor.email, series=series)

    assert made == ["test@example.com"]


def test_query_sharp_falls_back_on_drms_failure(monkeypatch):
    class Client:
        def __init__(self, email):
            raise RuntimeError("primary failed")

    expected = pd.DataFrame({"T_REC": ["2023.08.01_00:00:00_TAI"]})
    processor = HARPProcessor()
    monkeypatch.setattr("helio_foxes.api.drms.Client", Client)
    monkeypatch.setattr(processor, "_query_sharp_via_sunpy", lambda timestamp, email, series=None: expected)

    assert processor._query_sharp(datetime(2023, 8, 1), "test@example.com") is expected


def test_nearest_good_sweep_skips_bad_nearest():
    processor = HARPProcessor()
    df = pd.DataFrame({
        "T_REC": ["2023.08.01_00:00:00_TAI", "2023.08.01_00:12:00_TAI"],
        "QUALITY": [65536, 0],
    })

    assert processor._nearest_good_t_rec(df, datetime(2023, 8, 1)) == "2023.08.01_00:12:00_TAI"
    assert processor._nearest_good_t_rec(df.assign(QUALITY=65536), datetime(2023, 8, 1)) is None


def test_fetch_returns_raw_rows_from_selected_good_sweep(monkeypatch):
    processor = HARPProcessor(email="test@example.com")
    df = pd.DataFrame({
        "T_REC": ["2023.08.01_00:00:00_TAI", "2023.08.01_00:12:00_TAI", "2023.08.01_00:12:00_TAI"],
        "QUALITY": [65536, 0, 65536],
        "HARPNUM": [1, 2, 3],
        "NOAA_ARS": ["10001", "10002,10003", "10004"],
    })
    monkeypatch.setattr(processor, "_query_sharp", lambda timestamp, email, series=None: df)
    monkeypatch.setattr(processor, "_bbox_to_pixel_fractions", lambda row: {
        "top_pct": 20.0, "left_pct": 30.0, "width_pct": 10.0, "height_pct": 5.0,
    })

    assert processor.fetch(datetime(2023, 8, 1)) == [
        {"T_REC": "2023.08.01_00:12:00_TAI", "QUALITY": 0,
         "HARPNUM": 2, "NOAA_ARS": "10002,10003", "SHARP_SERIES": "hmi.sharp_720s",
         "top_pct": 20.0, "left_pct": 30.0,
         "width_pct": 10.0, "height_pct": 5.0}
    ]


def _sweep(harpnum):
    return pd.DataFrame({"T_REC": ["2023.08.01_00:00:00_TAI"], "QUALITY": [0], "HARPNUM": [harpnum]})


def test_fetch_falls_back_to_near_real_time_when_definitive_is_empty(monkeypatch):
    processor = HARPProcessor(email="test@example.com")
    asked = []

    def query(timestamp, email, series=None):
        asked.append(series)
        return pd.DataFrame() if series == "hmi.sharp_720s" else _sweep(14283)

    monkeypatch.setattr(processor, "_query_sharp", query)
    monkeypatch.setattr(processor, "_bbox_to_pixel_fractions", lambda row: {"top_pct": 20.0})
    regions = processor.fetch("2026-12-09T19:36:00")

    assert asked == ["hmi.sharp_720s", "hmi.sharp_720s_nrt"]
    assert [(r["HARPNUM"], r["SHARP_SERIES"]) for r in regions] == [(14283, "hmi.sharp_720s_nrt")]


def test_fetch_prefers_definitive_and_can_skip_near_real_time(monkeypatch):
    asked = []

    def query(timestamp, email, series=None):
        asked.append(series)
        return _sweep(15300) if series == "hmi.sharp_720s" else pd.DataFrame()

    processor = HARPProcessor()
    monkeypatch.setattr(processor, "_query_sharp", query)
    monkeypatch.setattr(processor, "_bbox_to_pixel_fractions", lambda row: {"top_pct": 20.0})
    assert [r["SHARP_SERIES"] for r in processor.fetch("2026-11-04")] == ["hmi.sharp_720s"]
    assert asked == ["hmi.sharp_720s"]  # NRT isn't asked when definitive has regions.

    asked.clear()
    strict = HARPProcessor(nrt_fallback=False)
    monkeypatch.setattr(strict, "_query_sharp", lambda timestamp, email, series=None: asked.append(series) or pd.DataFrame())
    assert strict.fetch("2026-12-09") == [] and asked == ["hmi.sharp_720s"]


def test_near_real_time_quality_ignores_only_its_nrt_bit():
    processor = HARPProcessor()
    quality = pd.Series([0, 0x400, 0x1400, 0x10400, "bad"])

    assert processor._good_quality(quality, "hmi.sharp_720s_nrt").tolist() == [True, True, False, False, False]
    assert processor._good_quality(quality).tolist() == [True, False, False, False, False]
    df = pd.DataFrame({"T_REC": ["2026.12.04_00:00:00_TAI", "2026.12.03_23:48:00_TAI"], "QUALITY": [0x1400, 0x400]})
    assert processor._nearest_good_t_rec(df, datetime(2026, 12, 4)) is None
    assert (processor._nearest_good_t_rec(df, datetime(2026, 12, 4), series="hmi.sharp_720s_nrt")
            == "2026.12.03_23:48:00_TAI")


def test_query_sharp_asks_for_the_requested_series(monkeypatch):
    seen = {}

    class Client:
        def __init__(self, email):
            pass

        def query(self, ds, key):
            seen["ds"] = ds
            return pd.DataFrame()

    monkeypatch.setattr("helio_foxes.api.drms.Client", Client)
    HARPProcessor()._query_sharp(datetime(2026, 12, 9), None, series="hmi.sharp_720s_nrt")
    assert seen["ds"] == "hmi.sharp_720s_nrt[][2026.12.08_23:45:00_TAI/1800s]"


def test_near_real_time_regions_are_titled_in_the_plot():
    import matplotlib.pyplot as plt

    regions = [{"HARPNUM": 14283, "SHARP_SERIES": "hmi.sharp_720s_nrt",
                "top_pct": 25.0, "left_pct": 25.0, "width_pct": 50.0, "height_pct": 50.0}]
    result = Prediction(total_flux=2e-6, flux_map=np.full((4, 4), 1e-7), harp_contributions=regions)
    fig = result.plot_flux_map().figure
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    plt.close(fig)
    assert "Near-Real-Time HARPs by Predicted Flux" in titles


@pytest.mark.parametrize("timestamp", [
    "2023-08-01T00:00:00Z",
    "2023-08-01T00:00:00",
    "2023-07-31T20:00:00-04:00",
    datetime(2023, 7, 31, 20, tzinfo=timezone(timedelta(hours=-4))),
])
def test_fetch_accepts_aia_timestamp_formats(monkeypatch, timestamp):
    processor = HARPProcessor(email="test@example.com")
    seen = []

    def query(normalized, email, series=None):
        seen.append((normalized, email))
        return pd.DataFrame({"T_REC": ["2023.08.01_00:00:00_TAI"], "QUALITY": [0], "HARPNUM": [2]})

    monkeypatch.setattr(processor, "_query_sharp", query)
    monkeypatch.setattr(processor, "_bbox_to_pixel_fractions", lambda row: {"top_pct": 20.0})
    assert processor.fetch(timestamp)[0]["HARPNUM"] == 2
    assert seen == [(datetime(2023, 8, 1), "test@example.com")]


def test_bbox_projects_visible_region_and_clips_far_crop():
    processor = HARPProcessor()
    row = pd.Series({
        "T_REC": "2023.08.01_00:00:00_TAI", "RSUN_OBS": 945.497437,
        "LON_MIN": -31.169172, "LON_MAX": 14.767216,
        "LAT_MIN": 7.121964, "LAT_MAX": 27.821505,
    })
    box = processor._bbox_to_pixel_fractions(row)
    assert box is not None
    assert all(0 <= box[key] <= 100 for key in ("top_pct", "left_pct", "width_pct", "height_pct"))
    assert box["width_pct"] > 0 and box["height_pct"] > 0
    outside = row.copy()
    outside["RSUN_OBS"] = 10.0
    assert processor._bbox_to_pixel_fractions(outside) is None


def test_bbox_dense_edge_sampling_covers_near_limb_extremum():
    processor = HARPProcessor()
    row = pd.Series({
        "T_REC": "2024.06.06_12:00:00_TAI", "RSUN_OBS": 945.497437,
        "LON_MIN": -89.0, "LON_MAX": -75.0,
        "LAT_MIN": -20.0, "LAT_MAX": 20.0,
    })
    box = processor._bbox_to_pixel_fractions(row)
    assert box is not None
    assert box["left_pct"] < 6.3
    assert box["width_pct"] > 2.82


@pytest.mark.parametrize("expansion,expected,total_flux", [
    (0, {"top_pct": 25.0, "left_pct": 25.0, "width_pct": 50.0, "height_pct": 50.0}, 30e-9),
    (0.5, {"top_pct": 0.0, "left_pct": 0.0, "width_pct": 100.0, "height_pct": 100.0}, 120e-9),
    (100, {"top_pct": 0.0, "left_pct": 0.0, "width_pct": 100.0, "height_pct": 100.0}, 120e-9),
])
def test_bbox_expansion_clips_to_crop_and_changes_prediction_sums(monkeypatch, expansion, expected, total_flux):
    projected = SimpleNamespace(
        Tx=SimpleNamespace(to_value=lambda unit: np.array([-500.0, 500.0])),
        Ty=SimpleNamespace(to_value=lambda unit: np.array([-500.0, 500.0])),
    )
    monkeypatch.setattr(
        "helio_foxes.api.frames.HeliographicStonyhurst",
        lambda *args, **kwargs: SimpleNamespace(transform_to=lambda target: projected),
    )
    row = pd.Series({
        "T_REC": "2023.08.01_00:00:00_TAI", "RSUN_OBS": 1000,
        "LON_MIN": -1, "LON_MAX": 1, "LAT_MIN": -1, "LAT_MAX": 1,
    })
    box = HARPProcessor(resolution=4, padding_factor=0, bbox_expansion=expansion)._bbox_to_pixel_fractions(row)
    assert box == expected
    result = Prediction(
        total_flux=120e-9, flux_map=np.arange(16).reshape(4, 4) * 1e-9,
        harp_contributions=[{"HARPNUM": 1234, **box}],
    )
    assert result.harp_contributions[0]["total_flux"] == pytest.approx(total_flux)
    assert result.harp_contributions[0]["width_pct"] == expected["width_pct"]


@pytest.mark.parametrize("expansion", [-0.1, np.nan, np.inf])
def test_invalid_bbox_expansion_is_rejected(expansion):
    with pytest.raises(ValueError, match="bbox_expansion must be finite and nonnegative"):
        HARPProcessor(bbox_expansion=expansion)


def _projected_box(monkeypatch, tx, ty):
    """Make the heliographic projection return a box spanning ``tx`` and ``ty`` arcsec."""
    projected = SimpleNamespace(
        Tx=SimpleNamespace(to_value=lambda unit: np.array(tx, dtype=float)),
        Ty=SimpleNamespace(to_value=lambda unit: np.array(ty, dtype=float)),
    )
    monkeypatch.setattr(
        "helio_foxes.api.frames.HeliographicStonyhurst",
        lambda *args, **kwargs: SimpleNamespace(transform_to=lambda target: projected),
    )
    return pd.Series({"T_REC": "2023.08.01_00:00:00_TAI", "RSUN_OBS": 1000,
                      "LON_MIN": 0, "LON_MAX": 1, "LAT_MIN": 0, "LAT_MAX": 1})


def test_limb_height_extends_boxes_away_from_disk_centre(monkeypatch):
    # 100 px crop with no padding: 20 arcsec per pixel, disk radius 50 px.
    row = _projected_box(monkeypatch, [400, 500], [-50, 50])  # 70-75 px, centred 22.5 px west of centre.
    plain = HARPProcessor(resolution=100, padding_factor=0, limb_height=0)._bbox_to_pixel_fractions(row)
    limb = HARPProcessor(resolution=100, padding_factor=0, limb_height=0.1)._bbox_to_pixel_fractions(row)

    reach = 0.1 * (22.5 / 50) * 50  # Height times the projected distance from centre, in pixels.
    assert limb["left_pct"] == plain["left_pct"] and limb["top_pct"] == plain["top_pct"]
    assert limb["width_pct"] == pytest.approx(plain["width_pct"] + reach, abs=0.01)
    assert limb["height_pct"] == plain["height_pct"]


def test_limb_height_leaves_disk_centre_boxes_alone(monkeypatch):
    row = _projected_box(monkeypatch, [-100, 100], [-100, 100])
    assert (HARPProcessor(resolution=100, padding_factor=0, limb_height=0.1)._bbox_to_pixel_fractions(row)
            == HARPProcessor(resolution=100, padding_factor=0, limb_height=0)._bbox_to_pixel_fractions(row))


def test_limb_height_is_the_default_and_recorded(monkeypatch):
    import helio_foxes

    assert HARPProcessor().limb_height == 0.1
    monkeypatch.setattr(helio_foxes.AIAProcessor, "fetch", lambda self, t: np.zeros((7, 2, 2), dtype=np.float32))
    observation = helio_foxes.ObservationFetcher(resolution=2, include_harps=False, include_sxr=False).fetch("2023-08-01")
    assert observation.metadata.harp_limb_height == 0.1
    with pytest.raises(ValueError, match="limb_height must be finite and nonnegative"):
        HARPProcessor(limb_height=-1)


def test_archives_from_before_limb_height_load_as_zero(tmp_path):
    import json

    import helio_foxes

    observation = helio_foxes.Observation.from_array(np.zeros((7, 2, 2)), timestamp="2023-08-01")
    path = observation.save(tmp_path / "observation.npz")
    with np.load(path) as archive:
        payload = json.loads(archive["metadata"].item())
        data = archive["data"]
    del payload["metadata"]["harp_limb_height"]  # As files written before the setting existed.
    np.savez_compressed(path, metadata=np.asarray(json.dumps(payload)), data=data)
    assert helio_foxes.Observation.load(path).metadata.harp_limb_height == 0.0


def test_default_limb_height_reaches_the_crop_edge_at_the_limb(monkeypatch):
    # 100 px crop padded 0.1 R☉ past the limb: the limb is 45.5 px from centre, the edge 50 px.
    row = _projected_box(monkeypatch, [900, 1000], [-50, 50])  # A box ending at the west limb.
    plain = HARPProcessor(resolution=100, limb_height=0)._bbox_to_pixel_fractions(row)
    box = HARPProcessor(resolution=100)._bbox_to_pixel_fractions(row)

    assert plain["left_pct"] + plain["width_pct"] == pytest.approx(95.45, abs=0.01)  # The limb.
    assert box["left_pct"] + box["width_pct"] == pytest.approx(100, abs=0.5)  # Nearly the image edge.


def test_with_harp_boxes_redraws_from_jsoc_coordinates(monkeypatch):
    import helio_foxes

    row = _projected_box(monkeypatch, [400, 500], [-50, 50])
    region = {"HARPNUM": 7, **row.to_dict()}
    observation = helio_foxes.Observation(
        metadata=helio_foxes.api.ObservationMetadata("2023-08-01", (7, 100, 100), padding_factor=0),
        aia_data=np.zeros((7, 100, 100), dtype=np.float32), harp_regions=[region], sxr_data={"xrsb_flux": 1e-6},
    )
    redrawn = observation.with_harp_boxes(bbox_expansion=0.5, limb_height=0.1)
    expected = HARPProcessor(resolution=100, padding_factor=0, bbox_expansion=0.5,
                             limb_height=0.1)._bbox_to_pixel_fractions(row)

    assert {key: redrawn.harp_regions[0][key] for key in expected} == expected
    assert redrawn.harp_regions[0]["HARPNUM"] == 7 and redrawn.sxr_data == observation.sxr_data
    assert (redrawn.metadata.harp_bbox_expansion, redrawn.metadata.harp_limb_height) == (0.5, 0.1)
    kept = redrawn.with_harp_boxes(limb_height=0)  # Omitted settings keep the observation's own.
    assert (kept.metadata.harp_bbox_expansion, kept.metadata.harp_limb_height) == (0.5, 0.0)


def test_with_harp_boxes_needs_jsoc_coordinates():
    import helio_foxes

    by_hand = helio_foxes.Observation.from_array(
        np.zeros((7, 4, 4)), timestamp="2023-08-01",
        harp_regions=[{"HARPNUM": 1, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 50}],
    )
    with pytest.raises(ValueError, match="HARP 1 has no JSOC coordinates"):
        by_hand.with_harp_boxes(limb_height=0.1)
    with pytest.raises(ValueError, match="no HARP regions"):
        helio_foxes.Observation.from_array(np.zeros((7, 4, 4)), timestamp="2023-08-01").with_harp_boxes()
