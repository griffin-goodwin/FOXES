"""Exercise the packaged calibration through ITI with no network or home cache."""

import hashlib
import os
from datetime import datetime
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from data import aia_calibration
from data.convert_aia import AIAStackDataset
from download.download_sdo import SDODownloader
from itipy.data import editor as iti_editor


@pytest.fixture
def offline_home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    def no_download(*args, **kwargs):
        pytest.fail("Calibration must not attempt a download")

    monkeypatch.setattr(iti_editor.request, "urlretrieve", no_download)
    return tmp_path


def test_bundled_snapshot_integrity(offline_home):
    resource = files("data").joinpath("calibration").joinpath("sdo_autocal_table.csv")
    assert hashlib.sha256(resource.read_bytes()).hexdigest() == (
        "7467f9fb65c2448237312d3973583351774bd2f2ac1da9eb564b0cfc75993fa3"
    )
    table = aia_calibration.get_auto_calibration_table()
    assert table.shape == (589, 8)
    assert table.DATE.min() == pd.Timestamp("2010-05-15 00:01:06.184")
    assert table.DATE.max() == pd.Timestamp("2020-07-08 00:01:09.184")
    assert not (offline_home / ".iti").exists()


def test_download_preserves_tile_compressed_fits_pixels(tmp_path, monkeypatch):
    image = np.linspace(0.5, 12.5, 256, dtype=np.float32).reshape(16, 16)
    source = BytesIO()
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(image, tile_shape=(8, 8))]).writeto(source)
    payload = source.getvalue()
    with fits.open(BytesIO(payload)) as compressed:
        expected = compressed[1].data.copy()

    monkeypatch.setattr("download.download_sdo.request.urlopen", lambda *args, **kwargs: BytesIO(payload))
    downloader = SDODownloader(tmp_path, wavelengths=[94])
    header = {"WAVELNTH": 94, "DATE__OBS": "2023-08-01T00:00:00", "QUALITY": 0}
    output = downloader.download((header, "/offline.fits", datetime(2023, 8, 1)))
    expected_name = "2023-08-01T000000.fits" if os.name == "nt" else "2023-08-01T00:00:00.fits"
    assert Path(output).name == expected_name
    assert not Path(output + ".part").exists()

    with fits.open(output) as restored:
        np.testing.assert_array_equal(restored[1].data, expected)
        assert restored[1].header["WAVELNTH"] == 94


def test_existing_cache_is_preferred_and_left_untouched(offline_home):
    expected = aia_calibration.get_auto_calibration_table().head(2).copy()
    expected["0094"] *= 2
    cache = offline_home / ".iti" / "sdo_autocal_table.csv"
    cache.parent.mkdir()
    expected.to_csv(cache)
    original = cache.read_bytes()

    pd.testing.assert_frame_equal(aia_calibration.get_auto_calibration_table(), expected)
    assert cache.read_bytes() == original


@pytest.mark.parametrize("invalid", ["empty", "html", "channel", "date", "zero", "nan", "index", "float_index"])
def test_invalid_cache_falls_back_without_overwriting(offline_home, caplog, invalid):
    expected = aia_calibration.get_auto_calibration_table()
    cache = offline_home / ".iti" / "sdo_autocal_table.csv"
    cache.parent.mkdir()
    broken = expected.head(2).copy()
    if invalid == "empty":
        cache.touch()
    elif invalid == "html":
        cache.write_text("<html>Server unavailable</html>")
    else:
        if invalid == "channel":
            broken = broken.drop(columns="0304")
        elif invalid == "date":
            broken["DATE"] = "invalid date"
        elif invalid == "zero":
            broken.loc[0, "0094"] = 0
        elif invalid == "nan":
            broken.loc[0, "0094"] = np.nan
        elif invalid == "index":
            broken.index = [3, 4]
        elif invalid == "float_index":
            broken.index = [0.0, 1.0]
        broken.to_csv(cache)
    original = cache.read_bytes()

    pd.testing.assert_frame_equal(aia_calibration.get_auto_calibration_table(), expected)
    assert cache.read_bytes() == original
    assert "using packaged table" in caplog.text


def test_unreadable_cache_uses_bundled_table(offline_home):
    # A directory at the cache filename also raises OSError when running as root.
    (offline_home / ".iti" / "sdo_autocal_table.csv").mkdir(parents=True)
    assert len(aia_calibration.get_auto_calibration_table()) == 589


def test_stacker_uses_packaged_table_offline(offline_home, monkeypatch):
    wavelengths = [94, 131, 171, 193, 211, 304, 335]
    stack = AIAStackDataset(data=[[] for _ in wavelengths], wavelengths=wavelengths, resolution=8)
    expected = aia_calibration.get_auto_calibration_table()
    corrected = []
    monkeypatch.setattr(iti_editor, "Map", lambda data, meta: SimpleNamespace(data=data, meta=meta))
    for dataset, wavelength in zip(stack.data_sets, wavelengths):
        prep = next(editor for editor in dataset.editors if isinstance(editor, iti_editor.AIAPrepEditor))
        pd.testing.assert_frame_equal(prep.table, expected)
        # ITI must retain nearest-endpoint behavior for data after the snapshot.
        s_map = SimpleNamespace(data=np.full((2, 2), 100.0),
                                date=SimpleNamespace(datetime=pd.Timestamp("2023-08-01").to_pydatetime()),
                                meta={"wavelnth": wavelength, "exptime": 2.0})
        corrected.append(prep.call(s_map).data)
        np.testing.assert_allclose(corrected[-1], 50.0 / expected.iloc[-1][f"{wavelength:04}"])
    assert len(corrected) == 7
    assert not (offline_home / ".iti").exists()


# Degradation experiments: extend the table past its last row.

def _decaying_table(rates, *, start="2016-01-06", end="2020-01-01"):
    """Weekly table where each channel follows 0.5 * exp(rate * years-before-end)."""
    dates = pd.date_range(start, end, freq="7D")
    years = (dates - dates[-1]).total_seconds().to_numpy() / (365.25 * 86400)
    table = pd.DataFrame({ch: 0.5 * np.exp(rate * years) for ch, rate in zip(aia_calibration._CHANNELS, rates)})
    table.insert(0, "DATE", dates)
    return table


def test_fit_recovers_each_channel_rate():
    rates = [-0.1, -0.05, 0.0, -0.2, -0.01, -0.3, 0.04]
    fitted = aia_calibration.fit_degradation_rates(_decaying_table(rates), fit_years=2)
    np.testing.assert_allclose(fitted[aia_calibration._CHANNELS], rates, atol=1e-12)


def test_extrapolation_continues_trends_and_keeps_original_rows(tmp_path):
    rates = [-0.1, -0.05, 0.0, -0.2, -0.01, -0.3, -0.02]
    table = _decaying_table(rates)
    extended = aia_calibration.extrapolate_calibration_table(table, until="2022-01-01", fit_years=2)

    pd.testing.assert_frame_equal(extended.iloc[:len(table)], table)
    new = extended.iloc[len(table):]
    assert (new["DATE"].diff().dropna() == pd.Timedelta("7D")).all()
    assert new["DATE"].iloc[0] == table["DATE"].iloc[-1] + pd.Timedelta("7D")
    assert pd.Timestamp("2022-01-01") <= new["DATE"].iloc[-1] < pd.Timestamp("2022-01-08")
    years = (new["DATE"] - table["DATE"].iloc[-1]).dt.total_seconds().to_numpy() / (365.25 * 86400)
    for ch, rate in zip(aia_calibration._CHANNELS, rates):
        np.testing.assert_allclose(new[ch], 0.5 * np.exp(rate * years), rtol=1e-9)
    # The result is a valid ITI table that survives a CSV round trip.
    extended.to_csv(tmp_path / "extended.csv")
    pd.testing.assert_frame_equal(aia_calibration._read_table(tmp_path / "extended.csv"), extended,
                                  check_dtype=False, check_index_type=False)


def test_rising_channels_are_held_unless_recovery_is_allowed():
    rates = [0.05, -0.05, 0.0, -0.1, 0.0, 0.0, 0.0]
    table = _decaying_table(rates)
    held = aia_calibration.extrapolate_calibration_table(table, until="2021-01-01")
    np.testing.assert_allclose(held["0094"].iloc[len(table):], table["0094"].iloc[-1])
    assert (held["0131"].iloc[len(table):] < table["0131"].iloc[-1]).all()

    rising = aia_calibration.extrapolate_calibration_table(table, until="2021-01-01", allow_recovery=True)
    assert (rising["0094"].iloc[len(table):] > table["0094"].iloc[-1]).all()


def test_rate_scale_scales_the_extrapolated_degradation():
    table = _decaying_table([-0.1] * 7)
    single = aia_calibration.extrapolate_calibration_table(table, until="2021-01-01")
    double = aia_calibration.extrapolate_calibration_table(table, until="2021-01-01", rate_scale=2)
    flat = aia_calibration.extrapolate_calibration_table(table, until="2021-01-01", rate_scale=0)
    n = len(table)
    np.testing.assert_allclose(np.log(double["0094"].iloc[n:] / 0.5), 2 * np.log(single["0094"].iloc[n:] / 0.5))
    np.testing.assert_allclose(flat[aia_calibration._CHANNELS].iloc[n:], 0.5)


def test_until_before_table_end_leaves_table_unchanged():
    table = _decaying_table([-0.1] * 7)
    pd.testing.assert_frame_equal(
        aia_calibration.extrapolate_calibration_table(table, until="2019-01-01"), table)


def test_packaged_extension_covers_2026(offline_home):
    table = aia_calibration.get_auto_calibration_table()
    extended = aia_calibration.extrapolate_calibration_table(table)
    assert extended["DATE"].iloc[-1] >= pd.Timestamp("2026-12-31")
    # Default settings only ever add degradation correction.
    assert (extended[aia_calibration._CHANNELS].iloc[len(table):] <= table[aia_calibration._CHANNELS].iloc[-1]).all().all()


def test_use_calibration_table_applies_inside_block_and_restores(offline_home, monkeypatch):
    wavelengths = [94, 131, 171, 193, 211, 304, 335]
    packaged = aia_calibration.get_auto_calibration_table()
    extended = aia_calibration.extrapolate_calibration_table(packaged)
    monkeypatch.setattr(iti_editor, "Map", lambda data, meta: SimpleNamespace(data=data, meta=meta))

    def prep_editors():
        stack = AIAStackDataset(data=[[] for _ in wavelengths], wavelengths=wavelengths, resolution=8)
        return [next(e for e in ds.editors if isinstance(e, iti_editor.AIAPrepEditor)) for ds in stack.data_sets]

    when = pd.Timestamp("2024-10-03T12:00")
    row = extended.loc[(extended["DATE"] - when).abs().idxmin()]
    with aia_calibration.use_calibration_table(extended):
        for prep, wavelength in zip(prep_editors(), wavelengths):
            pd.testing.assert_frame_equal(prep.table, extended)
            s_map = SimpleNamespace(data=np.full((2, 2), 100.0), date=SimpleNamespace(datetime=when.to_pydatetime()),
                                    meta={"wavelnth": wavelength, "exptime": 2.0})
            np.testing.assert_allclose(prep.call(s_map).data, 50.0 / row[f"{wavelength:04}"])

    for prep in prep_editors():
        pd.testing.assert_frame_equal(prep.table, packaged)

    with pytest.raises(RuntimeError), aia_calibration.use_calibration_table(extended):
        raise RuntimeError("fetch failed")
    pd.testing.assert_frame_equal(prep_editors()[0].table, packaged)
    assert not (offline_home / ".iti").exists()
