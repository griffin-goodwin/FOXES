import argparse
import logging
import os
import shutil
import sys
import threading
import time
from datetime import timedelta, datetime
from multiprocessing.pool import ThreadPool
from http.client import IncompleteRead
from urllib import request
from pathlib import Path


import drms
import numpy as np
import pandas as pd
from astropy.io import fits
from sunpy.io._fits import header_to_fits
from sunpy.util import MetaDict
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting.config import load_config
from data._timestamps import timestamp_filename

_JSOC_CONNECTION_LIMIT = threading.Semaphore(6)


def aia_fits_filename(timestamp):
    """Name a raw AIA FITS file for the requested timestamp."""
    return timestamp_filename(timestamp.isoformat('T', timespec='seconds'), '.fits')


class SDODownloader:
    """
    Class to download SDO data from JSOC.

    Args:
        base_path (str): Path to the directory where the downloaded data should be stored.
        email (str): Email address for JSOC registration.
        wavelengths (list): List of wavelengths to download.
        n_workers (int): Number of worker threads for parallel download.
        tolerance (int): Hard half-width, in seconds, of the search window around the
            requested timestamp. Only frames within [t-tolerance, t+tolerance] are
            ever considered; the nearest quality-0 frame per wavelength is selected.
            A wavelength with no frame in that window is reported missing rather than
            substituting an unrelated image far from the peak. Default 120s.
        timeout (int): Per-file HTTP download timeout in seconds.
    """
    def __init__(self, base_path, email=None,
                 wavelengths=('94', '131', '171', '193', '211', '304', '335'),
                 n_workers=4, tolerance=120, timeout=120):
        self.ds_path = base_path
        self.wavelengths = [str(wl) for wl in wavelengths]
        self.n_workers = n_workers
        self.tolerance = tolerance
        self.timeout = timeout
        for wl in self.wavelengths:
            os.makedirs(os.path.join(base_path, wl), exist_ok=True)
        self.drms_client = drms.Client(email=email)
        self._keys_cache = None

    # ------------------------------------------------------------------ helpers

    def _keys_str(self):
        """Comma-joined keyword list for the EUV series, fetched once and cached.

        The keyword set is identical for every record, so querying it per-timestamp
        (as the old code did) was a wasted JSOC round-trip on every download.
        """
        if self._keys_cache is None:
            self._keys_cache = ','.join(self.drms_client.keys('aia.lev1_euv_12s'))
        return self._keys_cache

    def _query_window(self, date, half_seconds):
        """Query all wavelengths over [date-half, date+half] in a single JSOC call.

        Returns the (header, segment) DataFrames as produced by drms.
        """
        start = date - timedelta(seconds=half_seconds)
        dur = 2 * half_seconds
        ds = 'aia.lev1_euv_12s[%sZ/%ds@12s][%s]{image}' % (
            start.isoformat('_', timespec='seconds'), dur, ','.join(self.wavelengths))
        return self.drms_client.query(ds, key=self._keys_str(), seg='image')

    def _select_nearest(self, header, segment, date, wavelengths=None):
        """Pick the nearest quality-0 frame per wavelength from a query result.

        Returns a list of pandas Series (one per wavelength that had any frame),
        each carrying all queried keywords plus '_seg' (the segment path) and
        '_diff' (time offset from `date`). Wavelengths with no rows are skipped.
        """
        wavelengths = wavelengths if wavelengths is not None else self.wavelengths
        if len(header) == 0:
            return []
        header = header.copy()
        header['_seg'] = segment['image'].values
        # DATE__OBS occasionally carries 'MISSING' or a seconds=60 artifact; clean both.
        date_str = (header['DATE__OBS'].astype(str)
                    .str.replace('MISSING', '', regex=False)
                    .str.replace('60', '59', regex=False))
        obs = pd.to_datetime(date_str, errors='coerce', utc=True).dt.tz_localize(None)
        header['_diff'] = (obs - date).abs()

        # QUALITY comes back from JSOC as a numeric keyword, but drms occasionally
        # yields it as object/string dtype — compare on the coerced numeric value
        # so a dtype quirk can't silently make every frame look "not quality-0"
        # (which would fall through to accepting whatever frame is closest,
        # calibration/dark frames included).
        quality_numeric = pd.to_numeric(header['QUALITY'], errors='coerce')

        rows = []
        for wl in wavelengths:
            mask = header['WAVELNTH'] == int(wl)
            sub = header[mask]
            if len(sub) == 0:
                continue
            good = sub[(quality_numeric[mask] == 0) | quality_numeric[mask].isna()]
            if len(good) > 0:
                sub = good
            else:
                logging.warning('No quality-0 frame for wl=%s near %s — using closest available'
                                % (wl, date.isoformat()))
            rows.append(sub.sort_values('_diff').iloc[0])
        return rows

    def _fetch_rows(self, date):
        """Resolve the nearest valid frame per wavelength within +-tolerance of `date`.

        The query window is bounded by `self.tolerance`, so a frame far from the
        peak can never be returned: a wavelength with no frame in the window is
        reported missing (recorded downstream) rather than backfilled with an
        unrelated image. This is deliberate for flare work — a frame hours from
        the peak is scientifically wrong, not a usable substitute.
        """
        header, segment = self._query_window(date, self.tolerance)
        rows = self._select_nearest(header, segment, date)
        have = {int(r['WAVELNTH']) for r in rows}
        missing = [wl for wl in self.wavelengths if int(wl) not in have]
        if missing:
            logging.warning('%s: no frame within +-%ds for wavelengths %s — reported missing'
                            % (date.isoformat(), self.tolerance, missing))
        return rows

    # ------------------------------------------------------------------ download

    def download(self, sample):
        """
        Download a single segment from JSOC to a FITS file (atomic, with retries).

        Args:
            sample (tuple): (header dict, segment path, time).

        Returns:
            str: Path to the downloaded file.
        """
        header, segment, t = sample
        tmp_path = None
        try:
            dir = os.path.join(self.ds_path, '%d' % header['WAVELNTH'])
            map_path = os.path.join(dir, aia_fits_filename(t))
            if os.path.exists(map_path):
                return map_path
            if not segment or pd.isna(segment):
                logging.error('Segment path is null for %s — data may not be in JSOC cache'
                              % header.get('DATE__OBS'))
                raise ValueError('Null segment path for %s' % header.get('DATE__OBS'))
            url = 'http://jsoc.stanford.edu' + segment
            logging.info('Downloading: %s' % url)

            # Download to a temp file so a crash/partial transfer never leaves a
            # truncated .fits that the resume logic would mistake for "done".
            tmp_path = map_path + '.part'
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    req = request.Request(
                        url, headers={'User-Agent': 'Mozilla/5.0 (compatible; SDO-Downloader/1.0)'})
                    with _JSOC_CONNECTION_LIMIT:
                        with request.urlopen(req, timeout=self.timeout) as resp, open(tmp_path, 'wb') as f:
                            shutil.copyfileobj(resp, f)
                    break
                except (OSError, IncompleteRead) as e:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                    if attempt < max_retries - 1:
                        wait_time = 2 ** attempt  # Exponential backoff: 1, 2, 4 seconds
                        logging.warning('Download attempt %d failed for %s: %s' % (attempt + 1, url, e))
                        logging.warning('Retrying in %d seconds...' % wait_time)
                        time.sleep(wait_time)
                        continue
                    logging.error('All download attempts failed for %s: %s' % (url, e))
                    raise

            # FITS keys are at most 8 characters, so JSOC's DATE__OBS is kept as DATE_OBS.
            header['DATE_OBS'] = header.pop('DATE__OBS')
            header = header_to_fits(MetaDict(header))

            with fits.open(tmp_path) as f:
                data = f[1].data
                hdr = f[1].header.copy()
            for k, v in header.items():
                if pd.isna(v):
                    continue
                hdr[k] = v
            fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data=data, header=hdr)]).writeto(
                tmp_path, overwrite=True, output_verify='silentfix')

            os.replace(tmp_path, map_path)
            return map_path
        except Exception as ex:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
            logging.info('Download failed: %s (requeue)' % header.get('DATE__OBS'))
            logging.info(ex)
            raise ex

    def downloadDate(self, date):
        """
        Download the data for the given date.

        Args:
            date (datetime): The date for which the data should be downloaded.

        Returns:
            list: List of paths to the downloaded files.
        """
        id = date.isoformat()
        logging.info('Start download: %s' % id)

        rows = self._fetch_rows(date)
        if not rows:
            logging.warning('No frames found for %s' % id)
            return

        queue = [(r.drop(['_seg', '_diff']).to_dict(), r['_seg'], date) for r in rows]

        # Downloads are I/O bound (urlretrieve); threads avoid per-timestamp
        # process-pool spawn overhead and share the cached keyword list.
        with ThreadPool(self.n_workers) as p:
            p.map(self.download, queue)

        time.sleep(.1)  # be gentle with the server
        logging.info('Finished: %s' % id)

    def iter_download_range(self, dates, *, on_error="raise", progress=False):
        """Resolve a requested UTC grid with one JSOC record/segment query.

        ``dates`` contains increasing naive UTC datetimes. Query native 12s
        records over the padded span so nearest-frame selection retains the
        single-date tolerance even when the requested cadence is unaligned.
        Only selected files are downloaded, one timestamp at a time. The
        separate series-key discovery is cached. Caller owns file cleanup.
        ``progress=True`` shows a tqdm bar for requested timestamps, counting
        skipped attempts as well. The bar waits at zero during the bulk query.
        """
        dates = list(dates)
        if on_error not in {"raise", "skip"}:
            raise ValueError("on_error must be 'raise' or 'skip'")
        if not dates:
            return
        if any(right <= left for left, right in zip(dates, dates[1:])):
            raise ValueError("dates must be strictly increasing")
        start = dates[0] - timedelta(seconds=self.tolerance)
        # Include the final tolerance boundary despite JSOC duration endpoints.
        duration = int(np.ceil((dates[-1] - start).total_seconds() + self.tolerance)) + 12
        selector = 'aia.lev1_euv_12s[%sZ/%ds@12s][%s]{image}' % (
            start.isoformat('_', timespec='microseconds'), duration, ','.join(self.wavelengths))
        with tqdm(total=len(dates), desc="Querying JSOC", unit="observation", disable=not progress) as bar:
            header, segment = self.drms_client.query(selector, key=self._keys_str(), seg='image')
            times = pd.to_datetime(header['DATE__OBS'], errors='coerce', utc=True).dt.tz_localize(None)
            bar.set_description("AIA observations")
            with ThreadPool(self.n_workers) as pool:
                for date in dates:
                    try:
                        mask = (times - date).abs() <= timedelta(seconds=self.tolerance)
                        rows = self._select_nearest(header.loc[mask], segment.loc[mask], date)
                        have = {int(row['WAVELNTH']) for row in rows}
                        missing = [wl for wl in self.wavelengths if int(wl) not in have]
                        if missing:
                            raise FileNotFoundError(
                                f"AIA frames missing within {self.tolerance}s of {date} UTC for wavelengths {missing}")
                        queue = [(row.drop(['_seg', '_diff']).to_dict(), row['_seg'], date) for row in rows]
                        paths = pool.map(self.download, queue)
                    except Exception as exc:
                        if on_error == "raise":
                            raise
                        logging.warning("Skipping AIA download at %s: %s", date, exc)
                        bar.update(1)
                    else:
                        # Caller preprocessing/prediction time is included in the
                        # ETA because the iterator resumes after consuming a sample.
                        try:
                            yield date, paths
                        finally:
                            bar.update(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download SDO data from JSOC with quality check and fallback')
    parser.add_argument('--config', type=str, default=str(Path(__file__).with_name('sdo_download_config.yaml')),
                        help='Path to sdo_download_config.yaml')
    args = parser.parse_args()

    config = load_config(args.config)

    download_dir = config['download_dir']
    wavelengths = config['wavelengths']
    cadence = config['cadence']

    downloader = SDODownloader(
        base_path=download_dir, email=config['email'], wavelengths=wavelengths,
    )
    start_date_datetime = datetime.strptime(config['start_date'], "%Y-%m-%d %H:%M:%S")
    end_date_datetime = datetime.strptime(config['end_date'], "%Y-%m-%d %H:%M:%S")

    #Skip over dates that already exist in the download directory
    for d in [start_date_datetime + i * timedelta(minutes=cadence) for i in
              range((end_date_datetime - start_date_datetime) // timedelta(minutes=cadence))]:
        #make sure the file exists in all wavelengths directories
        for wl in wavelengths:
            if not os.path.exists(os.path.join(
                download_dir,
                str(wl),
                aia_fits_filename(d)
            )):
                break
        else:
            logging.info(f"Skipping {d.isoformat()} because it already exists in the download directory")
            continue
        downloader.downloadDate(d)
