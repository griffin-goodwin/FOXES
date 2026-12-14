"""Catalogue and availability lookups the FOXES API doesn't cover.

These answer questions about what data exists rather than running the model:
NOAA SWPC flare events (through the HEK), the newest complete AIA record, and
the newest published HARP sweep. They talk to JSOC and the HEK directly.
"""

from __future__ import annotations

import functools
import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from ..api import AIAProcessor

if TYPE_CHECKING:
    import drms

logger = logging.getLogger(__name__)

#: Newest-AIA search: step back a day at a time, for up to ten days. JSOC's
#: level-1 publication lag varies and can be several days.
LATEST_AIA_STEP = timedelta(days=1)
LATEST_AIA_LOOKBACK = timedelta(days=10)
# A day-wide window only needs a sparse sample to show data exists, and only
# these keywords, or JSOC can run out of memory answering the query.
_AIA_PROBE_CADENCE = "60m"
_AIA_PROBE_KEYS = "WAVELNTH,QUALITY,DATE__OBS"

_SHARP_SERIES = "hmi.sharp_720s"
#: How JSOC writes a record time (T_REC), for both AIA and HARP queries.
_T_REC_FORMAT = "%Y.%m.%d_%H:%M:%S"


# ---------------------------------------------------------------------------
# Flares (find_flares)
#
# NOAA SWPC's flare list, searched through the HEK with sunpy's Fido. The HEK
# also lists automated detections of the same flares, so only rows from SWPC
# (frm_name == "SWPC") are kept. A failed search raises
# FlareCatalogueUnavailable instead of returning [], so an outage can't pass
# for a quiet range.
# ---------------------------------------------------------------------------


class FlareCatalogueUnavailable(RuntimeError):
    """The HEK, which serves NOAA SWPC's flare list, couldn't be searched."""


def flare_events(start: datetime, end: datetime) -> list[dict[str, Any]]:
    """NOAA SWPC flare events between two UTC datetimes, by peak time.

    Each event is ``{start_time, peak_time, end_time, goes_class, noaa_ar}``
    with ISO-8601 UTC times and ``noaa_ar`` set to ``None`` when SWPC
    assigned no region. The HEK also lists detections from automated
    modules; only SWPC's own edited list is kept, so each flare appears once.

    Raises
    ------
    FlareCatalogueUnavailable
        If the HEK can't be searched. ``Fido`` reports a failed search in
        ``result.errors`` rather than raising, and returns no rows, so
        without this an outage would look like a range with no flares.
    """
    from sunpy.net import Fido
    from sunpy.net import attrs as a
    from sunpy.net.hek import attrs as hek_attrs  # The same classes as a.hek.*, visible to type checkers.

    try:
        result = Fido.search(
            a.Time(_naive(start).isoformat(), _naive(end).isoformat()),
            hek_attrs.EventType("FL"),
        )
        errors = list(getattr(result, "errors", None) or [])
        table = result["hek"] if len(result) and not errors else None
    except Exception as exc:
        raise FlareCatalogueUnavailable(_describe(exc)) from exc
    if errors:
        raise FlareCatalogueUnavailable("; ".join(_describe(error) for error in errors))
    if table is None or len(table) == 0 or "frm_name" not in table.colnames:
        return []

    events = []
    for row in table:
        try:
            if str(row["frm_name"]) != "SWPC" or not str(row["fl_goescls"]).strip():
                continue
            noaa_ar = int(row["ar_noaanum"])
            events.append({
                "start_time": row["event_starttime"].to_datetime().isoformat(),
                "peak_time": row["event_peaktime"].to_datetime().isoformat(),
                "end_time": row["event_endtime"].to_datetime().isoformat(),
                "goes_class": str(row["fl_goescls"]).strip(),
                "noaa_ar": noaa_ar or None,  # SWPC uses 0 for "no region".
            })
        except Exception as exc:
            logger.warning("Skipping unreadable HEK flare row: %s", exc)
    return sorted(events, key=lambda event: event["peak_time"])


# ---------------------------------------------------------------------------
# What JSOC has published
#
# Header-only JSOC queries (nothing is downloaded):
#
# - latest_aia_time: what "latest" means as a time. JSOC publishes AIA
#   level-1 data days late, so this steps back a day at a time until one has
#   good frames in all seven FOXES channels.
# - latest_harp_time: how far the definitive HARP series reaches. predict_flux
#   uses it to explain an empty region list: "not published yet" rather than
#   "quiet Sun".
# ---------------------------------------------------------------------------


def latest_aia_time(email: str | None, *, now: datetime | None = None) -> datetime:
    """The newest day with a complete AIA record, as a UTC datetime.

    Steps back from the start of today's UTC date (so repeated calls on one
    day agree) until a day has a quality-0 frame in all seven FOXES channels.
    Only headers are queried; nothing is downloaded.

    Raises
    ------
    RuntimeError
        If no complete record turns up within :data:`LATEST_AIA_LOOKBACK`.
    """
    client = _drms_client(email)
    cursor = _naive(now or datetime.now(timezone.utc)).replace(hour=0, minute=0, second=0, microsecond=0)
    earliest = cursor - LATEST_AIA_LOOKBACK
    half = LATEST_AIA_STEP / 2
    channels = ",".join(str(w) for w in AIAProcessor.WAVELENGTHS)
    while cursor >= earliest:
        start = (cursor - half).strftime(_T_REC_FORMAT)
        window = f"{start}Z/{int(LATEST_AIA_STEP.total_seconds())}s@{_AIA_PROBE_CADENCE}"
        header = client.query(f"aia.lev1_euv_12s[{window}][{channels}]", key=_AIA_PROBE_KEYS)
        if _has_every_channel(header):
            return cursor.replace(tzinfo=timezone.utc)
        cursor -= LATEST_AIA_STEP
    raise RuntimeError(f"No complete AIA record in the {LATEST_AIA_LOOKBACK.days} days before {cursor:%Y-%m-%d}")


def latest_harp_time(email: str | None) -> datetime:
    """When JSOC's newest published HARP sweep was taken, as a UTC datetime.

    HARP publication can lag AIA and GOES by weeks, so an empty region list
    may mean "not published yet" rather than a quiet Sun.
    """
    # With only key= (no seg or link), drms returns a single DataFrame.
    header = cast(pd.DataFrame, _drms_client(email).query(f"{_SHARP_SERIES}[][$]", key="T_REC"))
    if header.empty:
        raise RuntimeError(f"JSOC returned no records for {_SHARP_SERIES}")
    t_rec = str(header["T_REC"].iloc[0]).replace("_TAI", "")
    return datetime.strptime(t_rec, _T_REC_FORMAT).replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# JSOC emails
#
# JSOC only exports data to registered emails. When the server asks the user
# for one, it checks the answer here before keeping it, so a typo doesn't
# break every download until the server restarts.
# ---------------------------------------------------------------------------


def jsoc_email_registered(email: str) -> bool | None:
    """Whether JSOC has ``email`` registered for data exports; ``None`` if JSOC couldn't be asked."""
    import drms

    try:
        return bool(drms.Client().check_email(email))
    except Exception as exc:  # Only a check: if the email is wrong, the download says so.
        logger.warning("Could not check the email with JSOC: %s", _describe(exc))
        return None


# Helpers.


@functools.lru_cache(maxsize=4)
def _drms_client(email: str | None) -> drms.Client:
    """A ``drms.Client`` for ``email``, kept for reuse: making one checks the email with JSOC."""
    import drms

    return drms.Client(email=email)


def _describe(error: object) -> str:
    """``ConnectionResetError: [Errno 54] Connection reset by peer``, or the text alone if it has no type."""
    return f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)


def _has_every_channel(header: Any) -> bool:
    if header is None or len(header) == 0:
        return False
    quality = pd.to_numeric(header["QUALITY"], errors="coerce")
    good = pd.to_numeric(header.loc[quality == 0, "WAVELNTH"], errors="coerce")
    return set(AIAProcessor.WAVELENGTHS) <= set(good.dropna().astype(int))


def _naive(value: datetime) -> datetime:
    """A UTC datetime without its timezone, as JSOC and the HEK expect."""
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc)
    return value.replace(tzinfo=None)
