"""Build the five-year sample and gauge-day observations from NOAA Global Hourly.

Request only fixed station IDs and years. One slot per UTC hour keeps missing
reports distinct from calm winds and both copies of a repeated Melbourne hour.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import re
from typing import NamedTuple
from zoneinfo import ZoneInfo

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .rainfall import ROOT, encode, write_file

CACHE = ROOT / "wind" / "source"
OUTPUT = CACHE.parent / "wind.json"
HOST = "https://noaa-global-hourly-pds.s3.amazonaws.com"
LOCAL = ZoneInfo("Australia/Melbourne")
START = dt.datetime(2020, 1, 1, tzinfo=LOCAL).astimezone(dt.UTC)
END = dt.datetime(2025, 1, 1, tzinfo=LOCAL).astimezone(dt.UTC)
HOUR = dt.timedelta(hours=1)
SLOTS = (END - START) // HOUR
# Gauge dates end at 09:00 fixed UTC+10. Pack only the February 2011 example
# and modern coverage. The last ISD files end at 2025-08-25 07:00 AEST.
GAUGE_PERIODS = (("2011-02-01", "2011-02-28"), ("2020-01-01", "2025-08-24"))
AEST = dt.timezone(10 * HOUR)
METADATA = "https://www.bom.gov.au/clim_data/cdio/metadata/pdf/siteinfo"


class Station(NamedTuple):
    name: str
    source_name: str
    bureau_id: str
    lat: float
    lon: float
    elevation: float


# Bureau of Meteorology, station information pp. 1–2 (28 July 2026).
# Match by WMO number, the first five digits of the ISD station ID.
# GPS positions differ from the coarse coordinates on the Global Hourly CSVs.
STATIONS = {
    "94872099999": Station("Ferny Creek", "FERNY CREEK, AS", "086266", -37.8748, 145.3497, 512.9),
    "95867099999": Station("Scoresby", "SCORESBY RESEARCH INSTITUTE, AS", "086104", -37.8710, 145.2561, 80.0),
    "95874099999": Station("Viewbank", "VIEWBANK ARPNSA, AS", "086068", -37.7408, 145.0972, 66.1),
}


def read_source(session, file, url, download):
    if file.exists():
        return file.read_bytes()
    if not download:
        raise FileNotFoundError(f"Missing {file}. Use --download to retrieve public files.")
    print(f"Downloading {file.name}", flush=True)
    response = session.get(url, timeout=(12, 60))
    response.raise_for_status()
    return response.content


def wind(value):
    """Direction from true north, speed in tenths of m/s. Omit suspect or ambiguous pairs."""
    if value == "999,9,C,0000,1":
        return None, 0
    match = re.fullmatch(r"([0-9]{3}),1,N,([0-9]{4}),1", value)
    if match:
        direction, speed = map(int, match.groups())
        if 1 <= direction <= 360 and 0 < speed <= 900:
            return direction % 360, speed
    return None, None


def temperature(value):
    if re.fullmatch(r"[+-][0-9]{4},1", value) and -932 <= (air := int(value[:5])) <= 618:
        return air
    return None


def gauge_calendar():
    """A shared opening observation and 24 hourly endpoints per reporting day."""
    periods, times = [], []
    for first, last in GAUGE_PERIODS:
        opening = dt.datetime.fromisoformat(first + "T09:00").replace(tzinfo=AEST) - dt.timedelta(days=1)
        closing = dt.datetime.fromisoformat(last + "T09:00").replace(tzinfo=AEST)
        periods.append({"first": first, "last": last, "offset": len(times)})
        start = opening.astimezone(dt.UTC)
        times.extend(start + i * HOUR for i in range((closing - opening) // HOUR + 1))
    return periods, times


def index_rows(raw, station, year, observations):
    metadata = set()
    first = last = None
    for row in csv.DictReader(io.StringIO(raw.decode("utf8"))):
        if row["STATION"] != station or row["NAME"] != STATIONS[station].source_name or row["REPORT_TYPE"] != "FM-12":
            raise ValueError(f"Unexpected station or report in {station} {year}")
        lat, lon, elevation = (float(row[key]) for key in ("LATITUDE", "LONGITUDE", "ELEVATION"))
        if not (-38 < lat < -37.5 and 145 < lon < 145.5 and 0 < elevation < 1000):
            raise ValueError(f"Unexpected station position for {station} {year}")
        metadata.add((lat, lon, elevation))
        stamp = dt.datetime.fromisoformat(row["DATE"])
        if stamp.tzinfo or stamp.year != year or stamp.minute or stamp.second or stamp.microsecond:
            raise ValueError(f"Expected whole UTC hour in {station} {year}")
        stamp = stamp.replace(tzinfo=dt.UTC)
        if last and stamp <= last:
            raise ValueError(f"Repeated or out-of-order hour in {station} {year}")
        first, last = first or stamp, stamp
        observations[stamp] = (*wind(row["WND"]), temperature(row["TMP"]))
    # Reject a truncated source file, including the final partial year.
    end = min(dt.date(year, 12, 31), dt.date.fromisoformat(GAUGE_PERIODS[-1][1]))
    if len(metadata) != 1 or first.month != 1 or last.date() < end - dt.timedelta(days=1):
        raise ValueError(f"Station moved or file incomplete for {station} {year}")
    return metadata.pop()


def recording_site(station, coordinates):
    """Keep the original ISD identity. Resolve the Bureau location separately for each period."""
    info = STATIONS[station]
    lat, lon, elevation = coordinates
    location = {
        "bureauId": info.bureau_id, "compiled": "2026-07-28",
        "url": f"{METADATA}/IDCJMD0040.{info.bureau_id}.SiteInfo.pdf",
        "csvLat": lat, "csvLon": lon, "csvElevationM": elevation, "inferred": False,
    }
    site = {"name": info.name, "lat": info.lat, "lon": info.lon, "elevationM": info.elevation, "location": location}
    # The Bureau opened 086266 on 16 March 2011. The 224 earlier reports in
    # our February window have fixed-width header -37.883, 145.333, 561 m.
    # The previous site is inferred from these headers and the Bureau dates.
    history = []
    if station == "94872099999":
        history.append({
            "first": "2011-02-01", "last": "2011-02-28", "name": "Dunns Hill",
            "lat": -37.8775, "lon": 145.3364, "elevationM": 561.0,
            "location": {
                **location, "bureauId": "086372", "compiled": "", "inferred": True,
                "url": "https://www.bom.gov.au/clim_data/cdio/tables/pdf/windrose/IDCJCM0021.086372.9amJan.pdf",
                "note": "The newer Ferny Creek station opened in March 2011. The older site matches the dates, "
                        "approximate coordinates and 561 m elevation in the NOAA record.",
            },
        })
    elif station == "95867099999":
        history.append({
            **site, "first": "2011-02-01", "last": "2011-02-28",
            "location": {**location, "note": "The February 2011 NOAA headers list 90 m. "
                         "The Bureau record and NOAA annual CSV list 80 m. The display uses the Bureau elevation."},
        })
    return {**site, "history": history}


def read_station(session, cache, station, download, times):
    info = STATIONS[station]
    observations = {}
    sources = []
    positions = set()
    for year in sorted({t.year for t in times}):
        file = cache / f"aws-{year}-{station}.csv"
        url = f"{HOST}/{year}/{station}.csv"
        raw = read_source(session, file, url, download)
        positions.add(index_rows(raw, station, year, observations))
        if not file.exists():
            write_file(file, raw)
        sources.append({"year": year, "url": url, "sha256": hashlib.sha256(raw).hexdigest()})
    if len(positions) != 1:
        raise ValueError(f"Position changed within the study for {station}")
    lat, lon, elevation = positions.pop()
    # All three Global Hourly locations agree within one arcminute of the GPS location.
    if max(abs(lat - info.lat), abs(lon - info.lon)) > 1 / 60 + 1e-6:
        raise ValueError(f"Unresolved location difference for {station}")
    return {
        "id": station, "sourceName": info.source_name,
        **recording_site(station, (lat, lon, elevation)),
        "sources": sources, "hours": [observations.get(t) for t in times],
    }


def build(cache=CACHE, output=OUTPUT, download=False):
    periods, times = gauge_calendar()
    with requests.Session() as session:
        retries = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retries))
        stations = [read_station(session, cache, station, download, times) for station in STATIONS]
    raw = encode({
        "schema": 2, "timeZone": LOCAL.key, "periods": periods,
        "first": START.astimezone(LOCAL).date().isoformat(), "last": (END - HOUR).astimezone(LOCAL).date().isoformat(),
        "calendar": [int(t.astimezone(LOCAL).strftime("%Y%m%d%H")) for t in times], "stations": stations,
    })
    digest = hashlib.sha256(raw).hexdigest()
    write_file(output, raw)
    write_file(output.with_suffix(".sha256"), (digest + "\n").encode())
    print(f"{digest[:24]} · {len(stations)} stations · {len(times):,} slots each, {SLOTS:,} in the wind rose · {output}")
    for station in stations:
        reports = [row for row in station["hours"] if row is not None]
        checked = [row for row in reports if row[1] is not None]
        calm = sum(row[1] == 0 for row in checked)
        print(f"{station['name']} · {len(checked) - calm:,} directions · {calm:,} calm · "
              f"{len(times) - len(reports):,} missing · {len(reports) - len(checked):,} unusable wind pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Get missing public station files")
    build(download=parser.parse_args().download)
