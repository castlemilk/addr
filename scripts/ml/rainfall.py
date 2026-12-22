"""Build an offline snapshot of public Water Data Online observations.

Each date labels a 24-hour interval ending at 09:00 AEST. The provider
uses a fixed offset even in summer. No location or address is submitted.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path("data/observations/mooroolbark")
CACHE = ROOT / "waterml"
OUTPUT = ROOT / "rainfall.json"
HOST = "https://www.bom.gov.au/waterdata/services"
IDENTIFIER = "http://bom.gov.au/waterdata/services"
AEST = dt.timezone(dt.timedelta(hours=10))
DAY = dt.timedelta(days=1)
GAUGES = {
    "229249A": "Brushy Creek · Mooroolbark",
    "229672A": "Olinda Creek · Lillydale Lake",
    "229690A": "Olinda Creek · Mount Evelyn",
    "228369A": "Bungalook Creek · Fussell Road",
}
# Keep these fixed for reproducible examples. Adjacent years are fetched
# separately to keep every high-resolution response reasonably small.
PERIODS = [("2011-02-01", "2011-02-28"), ("2022-01-01", "2026-10-31")]
RAIN_SERIES = ("total", "rain", "level", "maximum")
FLOW_SERIES = ("discharge", "hourly", "daily")
SERIES = {
    "total": ("Rainfall", "Pat2_C_B_1_DailyTot09", "mm"),
    "rain": ("Rainfall", "Pat2_C_B_1", "mm"),
    "level": ("Water Course Level", "Pat3_C_B_1", "m"),
    "maximum": ("Water Course Level", "Pat3_C_B_1_DailyMax", "m"),
    "discharge": ("Water Course Discharge", "Pat4_C_B_1", "cumec"),
    "hourly": ("Water Course Discharge", "Pat4_C_B_1_HourlyMean", "cumec"),
    "daily": ("Water Course Discharge", "Pat4_C_B_1_DailyMean09", "cumec"),
}
TITLE = "{http://www.w3.org/1999/xlink}title"
HREF = "{http://www.w3.org/1999/xlink}href"


def years(periods=PERIODS):
    for start, stop in periods:
        day, last = dt.date.fromisoformat(start), dt.date.fromisoformat(stop)
        while day <= last:
            end = min(last, day.replace(month=12, day=31))
            yield day, end
            day = end + DAY


def request_url(operation, **params):
    query = {"service": "SOS", "version": "2.0", "datasource": "0", "request": operation, **params}
    return requests.Request("GET", HOST, params=query).prepare().url


def source_files(stations=GAUGES, periods=PERIODS, series_names=RAIN_SERIES):
    for station in stations:
        location = f"{IDENTIFIER}/stations/{station}"
        yield station, request_url("GetFeatureOfInterest", featureOfInterest=location)
        for start, end in years(periods):
            # Include both sides of each boundary. The query times are UTC.
            for series in series_names:
                parameter, procedure, _ = SERIES[series]
                # Sparse continuous flow needs a sample before the first
                # hour to check the provider's mean at the boundary.
                lead = 4 if series == "discharge" else 2
                window = f"{start - lead * DAY}T00:00:00Z/{end + DAY}T00:00:00Z"
                yield f"{station}-{start.year}-{series}", request_url(
                    "GetObservation",
                    featureOfInterest=location,
                    observedProperty=f"{IDENTIFIER}/parameters/{parameter}",
                    procedure=f"{IDENTIFIER}/tstypes/{procedure}",
                    temporalFilter=f"om:phenomenonTime,{window}",
                )


def write_file(target, data):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        try:
            f.write(data)
            f.close()
            os.replace(f.name, target)
        finally:
            Path(f.name).unlink(missing_ok=True)


def download(cache, sources=None):
    # One request at a time. Completed downloads are also used on resume.
    with requests.Session() as session:
        retries = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retries))
        for name, url in (source_files() if sources is None else sources):
            target = cache / f"{name}.xml.gz"
            if target.exists():
                continue
            print(f"Downloading {name}", flush=True)
            response = session.get(url, timeout=(15, 90))
            response.raise_for_status()
            raw = response.content
            tree = ET.fromstring(raw)
            if "-" not in name:
                if tree.findtext(".//{*}identifier") != f"{IDENTIFIER}/stations/{name}":
                    raise ValueError(f"Unexpected station in {name}")
            elif len(tree.findall(".//{*}MeasurementTimeseries")) != 1:
                raise ValueError(f"Expected one time series for {name}")
            write_file(target, gzip.compress(raw, mtime=0))


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read_source(cache, name, sources):
    raw = gzip.decompress((cache / f"{name}.xml.gz").read_bytes())
    tree = ET.fromstring(raw)
    sources[name]["sha256"] = hashlib.sha256(raw).hexdigest()
    generated = tree.findtext(".//{*}generationDate")
    if generated:
        sources[name]["generated"] = generated
    return tree


def station_details(cache, key, sources, stations=GAUGES):
    tree = read_source(cache, key, sources)
    point = tree.find(".//{*}pos")
    if (tree.findtext(".//{*}identifier") != f"{IDENTIFIER}/stations/{key}"
            or point is None or not point.get("srsName", "").endswith("/EPSG/0/4326")):
        raise ValueError(f"Unrecognised station metadata for {key}")
    lat, lon = map(float, point.text.split())
    if not (-37.86 < lat < -37.66 and 145.23 < lon < 145.42):
        raise ValueError(f"Station {key} is outside the study area")
    return {"id": key, "name": stations[key], "sourceName": tree.findtext(".//{*}name"), "lat": lat, "lon": lon}


def quality(element, default=None):
    flags = element.findall(".//{*}qualifier")
    if not flags:
        return default
    url = flags[0].get(HREF, "")
    code = url.rsplit("/", 1)[-1]
    if len(flags) != 1 or url != f"{IDENTIFIER}/qualifiers/{code}" or flags[0].get(TITLE, code) != code:
        raise ValueError("Ambiguous WaterML quality code")
    return int(code)


def points(tree, station, series):
    """Decode the WaterML defaults and per-point overrides, including nil values."""
    parameter, procedure, units = SERIES[series]
    times = tree.findall(".//{*}MeasurementTimeseries")
    expected = {"procedure": f"tstypes/{procedure}", "observedProperty": f"parameters/{parameter}",
                "featureOfInterest": f"stations/{station}"}
    if len(times) != 1 or any(
        [e.get(HREF) for e in tree.iterfind(f".//{{*}}{key}")] != [f"{IDENTIFIER}/{value}"]
        for key, value in expected.items()
    ):
        raise ValueError(f"Unexpected {station} {series} WaterML series")
    data = times[0]
    meta = data.find("{*}defaultPointMetadata")
    if meta is None or any(item.get("code") != units for item in data.iterfind(".//{*}uom")) or meta.find(".//{*}uom") is None:
        raise ValueError(f"Expected {units} at {station}")
    expected_type = {
        "rain": "Discontinuous", "level": "Continuous", "total": "ConstPrec", "maximum": "ConstSucc",
        "discharge": "Continuous", "hourly": "ConstSucc", "daily": "ConstPrec",
    }[series]

    def interval_types(element):
        return [e.get(HREF, "").rsplit("/", 1)[-1] for e in element.iterfind(".//{*}interpolationType")]

    if interval_types(meta) != [expected_type]:
        raise ValueError(f"Unexpected WaterML interval type at {station}")
    default = quality(meta)
    previous = None
    for point in data.iterfind(".//{*}MeasurementTVP"):
        stamp = dt.datetime.fromisoformat(point.findtext("{*}time"))
        if stamp.microsecond or stamp.utcoffset() != dt.timedelta(hours=10) or (previous and stamp <= previous):
            raise ValueError(f"Unexpected offset or unordered readings at {station} {stamp}")
        if series in ("total", "daily") and stamp.time() != dt.time(9):
            raise ValueError(f"Unexpected daily boundary at {station} {stamp}")
        if series == "hourly" and (stamp.minute or stamp.second):
            raise ValueError(f"Unexpected hourly boundary at {station} {stamp}")
        field = point.find("{*}value")
        if field is None:
            raise ValueError(f"Missing measurement field at {station} {stamp}")
        value = float(field.text) if field.text else None
        # WaterML can mark a nil gap as discontinuous even in a continuous
        # level series. A conflicting type on a numeric sample is ambiguous.
        if value is not None and (
            not math.isfinite(value)
            or field.get("{http://www.w3.org/2001/XMLSchema-instance}nil") in ("1", "true")
            or interval_types(point) not in ([], [expected_type])
        ):
            raise ValueError(f"Invalid measurement at {station} {stamp}")
        yield stamp, value, quality(point, default)
        previous = stamp


def interval(stamp):
    # The 09:00 observation completes the preceding hour and day. Do not put
    # an exact boundary reading in both windows or shift in daylight saving.
    end = (stamp + dt.timedelta(hours=15, microseconds=-1)).date()
    start = dt.datetime.combine(end - DAY, dt.time(9), AEST)
    elapsed = int((stamp - start).total_seconds())
    return end, (elapsed - 1) // 3600, elapsed


def rain_day(total, readings):
    """Keep the published daily result separate from the sum of interval amounts."""
    mm, flag = total
    amounts = [0.0] * 24
    rejected = 0
    for hour, value, code in readings:
        if code != 10 or value is None or value < 0:
            rejected += 1
        else:
            amounts[hour] += value
    measured = round(sum(amounts), 6) if readings and not rejected else None
    if mm is None:
        status = "missing"
    elif flag != 10:
        status = "quality"
    elif measured is None:
        status = "incomplete"
    elif mm != measured:
        status = "mismatch"
    else:
        status = "checked"
    return {
        "totalMm": mm, "quality": flag, "readingCount": len(readings), "rejected": rejected,
        "sumMm": measured, "status": status,
        "amounts": [round(x, 6) for x in amounts] if status == "checked" else [],
    }


def daily_records(first, last, totals, rainfall, levels):
    days = {}
    samples = {}
    for stamp, amount, flag in totals:
        samples[stamp.date()] = amount, flag
    readings = {}
    for stamp, amount, code in rainfall:
        date, hour, _ = interval(stamp)
        readings.setdefault(date, []).append((hour, amount, code))
    day = first
    while day <= last:
        item = rain_day(samples.get(day, (None, None)), readings.get(day, []))
        days[day.isoformat()] = {**item, "levels": [None] * 24, "omitted": 0}
        day += DAY
    for stamp, value, code in levels:
        date, hour, seconds = interval(stamp)
        item = days.get(date.isoformat())
        if item is None:
            continue
        # Heights are instantaneous, relative to the local gauge. Keep the
        # time of the highest sample per hour. Never fill an unobserved hour.
        if code != 10 or value is None:
            item["omitted"] += 1
            continue
        peak = item["levels"][hour]
        if not peak:
            item["levels"][hour] = [seconds, value, 1]
        else:
            peak[2] += 1
            if value > peak[1]:
                peak[:2] = [seconds, value]
    return days


def check_neighbours(stations):
    # Review a very small isolated total on a regionally wet day. This flag
    # is a local screening choice, independent of the supplier's quality code.
    for date in stations[0]["days"]:
        rows = [st["days"][date] for st in stations]
        if any(row["status"] != "checked" for row in rows):
            continue
        lowest, next_lowest = sorted(rows, key=lambda row: row["totalMm"])[:2]
        if next_lowest["totalMm"] - lowest["totalMm"] >= 50 and lowest["totalMm"] * 10 < next_lowest["totalMm"]:
            lowest["status"] = "review"


def write_archive(output, stations, sources):
    raw = encode({"periods": PERIODS, "stations": stations, "schema": 1})
    digest = hashlib.sha256(raw).hexdigest()
    manifest = {"sha256": digest, "files": sources}
    write_file(output, raw)
    write_file(output.with_suffix(".sources.json"), encode(manifest))
    print(f"{digest[:24]} · {len(stations)} gauges · {len(stations[0]['days'])} dates · {output}")


def build(cache=CACHE, output=OUTPUT):
    sources = {key: {"url": url} for key, url in source_files()}
    stations = []
    for key in GAUGES:
        station = station_details(cache, key, sources)
        days = {}
        for first, last in years():
            prefix = f"{key}-{first.year}"
            fields = {name: points(read_source(cache, f"{prefix}-{name}", sources), key, name)
                      for name in ("total", "rain", "level")}
            days.update(daily_records(first, last, fields["total"], fields["rain"], fields["level"]))
            # The independent check compares calendar-day maxima with the
            # observations. They are never substituted for a 09:00 window.
            read_source(cache, f"{prefix}-maximum", sources)
        stations.append({**station, "days": days})
    check_neighbours(stations)
    for sta in stations:
        print(sta["name"], Counter(row["status"] for row in sta["days"].values()))
    write_archive(output, stations, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing WaterML files from the public Bureau service.")
    args = parser.parse_args()
    if args.download:
        download(CACHE)
    build()


if __name__ == "__main__":
    main()
