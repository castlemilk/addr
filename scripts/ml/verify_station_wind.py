"""Check every hour against NOAA's fixed-width publication and recompute API results.

The two representations come from the same observations. Agreement checks
conversion and aggregation, not conditions at a property.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
from collections import Counter
from statistics import mean
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import requests

from .rainfall import write_file
from .station_wind import CACHE, OUTPUT, read_source

NOAA = "https://www.ncei.noaa.gov/pub/data/noaa"
ZONE = ZoneInfo("Australia/Melbourne")
AEST = dt.timezone(dt.timedelta(hours=10))
PERIODS = (("2011-02-01", "2011-02-28"), ("2020-01-01", "2025-08-24"))


def windows():
    # Enumerate end dates on the gauge clock. Compare the converted local times
    # with the stored calendar without using the installer's period offsets.
    for first, last in PERIODS:
        end = dt.datetime.fromisoformat(first).replace(hour=9, tzinfo=AEST)
        while end.date().isoformat() <= last:
            yield end
            end += dt.timedelta(days=1)


SCHEDULE = sorted({end - dt.timedelta(hours=i) for end in windows() for i in range(25)})
INDEX = {t: i for i, t in enumerate(SCHEDULE)}
MELBOURNE = [t.astimezone(ZONE) for t in SCHEDULE]
MONTHS = {"summer": (12, 1, 2), "autumn": (3, 4, 5), "winter": (6, 7, 8), "spring": (9, 10, 11)}


def decode(line):
    # ISD positions are one based. Read the quality flags separately from the values.
    angle, speed, air = int(line[60:63]), int(line[65:69]), int(line[87:92])
    if line[92] != "1" or air == 9999:
        air = None
    if line[63:65] == "9C" and line[69] == "1" and speed == 0 and angle == 999:
        return [None, 0, air]
    if line[63:65] != "1N" or line[69] != "1" or not (0 < speed <= 900 and 0 < angle <= 360):
        return [None, None, air]
    return [0 if angle == 360 else angle, speed, air]


def fixed_hours(session, station, download):
    sid = station["id"]
    assert [s["year"] for s in station["sources"]] == [2011, *range(2019, 2026)]
    observed = {}
    coordinates, historical = Counter(), Counter()
    for source in station["sources"]:
        year = source["year"]
        file = CACHE / f"{sid[:6]}-{sid[6:]}-{year}.gz"
        payload = read_source(session, file, f"{NOAA}/{year}/{file.name}", download)
        original = CACHE / f"aws-{year}-{sid}.csv"
        assert hashlib.sha256(original.read_bytes()).hexdigest() == source["sha256"]
        assert source["url"] == f"https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{sid}.csv"
        lines = gzip.decompress(payload).decode("ascii").splitlines()
        with original.open(encoding="utf8") as handle:
            for line, row in zip(lines, csv.DictReader(handle), strict=True):
                assert line[4:15] == row["STATION"] == sid and line[41:46] == "FM-12"
                stamp = dt.datetime.fromisoformat(row["DATE"]).replace(tzinfo=dt.UTC)
                header = (int(line[28:34]), int(line[34:41]), int(line[46:51]))
                if year != 2011:
                    coordinates[header] += 1
                elif stamp in INDEX:
                    historical[header] += 1
                assert stamp.strftime("%Y%m%d%H%M") == line[15:27] and stamp not in observed
                assert row["WND"].replace(",", "") == line[60:70]
                assert row["TMP"].replace(",", "") == line[87:93]
                observed[stamp] = decode(line)
        if not file.exists():
            write_file(file, payload)
    # Only February is used in 2011. Ferny Creek had a different site before March.
    february = {
        "94872099999": (-37883, 145333, 561),
        "95867099999": (-37867, 145250, 90),
        "95874099999": (-37733, 145100, 66),
    }
    assert set(historical) == {february[sid]}
    # Modern ISD records for each station have two distinct header positions. Both must
    # be accounted for, including the rarer one matching the Bureau GPS metadata.
    location = station["location"]
    gps = (round(station["lat"] * 1000), round(station["lon"] * 1000), round(station["elevationM"]))
    listed = (round(location["csvLat"] * 1000), round(location["csvLon"] * 1000), location["csvElevationM"])
    assert set(coordinates) == {gps, listed}
    print(f"{station['name']} · {sum(historical.values()):,} early reports · "
          f"{coordinates[gps]:,} GPS headers · {coordinates[listed]:,} catalogue headers")
    # UTC keys preserve distinct observations during Melbourne's repeated autumn hour.
    native = [observed.get(t) for t in SCHEDULE]
    assert station["hours"] == native
    print(f"{station['name']} · {len(observed):,} matching source reports · {native.count(None):,} missing local hours")
    return native


def expected(station, hours, indices, threshold):
    counts = Counter()
    bearings, air = {}, []
    bands = ("under10", "from10", "from20", "from30")
    for i in indices:
        if hours[i] is None:
            counts["missing"] += 1
            continue
        angle, speed, temp = hours[i]
        if speed is None:
            counts["rejected"] += 1
        elif threshold is not None and temp is None:
            counts["missingAir"] += 1
        elif threshold is not None and temp < threshold * 10:
            counts["belowMinimum"] += 1
        else:
            counts["count"] += 1
            if temp is not None:
                air.append(temp / 10)
            if not speed:
                counts["calm"] += 1
                bearings[i] = None
                continue
            direction = 45 * round(angle / 45) % 360
            kmh = (speed / 10) * 3.6
            counts[direction, bands[sum(kmh >= v for v in (10, 20, 30))]] += 1
            bearings[i] = direction
    for key in ("count", "calm", "missing", "rejected", "missingAir", "belowMinimum"):
        assert station[key] == counts[key], (station["id"], key, counts[key])
    if air:
        actual = station["air"]
        assert actual["count"] == len(air) and math.isclose(actual["meanC"], mean(air), abs_tol=1e-12)
        assert (min(air), max(air)) == (actual["lowC"], actual["highC"])
    else:
        assert not station.get("air")
    assert len(station["sectors"]) == 8
    for j, sector in enumerate(station["sectors"]):
        assert sector["bearing"] == j * 45
        assert all(sector[k] == counts[j * 45, k] for k in bands)
        assert sector["count"] == sum(sector[k] for k in bands)
    return bearings


def check_api(records, version):
    from .verify_property_api import get

    endpoint = "/properties/28756/station-wind?"
    queries = [{}, {"minAirC": 30, "hour": 15}, {"minAirC": 55}, {"minAirC": -0.5, "hour": 0}]
    queries += [{"year": y} for y in range(2020, 2025)]
    queries += [{"hour": h, "season": s} for s in MONTHS for h in (2, 9, 15)]
    queries += [{"hour": h} for h in range(24)]
    for params in queries:
        result = get(endpoint + urlencode({**params, "version": version}))
        assert result["version"] == version and result["timeZone"] == ZONE.key
        assert all(result[k] == v for k, v in params.items())
        indices = [i for i, t in enumerate(MELBOURNE)
                   if 2020 <= t.year <= 2024 and t.year == params.get("year", t.year) and t.hour == params.get("hour", t.hour)
                   and t.month in MONTHS.get(params.get("season"), range(1, 13))]
        assert result["scheduled"] == len(indices)
        wind = {s["id"]: expected(s, records[s["id"]], indices, params.get("minAirC")) for s in result["stations"]}
        assert wind.keys() == records.keys() and len(result["pairs"]) == 3
        for pair in result["pairs"]:
            a, b = wind[pair["stationA"]], wind[pair["stationB"]]
            common = a.keys() & b.keys()
            angles = [abs(a[k] - b[k]) for k in common if a[k] is not None and b[k] is not None]
            assert pair["both"] == len(common) and pair["bothDirectional"] == len(angles)
            assert pair["bothCalm"] == sum(a[k] is None and b[k] is None for k in common)
            assert pair["sameSector"] == angles.count(0) and pair["oppositeSector"] == angles.count(180)
    print(f"Matched {len(queries)} selections, including all 24 clock hours, local seasons, DST and hot samples")


def check_gauge_days(records, version):
    """Compare every supported gauge date, including days outside the separate rainfall archive."""
    from .verify_property_api import get

    states, overlap = Counter(), Counter()
    for end in windows():
        date = end.date().isoformat()
        has_gauge = end.year == 2011 or end.year >= 2022
        query = f"/properties/28374/station-wind?rainDate={date}&version={version}"
        data = get(query)
        timeline = data["timeline"]
        assert len(timeline) == 25 and data["scheduled"] == 24 and data["rainDate"] == date
        assert [(p["first"], p["last"]) for p in data["rainPeriods"]] == list(PERIODS)
        years = sorted({(end - dt.timedelta(hours=i)).astimezone(dt.UTC).year for i in (0, 24)})
        for station in data["stations"]:
            assert [s["year"] for s in station["sources"]] == years
            inferred = end.year == 2011 and station["id"] == "94872099999"
            assert bool(station["location"].get("inferred")) is inferred
            if inferred:
                assert station["location"]["bureauId"] == "086372"
                assert (station["lat"], station["lon"], station["elevationM"]) == (-37.8775, 145.3364, 561)
        indices = []
        for step, point in enumerate(timeline):
            at = end + dt.timedelta(hours=step - 24)
            i = INDEX[at]
            indices.append(i)
            assert point["step"] == step and point["gaugeTime"] == at.isoformat()
            assert point["localTime"] == at.astimezone(ZONE).isoformat()
            assert {s["stationId"] for s in point["readings"]} == records.keys()
            for reading in point["readings"]:
                sample = records[reading["stationId"]][i]
                wind, rate, air = sample or (None, None, None)
                status = "missing" if sample is None else "rejected" if rate is None else "directional" if rate else "calm"
                assert reading["status"] == status and reading.get("fromDegrees") == wind
                assert reading.get("speedKmh") == (None if rate is None else rate * 36 / 100)
                assert reading.get("airC") == (None if air is None else air / 10)
                if step:
                    states[status] += 1
                    if has_gauge:
                        overlap[status] += 1
        for station in data["stations"]:
            expected(station, records[station["id"]], indices[1:], None)
    assert sum(states.values()) == 24 * 2091 * len(records)
    assert sum(overlap.values()) == 24 * 1360 * len(records)
    print(f"Checked 2,091 full gauge days with both clocks and 25 boundary times · endpoints {dict(states)}")
    print(f"On 1,360 dates shared with the rain archive · endpoints {dict(overlap)}")


def verify(download=False, live=False):
    raw = OUTPUT.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == OUTPUT.with_suffix(".sha256").read_text().strip()
    data = json.loads(raw)
    assert data["schema"] == 2 and len(SCHEDULE) == 50186
    assert [(p["first"], p["last"], p["offset"]) for p in data["periods"]] == [
        ("2011-02-01", "2011-02-28", 0), ("2020-01-01", "2025-08-24", 673),
    ]
    assert data["first"] == "2020-01-01" and data["last"] == "2024-12-31"
    assert data["calendar"] == [int(t.strftime("%Y%m%d%H")) for t in MELBOURNE]
    with requests.Session() as session:
        records = {s["id"]: fixed_hours(session, s, download) for s in data["stations"]}
    assert set(records) == {"94872099999", "95867099999", "95874099999"}
    if live:
        check_api(records, digest[:24])
        check_gauge_days(records, digest[:24])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    verify(args.download, args.live)
