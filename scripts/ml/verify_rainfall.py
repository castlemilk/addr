"""Audit archived WaterML offline and optionally compare each date with the local service."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

from .rainfall import CACHE, GAUGES, OUTPUT, PERIODS, source_files, years

WML = "{http://www.opengis.net/waterml/2.0}"
TITLE = "{http://www.w3.org/1999/xlink}title"
ZONE = timezone(timedelta(hours=10))


def read(files, name):
    raw = gzip.decompress((CACHE / (name + ".xml.gz")).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == files[name]["sha256"], name
    root = ET.fromstring(raw)
    assert root.findtext(".//" + WML + "generationDate") == files[name].get("generated"), name
    return root


class Series:
    """Independent index by absolute seconds. Read quality from the WaterML title."""

    def __init__(self, tree):
        self.times = []
        self.samples = []
        meta = tree.find(".//" + WML + "defaultPointMetadata")
        default = meta.find(".//" + WML + "qualifier")
        for point in tree.iter(WML + "MeasurementTVP"):
            when = datetime.fromisoformat(point.findtext(WML + "time"))
            assert when.utcoffset() == timedelta(hours=10) and when.microsecond == 0
            stamp = int(when.timestamp())
            assert not self.times or stamp > self.times[-1], when
            value = point.findtext(WML + "value")
            flag = point.find(".//" + WML + "qualifier")
            if flag is None:
                flag = default
            self.times.append(stamp)
            self.samples.append((stamp, Decimal(value) if value else None, int(flag.get(TITLE)) if flag is not None else None))

    def between(self, start, end):
        return self.samples[bisect_right(self.times, start):bisect_right(self.times, end)]

    def boundary(self, stamp):
        i = bisect_left(self.times, stamp)
        if i == 0 or i == len(self.times):
            return None
        left, right = self.samples[i-1:i+1]
        if not accepted(left) or not accepted(right):
            return None
        return left[1] + (right[1] - left[1]) * Decimal(stamp-left[0]) / (right[0]-left[0])


def accepted(row):
    return row[1] is not None and row[2] == 10


def calendar_check(level, stamp, expected, counts):
    # The separate DailyMax has ConstSucc semantics. Test [midnight, midnight]
    # including both endpoints. Check a linearly interpolated boundary only
    # when a raw maximum cannot explain the daily figure. This independent
    # diagnostic must never feed the hourly graph or the property calculation.
    first = bisect_left(level.times, stamp)
    last = bisect_right(level.times, stamp+86400)
    rows = level.samples[first:last]
    if not accepted(expected) or not rows or not all(map(accepted, rows)):
        counts["excluded"] += 1
        return
    high = max(x[1] for x in rows)
    if high == expected[1]:
        counts["raw"] += 1
        return
    boundaries = [level.boundary(stamp), level.boundary(stamp+86400)]
    if None in boundaries:
        counts["unbracketed"] += 1
        return
    assert abs(max(high, *boundaries) - expected[1]) <= Decimal("0.0005"), (expected, high, boundaries)
    counts["boundary"] += 1


def check_rain_day(row, end, total, rain):
    start = end - 86400
    _, published, flag = total
    assert row["quality"] == flag and row["totalMm"] == (float(published) if published is not None else None)
    readings = rain.between(start, end)
    failed = sum(not accepted(sample) or sample[1] < 0 for sample in readings)
    assert len(readings) == row["readingCount"] and failed == row["rejected"]
    measured = sum(x[1] for x in readings) if readings and not failed else None
    assert row["sumMm"] == (float(measured) if measured is not None else None)
    if accepted(total) and published == measured:
        assert row["status"] in ("checked", "review")
        hourly = [float(sum(x[1] for x in rain.between(t, t+3600))) for t in range(start, end, 3600)]
        assert row["amounts"] == hourly
    else:
        assert not row["amounts"]
        expected = "missing" if published is None else "quality" if flag != 10 else "incomplete" if measured is None else "mismatch"
        assert row["status"] == expected


def check_day(row, end, total, rain, level):
    check_rain_day(row, end, total, rain)
    start = end - 86400
    assert row["omitted"] == sum(not accepted(x) for x in level.between(start, end))
    assert len(row["levels"]) == 24
    for index, peak in enumerate(row["levels"]):
        t = start+index*3600
        good = list(filter(accepted, level.between(t, t+3600)))
        if good:
            when, height, _ = max(good, key=lambda reading: reading[1])
            assert peak == [when-start, float(height), len(good)], (index, peak, when, height)
        else:
            assert peak is None


def check_service(stations, dates, version):
    # One local request per date covers all four stations. Rotate the detailed
    # chart across instruments and addresses so nearest and selected can differ.
    from .verify_property_api import get

    ids = list(stations)
    hours = 0
    for index, date in enumerate(dates):
        key = "29790" if index % 2 else "28374"
        selected = ids[index % len(ids)]
        params = urlencode({"date": date, "gauge": selected, "version": version})
        response = get(f"/properties/{key}/rainfall?{params}")
        assert response["version"] == version and response["date"] == date and response["gauge"] == selected
        assert sorted(s["id"] for s in response["gauges"]) == sorted(ids)
        start = datetime.fromisoformat(date + "T09:00:00+10:00") - timedelta(days=1)
        assert response["start"] == start.isoformat() and response["end"] == (start + timedelta(days=1)).isoformat()
        for station in response["gauges"]:
            gauge = station["id"]
            row = stations[gauge]["days"][date]
            actual = station["day"]
            assert all(actual.get(k) == v for k, v in row.items() if k not in ("amounts", "levels")), (gauge, date)
            samples = [item for item in row["levels"] if item]
            high = max(samples, key=lambda point: point[1], default=None)
            assert actual["levelSamples"] == sum(item[2] for item in samples)
            assert actual.get("highM") == (high[1] if high else None)
            assert actual.get("highAt") == ((start + timedelta(seconds=high[0])).isoformat() if high else None)
            eligible = row["status"] == "checked"
            cumulative = [round(sum(row["amounts"][:n]), 6) for n in range(1, 25)] if eligible else []
            assert station["cumulativeMm"] == cumulative, (gauge, date)
            hours += len(cumulative)
            if gauge != selected:
                continue
            assert len(response["hours"]) == 24
            for h, detail in enumerate(response["hours"], 1):
                assert detail["hour"] == h and detail["end"] == (start + timedelta(hours=h)).isoformat()
                assert detail.get("rainRecord") == (f"{gauge}:{date}:{h}:{version}" if eligible else None)
                peak = row["levels"][h-1]
                assert detail.get("highM") == (peak[1] if peak else None)
                if eligible:
                    assert detail["throughMm"] == cumulative[h-1] and detail["rainMm"] == row["amounts"][h-1]
                    assert abs(detail["grossL"] - response["lotM2"] * cumulative[h-1]) < 1e-6
                else:
                    assert detail.get("grossL") is None
    print(len(dates), "dates and", hours, "checked station hours matched the local API.")


def verify(live=False):
    raw = OUTPUT.read_bytes()
    archive = json.loads(raw)
    sources = json.loads(OUTPUT.with_suffix(".sources.json").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == sources["sha256"]
    files = sources["files"]
    assert {key: file["url"] for key, file in files.items()} == dict(source_files())
    assert archive["schema"] == 1 and archive["periods"] == list(map(list, PERIODS))
    stations = {s["id"]: s for s in archive["stations"]}
    assert len(archive["stations"]) == len(GAUGES) and stations.keys() == GAUGES.keys()
    counts, maxima = Counter(), Counter()
    for key, station in stations.items():
        point = read(files, key)
        assert tuple(map(float, point.findtext(".//{*}pos").split())) == (station["lat"], station["lon"])
        assert point.findtext(".//{*}identifier").endswith("/stations/" + key)
        assert point.findtext(".//{*}name") == station["sourceName"] and station["name"] == GAUGES[key]
        dates = []
        for first, last in years():
            series = {name: Series(read(files, f"{key}-{first.year}-{name}")) for name in ("rain", "total", "level", "maximum")}
            totals = {sample[0]: sample for sample in series["total"].samples}
            highs = {sample[0]: sample for sample in series["maximum"].samples}
            for i in range((last-first).days+1):
                day = first+timedelta(days=i)
                dates.append(day.isoformat())
                midnight = int(datetime.combine(day, time.min, ZONE).timestamp())
                end = midnight+9*3600
                row = station["days"][day.isoformat()]
                check_day(row, end, totals.get(end, (end, None, None)), series["rain"], series["level"])
                calendar_check(series["level"], midnight, highs.get(midnight, (midnight, None, None)), maxima)
                counts[row["status"]] += 1
        assert list(station["days"]) == dates
        print(station["name"], len(dates), "days", flush=True)
    for day in dates:
        rows = [s["days"][day] for s in stations.values()]
        for item in rows:
            others = [x for x in rows if x is not item]
            review = item["status"] in ("review", "checked") and all(
                x["status"] in ("review", "checked") and x["totalMm"] >= item["totalMm"]+50
                and x["totalMm"] > item["totalMm"]*10 for x in others
            )
            assert (item["status"] == "review") == review, (day, item)
    brushy = stations["229249A"]["days"]
    # VICSES, Mooroolbark Local Flood Guide, February 2011 historical peak.
    assert brushy["2011-02-05"]["levels"][-1][:2] == [83880, 2.87]
    assert brushy["2022-10-26"]["amounts"][7] == 41.8
    assert brushy["2022-10-26"]["levels"][7][:2] == [28800, 3.109]
    assert maxima["raw"] > 0 and counts["checked"] > 0
    print(len(files), "verified files.", sum(counts.values()), "gauge days.", dict(counts))
    print("Separate calendar maxima (never used as observations)", dict(maxima), flush=True)
    if live:
        check_service(stations, dates, sources["sha256"][:24])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also compare every date with the local property service.")
    verify(parser.parse_args().live)
