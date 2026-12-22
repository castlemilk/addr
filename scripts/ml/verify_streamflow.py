"""Check WaterML intervals with decimal arithmetic, independent of the archive builder."""

from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, time, timedelta
from decimal import Decimal
from itertools import pairwise
from urllib.parse import urlencode

from . import rainfall, streamflow
from .verify_rainfall import ZONE, Series, accepted, read

EPSILON = Decimal("0.001")


def mean_between(series, stamp):
    """Trapezoids from the two bounding readings and all interior samples."""
    end = stamp + 3600
    first = bisect_right(series.times, stamp) - 1
    last = bisect_left(series.times, end)
    if first < 0 or last >= len(series.times):
        return None
    observations = series.samples[first:last+1]
    if not all(accepted(v) and v[1] >= 0 for v in observations):
        return None
    volume = Decimal(0)
    for (a, x, _), (b, y, _) in pairwise(observations):
        lo, hi = max(stamp, a), min(end, b)
        initial = x + (y-x) * (lo-a) / (b-a)
        final = y - (y-x) * (b-hi) / (b-a)
        volume += (initial + final) * (hi-lo) / 2
    return volume / 3600


def check(expected, published, reference, counts):
    _, value, flag = published
    if value is None:
        status = "missing"
    elif flag != 10 or value < 0:
        status = "quality"
    elif reference is None:
        status = "incomplete"
    elif abs(value-reference) > EPSILON:
        status = "mismatch"
    else:
        status = "checked"
    assert expected["quality"] == flag and expected["status"] == status, (published, reference, expected)
    assert expected["meanM3s"] == (float(value) if status == "checked" else None), (published, expected)
    counts[status] += 1
    return value if status == "checked" else None


def check_api(gauge, day, chart, start, version, files):
    from .verify_property_api import get

    query = urlencode({"date": day, "gauge": gauge})
    data = get(f"/properties/28374/rainfall?{query}")
    assert data["gauge"] == gauge and data["date"] == day
    summary = data["flow"]
    assert summary["version"] == version and not summary["highs"] and summary.get("checkedDays") is None
    assert summary["sources"] == [{"series": k, **files[f"{gauge}-{day[:4]}-{k}"]} for k in rainfall.FLOW_SERIES]
    assert all(summary[key] == value for key, value in chart.items() if key != "hours")
    for index, row in enumerate(data["hours"]):
        tick = datetime.fromtimestamp(start + index*3600, ZONE)
        assert row["flow"] == {"start": tick.isoformat(), **chart["hours"][index]}, (day, gauge, index)
        assert row["end"] == (tick + timedelta(hours=1)).isoformat() and row["hour"] == index+1
    assert len(data["hours"]) == 24


def verify(live=False):
    raw = streamflow.OUTPUT.read_bytes()
    archive = json.loads(raw)
    manifest = json.loads(streamflow.OUTPUT.with_suffix(".sources.json").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256"]
    files = manifest["files"]
    assert {key: data["url"] for key, data in files.items()} == dict(streamflow.sources())
    assert archive["schema"] == 1 and archive["periods"] == list(map(list, rainfall.PERIODS))
    assert [s["id"] for s in archive["stations"]] == list(rainfall.GAUGES)
    hours, days = Counter(), Counter()
    for station in archive["stations"]:
        gauge = station["id"]
        point = read(files, gauge)
        assert tuple(map(float, point.findtext(".//{*}pos").split())) == (station["lat"], station["lon"])
        assert point.findtext(".//{*}identifier").endswith("/stations/" + gauge)
        assert point.findtext(".//{*}name") == station["sourceName"]
        dates = []
        for first, last in rainfall.years():
            series = {k: Series(read(files, f"{gauge}-{first.year}-{k}")) for k in rainfall.FLOW_SERIES}
            hourly = {row[0]: row for row in series["hourly"].samples}
            daily = {row[0]: row for row in series["daily"].samples}
            for offset in range((last-first).days+1):
                day = first + timedelta(days=offset)
                dates.append(day.isoformat())
                end = int(datetime.combine(day, time(9), ZONE).timestamp())
                chart = station["days"][day.isoformat()]
                assert len(chart["hours"]) == 24
                values = []
                for expected, stamp in zip(chart["hours"], range(end-86400, end, 3600), strict=True):
                    mean = mean_between(series["discharge"], stamp)
                    value = check(expected, hourly.get(stamp, (stamp, None, None)), mean, hours)
                    if value is not None:
                        values.append(value)
                assert chart["checkedHours"] == len(values)
                reference = sum(values) / 24 if len(values) == 24 else None
                check(chart, daily.get(end, (end, None, None)), reference, days)
                if live:
                    check_api(gauge, day.isoformat(), chart, end-86400, manifest["sha256"][:24], files)
        assert list(station["days"]) == dates
        print(station["name"], len(dates), "reporting days", flush=True)
    print(len(files), "verified files.", sum(hours.values()), "hours.", dict(hours))
    print(sum(days.values()), "days.", dict(days))
    if live:
        print("Every hourly and daily flow result matched the local API.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also compare each station-day with the local property API.")
    verify(parser.parse_args().live)
