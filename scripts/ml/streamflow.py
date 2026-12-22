"""Check Water Data Online discharge aggregates. Never infer flow from creek height."""

from __future__ import annotations

import argparse
import datetime as dt
import math
from collections import Counter
from itertools import pairwise

from . import rainfall as rain

OUTPUT = rain.ROOT / "streamflow.json"
HOUR = dt.timedelta(hours=1)
# Two independently rounded series, each recorded to 0.001 m³/s.
TOLERANCE = 0.001


def sources():
    return rain.source_files(series_names=rain.FLOW_SERIES)


def integrate(readings):
    """Check published hourly means against the continuous series.

    Split each suitable segment at hour boundaries. Accumulate seconds as
    well as volume so a gap, including one at a boundary, stays a gap.
    Only the provider's own published mean is ever returned to the UI.
    """
    totals = {}
    for (t, a, qa), (u, b, qb) in pairwise(readings):
        if qa != 10 or qb != 10 or a is None or b is None or min(a, b) < 0:
            continue
        hour = t.replace(minute=0, second=0)
        slope = (b - a) / (u - t).total_seconds()
        while hour < u:
            left, right = max(t, hour), min(u, hour + HOUR)
            seconds = (right - left).total_seconds()
            midpoint = (left - t).total_seconds() + seconds / 2
            length, volume = totals.get(hour, (0, 0))
            totals[hour] = length + seconds, volume + seconds * (a + slope * midpoint)
            hour += HOUR
    return {t: volume / 3600 for t, (seconds, volume) in totals.items() if seconds == 3600}


def compare(published, independent):
    mean, quality = published
    if mean is None:
        status = "missing"
    elif quality != 10 or mean < 0:
        status = "quality"
    elif independent is None:
        status = "incomplete"
    elif abs(mean - independent) > TOLERANCE + 1e-12:
        status = "mismatch"
    else:
        status = "checked"
    return {"quality": quality, "status": status, "meanM3s": mean if status == "checked" else None}


def days(first, last, discharge, hourly, daily):
    # WaterML HourlyMean is ConstSucc (stamp starts the hour) while
    # DailyMean09 is ConstPrec (stamp ends the day). Never shift by DST.
    reference = integrate(discharge)
    published = {t: (v, q) for t, v, q in hourly}
    totals = {t: (v, q) for t, v, q in daily}
    result = {}
    day = first
    while day <= last:
        end = dt.datetime.combine(day, dt.time(9), rain.AEST)
        hours = []
        for i in range(24):
            start = end - rain.DAY + i * HOUR
            hours.append(compare(published.get(start, (None, None)), reference.get(start)))
        checked = [h["meanM3s"] for h in hours if h["status"] == "checked"]
        mean = math.fsum(checked) / 24 if len(checked) == 24 else None
        summary = compare(totals.get(end, (None, None)), mean)
        result[day.isoformat()] = {**summary, "checkedHours": len(checked), "hours": hours}
        day += rain.DAY
    return result


def build(cache=rain.CACHE, output=OUTPUT):
    files = {key: {"url": url} for key, url in sources()}
    stations = []
    for key in rain.GAUGES:
        station = rain.station_details(cache, key, files)
        rows = {}
        for first, last in rain.years():
            series = {
                kind: rain.points(rain.read_source(cache, f"{key}-{first.year}-{kind}", files), key, kind)
                for kind in rain.FLOW_SERIES
            }
            rows.update(days(first, last, **series))
        stations.append({**station, "days": rows})
        print(station["name"], Counter(h["status"] for row in rows.values() for h in row["hours"]))
    rain.write_archive(output, stations, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public WaterML series.")
    if parser.parse_args().download:
        rain.download(rain.CACHE, sources())
    build()
