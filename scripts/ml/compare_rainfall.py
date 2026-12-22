"""Compare installed gauges with separate public instruments. No site estimates."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import statistics
from collections import Counter

from pyproj import Geod

from . import rainfall as rain
from .verify_rainfall import Series, check_rain_day

# Fix the geography before looking at amounts. These are the remaining local
# rain gauges within 6 km of 37.79 S, 145.31 E in the SOS station catalogue.
REFERENCE = {
    "586065": "Ringwood",
    "586090": "Mount Dandenong",
    "228373A": "Dandenong Creek · Liverpool Road",
}
PERIODS = (("2022-01-01", "2025-12-31"),)
# Leave out the featured gauge days and two days on either side of each.
EXAMPLES = ("2022-08-23", "2022-10-26", "2024-01-08", "2024-04-02")
CACHE = rain.ROOT / "validation"


def sources():
    return rain.source_files(REFERENCE, PERIODS, ("total", "rain"))


def read_station(key, files):
    station = rain.station_details(CACHE, key, files, REFERENCE)
    days = {}
    for first, last in rain.years(PERIODS):
        total, tips = [rain.read_source(CACHE, f"{key}-{first.year}-{series}", files) for series in ("total", "rain")]
        rows = rain.daily_records(first, last, rain.points(total, key, "total"), rain.points(tips, key, "rain"), ())
        # Recompute amount and time from absolute WaterML timestamps and Decimal values.
        by_end = {s[0]: s for s in Series(total).samples}
        series = Series(tips)
        for date, row in rows.items():
            end = int(dt.datetime.fromisoformat(date + "T09:00:00+10:00").timestamp())
            check_rain_day(row, end, by_end.get(end, (end, None, None)), series)
            assert row["status"] != "review"
        days.update(rows)
    return {**station, "days": days}


def peak_hour(row):
    # Timing is ambiguous when several hours share a maximum.
    values = row["amounts"]
    high = max(values)
    return values.index(high)+1 if high > 0 and values.count(high) == 1 else None


def errors(rows):
    if not rows:
        return {"days": 0}
    differences = sorted(abs(r["differenceMm"]) for r in rows)
    times = [r["peakDifferenceHours"] for r in rows if r["peakDifferenceHours"] is not None]
    worst = max(rows, key=lambda r: abs(r["differenceMm"]))
    return {
        "days": len(rows),
        "medianAbsoluteMm": round(statistics.median(differences), 3),
        "meanAbsoluteMm": round(statistics.mean(differences), 3),
        "p90AbsoluteMm": differences[math.ceil(0.9 * len(rows))-1],
        "biasMm": round(statistics.mean(r["differenceMm"] for r in rows), 3),
        "worst": worst["date"], "maxAbsoluteMm": abs(worst["differenceMm"]),
        "uniquePeakPairs": len(times),
        "samePeakHour": times.count(0),
        "medianAbsoluteHours": statistics.median(map(abs, times)) if times else None,
    }


def compare(reference, stations):
    geod = Geod(ellps="WGS84")

    def distance(g):
        return geod.inv(reference["lon"], reference["lat"], g["lon"], g["lat"])[2]

    # Fix a single station for all dates, even if another has better coverage.
    near = min(stations, key=distance)
    excluded = {(dt.date.fromisoformat(day) + dt.timedelta(days=delta)).isoformat()
                for day in EXAMPLES for delta in range(-2, 3)}
    status = Counter()
    rows = []
    for date, measured in reference["days"].items():
        if date in excluded:
            status["example"] += 1
            continue
        proxy = near["days"][date]
        if measured["status"] != "checked" or proxy["status"] != "checked":
            status["onlyNearest" if proxy["status"] == "checked" else
                   "onlyReference" if measured["status"] == "checked" else "neither"] += 1
            continue
        status["both"] += 1
        a, b = peak_hour(measured), peak_hour(proxy)
        rows.append({
            "date": date, "referenceMm": measured["totalMm"], "nearestMm": proxy["totalMm"],
            "differenceMm": round(proxy["totalMm"] - measured["totalMm"], 6),
            "referencePeakHour": a, "nearestPeakHour": b, "peakDifferenceHours": b-a if a and b else None,
        })
    return {
        "reference": {k: v for k, v in reference.items() if k != "days"},
        "nearest": near["id"], "distanceM": round(distance(near), 1), "counts": dict(status),
        "all": errors(rows), "atLeast10Mm": errors([r for r in rows if r["referenceMm"] >= 10]),
        "pairs": rows,
    }


def run():
    raw = rain.OUTPUT.read_bytes()
    version = hashlib.sha256(raw).hexdigest()
    assert version == json.loads(rain.OUTPUT.with_suffix(".sources.json").read_bytes())["sha256"]
    stations = json.loads(raw)["stations"]
    assert {s["id"] for s in stations} == rain.GAUGES.keys() and not set(REFERENCE).intersection(rain.GAUGES)
    files = {k: {"url": url} for k, url in sources()}
    results = []
    for key in REFERENCE:
        result = compare(read_station(key, files), stations)
        assert sum(result["counts"].values()) == sum((end-start).days + 1 for start, end in rain.years(PERIODS))
        assert result["counts"]["example"] == 5 * len(EXAMPLES)
        assert result["all"]["days"] > 0 and result["atLeast10Mm"]["days"] > 0
        print(key, result["nearest"], result["distanceM"], "m", result["counts"])
        print("Paired days", result["all"])
        print("Reference >= 10 mm", result["atLeast10Mm"])
        results.append(result)
    report = {
        "schema": 1, "archiveSha256": version, "periods": PERIODS, "excludedExamples": EXAMPLES,
        "files": files, "instruments": results,
        "credit": "© Melbourne Water Corporation (Melbourne Water) via Bureau of Meteorology Water Data Online",
        "licence": "https://creativecommons.org/licenses/by/4.0/",
        "method": "Compare paired checked totals with a fixed nearest station. Exclude each example and two days either side. "
                  "Differences are nearest minus reference. Compare peak clock hours only when both have unique positive peaks. "
                  "The 10 mm cut uses the reference alone. Gauge comparisons cannot measure rain at a property.",
    }
    output = CACHE / "comparison.json"
    rain.write_file(output, rain.encode(report))
    print(output, hashlib.sha256(output.read_bytes()).hexdigest()[:24])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing public WaterML for the comparison gauges.")
    if parser.parse_args().download:
        rain.download(CACHE, sources())
    run()
