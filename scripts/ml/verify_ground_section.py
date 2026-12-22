"""Check street sections and individual exterior cells against the local terrain raster.

Run with 'task verify:ground-section' against the installed public district.
The oracle uses Shapely intersections and independently walks each source cell,
without using the server's downstream assignments or accumulation algorithm.
"""

from __future__ import annotations

import http.client
import json
import os
import struct
from collections import Counter
from math import asinh, cos, pi, radians, tan
from urllib.parse import urlencode

import numpy as np
import shapely as sh
from shapely.geometry import LineString, Point, shape
from shapely.ops import transform

from .property_mcp import _target


def body(path: str, terrain=False, status=200) -> bytes:
    host, port = _target()
    if terrain:
        port = int(os.environ.get("WEB_PORT", port))
    conn = http.client.HTTPConnection(host, port, timeout=40)
    try:
        conn.request("GET", path)
        res = conn.getresponse()
        buf = res.read()
        assert res.status == status, (path, res.status, buf[:128])
        return buf
    finally:
        conn.close()


def read(key, status=200, **options):
    path = f"/api/v1/properties/{key}/ground-section?"
    return json.loads(body(path + urlencode({"includeMap": "true", **options}), status=status))


class Raster:
    def __init__(self, report):
        origin = report["runoff"]["grid"]["origin"]
        self.lon = origin["lon"]
        self.y = asinh(tan(radians(origin["lat"])))
        self.scale = 40075016.686 * cos(radians(origin["lat"]))
        raw = body("/api/map/elevation?" + urlencode(dict(origin, width=480, v=report["elevationVersion"])), True)
        px, py, n = struct.unpack("<iii", raw[:12])
        self.values = np.frombuffer(raw[12:], dtype="<i2").reshape(n, n)
        world = 256 << 16
        self.step = self.scale / world
        self.px = (self.lon+180)*world/360 - px - .5
        self.py = (1-self.y/pi)*world/2 - py - .5

    def project(self, lon, lat):
        return (float(lon)-self.lon)*self.scale/360, (asinh(tan(radians(float(lat))))-self.y)*self.scale/(2*pi)

    def sample(self, x, y):
        u, v = self.px+x/self.step, self.py-y/self.step
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        assert (i >= 0).all() and (j >= 0).all()
        fx, fy = u-i, v-j
        z = 0.
        for dx, wx in [(0, 1-fx), (1, fx)]:
            for dy, wy in [(0, 1-fy), (1, fy)]:
                value = self.values[j+dy, i+dx]
                assert (value != -32768).all()
                z += wx * wy * value
        return np.floor(z*10+.5)/1000


def slopes(x, y, z):
    rows, cols = z.shape
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy]
    slopes, neighbours = [], []
    ids = np.arange(z.size).reshape(z.shape)
    for dy, dx in offsets:
        other = np.roll(ids, (-dy, -dx), axis=(0, 1))
        distance = np.hypot(x-x.flat[other], y-y.flat[other])
        slopes.append(np.rint((z-z.flat[other])*1000)/distance)
        neighbours.append(other)
    slopes = np.stack(slopes)
    idx = slopes.argmax(axis=0)
    dest = np.choose(idx, neighbours)
    peak = slopes.max(axis=0)
    dest[(slopes == peak).sum(axis=0) > 1] = -2
    dest[peak <= 0] = -1
    dest[[0, rows-1], :] = -3
    dest[:, [0, cols-1]] = -3
    return dest.ravel()


def verify_routing(report, raster, features, east=0, north=0):
    summary = report["runoff"]
    grid, step = summary["grid"], summary["stepM"]
    y, x = np.indices((grid["rows"], grid["cols"]))
    x = grid["west"] + (x+.5)*step + east
    y = grid["north"] - (y+.5)*step + north
    z = raster.sample(x, y)
    dest = slopes(x, y, z)
    xy = np.column_stack((x.ravel(), y.ravel()))
    baseline = not (east or north)
    if baseline:
        np.testing.assert_array_equal(z.ravel(), grid["heightsAhd"])
        np.testing.assert_array_equal(dest, grid["downstream"])

    lot = next(g for kind, g in features if kind == "lot")
    buildings = sh.union_all([g for kind, g in features if kind == "building"])
    inside = sh.contains_xy(lot, *xy.T)
    start = np.flatnonzero((dest >= 0) & ~inside)
    paths = sh.linestrings(np.stack([xy[start], xy[dest[start]]], axis=1))
    cross = start[sh.relate_pattern(paths, lot, "T********")]
    hits = {}
    for i in cross:
        a, b = xy[i], xy[dest[i]]
        segment = LineString([a, b])
        enter = min((g for g in sh.get_parts(lot.intersection(segment)) if g.length),
                    key=lambda g: segment.project(g.interpolate(0)))
        hits[i] = enter.interpolate(0)

    edge, stopped = 0, 0
    counts = Counter()
    outer = np.flatnonzero((dest != -3) & ~inside)
    entry_ids = np.array(grid["entryIds"])
    edge_hits = set()
    if baseline:
        assert (entry_ids[inside] == -1).all() and (entry_ids[dest == -3] == -2).all()
    for source in outer:
        i = source
        while dest[i] >= 0 and i not in hits:
            i = dest[i]
        if i in hits:
            counts[i] += 1
            r, c = divmod(source, grid["cols"])
            if r in (1, grid["rows"]-2) or c in (1, grid["cols"]-2):
                edge_hits.add(i)
        elif dest[i] == -3:
            edge += 1
        else:
            stopped += 1
        if baseline:
            assert entry_ids[source] == (entry_ids[i] if i in hits else 0)
    area = sum(counts.values())*step**2
    if not baseline:
        shift = next(s for s in summary["shifts"] if (s["eastM"], s["northM"]) == (east, north))
        assert shift["contributingM2"] == area and shift["atEdge"] == bool(edge_hits)
        touched = 0
        for i, count in counts.items():
            branch = [xy[i]]
            while dest[i] >= 0:
                i = dest[i]
                branch.append(xy[i])
            line = LineString(branch)
            first = min((g for g in sh.get_parts(line.intersection(lot)) if g.length),
                        key=lambda g: line.project(g.interpolate(0)))
            if first.intersection(buildings).length:
                touched += count
        assert shift.get("toBuildingM2") == (touched*step**2 if report["hasFootprint"] else None)
        return area
    assert len(outer) == summary["outsideCells"] == stopped+edge+sum(counts.values())
    assert (edge, stopped) == (summary["leavingCells"], summary["stoppedCells"])
    assert area == summary["contributingM2"] == summary["contributingCells"]*step**2
    assert report["runoff"]["incomingL"] == area*summary["excessMm"]
    entries = {p["id"]: p for p in summary["entries"]}
    assert len(entries) == len(counts) == len(set(entry_ids[list(hits)]))
    to_building = 0
    for i, pt in hits.items():
        entry = entries[entry_ids[i]]
        assert entry["cells"] == counts[i] and entry["atEdge"] == (i in edge_hits)
        assert entry["areaM2"] == counts[i]*step**2 and entry["litres"] == entry["areaM2"]*summary["excessMm"]
        reported = Point(raster.project(**entry["entry"]))
        assert reported.distance(pt) < 1e-5
        # Walk downstream again. Intersect the whole path with the two polygons.
        branch = [xy[i]]
        j = i
        while dest[j] >= 0:
            j = dest[j]
            branch.append(xy[j])
        line = LineString(branch)
        inside_part = min((g for g in sh.get_parts(line.intersection(lot)) if g.length),
                          key=lambda g: line.project(g.interpolate(0)))
        contact = [g for g in sh.get_parts(inside_part.intersection(buildings)) if g.length]
        if contact:
            end = min((g.interpolate(0) for g in contact), key=line.project)
            stop = "building"
            to_building += entry["litres"]
        else:
            end = inside_part.interpolate(1, normalized=True)
            stop = "exit" if end.distance(lot.boundary) < 1e-6 else ("low" if dest[j] == -1 else "tie")
        assert stop == entry["stop"] and end.distance(Point(raster.project(**entry["end"]))) < 1e-5
        route = transform(raster.project, shape(entry["trace"]))
        assert route.distance(pt) < 1e-5 and end.distance(Point(route.coords[-1])) < 1e-5
        assert route.is_simple and route.length > 0
        upstream = next(k for k in np.flatnonzero(entry_ids == entry["id"]) if Point(xy[k]).distance(Point(route.coords[0])) < 1e-5)
        while upstream != i:
            assert route.distance(Point(xy[upstream])) < 1e-5
            upstream = dest[upstream]
            assert upstream >= 0
    assert summary.get("toBuildingL") == (to_building if report["hasFootprint"] else None)
    return area


def verify_section(section, raster, features):
    samples = section["samples"]
    x, y = np.array([raster.project(p["lon"], p["lat"]) for p in samples]).T
    np.testing.assert_allclose(np.hypot(x-x[0], y-y[0]), [p["distanceM"] for p in samples], atol=.00051, rtol=0)
    np.testing.assert_array_equal(raster.sample(x, y), [p["groundAhd"] for p in samples])
    line = LineString([(x[0], y[0]), (x[-1], y[-1])])
    assert all(line.distance(Point(a, b)) < .00051 for a, b in zip(x, y, strict=True))
    lot = next(g for k, g in features if k == "lot")
    for mark in section["marks"]:
        kind = mark["kind"]
        parts = [g for k, g in features if k == ("lot" if kind in ("front", "opposite") else kind)]
        i = mark["sample"]
        start = Point(x[i], y[i])
        if "endSample" not in mark:
            assert min((g if g.geom_type == "LineString" else g.boundary).distance(start) for g in parts) < .001
            continue
        # A crossing may extend behind the front boundary, or a building
        # beyond the lot. Check both ends of the same clipped span in GEOS.
        if kind == "building":
            segment = line.intersection(lot)
            parts = [sh.union_all(parts)]
        else:
            segment = line.difference(lot)
        j = mark["endSample"]
        end = Point(x[j], y[j])
        assert i <= j
        spans = [g for geom in parts for g in sh.get_parts(segment.intersection(geom)) if g.length]
        assert any(max(start.distance(g.interpolate(0)), end.distance(g.interpolate(1, normalized=True))) < .001
                   for g in spans), (kind, i, j)


def verify_upstream(key, margin, pad, expected):
    """Walk forward from every centre of an independent, much wider terrain grid."""
    report = read(key, marginM=margin, includeUpstream="true")
    flow = report["runoff"]
    grid, step, up = flow["grid"], flow["stepM"], flow["upstream"]
    assert not any(up[k] for k in ("terrainGaps", "reachedCellLimit", "reachedDistanceLimit"))
    raster = Raster(report)
    rows, cols = grid["rows"], grid["cols"]
    r, c = np.indices((rows+pad*2, cols+pad*2))
    x = grid["west"] + (c-pad+.5)*step
    y = grid["north"] - (r-pad+.5)*step
    dest = slopes(x, y, raster.sample(x, y))
    xy = np.column_stack((x.ravel(), y.ravel()))
    lot = transform(raster.project, shape(next(f["geometry"] for f in report["features"] if f["kind"] == "lot")))
    inside = sh.contains_xy(lot, *xy.T)
    candidates = np.flatnonzero((dest >= 0) & ~inside)
    segments = sh.linestrings(np.stack([xy[candidates], xy[dest[candidates]]], axis=1))
    starts = candidates[sh.relate_pattern(segments, lot, "T********")]
    base = np.array(grid["entryIds"]).reshape(rows, cols)
    entries = {e["id"]: e for e in flow["entries"]}
    crossings = {}
    for i in starts:
        row, col = r.flat[i]-pad, c.flat[i]-pad
        eid = int(base[row, col])
        line = LineString([xy[i], xy[dest[i]]])
        point = entries[eid]["entry"]
        assert line.distance(Point(raster.project(point["lon"], point["lat"]))) < .001
        crossings[i] = eid

    predicted = {}
    for source in candidates:
        i = source
        while dest[i] >= 0 and i not in crossings:
            i = dest[i]
        if i not in crossings:
            continue
        row, col = r.flat[source], c.flat[source]
        assert 1 < row < r.shape[0]-2 and 1 < col < c.shape[1]-2, "enlarge the reference window"
        predicted[row-pad, col-pad] = crossings[i]
    reported = {(i, j): int(base[i, j]) for i, j in zip(*np.where(base > 0), strict=True)}
    additional = Counter()
    for run in up["runs"]:
        for col in range(run["firstCol"], run["firstCol"]+run["cells"]):
            k = (run["row"], col)
            assert k not in reported
            reported[k] = run["entryId"]
            additional[run["entryId"]] += 1
    assert reported == predicted
    assert up["additionalCells"] == sum(additional.values())
    assert len(reported)*step**2 == up["contributingM2"] == expected
    assert up["incomingL"] == expected*flow["excessMm"]
    contact = 0
    for eid, entry in entries.items():
        assert additional[eid] == entry["additionalCells"]
        if entry["stop"] == "building":
            contact += entry["cells"] + additional[eid]
        if entry.get("trace"):
            start = raster.project(*entry["trace"]["coordinates"][0])
            row, col = int((grid["north"]-start[1])//step), int((start[0]-grid["west"])//step)
            assert reported[row, col] == eid
    if report["hasFootprint"]:
        assert contact*step**2*flow["excessMm"] == up["toBuildingL"]
    print(key, len(reported), "sources matched forward routing,", up["additionalCells"], "additional", flush=True)


def check(key, **settings):
    report = read(key, **settings)
    raster = Raster(report)
    features = [(f["kind"], transform(raster.project, shape(f["geometry"]))) for f in report["features"]]
    if section := report.get("section"):
        verify_section(section, raster, features)
    areas = [verify_routing(report, raster, features, *shift) for shift in ((0, 0), (1, 0), (0, 1), (1, 1))]
    print(key, len(report["runoff"]["entries"]), "entries, contributing m² at four grid placements", areas, flush=True)
    return report


def main():
    cambridge = check(29790)
    assert cambridge["uuid"] == "32db808e-1bd3-454c-a020-8512ee05b6e5"
    assert cambridge["section"]["roadUfi"] == "51137562"
    assert abs(cambridge["section"]["fallToBuildingM"]-1.987) < .01
    district = read("vicmap-addr-50999467")
    assert district["runoff"] == cambridge["runoff"] and district["section"] == cambridge["section"]
    dry = read(29790, version=cambridge["version"], excessMm=0, alongPercent=25)
    assert dry["runoff"]["grid"] == cambridge["runoff"]["grid"] and dry["runoff"]["incomingL"] == 0
    assert dry["section"] != cambridge["section"]
    read(29790, version="0"*24, status=422)
    read(29790, frontage=9999, status=422)
    read(29790, excessMm=-1, status=400)
    read(1, status=422)
    first = read(28374, frontage=1)
    second = read(28374, frontage=2)
    assert "fallToBuildingM" not in first["section"] and "fallToBuildingM" in second["section"]
    assert "runoff" not in first and first["runoffUnavailable"]
    assert not check(15912).get("section")
    assert not check(10290)["runoff"]["entries"]
    morack = check(10003)["runoff"]
    assert sum(e["stop"] == "tie" for e in morack["entries"]) == 9
    summit = check(29470, alongPercent=75, marginM=80)["section"]
    marks = {m["kind"]: m for m in summit["marks"]}
    assert marks["crossing"]["endSample"] == marks["front"]["sample"]
    erang = check(30839)["runoff"]
    assert erang["contributingM2"] == 1432 and erang["shifts"][0]["contributingM2"] == 3468
    check(29676)
    near = check(30288)
    wide = check(30288, marginM=80, version=near["version"])
    assert near["section"] == wide["section"]
    a, b = near["runoff"], wide["runoff"]
    assert (a["marginM"], b["marginM"]) == (40, 80)
    assert a["contributingM2"] == b["comparison"]["contributingM2"] == 1988
    assert b["contributingM2"] == a["comparison"]["contributingM2"] == 2176
    assert not a["comparison"]["atEdge"] and b["comparison"]["atEdge"]
    for field in ("incomingL", "toBuildingL"):
        assert a[field] == b["comparison"][field] and b[field] == a["comparison"][field]
    assert "runoff" not in read(15912, marginM=80)
    read(29790, marginM=60, status=400)
    verify_upstream(29790, 40, 10, 700)
    verify_upstream(30288, 40, 15, 2176)
    verify_upstream(30839, 40, 30, 2320)
    verify_upstream(29256, 80, 36, 7052)
    partial = read(31461, marginM=80, includeUpstream="true")["runoff"]["upstream"]
    assert partial["terrainGaps"] > 0


if __name__ == "__main__":
    main()
