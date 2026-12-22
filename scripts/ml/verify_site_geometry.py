"""Cross-check the running property API against independent GEOS unions.

Run with ADDR_PROPERTY_API_URL pointing at this checkout's loopback preview.
The standard and optional study indexes are checked separately. No downloads
or edits to source registers are needed.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from math import cos, floor, log, pi, radians, sin, tan
from random import Random
from urllib.parse import urlencode

import numpy as np
import shapely as shp
from shapely.affinity import rotate
from shapely.geometry import shape

from .site_analysis import DISTRICT, ROOT, TOTALS, area, meta, readonly
from .verify_property_api import HILL_SKETCH, get


def regions(lots):
    # Compare every site and the district-wide dissolve before small selections.
    yield {"bbox": "145,-38,146,-37"}, shp.box(145, -38, 146, -37)
    yield {"bbox": "145.31,-37.79,145.32,-37.78"}, shp.box(145.31, -37.79, 145.32, -37.78)
    ring = [[145.315, -37.795], [145.327, -37.796], [145.32, -37.788],
            [145.328, -37.782], [145.31, -37.778], [145.315, -37.784]]
    yield {"polygon": json.dumps(ring)}, shp.Polygon(ring)
    # A tiny area crossing one lot and a selection around a real courtyard.
    a, b, c, d = lots[50998375][0].bounds
    for rect in [shp.box(a, b, c, (d + b) / 2), shp.box(c, b, c + .0001, d)]:
        yield {"bbox": ",".join(map(str, rect.bounds))}, rect
    hole = next((shp.Polygon(hole) for lot, _ in lots.values() for g in shp.get_parts(lot)
                 for hole in g.interiors if len(hole.coords) <= 65 and area(shp.Polygon(hole)) > 1), None)
    if hole is not None:
        yield {"polygon": json.dumps(list(hole.exterior.coords))}, hole
    yield {"bbox": "140,-37,140.1,-36.9"}, shp.box(140, -37, 140.1, -36.9)


def components(lot, layers):
    """Recompute unions from original layer geometries, without adjustment terms."""
    shapes = {row["kind"]: shape(row["geometry"]) for row in json.loads(layers)}
    shapes["lot"] = lot
    for name, members in [("either", ("planning", "study")), ("paving", ("crossing", "path"))]:
        shapes[name] = shp.union_all([shapes[k] for k in members if k in shapes])
    return shapes


def check_selection(lots, request, region):
    def read(**args):
        return get("/sites?" + urlencode(dict(**request, **args)))

    page = read(overview="ids", limit=250)
    summary = page["totals"]
    keys = list(lots)
    matches = shp.intersection([lots[k][0] for k in keys], region)
    expected = [k for k, g in zip(keys, matches, strict=True) if area(g) > 1e-8]
    assert page["matchedIds"] == expected, (request, set(expected) ^ set(page["matchedIds"]))
    assert summary["sites"] == len(expected)
    layers, seen = {k: [] for k in TOTALS}, []
    largest_difference = 0.0

    def check(result, expected):
        nonlocal largest_difference
        difference = abs(result - expected)
        largest_difference = max(largest_difference, difference)
        assert difference < .0001, (request, result, expected)

    while True:
        assert page["totals"] == summary
        for row in page["results"]:
            pid = row["addresses"][0]["id"]
            seen.append(pid)
            features = components(*lots[pid])
            for name in TOTALS:
                key = name + "M2"
                if row[key] is None:
                    assert row["within"][key] is None
                    continue
                g = features.get(name, shp.Polygon())
                check(row[key], area(g))
                check(row["within"][key], area(g.intersection(region)))
                layers[name].append(g)
        if not page.get("nextCursor"):
            break
        page = read(limit=250, cursor=page["nextCursor"], snapshot=page["release"]["version"])
    assert seen == expected
    for name, source in layers.items():
        metric = name + "M2"
        if name != "lot" and not source:
            assert summary[metric] is None and summary["within"][metric] is None
            continue
        dissolved = shp.union_all(source)
        check(summary[metric], area(dissolved))
        check(summary["within"][metric], area(dissolved.intersection(region)))
    print("Checked", len(expected), "sites, max area difference", f"{largest_difference:.9f}", "m²", flush=True)


def design_cases(db):
    """Keep extreme and shared sites in the sample alongside ordinary parcels."""
    info = {pid: json.loads(row) for pid, row in db.execute("SELECT id,info FROM site ORDER BY id")}
    rng = Random(1716)
    chosen = set()
    for name in ("lotM2", "gradePercent", "reliefM", "studyM2", "planningM2", "footprintM2"):
        ranked = sorted((k for k, site in info.items() if site.get(name) is not None), key=lambda k: info[k][name])
        chosen.update(ranked[:3] + ranked[-3:])
    chosen.update(sorted(info, key=lambda k: len(info[k]["addresses"]))[-5:])
    for name in ("groundSamples", "footprintM2", "studyM2"):
        missing = [k for k, site in info.items() if not site.get(name)]
        chosen.update(rng.sample(missing, min(5, len(missing))))
    chosen.update(rng.sample(sorted(info.keys() - chosen), min(80, len(info)) - len(chosen)))
    return {k: info[k] for k in sorted(chosen)}


def check_cell_map(result, lot, counts):
    """Rebuild north-up rectangles solely from the compact response, then reclip the source lot."""
    event = result["rain"]
    cells = result.get("cells")
    if not event.get("existing") or event["existing"]["edgeL"] is None:
        assert cells is None
        counts["unavailable"] += 1
        return
    assert cells and cells["elevation"] and cells["credit"]
    size, step = cells["rows"] * cells["cols"], cells["step"]
    row, col = np.divmod(np.arange(size), cells["cols"])
    sx, sy = cells["metresLon"], cells["metresLat"]
    west = cells["origin"]["lon"] + (cells["west"] + col * step) / sx
    north = cells["origin"]["lat"] + (cells["north"] - row * step) / sy
    boxes = shp.box(west, north - step/sy, west + step/sx, north)
    expected = shp.area(shp.intersection(boxes, lot)) * sx * sy
    weights = np.asarray(cells["areaM2"])
    assert weights.size == size and np.all(weights >= 0)
    assert np.max(np.abs(expected - weights)) < 1e-6, result["sitePfi"]
    valid = weights > 0
    assert abs(weights.sum() - area(lot)) < 1e-4
    assert np.all(valid[expected > 1e-7]) and not np.any(valid[expected == 0] & (weights[expected == 0] > 1e-7))
    counts["mapped"] += 1
    counts["valid cells"] += int(valid.sum())
    counts["edge centres outside"] += int((valid & ~shp.covers(lot, shp.centroid(boxes))).sum())
    for stage in ("existing", "proposed"):
        budget = event[stage]
        if budget["edgeL"] is None:
            assert not cells.get(stage)
            continue
        flow = cells[stage]
        for field in ("east", "north", "remainingL", "leavingL"):
            values = np.asarray(flow[field])
            assert values.size == size and np.isfinite(values).all() and not values[~valid].any()
            if field.endswith("L"):
                assert values.min() >= -1e-10
            if budget["runoffL"] == 0:
                assert not values.any()
        assert abs(sum(flow["leavingL"]) - budget["edgeL"]) < 1e-6
        assert abs(sum(flow["remainingL"]) - budget["remainingL"]) < 1e-6
    sun = result["sun"]
    if sun["shadowM2"] is None:
        assert not cells.get("shadow")
        return
    shade = cells["shadow"]
    classes = np.array(list(shade["classes"]))
    covered = np.asarray(shade["shadedM2"])
    assert classes.size == covered.size == size
    assert np.array_equal(classes != "-", covered > 0)
    assert np.all((covered >= 0) & (covered <= weights + 1e-8))
    assert abs(covered.sum() - sun["shadowM2"]) < 1e-6
    impact = sun.get("impact")
    if not impact:
        assert set(classes) <= set("-?")
        return
    assert set(classes) <= set("-NBT")
    assert abs(covered[classes == "N"].sum() - impact["addedM2"]) < 1e-6
    assert abs(covered[classes == "T"].sum() - impact["treeM2"]) < 1e-6
    assert abs(covered[np.isin(classes, ["B", "T"])].sum() - impact["overlapM2"]) < 1e-6


def check_storage(key, release, sketch, features, site, i, checks):
    """Subtract roof unions independently, including a roof over part or all of the surface."""
    coords = list(sketch.exterior.coords)[:-1]
    # Take half of a rotated rectangle, or put the same roof over the entire patch.
    a, b, c, d = coords
    def mid(u, v):
        return ((u[0]+v[0])/2, (u[1]+v[1])/2)

    roof = shp.Polygon([a, mid(a,b), mid(c,d), d]) if i % 3 == 1 else sketch if i % 3 == 2 else None
    if roof is not None and area(roof) < .01:
        roof = None
    depth = (0, 10, 20, 40, 80)[i % 5]
    args = dict(surfacePolygon=json.dumps(coords), surfaceType="garden" if i % 2 else "paving",
                surfaceRetentionMm=depth, rainMm=30, lossMm=10, storageL=45, snapshot=release["version"])
    if roof is not None:
        args.update(polygon=json.dumps(list(roof.exterior.coords)[:-1]), outletPercent=30)
    data = get(f"/properties/{key}/design?{urlencode(args)}")
    event = data["rain"]
    surface = event["surface"]
    assert abs(surface["drawnM2"] - area(sketch)) < .0001
    assert not surface.get("applied")
    if site.get("footprintM2") is None:
        assert all(surface[k] is None for k in ("appliedM2", "excludedM2", "retainedL", "excessL", "capacityL", "changeL"))
        assert not event.get("proposed") and event["changeL"] is None
        checks["unknown"] += 1
        return
    existing = features.get("footprint", shp.Polygon())
    union = existing if roof is None else existing.union(roof)
    applied = area(sketch.difference(union))
    held = applied*min(30, depth)
    assert abs(surface["appliedM2"] - applied) < .0001
    assert abs(surface["excludedM2"] - (area(sketch)-applied)) < .0001
    assert abs(surface["retainedL"] - held) < .005
    assert abs(surface["capacityL"] - depth*applied) < .01
    assert abs(surface["excessL"] - (30*applied-held)) < .005
    assert abs(surface["changeL"] - (10*applied-held)) < .005
    trapped = min(45, area(union.difference(existing))*30)
    ground = (area(features["lot"].difference(union))-applied)*10 + held
    runoff = area(features["lot"])*30 - trapped - ground
    after = event["proposed"]
    assert abs(after["capturedL"] - trapped) < .005
    assert abs(after["groundLossL"] - ground) < .005
    assert abs(after["runoffL"] - runoff) < .005, key
    if after["edgeL"] is not None:
        assert abs(after["edgeL"] + after["remainingL"] - runoff) < .005
        checks["routed"] += 1
    checks["covered" if applied<.0001 else "partial" if applied<area(sketch)-.0001 else "open"] += 1


def check_designs(release, lots, cases):
    """Independent polygon intersection, volume budget and conservation at the boundary."""
    counts = Counter()
    storage_checks = Counter()
    cell_checks = Counter()
    for i, (pid, site) in enumerate(cases.items()):
        lot, layers = lots[pid]
        p = max(shp.get_parts(lot), key=lambda g: g.area).representative_point()
        # Include non-axis-aligned proposals. Shrink until all edges fit.
        for size in (5, 3, 2, 1, .5, .25, .125, .0625):
            dx, dy = size / release["metresLon"], size / release["metresLat"]
            sketch = rotate(shp.box(p.x-dx, p.y-dy, p.x+dx, p.y+dy), i*17)
            if lot.contains(sketch):
                break
        else:
            counts["no fitting sketch"] += 1
            continue

        key = site["addresses"][-1]["uuid"]
        rain = (30, 90, 50, 2, 1000, 75, 10, 0)[i % 8]
        storage = (0, 50, 500, 5000)[i % 4]
        query = urlencode(dict(polygon=json.dumps(list(sketch.exterior.coords)[:-1]), snapshot=release["version"],
                               rainMm=rain, storageL=storage, lossMm=10, outletPercent=i % 101, includeCells="true"))
        result = get(f"/properties/{key}/design?{query}")
        assert result["sitePfi"] == pid and result["uuid"] == key
        check_cell_map(result, lot, cell_checks)
        sun = result["sun"]
        if sun.get("impact"):
            added, overlap, tree = (sun["impact"][k] for k in ("addedM2", "overlapM2", "treeM2"))
            assert 0 <= tree <= overlap and added >= 0, pid
            assert abs(added + overlap - sun["shadowM2"]) < 1e-6, pid
            counts["compared shade"] += 1
        elif sun["shadowM2"] is not None:
            assert result["shade"]["unavailable"], pid
            counts["proposal shade only"] += 1
        if len(site["addresses"]) > 1:
            counts["shared"] += 1
        plan, event = result["proposal"], result["rain"]
        assert abs(plan["areaM2"] - area(sketch)) < .0001
        features = components(lot, layers)
        check_storage(key, release, sketch, features, site, i, storage_checks)
        for kind, source, target in (("footprint", "footprintM2", "buildingM2"),
                                     ("planning", "planningM2", "planningM2"), ("study", "studyM2", "studyM2")):
            if site.get(source) is None:
                assert plan[target] is None, (pid, target)
            else:
                overlap = area(sketch.intersection(features[kind])) if kind in features else 0
                assert abs(plan[target] - overlap) < .0001, (pid, target)
        gross = area(lot) * rain
        assert abs(event["grossL"] - gross) < .001
        if site.get("footprintM2") is None:
            assert not any(event.get(k) for k in ("existing", "proposed", "outlet")), pid
            counts["gross only"] += 1
            continue
        added = area(sketch) - plan["buildingM2"]
        for mode, extra in (("existing", 0), ("proposed", added)):
            row = event[mode]
            tank = min(extra * rain, storage)
            loss = (area(lot) - site["footprintM2"] - extra) * min(10, rain)
            assert abs(row["capturedL"] - tank) < .0001, pid
            assert abs(row["runoffL"] - (gross - loss - tank)) < .001, pid
            if row["edgeL"] is not None:
                assert abs(row["edgeL"] + row["remainingL"] - row["runoffL"]) < .001, pid
            else:
                assert row["remainingL"] is None, pid
        outlet = event["outlet"]
        assert abs(outlet["releasedL"] - max(0, added * rain - storage)) < .0001, pid
        assert outlet["routed"] == (event["proposed"]["edgeL"] is not None)
        if outlet["routed"]:
            assert site.get("groundSamples"), pid
        counts["routed" if outlet["routed"] else "volume only"] += 1
    print("Checked site designs", dict(counts), flush=True)
    assert cell_checks["mapped"] and cell_checks["edge centres outside"]
    print("Reconstructed design grids against source lots", dict(cell_checks), flush=True)
    print("Checked drawn surfaces against GEOS", dict(storage_checks), flush=True)


def check_community_crossing(release, lots):
    """This small sketch cuts a community power route close to the Cardigan Road boundary."""
    key = "vicmap-addr-210071423"
    x, y = 145.34479080933653, -37.79100168906494
    sketch = shp.box(x-.000011, y-.000008, x+.000011, y+.000008)
    lot, _ = lots[210071423]
    assert lot.contains(sketch)
    query = urlencode(dict(detail="true", polygon=json.dumps(list(sketch.exterior.coords)[:-1]), snapshot=release["version"]))
    result = get(f"/properties/{key}/design?{query}")
    assert abs(result["proposal"]["areaM2"] - area(sketch)) < .0001
    assert not result["proposal"]["contacts"]
    utilities = result["utilities"]
    if not any(s["layer"] == "osm_power_ways" and s["available"] for s in utilities["sources"]):
        assert not any(f["layer"] == "osm_power_ways" for f in utilities["observations"])
        return
    [route] = [f for f in utilities["observations"] if f["layer"] == "osm_power_ways"]
    line = shp.from_geojson(json.dumps(route["paths"][0]))
    assert line.crosses(sketch) and route["relation"] == "inside"
    metres = shp.transform(lot.intersection(line), lambda p: (p - [x, y])*[release["metresLon"], release["metresLat"]])
    assert abs(metres.length - route["insideM"]) < .0001
    print("Checked community crossing excluded from proposal contacts", flush=True)


def check_shadow_area(design):
    """Intersect independent GEOS rays and cell polygons on the real hillside."""
    report, grid = design["sun"], design["terrain"]
    sample = next(s for s in design["shade"]["samples"]
                  if s["hour"] == report["hour"] and s["season"] == report["season"])
    source = design["assessment"]
    mx, my = (source["release"][k] for k in ("metresLon", "metresLat"))
    site = source["site"]
    block = shp.Polygon(HILL_SKETCH)
    roofs = [shape(row["geometry"]) for row in site["layers"] if row["kind"] == "footprint"]
    bare = shape(site["lot"]).difference(shp.union_all([block, *roofs]))
    az, alt = radians(report["azimuth"]), radians(report["altitude"])
    totals = Counter()
    for i, code in enumerate(sample["cells"]):
        if code == "-":
            continue
        r, c = divmod(i, grid["cols"])
        lon = grid["origin"]["lon"] + (grid["west"] + (c + .5) * grid["step"]) / mx
        lat = grid["origin"]["lat"] + (grid["north"] - (r + .5) * grid["step"]) / my
        length = (report["topAhd"] - grid["values"][i]) / tan(alt)
        if length <= 0 or block.covers(shp.Point(lon, lat)):
            continue
        target = (lon + sin(az) * length / mx, lat + cos(az) * length / my)
        if not block.intersects(shp.LineString([(lon, lat), target])):
            continue
        dx, dy = grid["step"] / (2 * mx), grid["step"] / (2 * my)
        totals[code] += area(bare.intersection(shp.box(lon - dx, lat - dy, lon + dx, lat + dy)))
    impact = report["impact"]
    assert abs(report["shadowM2"] - sum(totals.values())) < .0001
    assert abs(impact["addedM2"] - totals["S"]) < .0001
    assert abs(impact["overlapM2"] - totals["T"] - totals["B"]) < .0001
    assert abs(impact["treeM2"] - totals["T"]) < .0001


def check_shade():
    """Reproject each design centre into the independently requested heat maps."""
    query = urlencode({"detail": "true", "polygon": json.dumps(HILL_SKETCH), "hour": 16})
    design = get("/properties/29790/design?" + query)
    check_shadow_area(design)
    source = design["terrain"]
    release = design["assessment"]["release"]
    shade = design["shade"]
    assert len(shade["samples"]) == 16
    checked = Counter()
    for sample in shade["samples"]:
        query = urlencode({"season": sample["season"], "hour": sample["hour"]})
        path = f"/properties/29790/scenarios/heat?{query}&trees="
        on = get(path + "true")["result"]["grid"]
        off = get(path + "false")["result"]["grid"]
        origin = on["origin"]
        radius = 6378137 * cos(radians(origin["lat"]))
        y0 = log(tan(pi / 4 + radians(origin["lat"]) / 2))
        for i, code in enumerate(sample["cells"]):
            if code == "-":
                continue
            row, col = divmod(i, source["cols"])
            x = source["west"] + (col + .5) * source["step"]
            y = source["north"] - (row + .5) * source["step"]
            lon = source["origin"]["lon"] + x / release["metresLon"]
            lat = source["origin"]["lat"] + y / release["metresLat"]
            east = radius * radians(lon - origin["lon"])
            north = radius * (log(tan(pi / 4 + radians(lat) / 2)) - y0)
            c = floor((east - on["west"]) / on["step"])
            r = floor((on["north"] - north) / on["step"])
            if not 0 <= c < on["cols"] or not 0 <= r < on["rows"]:
                continue
            j = r * on["cols"] + c
            # Heat maps mask centre points outside the lot or under roofs.
            # Design retains the open portion of partially covered cells.
            if on["values"][j] is None:
                continue
            expected = "S" if on["values"][j] else "T" if off["values"][j] else "B"
            assert code == expected, (query, i, j, code, expected)
            checked[code] += 1
    assert min(checked[k] for k in "BST") > 0 and sum(checked.values()) > 10000, checked
    print("Checked hourly design cells against paired Sun and shade maps", dict(checked), flush=True)


def check_map_addresses(db, listing):
    """Validate map pins against original address coordinates and both versions of the outline."""
    with readonly(DISTRICT) as register:
        locations = {key: (x, y) for key, x, y in register.execute("SELECT address_id,lon,lat FROM record")}
    outlines = {row["id"]: row for row in listing["outlines"]}
    outside = linked = 0
    for key, raw, lot in db.execute("SELECT id,info,lot FROM site"):
        row = outlines.pop(key)
        polygon = shp.from_geojson(lot)
        west, south, east, north = polygon.bounds
        if not shp.contains_xy(polygon, (west + east) / 2, (south + north) / 2):
            outside += 1
        rings = [shp.Polygon(np.array(r["path"]).reshape(-1, 2)) for r in row["rings"]]
        for address in json.loads(raw)["addresses"]:
            x, y = locations[address["id"]]
            assert (address["lon"], address["lat"]) == (x, y) and shp.contains_xy(polygon, x, y), address["id"]
            if address["id"] == key:
                xx, yy = row["addressPin"]
                assert abs(xx - x * 1e7) <= .500001 and abs(yy - y * 1e7) <= .500001, key
            else:
                xx, yy = x * 1e7, y * 1e7
            assert np.count_nonzero(shp.contains_xy(rings, xx, yy)) % 2 == 1, address["id"]
            linked += 1
    assert not outlines and len(listing["outlines"]) == 9917 and linked == 10352
    print(f"All {linked} registered pins fall inside both outlines. {outside} box centres fall outside.", flush=True)


def check_streets(db, release):
    """Rebuild each selection from the original address PFIs, including corners."""
    with readonly(DISTRICT) as original:
        names = dict(original.execute("SELECT pfi,street FROM official"))
    expected = defaultdict(list)
    corners = count = 0
    overrides = defaultdict(dict)
    cambridge = []
    for site_id, info in db.execute("SELECT id,info FROM site ORDER BY id"):
        record = json.loads(info)
        streets = {names[a["id"]] for a in record["addresses"]}
        count += len(record["addresses"])
        corners += len(streets) > 1
        for street in streets:
            expected[street].append(site_id)
            first = next(a for a in record["addresses"] if names[a["id"]] == street)
            if first["id"] != site_id:
                overrides[street][str(site_id)] = first
        if "CAMBRIDGE ROAD" in streets and record.get("gradePercent") is not None and record["gradePercent"] >= 10:
            if record.get("canopyPercent") is not None and record["canopyPercent"] < 15:
                cambridge.append(site_id)
    assert count == 10352 and corners == 26 and len(expected) == 393
    listing = get("/sites?overview=map&limit=1&snapshot=" + release["version"])
    assert listing["streetNames"] == sorted(expected) and not listing["streetMatches"]
    check_map_addresses(db, listing)
    for street, ids in expected.items():
        params = dict(overview="ids", streetName=street, snapshot=release["version"], limit=1)
        data = get("/sites?" + urlencode(params))
        assert data["matchedIds"] == ids and data["totals"]["sites"] == len(ids), street
        assert street in {a["streetName"] for a in data["results"][0]["addresses"]}
        markers = data["streetMatches"]
        assert markers.keys() == overrides[street].keys(), street
        for representative, address in markers.items():
            source = overrides[street][representative]
            assert all(source[k] == address[k] for k in ("id", "uuid", "name", "lon", "lat")), street
            assert address["streetName"] == street
    page = get("/sites?overview=ids&streetName=Cambridge%20Road&canopyBelow=15&minGrade=10")
    assert page["matchedIds"] == cambridge and len(cambridge) == 15
    print("Checked", sum(len(group) for group in overrides.values()), "alternate street markers", flush=True)
    print(f"Checked {count} addresses across {len(expected)} streets, {corners} sites on multiple streets", flush=True)


def main():
    release = get("/sites?limit=1")["release"]
    filename = "analysis-local.sqlite" if release["study"] else "analysis.sqlite"
    with readonly(ROOT / filename) as db:
        assert meta(db, "release")["version"] == release["version"]
        check_streets(db, release)
        cases = design_cases(db)
        lots = {pid: (shp.from_geojson(lot), layers)
                for pid, lot, layers in db.execute("SELECT id,lot,layers FROM site ORDER BY id")}
    for request, region in regions(lots):
        check_selection(lots, request, region)
    check_designs(release, lots, cases)
    check_community_crossing(release, lots)
    check_shade()


if __name__ == "__main__":
    main()
