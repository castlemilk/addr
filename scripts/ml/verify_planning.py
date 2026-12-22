"""Compare the public planning API and exported geometry to independent GEOS results."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from random import Random
from urllib.parse import urlencode

import shapely as shp
from shapely.affinity import rotate
from shapely.geometry import shape

from .site_constraints import OUTPUT, ROOT, area, meta, project, readonly
from .verify_property_api import get


def cases(source, sites):
    """Include every mapped code, evidence gap and extreme surface."""
    ids = {key: pfi for key, pfi in sites.execute("SELECT key,id FROM site")}
    sample = set(Random(2779).sample(sorted(ids.values()), 64))
    sample.update((50999467, 50998367, 50998360, 50998220, 50998216, 50998285))
    sample.update(
        key for (key,) in sites.execute("SELECT id FROM site ORDER BY length(lot) DESC LIMIT 6")
    )
    seen = set()
    for key, raw in source.execute("SELECT key,result FROM site ORDER BY key"):
        row = json.loads(raw)
        labels = {
            row["cadastreStatus"],
            ("parcels", len(row["parcels"])),
            ("street", len(row["streetEdges"])),
        }
        for control in row["controls"]:
            parts = control["parts"] or [control]
            labels.add(("parts",len(parts)))
            labels.update((p["council"], control["code"]) for p in parts)
        if labels - seen:
            sample.add(ids[key])
            seen.update(labels)
    return sorted(sample)


def outline(lot, index):
    p = max(shp.get_parts(lot), key=lambda part: part.area).representative_point()
    for size in (0.00004, 0.00002, 0.00001, 0.000005, 0.000001):
        trial = rotate(shp.box(p.x - size, p.y - size, p.x + size, p.y + size), index * 17)
        if lot.contains(trial):
            return trial
    return None


def verify(release, evidence, site, index):
    pid = site["addresses"][0]["id"]
    lot = shape(site["lot"])
    sketch = outline(lot, index)
    base = (0, 1.25, 2, 5, 3.7, 2, 0.2)[index % 7]
    street = (0, 6, 4.25, 10, 15)[index % 5] if evidence["streetEdges"] else 0
    avoid = sorted({p["code"] for p in evidence["controls"] if p["percent"] < 95 or index % 9 == 0})
    params = dict(
        setbackM=base, streetSetbackM=street, detail="true", planningVersion=release["version"]
    )
    if avoid:
        params["avoidCodes"] = ",".join(avoid)
    if sketch:
        params["polygon"] = json.dumps(list(sketch.exterior.coords)[:-1])
    key = site["addresses"][-1]["uuid"]
    result = get(f"/properties/{key}/design?{urlencode(params)}")
    report, plan = result["envelope"], result["planning"]
    assert result["sitePfi"] == pid and plan["available"] and plan["version"] == release["version"]
    assert (
        plan["propertyPfis"] == evidence["propertyPfis"]
        and plan["cadastreStatus"] == evidence["cadastreStatus"]
    )
    assert len(plan["controls"]) == len(evidence["controls"])
    assert all(s["url"].startswith("https://") and len(s["sha256"]) == 64 for s in plan["sources"])
    chosen = []
    for item in plan["controls"]:
        g = shape(item["geometry"])
        assert g.is_valid and area(g.difference(lot)) < 1e-5, pid
        if item["parts"]:
            original = shp.union_all([shape(part["geometry"]) for part in item["parts"]])
            assert area(g.symmetric_difference(original)) < 1e-5, pid
            assert set(item["sourceIds"]) == {ref for part in item["parts"] for ref in part["sourceIds"]}
        assert abs(area(g) - item["areaM2"]) < 0.0001, pid
        if sketch:
            assert abs(area(g.intersection(sketch)) - item["proposalM2"]) < 0.001, (
                pid,
                item["code"],
            )
        if item["code"] in avoid:
            chosen.append(project(g))
    assert plan["streetEdges"] == evidence["streetEdges"], pid
    roads = [project(shape(edge["geometry"])) for edge in evidence["streetEdges"]]
    # Reconstruct from the source clips using Shapely's native GEOS and
    # higher arc resolution, independently of the web and worker WASM path.
    land = project(lot)
    interior = land.buffer(-base, quad_segs=256) if base else land
    if street:
        interior = interior.difference(shp.union_all(roads).buffer(street, quad_segs=256))
    expected = interior.difference(shp.union_all(chosen))
    actual = project(shape(report["remaining"])) if report.get("remaining") else shp.Polygon()
    error = abs(report["remainingM2"] - expected.area)
    # Arc and coordinate discretisation scale with perimeter.
    bound = 0.012 + 0.00003 * land.length
    assert actual.is_valid, pid
    assert abs(land.area - report["setbackAreaM2"] - interior.area) < bound, (pid, base, street)
    assert abs(interior.area - report["avoidedAreaM2"] - expected.area) < bound, pid
    assert error < bound, (pid, error, base, street, avoid)
    assert expected.symmetric_difference(actual).area < 2 * bound, (pid, "shape")
    if sketch:
        footprint = project(sketch)
        assert abs(footprint.difference(expected).area - report["proposalOutsideM2"]) < 0.008, pid
        assert abs(footprint.distance(land.boundary) - report["nearestEdgeM"]) < 0.00001, pid
        if roads:
            assert (
                abs(footprint.distance(shp.union_all(roads)) - report["nearestStreetM"]) < 0.00001
            ), pid
        else:
            assert report["nearestStreetM"] is None, pid
    return error, bool(sketch), len(chosen), expected.is_empty


def preview_area(rings):
    # The map fills preview rings with the even-odd rule, including holes.
    result = shp.Polygon()
    for ring in rings:
        coords = ring["path"]
        assert len(coords) % 2 == 0 and len(coords) >= 6
        xy = [(x * 1e-7, y * 1e-7) for x, y in zip(coords[::2], coords[1::2], strict=True)]
        result = result.symmetric_difference(shp.make_valid(shp.Polygon(xy)))
    return result


def verify_district(source, sites, release):
    """Rebuild the district matches from their original site polygons, without reading the lookup."""
    lots = {
        key: (pid, shp.from_geojson(raw).area)
        for pid, key, raw in sites.execute("SELECT id,key,lot FROM site")
    }
    expected = defaultdict(dict)
    clips = defaultdict(dict)
    repairs = {}
    duplicates = 0
    for key, raw in source.execute("SELECT key,result FROM site"):
        pid, total = lots[key]
        groups = defaultdict(list)
        for item in json.loads(raw)["controls"]:
            assert item["code"] not in groups
            repairs[item["code"], pid] = item["repairedSourceIds"]
            for part in item["parts"] or [item]:
                groups[item["code"]].append(shape(part["geometry"]))
        for code, parts in groups.items():
            duplicates += int(len(parts) > 1)
            merged = shp.union_all(parts)
            expected[code][str(pid)] = 100 * merged.area / total
            clips[code][pid] = merged

    planning = get("/sites?limit=1")["planning"]
    assert planning["version"] == release["version"]
    assert planning["mappedSites"] == source.execute("SELECT count(*) FROM site").fetchone()[0]
    assert {o["code"] for o in planning["options"]} == set(expected)
    for option in planning["options"]:
        code = option["code"]
        rows = expected[code]
        assert option["sites"] == len(rows)
        assert option["smallSites"] == sum(n < 1 for n in rows.values())
        query = urlencode(
            dict(planningCode=code, planningVersion=release["version"], limit=1, overview="ids")
        )
        page = get("/sites?" + query)
        actual = page["controlPercent"]
        assert actual.keys() == rows.keys() == set(map(str, page["matchedIds"])), code
        assert page["totals"]["sites"] == len(rows)
        assert all(abs(actual[k] - n) < 1e-8 for k, n in rows.items()), code
        preview = get(
            "/sites?" + query.replace("overview=ids", "overview=control") + "&geometry=all"
        )
        assert preview["matchedIds"] == page["matchedIds"]
        assert [c["id"] for c in preview["clips"]] == page["matchedIds"]
        for item in preview["clips"]:
            assert item["kind"] == "control"
            original = clips[code][item["id"]]
            rendered = preview_area(item["rings"])
            # Preview vertices are in 10^-7 degrees. Each shifts by < 8 mm here.
            delta = area(rendered.symmetric_difference(original))
            assert delta < 0.01 * project(original).length + 0.001, (code, item["id"], delta)
        first = preview["results"][0]
        [clip] = [x for x in first["layers"] if x["kind"] == "control"]
        pid = first["addresses"][0]["id"]
        assert first["planningMatch"]["repairedSourceIds"] == repairs[code, pid]
        original = clips[code][pid]
        assert area(shape(clip["geometry"]).symmetric_difference(original)) < 1e-5, code
        assert abs(area(original) - first["planningMatch"]["areaM2"]) < 1e-5, code
        larger = get("/sites?" + query + "&minControlPercent=1")
        assert set(larger["controlPercent"]) == {k for k, n in rows.items() if n >= 1}, code
    print(
        "District coverage",
        len(expected),
        "codes,",
        sum(map(len, expected.values())),
        "matches,",
        duplicates,
        "merged",
    )


def verify_reserve_setbacks(source, sites, release):
    """Recompute the 2 m and 6 m example along every new road-reserve edge."""
    lots = {k: (pid, lot) for k, pid, lot in sites.execute("SELECT key,id,lot FROM site")}
    errors = []
    for key, raw in source.execute(
        "SELECT key,result FROM site WHERE json_extract(result,'$.streetEdges[0].method')='roadReserve'"
    ):
        pid, lot = lots[key]
        [edge] = json.loads(raw)["streetEdges"]
        road = project(shape(edge.pop("geometry")))
        land = project(shp.from_geojson(lot))
        interior = land.buffer(-2, quad_segs=512).difference(road.buffer(6, quad_segs=512))
        url = f"/properties/vicmap-addr-{pid}/design?setbackM=2&streetSetbackM=6"
        reply = get(url + "&planningVersion=" + release["version"])
        assert reply["sitePfi"] == pid and reply["planning"]["streetEdges"] == [edge], pid
        error = abs(reply["envelope"]["remainingM2"] - interior.area)
        assert error < 0.012 + 0.00003 * land.length, (pid, error)
        errors.append(error)
    assert len(errors) == meta(source, "counts").get("reserveFrontages", 0)
    print("Road reserve setbacks", len(errors), "sites, max area error", round(max(errors, default=0), 5), "m²")


def main():
    if not OUTPUT.is_file():
        print("No optional planning index installed")
        return
    with readonly(OUTPUT) as source, readonly(ROOT / "analysis.sqlite") as sites:
        release = meta(source, "release")
        verify_district(source, sites, release)
        verify_reserve_setbacks(source, sites, release)
        counts = Counter()
        errors = []
        for i, pid in enumerate(cases(source, sites)):
            key, details, raw = sites.execute(
                "SELECT key,info,lot FROM site WHERE id=?", (pid,)
            ).fetchone()
            evidence = json.loads(
                source.execute("SELECT result FROM site WHERE key=?", (key,)).fetchone()[0]
            )
            site = {**json.loads(details), "lot": json.loads(raw)}
            error, sketch, count, empty = verify(release, evidence, site, i)
            counts.update(sites=1, sketches=int(sketch), exclusions=count, empty=int(empty))
            errors.append(error)
        print(
            "Planning checks against GEOS",
            dict(counts),
            "max area error",
            round(max(errors), 5),
            "m²",
        )


if __name__ == "__main__":
    main()
