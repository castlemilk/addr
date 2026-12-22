"""Check public water maps, exports and district searches against the full WFS features.

Use an independent lot index and GRS80 inverse geodesics. Retain the
register scale for areas and report sensitivity to the choice of projection.
This is an implementation check, not a field validation of the source.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely as shp

from .street_index import readonly
from .urban_heat import SITES
from .verify_utility_lines import metric
from .verify_water import check_gaps, search_pairs
from .vicmap_hydro import BOUNDS, CACHE, LAYERS, feature_pages

# Deliberately independent of the app's groups. Fail on an unfamiliar class.
GROUPS = {
    "streams": ("watercourse_stream",),
    "drains": ("watercourse_drain", "watercourse_channel_drain"),
    "waterbodies": ("wb_lake", "wetland_swamp", "reservoir", "watercourse_area_river"),
    "dams": ("wb_dam",),
    "hydrants": ("water hydrant",),
    "tanks": ("tank_water",),
    "pipelines": ("pipe_water_uground",),
    "structures": ("dam_wall", "wharf"),
    "connectors": ("connector_channel_drain", "connector_drain", "connector_stream", "connector_structure"),
}
BY_CODE = {code: name for name, codes in GROUPS.items() for code in codes}


def identity(row):
    p = row["properties"]
    return dict(ufi=p["ufi"], pfi=p["pfi"], created=p["create_date_ufi"], qualityId=p["feature_quality_id"],
                code=p["feature_type_code"])


def check_share(value, area, total, count):
    assert value["features"] == count
    assert math.isclose(value["areaM2"], area, abs_tol=1e-5)
    assert math.isclose(value["percent"], 100 * area / total, abs_tol=1e-6)


def check_live(matches, records, covers):
    from .verify_property_api import get

    version = None
    for layer in GROUPS:
        counts = []
        for limit in (0, 30, 100, 150):
            query = f"/sites?hydroLayer={layer}&maxHydroDistanceM={limit}&overview=ids&limit=1"
            data = get(query + ("&hydroVersion=" + version if version else ""))
            info = data["hydroIndex"]
            version = version or info["version"]
            assert version == info["version"] and info["radiusM"] == 150
            assert {s["layer"] for s in info["sources"] if s["available"]} == GROUPS.keys()
            expected = {key: [v for v in rows if v[0] <= limit] for key, rows in matches[layer].items()}
            expected = {k: sorted(v) for k, v in expected.items() if v}
            hits = data["hydroMatches"]
            assert set(map(str, data["matchedIds"])) == hits.keys() == expected.keys(), (layer, limit)
            counts.append(len(hits))
            assert len(hits) == data["totals"]["sites"]
            for key, found in hits.items():
                d, source = expected[key][0]
                assert (found["count"], found["layer"], found["sourceId"]) == (len(expected[key]), layer, source)
                assert math.isclose(found["distanceM"], d, abs_tol=1e-6)
                assert found["vicmap"] == records[source]
                if layer == "waterbodies":
                    check_share(found["hydroArea"], *covers[key][:3])
                else:
                    assert "hydroArea" not in found
        print(f"{layer} (0, 30, 100, 150 m):", *counts)
    for key, (area, total, count, outline) in covers.items():
        if not count:
            continue
        detail = get(f"/properties/vicmap-addr-{key}/design?waterContext=hydro&hydroVersion={version}")
        assert detail["sitePfi"] == int(key) and detail["hydroVersion"] == version
        water = detail["water"]
        assert water["addressId"] == int(key) and water["available"] and not water["partial"]
        check_share(water["hydroArea"], area, total, count)
        assert water["hydroOutline"] == outline
    stale = "f" * 24
    get(f"/sites?hydroLayer=drains&hydroVersion={stale}", 422)
    get(f"/properties/29790/design?waterContext=hydro&hydroVersion={stale}", 422)
    get("/sites?maxHydroDistanceM=0", 400)
    get("/sites?hydroLayer=drains&maxHydroDistanceM=151", 400)
    print("Checked live site queries and every positive site intersection", version)


def verify(path, live):
    with readonly(SITES) as db:
        release = json.loads(db.execute("SELECT value FROM metadata WHERE key='release'").fetchone()[0])
        ids, raw = zip(*db.execute("SELECT id,lot FROM site ORDER BY id"), strict=True)
    rows = [r for layer in LAYERS for r in feature_pages(layer, CACHE, False, BOUNDS)[0]]
    sources = {r["id"]: i for i, r in enumerate(rows)}
    assert len(sources) == len(rows)
    records = {r["id"]: identity(r) for r in rows}
    sites = shp.from_geojson(raw)
    shapes = shp.from_geojson([json.dumps(r["geometry"]) for r in rows])
    scale = np.array([release["metresLon"], release["metresLat"]])

    def register(xy):
        return (xy - BOUNDS[:2]) * scale

    lots = shp.transform(sites, register)
    features = shp.transform(shapes, register)
    idx, lot, dist, windows = search_pairs(lots, features, scale, BOUNDS)
    pairs = dict(zip(zip(lot, idx, strict=True), dist, strict=True))
    assert len(pairs) == len(dist)
    matches = defaultdict(lambda: defaultdict(list))
    covers = {}
    exported, original, views = [], [], []
    gaps, gap_sites, gap_features, lengths = [], [], [], []
    areas = []
    with path.open() as stream:
        for i, (site, line) in enumerate(zip(ids, stream, strict=True)):
            result = json.loads(line)
            assert site == result["id"]
            key = str(site)
            hits = []
            for source, layer, distance, share, geometry, vicmap, gap in result["nearby"]:
                j = sources[source]
                expected = pairs.pop((i, j))
                assert math.isclose(distance, expected, abs_tol=1e-6), (site, source, distance, expected)
                assert (gap is not None) == (distance > 0)
                if gap is not None:
                    gaps.append(gap)
                    gap_sites.append(i)
                    gap_features.append(j)
                    lengths.append(distance)
                assert records[source] == vicmap and BY_CODE[vicmap["code"]] == layer
                matches[layer][key].append((expected, source))
                if layer == "waterbodies":
                    clipped = lots[i].intersection(features[j])
                    check_share(share, clipped.area, lots[i].area, int(clipped.area > 0))
                    if clipped.area > 0:
                        hits.append(clipped)
                else:
                    assert share is None
                exported.append(json.dumps(geometry))
                original.append(j)
                views.append(i)
            merged = shp.union_all(hits)
            check_share(result["area"], merged.area, lots[i].area, len(hits))
            if hits:
                geom = shp.transform(shp.from_geojson(json.dumps(result["outline"])), register)
                assert geom.is_valid and geom.symmetric_difference(merged).area < 1e-5
                areas.append(merged.area)
            else:
                assert "outline" not in result
            covers[key] = merged.area, lots[i].area, len(hits), result.get("outline")
    assert not pairs, list(pairs)[:3]
    check_gaps(gaps, lengths, lots[gap_sites], features[gap_features], register)
    shown = shp.transform(shp.from_geojson(exported), register)
    assert shp.is_valid(shown).all()
    expected = shp.intersection(features[original], windows[views])
    error = shp.hausdorff_distance(expected, shown)
    assert np.all(error < 1e-5), (np.argmax(error), np.max(error))
    assert np.allclose(shp.length(expected), shp.length(shown), atol=1e-5, rtol=1e-9)
    polygon = shp.area(expected) > 0
    assert np.all(shp.area(shp.symmetric_difference(expected[polygon], shown[polygon])) < 1e-5)
    print(len(rows), "original features,", len(ids), "lots,", len(dist), "nearby pairs and GIS geometries")
    print(len(areas), "positive water intersections,", round(sum(areas), 2), "m² summed over sites")
    zone_lots, zone_features = metric(sites), metric(shapes)
    near, which = shp.STRtree(zone_lots).query(zone_features, predicate="dwithin", distance=150)
    other = set(zip(which, near, strict=True))
    changed = other ^ set(zip(lot, idx, strict=True))
    difference = np.abs(shp.distance(zone_features[idx], zone_lots[lot]) - dist)
    print(f"MGA2020 zone 55 changes {len(changed)} pairs at 150 m. Max difference {np.max(difference):.3f} m.")
    if live:
        check_live(matches, records, covers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    parser.add_argument("--live", action="store_true", help="Also check the local property API")
    args = parser.parse_args()
    verify(args.maps, args.live)
