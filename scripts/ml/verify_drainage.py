"""Compare local whole-site drainage maps to the five original GeoJSON layers.

Check catchments at the register scale and distances with GRS80 inverse geodesics.
No calls to the app, remote services or derived utility lookup tables.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import shapely as shp

from .verify_service_levels import DISTRICT, PACKAGE, read
from .verify_utility_lines import metric
from .verify_water import check_gaps, search_pairs

LAYERS = ("mw_drain_catchments", "mw_waterways", "mw_retarding_basins", "mw_wetlands_lakes", "mw_waterway_structures")
RADIUS = 150


def main():
    with Path(sys.argv[1]).open() as f:
        rows = [json.loads(line) for line in f]
    with read(DISTRICT) as db:
        release = json.loads(db.execute("SELECT value FROM metadata WHERE key='release'").fetchone()[0])
        ids, raw = zip(*db.execute("SELECT id, lot FROM site ORDER BY id"), strict=True)
    assert len(ids) == 9917 and [r["id"] for r in rows] == list(ids)
    bounds = np.array(release["bounds"])
    scale = np.array([release["metresLon"], release["metresLat"]])

    def register(points):
        return (points - bounds[:2]) * scale

    def project(source):
        return shp.transform(shp.from_geojson(source), register)

    lots = project(raw)
    index = shp.STRtree(lots)
    # Independent sensitivity check. The public API uses the register
    # scale to keep design and drainage areas on the same basis.
    mga_lots = metric(shp.from_geojson(raw))
    mga_index = shp.STRtree(mga_lots)
    cutoff_changes = 0
    max_delta = 0.0
    coverage = shp.box(0, 0, *((bounds[2:] - bounds[:2]) * scale))
    partial = np.array([r["partial"] for r in rows])
    areas = shp.area(lots)
    shares = {(j, part["sourceId"]): part for j, r in enumerate(rows) for part in r["catchments"]}
    nearby = {(j, a["layer"], a["sourceId"]): a for j, r in enumerate(rows) for a in r["nearby"]}
    assert len(shares) == sum(len(r["catchments"]) for r in rows)
    assert len(nearby) == sum(len(r["nearby"]) for r in rows)
    root = PACKAGE.parent
    sources = {s["layer"]: s for s in rows[0]["sources"]}
    assert set(sources) == set(LAYERS)
    metadata = json.loads((root / "metadata/sources.json").read_text())
    assert metadata["crs"] == "EPSG:4326" and np.array_equal(metadata["bbox_lonlat"], bounds)
    with (root / "layers.csv").open(encoding="utf-8-sig") as f:
        layers = {item["layer"]: item for item in csv.DictReader(f) if item["collection"] == "main"}
    hashes = dict(reversed(row.split("  ", 1)) for row in (root / "SHA256SUMS").read_text().splitlines())
    for layer in LAYERS:
        path = Path("geojson/Melbourne-Water") / (layer + ".geojson")
        data = (root / path).read_bytes()
        source = sources[layer]
        original = metadata["inputs"][layers[layer]["source_layer"]]
        assert layers[layer]["file"] == str(path)
        assert hashlib.sha256(data).hexdigest() == hashes[str(path)] == source["sha256"]
        assert source["url"] == original["source"] and source["retrieved"] == metadata["snapshot"]
        assert source["sourceCrs"] == f'EPSG:{original["epsg"]}'
        assert source["sourceDate"] == original["last_data_edit_utc"][:10]
        assert source["radiusM"] == (0 if layer == "mw_drain_catchments" else RADIUS)
        features = json.loads(data)["features"]
        assert len(features) == original["exact"]
        geometries = [json.dumps(f["geometry"]) for f in features]
        shapes = project(geometries)
        mga = metric(shp.from_geojson(geometries))
        assert np.all(shp.is_valid(shapes))
        labels = [f["properties"] for f in features]
        if layer == "mw_drain_catchments":
            i, j = index.query(shapes, predicate="intersects")
            parts = shp.intersection(shapes[i], lots[j])
            positive = shp.area(parts) > 0
            i, j, parts = i[positive], j[positive], parts[positive]
            expected = [shares.pop((b, str(labels[a]["source_id"]))) for a, b in zip(i, j, strict=True)]
            for field, name in (("SUB_CATCHMENT_NAME", "name"), ("SUB_CATCHMENT_NBR", "code"),
                                ("MAJOR_CATCHMENT_NAME", "major"), ("RIVER_BASIN_CATCHMENT_NAME", "basin")):
                assert [labels[a][field] for a in i] == [s[name] for s in expected]
            pct = 100 * shp.area(parts) / areas[j]
            np.testing.assert_allclose([s["areaM2"] for s in expected], shp.area(parts), rtol=0, atol=1e-5)
            np.testing.assert_allclose([s["percent"] for s in expected], pct, rtol=0, atol=1e-6)
            np.testing.assert_allclose(np.bincount(j, weights=pct), 100, rtol=0, atol=1e-6)
            actual = project([json.dumps(s["geometry"]) for s in expected])
            assert np.max(shp.area(shp.symmetric_difference(parts, actual))) < 1e-5
            a, b = mga_index.query(mga, predicate="intersects")
            sizes = shp.area(shp.intersection(mga[a], mga_lots[b]))
            check = {(x, y): p for x, y, p in zip(a, b, 100 * sizes / shp.area(mga_lots[b]), strict=True) if p > 0}
            assert set(check) == set(zip(i, j, strict=True))
            delta = max(abs(p - check[x, y]) for x, y, p in zip(i, j, pct, strict=True))
            print(f"Identical MGA2020 zone 55 catchment matches. Largest change in share {delta:.4f} percentage points")
            split = np.count_nonzero(np.bincount(j) > 1)
            substantial = np.count_nonzero(np.bincount(j[pct > 1]) > 1)
            print(f"{len(parts)} catchment intersections, {split} split sites, {substantial} with two or more above 1%")
            continue
        i, j, distance, clips = search_pairs(lots, shapes, scale, bounds)
        assert np.array_equal(partial, ~shp.covers(coverage, clips))
        matches = [nearby.pop((b, layer, str(labels[a]["source_id"]))) for a, b in zip(i, j, strict=True)]
        assert [labels[a].get("ASSET_NAME") or labels[a]["UNITID"] for a in i] == [s["name"] for s in matches]
        assert [labels[a].get("UNITTYPE_DESC") or labels[a]["UNITTYPE"] for a in i] == [s["kind"] for s in matches]
        np.testing.assert_allclose([s["distanceM"] for s in matches], distance, rtol=0, atol=1e-6)
        measured = distance > 0
        assert all(("distanceLine" in item) == ok for item, ok in zip(matches, measured, strict=True))
        segments = [item["distanceLine"] for item in matches if "distanceLine" in item]
        assert all(s["type"] == "LineString" for s in segments)
        check_gaps([s["coordinates"] for s in segments], distance[measured],
                   lots[j[measured]], shapes[i[measured]], register)
        a, b = mga_index.query(mga, predicate="dwithin", distance=RADIUS)
        cutoff_changes += len(set(zip(a, b, strict=True)) ^ set(zip(i, j, strict=True)))
        max_delta = max(max_delta, np.max(np.abs(shp.distance(mga[i], mga_lots[j]) - distance)))
        pieces = shp.intersection(shapes[i], clips[j])
        drawn = [shp.union_all(project([json.dumps(path) for path in s["paths"]])) for s in matches]
        assert not np.any(shp.is_empty(drawn))
        if layer == "mw_waterways":
            assert np.max(shp.hausdorff_distance(drawn, pieces)) < 1e-6
            np.testing.assert_allclose(shp.length(drawn), shp.length(pieces), rtol=0, atol=1e-6)
        else:
            assert np.max(shp.area(shp.symmetric_difference(drawn, pieces))) < 1e-5
        print(f"{layer} · {len(matches)} clipped features across {len(set(j))} sites, {len(set(j[distance == 0]))} touch")
    assert not shares and not nearby
    print(f"Pairs changed at {RADIUS} m across projections: {cutoff_changes}. Largest distance change {max_delta:.3f} m")
    print(f'{sum(bool(r["nearby"]) for r in rows)} sites with nearby features, {partial.sum()} partial windows')


if __name__ == "__main__":
    main()
