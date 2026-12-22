"""Check every selected pin and feature from the original MGA2020 WFS files.

Use all source geometries, an independent projected closest point and geodesic
distances. The importer uses a spatial index and a local projection per pin.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from urllib.parse import parse_qs, urlsplit

import numpy as np
import shapely as sh
from pyproj import Geod, Transformer

from .verify_property_api import layer_pages
from .vicmap_surroundings import BOUNDS, DISTRICT, MOOROOLBARK, OUTPUT, REGISTER

PROJECT = Transformer.from_crs(4326, 7855, always_xy=True).transform
INVERSE = Transformer.from_crs(7855, 4326, always_xy=True).transform
GEOD = Geod(ellps="WGS84")


def original_entries(pages, cache, bounds):
    seen, totals = Counter(), {}
    entries = {}
    for page in pages:
        layer = page["layer"]
        query = parse_qs(urlsplit(page["download"]).query)
        assert query["typeNames"] == ["open-data-platform:"+layer] and query["srsName"] == ["EPSG:7855"]
        assert query["startIndex"] == [str(seen[layer])]
        west, south, east, north = bounds
        assert query["bbox"] == [f"{south},{west},{north},{east},urn:ogc:def:crs:EPSG::4326"]
        raw = (cache/f"{layer}-{seen[layer]}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == page["sha256"]
        source = json.loads(raw)
        assert page["retrieved"] == source["timeStamp"]
        assert source["crs"]["properties"]["name"].endswith("::7855")
        assert len(source["features"]) == page["records"] == source["numberReturned"]
        assert source["numberMatched"] == totals.setdefault(layer, source["numberMatched"])
        seen[layer] += len(source["features"])
        for f in source["features"]:
            props = f["properties"]
            if layer == "parcel_view" and props["status"] != "A":
                continue
            if layer != "tr_road" and props["z_level"] != "G":
                continue
            item = {"layer": layer, "ufi": str(props["ufi"]), "pfi": str(props["pfi"])}
            if layer == "tr_road":
                item["featureType"] = props["feature_type_code"]
                if props.get("ezi_road_name_label"):
                    item["name"] = props["ezi_road_name_label"]
            identity = (layer, item["ufi"])
            assert identity not in entries
            entries[identity] = item, sh.geometry.shape(f["geometry"])
    assert dict(seen) == totals and set(seen) == {"parcel_view", "tr_road", "road_casement_polygon"}
    return entries


def identify(item):
    return item["layer"], item["ufi"]


def api(uuid, matches, records, version, sources, limit, pin, originals):
    results, nearest = [], None
    for response in layer_pages(uuid, "surroundings", len(matches), limit=limit):
        summary = response["surroundings"]
        assert summary["version"] == version and summary["radiusM"] == 120
        assert summary["sources"] == sources
        if nearest is None:
            nearest = summary["nearestTransport"]
        assert summary["nearestTransport"] == nearest
        assert summary["atPin"] == [{**records[identify(m)]["record"], **m} for m in matches if m["relation"] != "nearby"]
        counts = Counter(m["layer"] for m in matches)
        assert (summary["parcels"], summary["casements"], summary["lines"]) == (
            counts["parcel_view"], counts["road_casement_polygon"], counts["tr_road"])
        results.extend(response["features"])
    # All matches have independently checked distances, ordering and source
    # classifications. Compare the full record, including the endpoint, even
    # when the closest feature of a type is on a later page.
    expected = {}
    for feature, match in zip(results, matches, strict=True):
        row = originals[identify(match)][0]
        if row["layer"] == "road_casement_polygon":
            kind = "roadCasement"
        elif row.get("featureType") == "trail":
            kind = "trail"
        elif row.get("featureType") == "road":
            label = row.get("name", "").strip().casefold()
            kind = "namedRoad" if label and label != "unnamed" else "unnamedRoad"
        else:
            continue
        expected.setdefault(kind, feature["properties"]["surrounding"])
    assert nearest == expected, (uuid, nearest, expected)
    contacts, edges, lengths = [], [], []
    for f, match in zip(results, matches, strict=True):
        key = identify(match)
        item = records[key]
        actual = f["properties"]["surrounding"]
        if match["relation"] == "nearby":
            target = actual.pop("nearestPoint")
            contacts.append((target["lon"], target["lat"]))
            original = originals[key][1]
            edges.append(original if original.geom_type == "LineString" else original.boundary)
            lengths.append(match["distanceM"])
        assert f["properties"] == {"addressUuid": uuid, "surrounding": {**item["record"], **match}}
        assert f["geometry"] == item["geometry"]
    if not contacts:
        return 0., 0.
    # Multiple points may tie for the minimum. Test the endpoint against both
    # the original MGA2020 linework and the pin, without assuming a tie order.
    x, y = pin
    lon, lat = np.asarray(contacts).T
    gap = sh.distance(sh.points(*PROJECT(lon, lat)), edges).max()
    length = GEOD.inv([x]*len(lon), [y]*len(lon), lon, lat)[2]
    residual = np.abs(length-lengths).max()
    assert gap < .001 and residual < .001, (uuid, gap, residual)
    return float(gap), float(residual)


def tiles(raw, folder, district):
    if not district:
        yield json.loads(raw)
        return
    manifest = json.loads(raw)
    assert manifest["schema"] == 1 and manifest["tiles"] and manifest["scale"] == 200
    for name, digest in manifest["tiles"].items():
        chunk = (folder/"tiles"/(digest+".json")).read_bytes()
        assert hashlib.sha256(chunk).hexdigest() == digest
        part = json.loads(chunk)
        assert part["pins"]
        for pin in part["pins"]:
            x, y = math.floor(200*pin["lon"]), math.floor(200*pin["lat"])
            assert f"{x}_{y}" == name
        yield part


def addresses(bounds, district):
    west, south, east, north = bounds
    with closing(sqlite3.connect(f"file:{REGISTER}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT lon,lat,uuid FROM addresses WHERE state='VIC' ORDER BY id").fetchall()
    if district:
        with closing(sqlite3.connect(f"file:{DISTRICT}?mode=ro", uri=True)) as db:
            rows.extend(db.execute("""SELECT r.lon, r.lat, 'vicmap-addr-'||pfi FROM official
                                  JOIN record r ON r.address_id=pfi WHERE active AND numbered AND inside_boundary"""))
    registered, counts = {}, Counter()
    for x, y, uuid in rows:
        if west+.002 <= x <= east-.002 and south+.002 <= y <= north-.002:
            registered.setdefault((x, y), uuid)
            counts[x, y] += 1
    return registered, counts


def verify(live=False, *, district=False, output=None):
    bounds = MOOROOLBARK if district else BOUNDS
    output = output or (OUTPUT.parent/"mooroolbark"/OUTPUT.name if district else OUTPUT)
    raw = output.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert output.with_suffix(".sha256").read_text().strip() == digest
    registered, counts = addresses(bounds, district)
    seen, used, categories = set(), set(), Counter()
    sources = None
    pairs = expanded = 0
    worst = worst_gap = worst_length = 0.
    for index, data in enumerate(tiles(raw, output.parent, district)):
        assert data["radiusM"] == 120 and data["schema"] == 1 and tuple(data["bounds"]) == bounds
        if sources is None:
            sources = data["sources"]
            source = original_entries(sources, output.parent/"source", bounds)
            keys = list(source)
            shapes = np.asarray([shape for _, shape in source.values()])
            tree = sh.STRtree(shapes)
        assert sources == data["sources"]
        records = {}
        for f in data["records"]:
            key = identify(f["record"])
            assert key not in records and source[key][0] == f["record"]
            actual = sh.transform(sh.geometry.shape(f["geometry"]), PROJECT, interleaved=False)
            assert actual.equals_exact(source[key][1], tolerance=.001), key
            records[key] = f
        matched = set()
        for pin in data["pins"]:
            x, y = pin["lon"], pin["lat"]
            origin = sh.Point(*PROJECT(x, y))
            # The projected index has a wider cut than the exact geodesic test.
            ids = tree.query(origin, predicate="dwithin", distance=120.25)
            ends = sh.get_point(sh.shortest_line(origin, shapes[ids]), 1)
            lon, lat = INVERSE(sh.get_x(ends), sh.get_y(ends))
            distances = GEOD.inv([x]*len(ids), [y]*len(ids), lon, lat)[2]
            expected = {keys[i]: d for i, d in zip(ids, distances, strict=True) if d <= 120}
            matches = pin["matches"]
            assert set(map(identify, matches)) == expected.keys() and len(matches) == len(expected), (x, y, set(map(identify, matches)) ^ expected.keys())
            assert matches == sorted(matches, key=lambda m: (m["distanceM"], m["layer"], m["ufi"]))
            for match in matches:
                key = identify(match)
                difference = abs(expected[key]-match["distanceM"])
                worst = max(worst, difference)
                assert difference < .001, (x, y, key, difference)
                geom = source[key][1]
                relation = "nearby"
                if expected[key] < .001 and geom.intersects(origin):
                    relation = "inside" if geom.geom_type != "LineString" and geom.contains(origin) else "boundary"
                assert relation == match["relation"]
                categories[match["layer"], relation] += 1
            assert (x, y) in registered and (x, y) not in seen
            seen.add((x, y))
            matched.update(expected)
            pairs += len(matches)
            expanded += len(matches)*counts[x, y]
            if live:
                gap, residual = api(registered[x, y], matches, records, digest[:24], sources,
                                    100 if district else None, (x, y), source)
                worst_gap = max(worst_gap, gap)
                worst_length = max(worst_length, residual)
        assert matched == records.keys()
        used.update(matched)
        if district and (index+1) % 10 == 0:
            print(len(seen), "of", len(registered), "pins checked", flush=True)
    assert seen == registered.keys()
    print(dict(categories))
    if live:
        print("Endpoint to original line", round(worst_gap, 7), "m, length difference", round(worst_length, 7), "m maximum")
    print(len(registered), "pins,", sum(counts.values()), "address records,", len(used), "features,", pairs,
          "matches,", expanded, "address matches. Maximum difference", round(worst, 7), "m. Live API", live)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also compare every pin to the live paged property API.")
    parser.add_argument("--mooroolbark", action="store_true", help="Check the local and district registers near Mooroolbark.")
    args = parser.parse_args()
    verify(args.live, district=args.mooroolbark)
