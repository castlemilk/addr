"""Check site and address-pin geometry independently, with optional API replay."""

import argparse
import json
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import shapely as sh
from pyproj import Geod, Transformer

from .verify_property_api import get, layer_pages

BASE = Path("data/property-register")
LOCAL = BASE / "current.sqlite"
DISTRICT = BASE / "mooroolbark/current.sqlite"
GEOD = Geod(ellps="WGS84")


def rows(path):
    # Group by the source surface, independently of the app's feature list.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        surfaces = dict(db.execute("SELECT id,surface FROM property"))
        shapes = dict(db.execute("SELECT id,geometry FROM surface"))
        for uuid, x, y, raw in db.execute("SELECT uuid,lon,lat,property_ids FROM record"):
            ids = {surfaces.get(key) for key in json.loads(raw)}
            if len(ids) == 1 and None not in ids:
                yield uuid, x, y, shapes[ids.pop()]


def compare(path, checks):
    keys, x, y, geometry = zip(*rows(path.resolve()), strict=True)
    x, y = np.array(x), np.array(y)
    sites = sh.from_geojson(geometry)
    points = sh.points(x, y)
    expected = np.where(sh.contains(sites, points), "inside", np.where(sh.touches(sites, points), "boundary", "outside"))
    measurements = [checks[key] for key in keys]
    for uuid, item, relation in zip(keys, measurements, expected, strict=True):
        assert item["relation"] == relation, (uuid, item, relation)
    # Densify the original lon/lat segments before projecting. Long rural
    # edges curve in MGA. Measure from the projected closest point on the
    # boundary (including holes), never to the polygon interior.
    edges = sh.boundary(sites)
    tx = Transformer.from_crs(4326, 7855, always_xy=True)
    lines = sh.transform(sh.segmentize(edges, .0002), tx.transform, interleaved=False)
    projected = sh.transform(points, tx.transform, interleaved=False)
    nearest = sh.get_point(sh.shortest_line(projected, lines), 1)
    lon, lat = tx.transform(sh.get_x(nearest), sh.get_y(nearest), direction="INVERSE")
    reference = GEOD.inv(x, y, lon, lat)[2]
    actual = np.array([m["edgeDistanceM"] for m in measurements])
    closest_x = np.array([m["nearestEdge"]["lon"] for m in measurements])
    closest_y = np.array([m["nearestEdge"]["lat"] for m in measurements])
    # Two edges can tie. Require a point on the original boundary at the
    # reported distance, without requiring the same side of a symmetric site.
    assert sh.distance(sh.points(closest_x, closest_y), edges).max() < 1e-10
    assert np.max(np.abs(GEOD.inv(x, y, closest_x, closest_y)[2] - actual)) < .000501
    delta = np.abs(reference - actual)
    worst = np.argmax(delta)
    assert delta[worst] < .001, (keys[worst], delta[worst])
    print(path, dict(Counter(expected.tolist())), "Largest numerical difference", round(delta[worst], 7), "m")
    return set(keys)


def search_keys(obj):
    """Rebuild each search from all its GeoJSON pages with its own token."""
    summary = obj["surroundings"]
    total = sum(summary[field] for field in ("parcels", "casements", "lines"))
    keys = []
    uuid = obj["address"]["uuid"]
    for page in layer_pages(uuid, "surroundings", total, limit=100):
        assert page["surroundings"] == summary
        for feature in page["features"]:
            props = feature["properties"]
            record = props["surrounding"]
            assert props["addressUuid"] == uuid
            keys.append(record["layer"] + "." + record["ufi"])
    assert len(keys) == len(set(keys)) == total
    return keys


def compare_searches(local, vicmap, comparison):
    left, right = local.get("surroundings"), vicmap.get("surroundings")
    if not left or not right or any(left[k] != right[k] for k in ("version", "radiusM")):
        assert comparison is None
        return "unavailable"
    first, second = search_keys(local), search_keys(vicmap)
    assert comparison == {
        "version": left["version"], "radiusM": left["radiusM"],
        "localOnly": [key for key in first if key not in second],
        "shared": [key for key in first if key in second],
        "vicmapOnly": [key for key in second if key not in first],
    }
    if len(first) != len(second):
        return "different totals"
    return "identical records" if set(first) == set(second) else "same totals, different records"


def replay(checks):
    with closing(sqlite3.connect(DISTRICT.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        conflicts = {uuid for uuid, in db.execute("SELECT local_uuid FROM local_link WHERE reason='position_conflict'")}
    outside = {key for key, obj in checks.items() if obj["relation"] == "outside"}
    seen = set()
    comparisons = Counter()
    for uuid in sorted(outside):
        obj = get("/properties/" + uuid)
        address = obj["address"]
        assert address["uuid"] == uuid
        check = obj["pinCheck"].copy()
        other = check.pop("vicmapAlternative", None)
        assert check == checks[uuid], (uuid, check)
        if other is None:
            continue
        assert uuid in conflicts
        point = other["address"]
        result = get("/properties/" + point["uuid"])
        assert result["address"] == point
        reverse = result["pinCheck"].copy()
        reciprocal = reverse.pop("localAlternative")
        assert reverse == checks[point["uuid"]] and reverse["relation"] == "inside"
        assert reciprocal["address"] == address
        assert reciprocal["edgeDistanceM"] == check["edgeDistanceM"]
        assert reciprocal["separationM"] == other["separationM"]
        assert reciprocal.get("nearby") == other.get("nearby")
        assert result["titles"] == obj["titles"] and len(obj["titles"]) == 1
        assert other["edgeDistanceM"] == result["pinCheck"]["edgeDistanceM"]
        comparisons[compare_searches(obj, result, other.get("nearby"))] += 1
        distance = GEOD.inv(address["lon"], address["lat"], point["lon"], point["lat"])[2]
        assert abs(distance - other["separationM"]) < .001
        for label in (address["name"].split(",")[0], point["name"].split(" MOOROOLBARK")[0]):
            options = get("/search?" + urlencode({"q": label}))["results"]
            hits = {o["uuid"]: o for o in options if o["uuid"] in (uuid, point["uuid"])}
            assert set(hits) == {uuid, point["uuid"]}
            assert all(o["ambiguous"] and o["sharedBoundary"] for o in hits.values())
            assert all(row["preview"]["pinCheck"] == checks[key] for key, row in hits.items())
        seen.add(uuid)
    assert seen == conflicts, (seen - conflicts, conflicts - seen)
    print("Nearby searches at both pins", dict(comparisons))
    for key in ("29790", "vicmap-addr-50999467", "1", "1128", "2001"):
        obj = get("/properties/" + key)
        assert obj.get("pinCheck") == checks.get(obj["address"]["uuid"])
        if key in {"1128", "2001"}:
            assert "pinCheck" not in obj
    print("Live API verified", len(outside), "outside pins,", len(seen), "separate Vicmap addresses, both search labels and five controls.")


def verify(live):
    results = json.loads(subprocess.check_output(["node", "scripts/test-pin-check.mjs", "--register"]))
    keys = compare(LOCAL, results) | compare(DISTRICT, results)
    assert keys == set(results)
    if live:
        replay(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    verify(parser.parse_args().live)
