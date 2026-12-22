"""Compare the map, tree layers and register against the cached public WFS downloads.

There are no scene writes. A point inside a polygon is a spatial join only.
"""

import argparse
import gzip
import hashlib
import http.client
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import median
from urllib.parse import urlencode

import shapely as geo

from . import property_mcp
from .verify_property_api import get

DISTRICT = "data/property-register/mooroolbark/current.sqlite"
INDEX = "data/vicmap/tree-urban-mooroolbark.sqlite"
TAYLOR = "551b86d3f00d2e1c"


def check_files():
    with closing(sqlite3.connect(f"file:{INDEX}?mode=ro", uri=True)) as db:
        index = dict((k, (x, y, r, h)) for k, x, y, r, h in db.execute("SELECT ufi,lon,lat,radius,height FROM tree"))
        meta = json.loads(db.execute("SELECT details FROM provenance").fetchone()[0])
    assert meta["heightDates"] == ["2017-11-28", "2018-10-27"]
    assert meta["sourceDates"] == ["2019-10-23", "2019-11-05"]
    seen = set()
    for source in meta["pages"]:
        name = hashlib.sha256(source["url"].encode()).hexdigest()
        file = Path("data/vicmap/tree-urban-wfs") / f"{name}.json.gz"
        saved = json.loads(gzip.decompress(file.read_bytes()))
        assert saved["url"] == source["url"]
        assert hashlib.sha256(saved["text"].encode()).hexdigest() == saved["sha256"] == source["sha256"]
        page = json.loads(saved["text"])
        assert len(page["features"]) == page["numberMatched"] == page["numberReturned"] == source["count"]
        for feature in page["features"]:
            p = feature["properties"]
            key = p["ufi"]
            x, y = feature["geometry"]["coordinates"]
            ok = (
                p["feature_subtype"] in (None, "tree") and p["dense_canopy"] in ("0", "N")
                and p["source_md_id"] == meta["sourceId"] and p["height_md_id"] == meta["heightId"]
                and [p["source_begin_date"], p["source_end_date"]] == ["2019-10-23Z", "2019-11-05Z"]
                and [p["height_begin_date"], p["height_end_date"]] == ["2017-11-28Z", "2018-10-27Z"]
                and all(isinstance(p[k], (int, float)) for k in ("canopy_radius_m", "height_m"))
            )
            pair = (p["canopy_radius_m"], p["height_m"]) if ok else (None, None)
            assert index[key] == (x, y, *pair), key
            seen.add(key)
    assert seen == index.keys()
    print("Checked", len(meta["pages"]), "WFS files and", len(seen), "unique point records")
    return index


def check_district(index):
    with closing(sqlite3.connect(f"file:{DISTRICT}?mode=ro", uri=True)) as db:
        records = db.execute("SELECT object_id,geometry FROM canopy").fetchall()
        position = db.execute("SELECT lon,lat FROM coverage WHERE pfi=51696510").fetchone()
        scene = db.execute("SELECT scene FROM canopy WHERE object_id=?", (TAYLOR,)).fetchone()[0]
    shapes = geo.from_geojson([r[1] for r in records])
    # Small-area approximation for the screening counts. Classification in the app
    # uses the registered rings, including any gaps and current human review.
    radius = (geo.area(shapes) * 111319.49**2 * math.cos(math.radians(position[1])) / math.pi) ** .5
    keys = list(index)
    pts = geo.points([(v[0], v[1]) for v in index.values()])
    tree = geo.STRtree(pts)
    large = shapes[radius > 25]
    overlaps = [len(tree.query(poly, predicate="contains")) for poly in large]
    print("District outlines", len(records), "above 25 m equal-area radius", len(large),
          "with multiple records", sum(n > 1 for n in overlaps))
    patch = geo.from_geojson(dict(records)[TAYLOR])
    inside = {keys[i] for i in tree.query(patch, predicate="contains")}
    heights = [index[key][3] for key in inside if index[key][3] is not None]
    print("Taylor Road", len(inside), "points in patch, height min / median / max (m)",
          min(heights), median(heights), max(heights))
    return position, scene, patch, inside


def neighbourhood(lon, lat, scene=None):
    params = {"lon": lon, "lat": lat}
    if scene:
        params["scene"] = scene
    with closing(http.client.HTTPConnection(*property_mcp._target(), timeout=120)) as conn:
        conn.request("GET", "/api/map/estimates?" + urlencode(params))
        response = conn.getresponse()
        assert response.status == 200 and "no-store" in response.getheader("Cache-Control", "")
        return json.loads(response.read())


def check_view(index, lon, lat, scene=None):
    area = neighbourhood(lon, lat, scene)
    markers = {row["ufi"]: row for row in area["survey"]}
    assert len(markers) == len(area["survey"])
    metre = 6378137 * math.cos(math.radians(lat))

    def north(y):
        return math.log(math.tan(math.radians(45 + y / 2)))

    count = 0
    for key, (x, y, radius, height) in index.items():
        if abs(x-lon) > .003 or abs(y-lat) > .003 or not radius or not 0 < radius <= 25 or not 1.5 <= height <= 45:
            continue
        xy = (metre * math.radians(x-lon), metre * (north(y) - north(lat)))
        if math.hypot(*xy) <= 145:
            count += 1
            record = markers[key]
            assert math.dist(xy, record["xy"]) < .00001
            assert (radius, height) == (record["radius"], record["height"])
    assert count == len(markers) and count > 0
    print(f"Verified {count} marker positions, radii and heights at {lat:.6f}, {lon:.6f}")
    return area


def check_live(index, position, scene, patch, inside):
    for dx, dy in ((0, 0), (.00029, -.00037)):
        view = check_view(index, position[0]+dx, position[1]+dy, scene)
        obj, = [row for row in view["objects"] if row["id"] == TAYLOR]
        assert obj["footprintOnly"] and obj["canopyPatch"] and "vicmap" not in obj
        assert inside.issubset({m["ufi"] for m in view["survey"]})
        heights = [index[key][3] for key in inside]
        assert obj["patchHeights"] == {
            "count": len(heights), "low": min(heights), "high": max(heights), "median": median(heights)
        }
    home = check_view(index, 145.3125228881836, -37.79043960571289)
    assert all(not item.get("canopyPatch") for item in home["objects"] if item.get("vicmap"))
    prefix = "/properties/vicmap-addr-51696510/layers/"
    outline, = [f for f in get(prefix+"trees")["features"] if f["properties"].get("area", 0) > 1900]
    assert geo.hausdorff_distance(geo.from_geojson(json.dumps(outline["geometry"])), patch) < 1e-8
    assert "height" not in outline["properties"] and "patch" in outline["properties"]["label"]
    markers = {}
    offset = 0
    while True:
        data = get(prefix+"survey?limit=10&offset="+str(offset))
        for row in data["features"]:
            p = row["properties"]
            key, = [fact["value"] for fact in p["facts"] if fact["name"] == "Survey ID"]
            assert key not in markers
            x, y = row["geometry"]["coordinates"]
            assert math.dist((x, y), index[key][:2]) < 1e-8
            assert (p.get("radius"), p.get("height")) == index[key][2:]
            markers[key] = (x, y)
        offset = data["page"]["nextOffset"]
        if offset is None:
            break
        assert offset == len(markers)
    assert data["page"]["total"] == len(markers)
    assert {k for k, p in markers.items() if geo.contains_xy(patch, *p)} == inside
    print("Verified", len(markers), "property survey rows including all", len(inside), "patch points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Also check local Next map and paginated property API")
    args = parser.parse_args()
    points = check_files()
    example = check_district(points)
    if args.live:
        check_live(points, *example)
