"""Cross-check line searches from the source GeoJSON, without the derived join tables."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely as shp
from pyproj import Transformer

from .verify_service_levels import DISTRICT, PACKAGE, read

PROJECT = Transformer.from_crs("EPSG:4326", "EPSG:7855", always_xy=True)


def metric(geometries):
    return shp.transform(geometries, PROJECT.transform, interleaved=False)


def examine(layer, filename, sites, outlines, inset, has_inset):
    features = json.loads(filename.read_bytes())["features"]
    if layer == "vic_watercourses":
        features = [f for f in features if f["properties"]["water_class"] in {"channel_drain", "drain"}]
    routes = metric(shp.from_geojson([json.dumps(f["geometry"]) for f in features]))
    # Query the lot tree with the source lines. A touch, including a segment
    # coincident with the lot boundary, does not cross the lot interior.
    line, site = shp.STRtree(outlines).query(routes, predicate="intersects")
    positive = shp.relate_pattern(routes[line], outlines[site], "1********")
    line, site = line[positive], site[positive]
    retained = shp.length(shp.intersection(routes[line], inset[site])) >= 1
    hits = defaultdict(dict)
    for i, j, check in zip(line, site, retained, strict=True):
        record = str(features[i]["properties"]["source_id"])
        assert record not in hits[j]
        hits[j][record] = bool(check)
    rows = {}
    for j, records in hits.items():
        kept = sorted(key for key, value in records.items() if value)
        rows[str(sites[j])] = {
            "firstSourceId": min(kept or records),
            "lines": len(records),
            "insetLines": len(kept) if has_inset[j] else None,
        }
    return rows


def main():
    data = json.loads(Path(sys.argv[1]).read_bytes())
    header = data["info"]
    with PACKAGE.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == header["sha256"]
    assert header["insetM"] == 2 and header["minLineM"] == 1
    with read(DISTRICT) as db:
        keys, raw = zip(*db.execute("SELECT id, lot FROM site ORDER BY id"), strict=True)
    outlines = metric(shp.from_geojson(raw))
    inset = shp.buffer(outlines, -2, join_style="mitre")
    assert np.all(shp.is_valid(outlines)) and np.all(shp.is_valid(inset))
    has_inset = ~shp.is_empty(inset)
    assert len(keys) == 9917 and np.count_nonzero(~has_inset) == 51
    root = PACKAGE.parent
    with (root / "layers.csv").open(encoding="utf-8-sig") as handle:
        files = {r["layer"]: root / r["file"] for r in csv.DictReader(handle) if r["collection"] == "main"}
    checksums = dict(reversed(row.split("  ", 1)) for row in (root / "SHA256SUMS").read_text().splitlines())
    assert len(data["result"]) == len(header["options"]) == 11
    pairs = unavailable = 0
    for option in header["options"]:
        key = option["layer"]
        path = files[key]
        assert path.resolve().is_relative_to(root.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksums[str(path.relative_to(root))]
        rows = examine(key, path, keys, outlines, inset, has_inset)
        expected = data["result"][key]
        assert rows.keys() == expected.keys(), (key, len(rows), len(expected))
        for site, row in rows.items():
            assert expected[site] == row, (key, site, row, expected[site])
        kept = sum(1 for row in rows.values() if row["insetLines"])
        missing = sum(row["insetLines"] is None for row in rows.values())
        assert (len(rows), kept, missing) == (option["sites"], option["retainedSites"], option["unavailableSites"])
        pairs += sum(row["lines"] for row in rows.values())
        unavailable += sum(row["lines"] for row in rows.values() if row["insetLines"] is None)
        print(f"{key} · {len(rows)} sites, {kept} retained, {missing} unavailable", flush=True)
    assert pairs == 26434 and unavailable == 7
    print(f"Checked {pairs} site and line pairs in MGA 2020 zone 55, including {unavailable} with no usable inset.")


if __name__ == "__main__":
    main()
