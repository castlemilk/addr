"""Freeze the public Vicmap Hydro features for the district, without sending an address.

Keep complete source geometries. WFS selects bounding boxes and can include
points or long features that turn out not to be near any registered lot.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from shapely.geometry import box, shape

from .rainfall import ROOT, encode, write_file
from .vicmap_streets import BOUNDS, feature_pages

FOLDER = ROOT / "hydro"
CACHE = FOLDER / "source"
OUTPUT = FOLDER / "hydro.json"
# The reader and both maps use this same classification. Refuse new codes
# before replacing a working snapshot, so an update cannot hide a layer.
CATALOGUE = json.loads((Path(__file__).resolve().parents[2] / "src/lib/design/vicmap-hydro.json").read_bytes())
LAYERS = {name: value["type"] for name, value in CATALOGUE["files"].items()}
CODES = {layer: {code for group in CATALOGUE["groups"].values() if group["source"] == layer
                for code in group["codes"]} for layer in LAYERS}
WINDOW = box(*BOUNDS)


def record(layer, row):
    p = row["properties"]
    geometry = row["geometry"]
    geom = shape(geometry)
    if (
        row["type"] != "Feature"
        or not row["id"].startswith(layer + ".")
        or geom.geom_type != LAYERS[layer]
        or geom.has_z
        or geom.is_empty
        or not geom.is_valid
        or not all(0 < value < 180 for value in geom.bounds[::2])
        or not all(-90 < value < 0 for value in geom.bounds[1::2])
    ):
        raise ValueError(f"Invalid geometry or identity for {row['id']}")
    # Vicmap includes quality code zero on some drain records.
    for key in ("ufi", "pfi", "feature_quality_id"):
        minimum = 0 if key == "feature_quality_id" else 1
        if type(p[key]) is not int or not minimum <= p[key] < 2**32:
            raise ValueError(f"Invalid {key} for {row['id']}")
    # This is a record creation stamp, not an installation or field check.
    stamp = dt.datetime.fromisoformat(p["create_date_ufi"])
    if stamp.tzinfo is None or not isinstance(p.get("name") or "", str):
        raise ValueError(f"Missing record metadata for {row['id']}")
    if p["feature_type_code"] not in CODES[layer]:
        raise ValueError(f"Unrecognised {layer} code {p['feature_type_code']!r}")
    # The Yarra River bounding box covers the district, but its polygon
    # misses it. Keep the original download for the independent check.
    if not geom.intersects(WINDOW):
        return None
    return {
        "sourceId": row["id"],
        "name": p.get("name") or "",
        "geometry": geometry,
        "vicmap": {
            "ufi": p["ufi"],
            "pfi": p["pfi"],
            "code": p["feature_type_code"],
            "qualityId": p["feature_quality_id"],
            "created": p["create_date_ufi"],
        },
    }


def build(cache: Path = CACHE, output: Path = OUTPUT, download=False):
    cache.mkdir(parents=True, exist_ok=True)
    sources = {}
    identifiers = set()
    for layer in LAYERS:
        rows, pages = feature_pages(layer, cache, download, BOUNDS)
        features = [item for row in rows if (item := record(layer, row)) is not None]
        for item in features:
            key = item["vicmap"]["ufi"]
            if key in identifiers:
                raise ValueError(f"Repeated feature identifier {key}")
            identifiers.add(key)
        sources[layer] = {"pages": pages, "features": features, "outside": len(rows) - len(features)}
        print(layer, len(features), "of", len(rows), pages[0]["fetched"])
    raw = encode({"schema": 1, "bounds": BOUNDS, "sources": sources})
    checksum = hashlib.sha256(raw).hexdigest()
    write_file(output, raw)
    write_file(output.with_suffix(".sha256"), checksum.encode())
    print(f"{len(identifiers)} public Vicmap Hydro records · {checksum[:24]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    build(download=parser.parse_args().download)
