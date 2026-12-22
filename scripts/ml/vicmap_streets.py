"""Freeze the two public Vicmap layers used to locate street frontages.

A fixed district request never contains a selected address. Keep complete raw
responses and verify them offline before deriving any roadside estimates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.parse import urlencode

import requests

ROOT = Path("data/vicmap/streets")
BOUNDS = (145.294, -37.8055, 145.3564, -37.7555)
SOURCES = {
    "tr_road": "https://discover.data.vic.gov.au/en_AU/dataset/vicmap-transport-road-line",
    "road_casement_polygon": "https://discover.data.vic.gov.au/dataset/vicmap-property-road-casement-polygon",
}
CREDIT = "Vicmap Transport and Vicmap Property © State of Victoria, Department of Transport and Planning, CC BY 4.0"


def query(layer: str, bounds=BOUNDS, *, epsg=4326):
    west, south, east, north = bounds
    return "https://opendata.maps.vic.gov.au/geoserver/wfs?" + urlencode(
        {
            "service": "WFS",
            "request": "GetFeature",
            "version": "2.0.0",
            "srsName": f"EPSG:{epsg}",
            "outputFormat": "application/json",
            "typeNames": "open-data-platform:" + layer,
            "bbox": f"{south},{west},{north},{east},urn:ogc:def:crs:EPSG::4326",
        }
    )


def feature_pages(layer, directory, download, bounds, page=4000, *, epsg=4326):
    """GeoServer caps results at 5,000. Reject missing, repeated or reordered pages."""
    rows, manifest = [], []
    total = None
    previous = -1
    while total is None or len(rows) < total:
        offset = len(rows)
        url = query(layer, bounds, epsg=epsg) + f"&count={page}&startIndex={offset}&sortBy=ufi"
        path = directory / f"{layer}-{offset}.json"
        if download:
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
        raw = path.read_bytes()
        payload = json.loads(raw)
        features = payload.get("features", [])
        count = payload.get("numberMatched")
        if (
            payload.get("type") != "FeatureCollection"
            or payload.get("crs", {}).get("properties", {}).get("name")
            != f"urn:ogc:def:crs:EPSG::{epsg}"
            or not isinstance(count, int)
            or not 0 < count <= 100_000
            or (total is not None and count != total)
            or not payload.get("timeStamp")
            or len(features) != payload.get("numberReturned")
            or len(features) != min(page, count - offset)
        ):
            raise ValueError(f"Incomplete Vicmap response for {layer} at {offset}")
        total = count
        for f in features:
            current = f["properties"]["ufi"]
            if current <= previous:
                raise ValueError(f"Invalid or repeated {layer} feature {f.get('id')}")
            previous = current
        rows.extend(features)
        manifest.append(
            {
                "url": url,
                "count": len(features),
                "fetched": payload["timeStamp"],
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return rows, manifest


def check(layer, raw):
    data = json.loads(raw)
    n = data.get("numberMatched")
    features = data["features"]
    geometry = "Polygon" if layer == "road_casement_polygon" else "LineString"
    if (
        data.get("type") != "FeatureCollection"
        or data.get("crs", {}).get("properties", {}).get("name") != "urn:ogc:def:crs:EPSG::4326"
        or not n
        or n != data.get("numberReturned")
        or n != len(features)
        or len({f["properties"]["pfi"] for f in features}) != n
        or any(f["geometry"]["type"] != geometry or not f["properties"]["pfi"] for f in features)
        or not data.get("timeStamp")
    ):
        raise ValueError(f"Unexpected or incomplete Vicmap data for {layer}")
    return features, {
        "url": query(layer),
        "dataset": SOURCES[layer],
        "count": n,
        "fetched": data["timeStamp"],
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fetch(root: Path, from_files: Path | None = None):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        working = Path(directory)
        metadata = {}
        for layer in SOURCES:
            if from_files:
                raw = (from_files / (layer + ".json")).read_bytes()
            else:
                response = requests.get(query(layer), timeout=90)
                response.raise_for_status()
                raw = response.content
            _, metadata[layer] = check(layer, raw)
            (working / (layer + ".json")).write_bytes(raw)
        manifest = json.dumps(
            {
                "bounds": BOUNDS,
                "layers": metadata,
                "credit": CREDIT,
                "licence": "https://creativecommons.org/licenses/by/4.0/",
            },
            indent=2,
        )
        (working / "sources.json").write_text(manifest)
        code = hashlib.sha256(manifest.encode()).hexdigest()[:16]
        if not (root / code).exists():
            working.rename(root / code)
        read(root / code)
        # One atomic switch only after both feeds validate.
        with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as current:
            current.write(code)
        Path(current.name).replace(root / "current")
        print(manifest)
        print(root / code)


def read(folder: Path | None = None):
    if folder is None:
        code = (ROOT / "current").read_text().strip()
        if len(code) != 16 or not all(c in "0123456789abcdef" for c in code):
            raise ValueError("Invalid street source version")
        folder = ROOT / code
    manifest = (folder / "sources.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest()[:16] != folder.name:
        raise ValueError("Street source manifest changed")
    sources = json.loads(manifest)
    data = {}
    for layer in SOURCES:
        data[layer], metadata = check(layer, (folder / (layer + ".json")).read_bytes())
        if metadata != sources["layers"][layer]:
            raise ValueError("Street source changed")
    return data, sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.offline:
        print(json.dumps(read()[1], indent=2))
    else:
        fetch(ROOT)
