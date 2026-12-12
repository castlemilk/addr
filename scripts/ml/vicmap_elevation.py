"""Freeze Vicmap metro contours and spot heights for the supported study areas."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import requests

from .vicmap_streets import BOUNDS, query

ROOT = Path("data/vicmap/elevation")
REGIONS = {
    "mooroolbark": BOUNDS,
    "ringwood": (145.195, -37.855, 145.239, -37.788),
}
CONTOURS = "el_contour_1to5m"
SPOTS = "el_grnd_surface_point_1to5m"
LAYERS = {CONTOURS: "LineString", SPOTS: "Point"}
SOURCE = "https://discover.data.vic.gov.au/dataset/vicmap-elevation-1-5-contours-relief"
CREDIT = "Vicmap Elevation © State of Victoria, Department of Transport and Planning, CC BY 4.0"
PAGE = 4000


def pages(layer, directory, download, bounds=BOUNDS):
    """GeoServer caps results at 5,000. Reject missing, repeated or reordered pages."""
    rows, manifest = [], []
    total = None
    previous = -1
    while total is None or len(rows) < total:
        offset = len(rows)
        url = query(layer, bounds) + f"&count={PAGE}&startIndex={offset}&sortBy=ufi"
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
            != "urn:ogc:def:crs:EPSG::4326"
            or not isinstance(count, int)
            or not 0 < count <= 100_000
            or (total is not None and count != total)
            or not payload.get("timeStamp")
            or len(features) != payload.get("numberReturned")
            or len(features) != min(PAGE, count - offset)
        ):
            raise ValueError(f"Incomplete Vicmap response for {layer} at {offset}")
        total = count
        for f in features:
            p = f["properties"]
            geom = f["geometry"]
            xy = geom["coordinates"] if layer == CONTOURS else [geom["coordinates"]]
            if (
                geom["type"] != LAYERS[layer]
                or p["ufi"] <= previous
                or not math.isfinite(p["altitude"])
                or not 0 < p["altitude"] < 1000
                or len(xy) < (2 if layer == CONTOURS else 1)
                or any(not (144 < x < 147 and -39 < y < -36) for x, y in xy)
            ):
                raise ValueError(f"Invalid or repeated elevation feature {f.get('id')}")
            previous = p["ufi"]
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


def snapshot(directory, download=False, bounds=BOUNDS):
    features, layers = {}, {}
    for name in LAYERS:
        features[name], layers[name] = pages(name, directory, download, bounds)
    metadata = {
        "bounds": list(bounds),
        "layers": layers,
        "source": SOURCE,
        "credit": CREDIT,
        "licence": "https://creativecommons.org/licenses/by/4.0/",
        "survey": "1970s–1980s Melbourne Water",
        "datum": "AHD",
        "unit": "m",
    }
    return features, metadata


def read(directory=None, *, region="mooroolbark"):
    if directory is None:
        root = ROOT / region
        version = (root / "current").read_text().strip()
        if len(version) != 16 or not all(c in "0123456789abcdef" for c in version):
            raise ValueError("Invalid Vicmap elevation snapshot")
        directory = root / version
    raw = (directory / "sources.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()[:16] != directory.name:
        raise ValueError("Elevation manifest changed")
    features, metadata = snapshot(directory, bounds=REGIONS[region])
    if metadata != json.loads(raw):
        raise ValueError("Elevation source changed")
    return features, metadata


def fetch(region):
    root = ROOT / region
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as name:
        directory = Path(name)
        _, metadata = snapshot(directory, download=True, bounds=REGIONS[region])
        raw = json.dumps(metadata, indent=2).encode()
        (directory / "sources.json").write_bytes(raw)
        version = hashlib.sha256(raw).hexdigest()[:16]
        if not (root / version).exists():
            directory.rename(root / version)
        result = read(root / version, region=region)
        with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as current:
            current.write(version)
        Path(current.name).replace(root / "current")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--region", action="append", choices=list(REGIONS))
    args = parser.parse_args()
    for region in args.region or REGIONS:
        data, sources = read(region=region) if args.offline else fetch(region)
        root = ROOT / region
        print(sources["credit"], sources["survey"], root / (root / "current").read_text())
        print({k: len(features) for k, features in data.items()})
