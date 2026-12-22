"""Freeze public parcel, line and protected-area evidence for a fixed district.

Reuse the separately verified planning release. Never send address selections,
user geometry or draft settings to a data provider.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import requests

from .street_index import DISTRICT, readonly
from .vicmap_streets import BOUNDS, query

CACHE = Path("data/vicmap/constraints")
CREDIT = "Vicmap Property, Designated Bushfire Prone Area and Victorian Heritage Register © State of Victoria, CC BY 4.0"
PAGE = 4000
DATA = "https://discover.data.vic.gov.au/dataset/"
PARCEL, BOUNDARY, BPA, HERITAGE = (
    "v_s_parcel_approved",
    "cad_area_bdy",
    "bushfire_prone_area",
    "heritage_register",
)
SOURCES = {
    PARCEL: DATA + "vicmap-property-parcel-polygon-with-approved-parcel-detail",
    BOUNDARY: DATA + "vicmap-property-cadastral-area-boundary-line",
    BPA: DATA + "designated-bushfire-prone-area-bpa",
    HERITAGE: DATA + "victorian-heritage-register",
}
LINKS = "parcel_property"
JOIN_URL = DATA + "vicmap-property-parcel-and-property-join-table"
BATCH = 260
KEYS = {
    PARCEL: ("parcel_ufi", "parv_ufi"),
    BOUNDARY: ("ufi",),
    BPA: ("lga_code",),
    HERITAGE: ("ufi",),
}


def checked(layer, raw, offset, expected, previous):
    """A missing, reordered or duplicated page must never turn into an empty layer."""
    payload = json.loads(raw)
    features = payload["features"]
    count = payload["numberMatched"]
    if (
        payload.get("type") != "FeatureCollection"
        or payload["crs"]["properties"]["name"] != "urn:ogc:def:crs:EPSG::4326"
        or not isinstance(count, int)
        or not 0 < count <= 250_000
        or (expected is not None and count != expected)
        or len(features) != min(PAGE, count - offset)
        or len(features) != payload["numberReturned"]
    ):
        raise ValueError(f"Incomplete {layer} page at {offset}")
    stamp = payload["timeStamp"]
    if datetime.fromisoformat(stamp).tzinfo is None:
        raise ValueError(f"Missing time zone for {layer}")
    shapes = ("LineString", "MultiLineString") if layer == BOUNDARY else ("Polygon", "MultiPolygon")
    for f in features:
        p = f["properties"]
        key = tuple(int(p[k]) for k in KEYS[layer])
        if previous is not None and key <= previous:
            raise ValueError(f"Repeated or unordered {layer} key {key}")
        if f["geometry"]["type"] not in shapes or not f["geometry"]["coordinates"]:
            raise ValueError(f"Invalid {layer} geometry {key}")
        if layer == PARCEL and p["status"] != "A":
            raise ValueError("Unexpected parcel status in approved layer")
        previous = key
    return features, count, previous, stamp


def pages(layer, directory, download=False):
    offset, total, last = 0, None, None
    while total is None or offset < total:
        url = query(layer) + f"&count={PAGE}&startIndex={offset}&sortBy=" + ",".join(KEYS[layer])
        file = directory / f"{layer}-{offset}.json"
        if download:
            response = requests.get(url, timeout=150)
            response.raise_for_status()
            file.write_bytes(response.content)
        raw = file.read_bytes()
        features, total, last, stamp = checked(layer, raw, offset, total, last)
        yield (
            features,
            {
                "url": url,
                "count": len(features),
                "retrieved": stamp,
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
        )
        offset += len(features)


def snapshot(directory, download=False):
    manifest = {"bounds": list(BOUNDS), "layers": {}, "credit": CREDIT}
    result = {}
    for layer, url in SOURCES.items():
        rows, entries = [], []
        for batch, page in pages(layer, directory, download):
            if not download:
                rows.extend(batch)
            entries.append(page)
        result[layer] = rows
        manifest["layers"][layer] = {"dataset": url, "pages": entries}
        if download:
            print(layer, sum(p["count"] for p in entries), flush=True)
    return result, manifest


def relationship_pages(directory, download=False, register=DISTRICT):
    """Use public property identifiers across the whole district, independent of any user lookup."""
    with readonly(register) as db:
        ids = [
            key.removeprefix("VIC:") for (key,) in db.execute("SELECT id FROM property ORDER BY id")
        ]
    if not ids or not all(re.fullmatch("[0-9]+", key) for key in ids):
        raise ValueError("Unexpected property identifiers")
    rows, pages, seen = [], [], set()
    base = query(LINKS).split("&bbox=")[0]
    for start in range(0, len(ids), BATCH):
        batch = ids[start : start + BATCH]
        match = "property_pfi IN (" + ",".join(f"'{key}'" for key in batch) + ")"
        url = base + "&" + urlencode({"CQL_FILTER": match, "count": PAGE, "sortBy": "ufi"})
        file = directory / f"{LINKS}-{start}.json"
        if download:
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            file.write_bytes(response.content)
        raw = file.read_bytes()
        data = json.loads(raw)
        results = data["features"]
        stamp = data["timeStamp"]
        if (
            data["type"] != "FeatureCollection"
            or data["numberMatched"] != len(results)
            or data["numberReturned"] != len(results)
            or not results
            or datetime.fromisoformat(stamp).tzinfo is None
        ):
            raise ValueError("Incomplete parcel relationships")
        for f in results:
            p = f["properties"]
            pair = (p["property_pfi"], p["parcel_pfi"])
            if pair in seen or pair[0] not in batch or not pair[1] or not p["ufi"]:
                raise ValueError("Unexpected or repeated parcel relationship")
            seen.add(pair)
            rows.append(p)
        pages.append(
            {
                "url": url,
                "count": len(results),
                "retrieved": stamp,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    if download:
        print(LINKS, len(rows), flush=True)
    return rows, {"dataset": JOIN_URL, "pages": pages}


def read(cache=CACHE, loader=snapshot):
    version = (cache / "current").read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{16}", version):
        raise ValueError("Invalid district source version")
    directory = cache / version
    raw = (directory / "sources.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()[:16] != version:
        raise ValueError("District manifest hash mismatch")
    rows, manifest = loader(directory)
    if manifest != json.loads(raw):
        raise ValueError("District downloads differ from the frozen manifest")
    return rows, manifest, version


def freeze(cache=CACHE, loader=snapshot):
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        directory = Path(temp)
        _, manifest = loader(directory, True)
        raw = json.dumps(manifest, separators=(",", ":")).encode()
        version = hashlib.sha256(raw).hexdigest()[:16]
        (directory / "sources.json").write_bytes(raw)
        if not (cache / version).exists():
            directory.rename(cache / version)
        with tempfile.NamedTemporaryFile(dir=cache, mode="w", delete=False) as pointer:
            pointer.write(version + "\n")
        Path(pointer.name).replace(cache / "current")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--links-only", action="store_true", help="Reuse the frozen district spatial layers"
    )
    args = parser.parse_args()
    if not args.links_only:
        freeze()
    freeze(CACHE / LINKS, relationship_pages)
