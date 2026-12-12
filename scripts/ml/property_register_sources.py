"""Capture bounded, reproducible government property extracts for the local property register."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import requests

from .building_addresses import DATA, FIELDS, SERVICE

NSW_PROPERTY = (
    "https://maps.six.nsw.gov.au/arcgis/rest/services/sixmaps/PropertyAddress/MapServer/3"
)
NSW_ADDRESS = "https://portal.spatial.nsw.gov.au/server/rest/services/Hosted/NSW_Address_Point_Formatted/FeatureServer/0"
SOURCES = {
    "vic-property": (SERVICE, "OBJECTID", FIELDS, True),
    "vic-zone": (
        "https://plan-gis.mapshare.vic.gov.au/arcgis/rest/services/Planning/Vicplan_PlanningSchemeZones/MapServer/0",
        "OBJECTID",
        "OBJECTID,PFI,SCHEME_CODE,ZONE_CODE,ZONE_STATUS,ZONE_DESCRIPTION,CODE_PARENT,ZONE_CODE_GROUP,ZONE_CODE_GROUP_LABEL",
        True,
    ),
    "vic-address": (
        "https://services-ap1.arcgis.com/P744lA0wf4LlBZ84/arcgis/rest/services/Vicmap_Address/FeatureServer/0",
        "OBJECTID",
        "*",
        True,
    ),
    "nsw-property": (NSW_PROPERTY, "RID", "RID,gurasid,propid,address,enddate,changetype", True),
    "nsw-address": (
        NSW_ADDRESS,
        "objectid",
        "objectid,prop_gurasid,ss_propid,cadastralidentifier,complexlevelnumber,"
        "complexunitidentifier,ss_unittype,streetname,streetnumber1,streetnumber2,streettypedescription,"
        "streetsuffix,localityname,postcode,stateterritory,formattedaddress",
        False,
    ),
}
DEFAULT_DIR = Path("data/property-register/sources")
STATE_SOURCES = {"VIC": ("vic-property",), "NSW": ("nsw-property", "nsw-address")}
PROVIDERS = {
    "VIC property": "vic-property",
    "NSW property": "nsw-property",
    "NSW address": "nsw-address",
}


def query(url, params):
    for attempt in range(3):
        try:
            response = requests.get(url + "/query", params=params, timeout=(10, 65))
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                raise ValueError(str(data["error"]))
            return data
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def capture_path(folder, source, bounds):
    key = hashlib.sha256(json.dumps(bounds).encode()).hexdigest()[:16]
    return folder / f"{source}-{key}.json.gz"


def capture(source, bounds, folder, fetch=query, *, locality=None):
    if locality is not None:
        if source != "vic-address" or bounds is not None or not locality.replace(" ", "").isalpha():
            raise ValueError("Choose one named Victorian locality for the address-point extract.")
        locality = locality.upper()
        scope = {"where": f"locality_name='{locality}'"}
    elif (
        not bounds
        or len(bounds) != 4
        or not all(map(math.isfinite, bounds))
        or not (0 < bounds[2] - bounds[0] <= 0.2 and 0 < bounds[3] - bounds[1] <= 0.2)
    ):
        raise ValueError("Supply one local extent up to 0.2 degrees on each side.")
    else:
        scope = dict(
            geometry=",".join(map(str, bounds)),
            geometryType="esriGeometryEnvelope",
            inSR="4326",
            spatialRel="esriSpatialRelIntersects",
            where="1=1",
        )
    url, oid, fields, spatial = SOURCES[source]
    output = capture_path(Path(folder), source, locality or bounds)

    def get_ids():
        result = fetch(url, dict(scope, f="json", returnIdsOnly="true"))
        ids = result["objectIds"] or []
        if result.get("exceededTransferLimit") or len(set(ids)) != len(ids):
            raise ValueError("Incomplete property identifier list.")
        return sorted(ids)

    ids = get_ids()

    def get_page(batch):
        params = dict(
            objectIds=",".join(map(str, batch)),
            outFields=fields,
            f="geojson" if spatial else "json",
            outSR="4326",
            returnGeometry="true" if spatial else "false",
        )
        result = fetch(url, params)
        features = result["features"]
        key = "properties" if spatial else "attributes"
        if sorted(f[key][oid] for f in features) != batch:
            raise ValueError(f"{source} returned a partial or changed identifier page.")
        return sorted(features, key=lambda f: f[key][oid])

    chunks = [ids[i : i + 75] for i in range(0, len(ids), 75)]
    print(f"{source} {len(ids)} records", flush=True)
    features = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(get_page, chunks):
            features.extend(batch)
    if get_ids() != ids:
        raise ValueError(f"{source} identifiers changed during capture.")
    payload = dict(
        source=source,
        url=url,
        bounds=bounds,
        complete=True,
        count=len(ids),
        fetched_at=datetime.now(UTC).isoformat(),
        features=features,
    )
    if locality:
        total = fetch(url, dict(scope, f="json", returnCountOnly="true"))["count"]
        if (
            not total
            or total != len(features)
            or any(f["properties"].get("locality_name") != locality for f in features)
        ):
            raise ValueError("The downloaded addresses do not match the provider's full locality.")
        payload["locality"] = locality
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with gzip.open(temp, "wt", encoding="utf8", compresslevel=4) as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def footprint_tiles(root, folder):
    """Fetch only the public quadkeys containing indexed addresses, using the frozen provider URL index."""
    from .heights_source import quadkey

    folder.mkdir(parents=True, exist_ok=True)
    catalogues = sorted((root / "data/elevation/raw/ms-buildings").glob("*.csv"))
    if len(catalogues) != 1:
        raise ValueError(
            "Expected one frozen Microsoft dataset-links.csv in the elevation source cache."
        )
    with catalogues[0].open() as f:
        catalog = {
            row["QuadKey"]: row for row in csv.DictReader(f) if row["Location"] == "Australia"
        }
    with closing(
        sqlite3.connect(f"file:{root / 'data/australia_geo.db'}?mode=ro", uri=True)
    ) as geo:
        wanted = {
            quadkey(lon, lat, 9)
            for lon, lat in geo.execute("SELECT DISTINCT lon,lat FROM addresses")
        }
    for tile in sorted(wanted):
        row = catalog.get(tile)
        if not row:
            print(f"No published building tile for {tile}", flush=True)
            continue
        path = folder / f"ms-{tile}.geojsonl.gz"
        if path.exists():
            print(f"Already downloaded {path.name}", flush=True)
            continue
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with (
                requests.get(row["Url"], stream=True, timeout=(10, 90)) as response,
                temp.open("wb") as f,
            ):
                response.raise_for_status()
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
            with gzip.open(temp, "rb") as f:
                while f.read(1024 * 1024):
                    pass
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def plan_extents(addresses, extents):
    """Group newly indexed pins into reproducible government queries, including both NSW sources."""
    from shapely.geometry import Point, box
    from shapely.ops import unary_union
    from shapely.prepared import prep

    coverage = {
        source: prep(unary_union([box(*b) for b in bounds])) for source, bounds in extents.items()
    }
    cells, unsupported = {}, {}
    for state, lon, lat, count in addresses:
        if state not in STATE_SOURCES:
            unsupported[state] = unsupported.get(state, 0) + count
            continue
        point = Point(lon, lat)
        for source in STATE_SOURCES[state]:
            if source in coverage and coverage[source].covers(point):
                continue
            key = source, math.floor(lon * 50), math.floor(lat * 50)
            cells[key] = cells.get(key, 0) + count
    planned = []
    for (source, x, y), count in sorted(cells.items()):
        # A small margin retains nearby registered features on each side of a cell.
        bounds = [
            round(x / 50 - 0.002, 6),
            round(y / 50 - 0.002, 6),
            round((x + 1) / 50 + 0.002, 6),
            round((y + 1) / 50 + 0.002, 6),
        ]
        planned.append({"source": source, "bounds": bounds, "address_records": count})
    return {"areas": planned, "unsupported_states": unsupported}


def expand(root, folder, fetch=False):
    extents = {}
    register = root / "data/property-register/current.sqlite"
    if register.is_file():
        with closing(sqlite3.connect(f"file:{register}?mode=ro", uri=True)) as previous:
            for sid, provider, bounds in previous.execute(
                "SELECT id,provider,bounds FROM source WHERE bounds IS NOT NULL"
            ):
                if provider in PROVIDERS and (
                    (folder / sid).is_file() or (sid == DATA.name and (root / DATA).is_file())
                ):
                    extents.setdefault(PROVIDERS[provider], []).append(json.loads(bounds))
    with closing(
        sqlite3.connect(f"file:{root / 'data/australia_geo.db'}?mode=ro", uri=True)
    ) as geo:
        addresses = geo.execute(
            "SELECT state,lon,lat,count(*) FROM addresses GROUP BY state,lon,lat"
        )
        plan = plan_extents(addresses, extents)
    print(json.dumps(plan, indent=2), flush=True)
    if fetch:
        for item in plan["areas"]:
            source, bounds = item["source"], item["bounds"]
            output = capture_path(folder, source, bounds)
            if output.is_file():
                with gzip.open(output, "rt") as stream:
                    saved = json.load(stream)
                if (
                    saved.get("source") == source
                    and saved.get("bounds") == bounds
                    and saved.get("complete") is True
                    and saved.get("count") == len(saved["features"])
                ):
                    continue
            capture(source, bounds, folder)
        footprint_tiles(root, folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=[*SOURCES, "footprints", "expand"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--locality", help="capture the whole named locality from Vicmap Address")
    p.add_argument("--bounds", help="west,south,east,north for a government property extract")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="download the missing areas and footprint tiles in expand mode",
    )
    args = p.parse_args()
    folder = args.out or args.root / DEFAULT_DIR
    if args.source == "expand":
        expand(args.root, folder, args.fetch)
    elif args.source == "footprints":
        footprint_tiles(args.root, folder)
    elif args.locality:
        if args.bounds:
            p.error("Choose either a locality or a geographic extent.")
        print(capture(args.source, None, folder, locality=args.locality))
    elif args.bounds:
        print(capture(args.source, list(map(float, args.bounds.split(","))), folder))
    else:
        p.error("--bounds is required for a government property extract")
