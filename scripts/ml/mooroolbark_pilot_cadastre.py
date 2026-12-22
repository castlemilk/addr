"""Freeze current Vicmap ground lots and reverse property links for a Mooroolbark pilot queue."""

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

import requests
from shapely.geometry import shape
from shapely.ops import unary_union

from .scene_training import atomic_json

WFS = "https://opendata.maps.vic.gov.au/geoserver/wfs"
CRS = "urn:ogc:def:crs:OGC:1.3:CRS84"


def features(layer, *, condition=None, bounds=None):
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": "open-data-platform:" + layer,
        "outputFormat": "application/json",
        "srsName": CRS,
        "count": 1000,
    }
    if condition:
        params["cql_filter"] = condition
    if bounds:
        params["bbox"] = ",".join(map(str, bounds)) + "," + CRS
    url = WFS + "?" + urlencode(params)
    response = requests.get(url, timeout=(10, 50))
    response.raise_for_status()
    data = response.json()
    if (
        len(data["features"]) != int(data["totalFeatures"])
        or len(data["features"]) >= params["count"]
    ):
        raise ValueError("Incomplete feature response for " + layer)
    return data["features"], {"url": url, "sha256": hashlib.sha256(response.content).hexdigest()}


def selected(layer, field, values, requests_made):
    out = {}
    numeric = sorted(set(map(int, values)))
    for start in range(0, len(numeric), 24):
        ids = ",".join(map(str, numeric[start : start + 24]))
        found, query = features(layer, condition=f"{field} IN ({ids})")
        requests_made.append(query)
        for row in found:
            if row["id"] in out and out[row["id"]] != row:
                raise ValueError(f"Feature changed during capture: {row['id']}")
            out[row["id"]] = row
    return list(out.values())


def capture(queue, output, refresh=False):
    queue_hash = hashlib.sha256(queue.read_bytes()).hexdigest()
    if output.exists() and not refresh:
        previous = json.loads(output.read_bytes())
        if previous.get("queueSha256") != queue_hash or "contextProperties" not in previous:
            raise ValueError(
                "Existing cadastre has different inputs. Choose a new output or refresh it."
            )
        return
    with queue.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    government = {int(row["property_id"].removeprefix("VIC:")) for row in records}
    requests_made = []
    links = selected("parcel_property", "property_pfi", government, requests_made)
    lots = {int(f["properties"]["parcel_pfi"]) for f in links}
    reverse = selected("parcel_property", "parcel_pfi", lots, requests_made)

    def pairs(rows):
        return {
            (int(f["properties"]["property_pfi"]), int(f["properties"]["parcel_pfi"])) for f in rows
        }

    if not pairs(links) <= pairs(reverse):
        raise ValueError("Property-to-parcel links changed while fetching")
    parcels = selected("v_parcel_mp", "parcel_pfi", lots, requests_made)
    properties = selected("v_property_mp", "prop_pfi", government, requests_made)
    other_properties = {a for a, _ in pairs(reverse)} - government
    context = selected("v_property_mp", "prop_pfi", other_properties, requests_made)
    if not properties:
        raise ValueError("No properties found in the pilot extent")
    area = unary_union([shape(f["geometry"]) for f in properties])
    open_space, query = features("veac_metro_open_space", bounds=area.bounds)
    requests_made.append(query)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        output,
        {
            "capturedAt": datetime.now(UTC).isoformat(),
            "requestedProperties": sorted(government),
            "queueSha256": queue_hash,
            "links": sorted(pairs(reverse)),
            "parcels": parcels,
            "properties": properties,
            "contextProperties": context,
            "openSpace": open_space,
            "requests": requests_made,
        },
    )
    print(
        f"{len(government)} properties, {len(lots)} linked parcels, {len(open_space)} inventory features"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    capture(args.queue, args.out, args.refresh)
