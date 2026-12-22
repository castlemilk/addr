"""Cross-check all heat joins using the source's native Vicgrid geometry.

This checks coordinate conversion and indexed results against an independent
representation of the same study. It cannot validate surface temperatures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from urllib.parse import urlencode

import numpy as np
import shapely as shp
from pyproj import Transformer

from .street_index import digest, readonly
from .urban_heat import BLOCKS, CACHE, OUTPUT, SITES, SUBURBS, source_file, url

VICGRID = Transformer.from_crs(4326, 3111, always_xy=True)


def project(shapes):
    return shp.transform(shapes, VICGRID.transform, interleaved=False)


def native(layer, metadata, rows, download):
    raw = CACHE / f"{layer}.geojson"
    assert digest(raw) == metadata["sha256"]
    assert digest(CACHE / f"{layer}.ids.json") == metadata["idsSha256"]
    source, _ = source_file(CACHE / f"{layer}.vicgrid.json", url(layer, native=True), download)
    assert source["spatialReference"]["latestWkid"] == 3111
    assert not source.get("exceededTransferLimit")
    features = source["features"]
    shapes = [shp.build_area(shp.MultiLineString(f["geometry"]["rings"])) for f in features]
    assert len(shapes) == len(rows) == metadata["count"] and shp.is_valid(shapes).all()
    wgs = shp.get_parts(shp.from_geojson(raw.read_bytes()))
    # The two public exports agree to within 1 mm at the source vertices.
    assert max(shp.hausdorff_distance(shapes, project(wgs))) < 0.001
    fields = {
        "excessC": "UHI18_M",
        "treePercent": "PERANYTREE",
        "vegetationPercent": "PERANYVEG",
        "smallTreePercent": "PERTR03_10",
        "mediumTreePercent": "PERTR10_15",
        "largeTreePercent": "PERTR15PL",
        "grassPercent": "PERGRASS",
        "shrubPercent": "PERSHRUB",
    }
    for record, row in zip(features, rows, strict=True):
        attrs = record["attributes"]
        assert attrs["OBJECTID"] == row["sourceId"]
        assert attrs.get("MB_CODE16", attrs.get("LOCALITY")) == row["code"]
        assert all(abs(row[key] - attrs[name]) < 1e-10 for key, name in fields.items())
    return np.array(shapes)


def check_pins(layer, values, regions, points, pins, addresses):
    hits = [[] for _ in addresses]
    for region, point in shp.STRtree(points).query(regions, predicate="covers").T:
        hits[point].append(values[region]["code"])
    for matches, addr in zip(hits, addresses, strict=True):
        expected = "boundary" if len(matches) > 1 else next(iter(matches), None)
        assert pins[str(addr["id"])][0 if layer == BLOCKS else 1] == expected, addr["id"]
    print(
        f"Layer {layer} · {len(hits)} pins · {sum(not m for m in hits)} outside · "
        f"{sum(len(m) > 1 for m in hits)} ambiguous"
    )


def check_lots(areas, values, lots, sites, shares):
    # Reverse the spatial join. Measure projected polygons, preserving holes,
    # in the source CRS instead of using the app's fixed scale in degrees.
    block, lot = shp.STRtree(lots).query(areas, predicate="intersects")
    common = shp.area(shp.intersection(areas[block], lots[lot]))
    percent = 100 * common / shp.area(lots)[lot]
    expected = {
        (i, values[j]["code"]): p for i, j, p in zip(lot, block, percent, strict=True) if p > 0
    }
    indexed = {(i, code): pct for i, s in enumerate(sites) for code, pct in shares[s["key"]]}
    assert expected.keys() == indexed.keys(), len(expected.keys() ^ indexed.keys())
    delta, (i, code) = max((abs(v - indexed[k]), k) for k, v in expected.items())
    # Long straight segments in one CRS curve slightly in the other.
    assert delta < 0.02, (sites[i]["addresses"][0]["id"], code, delta)
    print(
        f"{len(lots)} lots · {len(expected)} positive overlaps · "
        f"max share difference {delta:.6f} percentage points at {sites[i]['addresses'][0]['id']}"
    )


def check_live(archive, sites, version):
    from .verify_property_api import get

    blocks = {b["values"]["code"]: b["values"] for b in archive["blocks"]}
    suburbs = {r["code"]: r for r in archive["suburbs"]}
    params = {"heatVersion": version, "heatScope": "all", "limit": 250}
    checked, selected, mixed, partial = [], [], [], []
    while True:
        page = get("/sites?" + urlencode(params))
        info = page["heatIndex"]
        assert info["version"] == version and info["year"] == 2018
        assert info["blockSource"] == archive["blockSource"]
        assert info["suburbSource"] == archive["suburbSource"]
        assert page["totals"]["sites"] == len(sites)
        for result in page["results"]:
            site = sites[len(checked)]
            key, address = site["key"], site["addresses"][0]["id"]
            heat = result["heat"]
            assert result["key"] == key and heat["addressId"] == address
            checked.append(address)
            code, name = archive["pins"][str(address)]
            assert heat.get("block") == blocks.get(code)
            assert heat.get("suburb") == suburbs.get(name)
            shares = archive["shares"][key]
            assert heat["shares"] == [{"block": blocks[c], "percent": p} for c, p in shares]
            total = sum(p for _, p in shares)
            assert abs(total - heat["coveragePercent"]) < 1e-8
            if len(shares) > 1:
                mixed.append(address)
            if 0 < total < 100 - 1e-8:
                partial.append(address)
            if code in blocks and blocks[code]["excessC"] >= 8 and blocks[code]["treePercent"] < 15:
                if site.get("canopyPercent") is not None and site["canopyPercent"] < 10:
                    selected.append(address)
        if not page.get("nextCursor"):
            break
        params.update(snapshot=page["release"]["version"], cursor=page["nextCursor"])
    assert len(checked) == len(sites)
    for filters, expected in [
        ("minHeatC=8&blockTreesBelow=15&canopyBelow=10", selected),
        ("heatScope=multiple", mixed),
        ("heatScope=partial", partial),
    ]:
        result = get(f"/sites?overview=ids&limit=1&{filters}&heatVersion={version}")
        assert result["matchedIds"] == expected
    context = get("/sites?overview=map&limit=1")
    assert context["heatBlocks"] == archive["blocks"]
    assert context["heatIndex"]["version"] == version
    # Recheck every alternative pin on a shared lot when it falls in a
    # different block. The site representative must never leak into that read.
    different = 0
    for site in sites:
        pins = site["addresses"]
        if len({archive["pins"][str(a["id"])][0] for a in pins}) < 2:
            continue
        for addr in pins[1:]:
            key = addr["uuid"]
            result = get(f"/properties/{key}/assessment?heatVersion={version}")
            h = result["site"]["heat"]
            assert h["addressId"] == addr["id"]
            assert h.get("block") == blocks.get(archive["pins"][str(addr["id"])][0])
            different += 1
    get("/sites?heatScope=unmapped&minHeatC=0", 400)
    get("/sites?heatScope=all&heatVersion=" + "0" * 24, 422)
    get("/sites?heatBlock=00000000000", 422)
    print(
        f"API · {len(checked)} sites · {different} alternative pins on mixed sites · "
        f"{len(mixed)} cross boundaries · {len(partial)} partial · {len(selected)} match the example"
    )


def verify(download=False, live=False):
    raw = OUTPUT.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    assert checksum == OUTPUT.with_suffix(".sha256").read_text()
    data = json.loads(raw)
    assert data["schema"] == 1
    with readonly(SITES) as db:
        records = db.execute("SELECT info,lot FROM site ORDER BY id").fetchall()
    sites = [json.loads(s) for s, _ in records]
    lots = project(shp.from_geojson([g for _, g in records]))
    addresses = [a for s in sites for a in s["addresses"]]
    points = project(shp.points([(a["lon"], a["lat"]) for a in addresses]))
    assert len(addresses) == len(data["pins"]) and len(sites) == len(data["shares"])
    for layer, source, values in [
        (BLOCKS, data["blockSource"], [b["values"] for b in data["blocks"]]),
        (SUBURBS, data["suburbSource"], data["suburbs"]),
    ]:
        regions = native(layer, source, values, download)
        check_pins(layer, values, regions, points, data["pins"], addresses)
        if layer == BLOCKS:
            check_lots(regions, values, lots, sites, data["shares"])
    if live:
        check_live(data, sites, checksum[:24])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing native geometry")
    parser.add_argument("--live", action="store_true", help="Also check the local HTTP API")
    args = parser.parse_args()
    verify(args.download, args.live)
