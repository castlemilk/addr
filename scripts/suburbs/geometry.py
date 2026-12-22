"""Expand shared, quantised ABS SAL arcs once and retain shared-edge neighbours."""

import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations

import shapefile
import shapely
from shapely.geometry import shape

from .sources import check, parse

STATES = {
    "NSW": 4542,
    "VIC": 2944,
    "QLD": 3233,
    "SA": 1696,
    "WA": 1699,
    "TAS": 776,
    "NT": 303,
    "ACT": 136,
}


def words(value):
    value = (
        unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode().lower()
    )
    return re.sub("[^a-z0-9]+", " ", value.replace("'", "")).strip()


def aliases(name):
    short = re.sub(r"\s+\([^()]+\)$", "", name)
    options = [short, name]
    if short.startswith("Mount "):
        options.append("Mt " + short[6:])
    if short.startswith("Saint "):
        options.append("St " + short[6:])
    if short.startswith("St "):
        options.append("Saint " + short[3:])
    if short.startswith("Mt "):
        options.append("Mount " + short[3:])
    return list(dict.fromkeys(options))


def expand(raw, state):
    topology = parse(raw)
    check(topology["type"] == "Topology", "Missing TopoJSON topology")
    sx, sy = topology["transform"]["scale"]
    dx, dy = topology["transform"]["translate"]
    arcs = []
    for deltas in topology["arcs"]:
        coords = []
        x = y = 0
        for a, b in deltas:
            x += a
            y += b
            coords.append((round(x * sx + dx, 7), round(y * sy + dy, 7)))
        arcs.append(coords)
    owners = defaultdict(set)
    localities, non_spatial = {}, set()

    def ring(ids, code):
        result = []
        for ref in ids:
            idx = ref if ref >= 0 else ~ref
            owners[idx].add(code)
            points = arcs[idx] if ref >= 0 else arcs[idx][::-1]
            check(
                not result or result[-1] == points[0],
                f"Disconnected arcs in SAL {code}",
            )
            result.extend(points[1:] if result else points)
        check(result and result[0] == result[-1], f"Open or collapsed SAL ring {code}")
        return result

    for obj in topology["objects"]["SAL_2021_AUST_GDA2020"]["geometries"]:
        props = obj["properties"]
        name, code = props["SAL_NAME21"], props["SAL_CODE21"]
        check(
            code not in localities
            and code not in non_spatial
            and re.fullmatch(r"[1-8]\d{4}", code)
            and code[0] == props["STE_CODE21"] == str(list(STATES).index(state) + 1),
            "Invalid or duplicate SAL",
        )
        kind = obj["type"]
        if not kind:
            check(code[1:] in ("9494", "9797"), "Missing geographic locality")
            non_spatial.add(code)
            continue
        check(kind in ("Polygon", "MultiPolygon"), f"Unsupported geometry for {code}")
        parts = [obj["arcs"]] if kind == "Polygon" else obj["arcs"]
        coords = [[ring(ids, code) for ids in part] for part in parts]
        geo = {"type": kind, "coordinates": coords[0] if kind == "Polygon" else coords}
        preview = (
            shape(geo) if all(len(r) >= 4 for part in coords for r in part) else None
        )
        if preview is None or not preview.is_valid or preview.is_empty:
            preview = None
        labels = aliases(name)
        localities[code] = {
            "sal": code,
            "state": state,
            "official": name,
            "name": labels[0],
            "aliases": labels,
            "slug": words(labels[0]).replace(" ", "-"),
            "preview": preview,
            "neighbours": set(),
        }
    for peers in owners.values():
        for a, b in combinations(peers, 2):
            localities[a]["neighbours"].add(b)
            localities[b]["neighbours"].add(a)
    counts = Counter(row["slug"] for row in localities.values())
    for code, row in localities.items():
        if counts[row["slug"]] > 1:
            row["name"] = row["official"]
            row["slug"] += "-" + code
    return localities, non_spatial


def boundaries(localities, path):
    """A map-scale preview is never the source for containment or parcel checks."""
    seen = set()
    with shapefile.Reader(str(path)) as reader:
        for row in reader.iterShapeRecords():
            code = row.record.SAL_CODE21
            if code not in localities:
                check(
                    code.startswith("9")
                    or code[1:] in ("9494", "9797")
                    or code == "ZZZZZ",
                    f"Unexpected ABS geography {code}",
                )
                continue
            loc = localities[code]
            check(
                code not in seen and loc["official"] == row.record.SAL_NAME21,
                f"ABS locality mismatch {code}",
            )
            seen.add(code)
            polygon = shape(row.shape.__geo_interface__)
            if not polygon.is_valid:
                valid = shapely.make_valid(polygon)
                polygonal = [
                    p
                    for p in shapely.get_parts(valid)
                    if p.geom_type in ("Polygon", "MultiPolygon")
                ]
                valid = shapely.union_all(polygonal)
                check(
                    not valid.is_empty
                    and abs(polygon.area - valid.area) <= 0.00001 * valid.area,
                    f"Boundary requires source review for SAL {code}",
                )
                polygon = valid
            west, south, east, north = polygon.bounds
            check(
                polygon.area > 0
                and 95 < west < east < 171
                and -50 < south < north < -8,
                f"Bad SAL bounds {code}",
            )
            point = polygon.representative_point()
            preview = loc.pop("preview")
            fallback = preview is None or not preview.intersects(polygon)
            if fallback:
                preview = polygon.simplify(0.0005)
            # Preserve all parts and holes. Bound a single JSON response on the
            # most intricate coastlines, recording its visual simplification.
            tolerance = 0.00001
            detail = polygon.simplify(tolerance)
            while shapely.get_num_coordinates(detail) > 35000 and tolerance < 0.01:
                tolerance *= 2
                detail = polygon.simplify(tolerance)
            check(
                not detail.is_empty
                and detail.is_valid
                and not preview.is_empty
                and preview.is_valid,
                f"Invalid derived geometry {code}",
            )
            loc.update(
                bounds=polygon.bounds,
                lon=point.x,
                lat=point.y,
                areaKm2=row.record.AREASQKM21,
                fallback=fallback,
                tolerance=tolerance,
            )
            yield loc, polygon, preview, detail
    check(seen == localities.keys(), "Incomplete ABS detail release")


def prepare(shorted, folder, download=False):
    """Build an input cache, distinct from the smaller read-only web release."""
    import hashlib
    import os
    import sqlite3
    import tempfile
    import urllib.request
    from pathlib import Path

    from .sources import ABS, HERE, atomic, digest, encode

    path = folder / "SAL_2021_AUST_GDA2020_SHP.zip"
    if download:
        req = urllib.request.Request(
            ABS.rsplit("/", 1)[0] + "/digital-boundary-files/" + path.name,
            headers={"User-Agent": "addr-suburb-import/1.0"},
        )
        with urllib.request.urlopen(req, timeout=240) as response:
            atomic(path, response.read())
    sources = {path.name: digest(path), "decoder": digest(HERE / "geometry.py")}
    locations = {}
    for state, count in STATES.items():
        file = shorted / f"web/public/geo/suburbs/{state}.topojson"
        raw = file.read_bytes()
        data, excluded = expand(raw, state)
        check(
            len(data) == count and len(excluded) == 2,
            "Incomplete ASGS topology for " + state,
        )
        sources[file.name] = hashlib.sha256(raw).hexdigest()
        locations.update(data)
    with tempfile.NamedTemporaryFile(dir=folder) as temp:
        db = sqlite3.connect(temp.name)
        try:
            db.execute(
                "CREATE TABLE shape(sal TEXT PRIMARY KEY,info TEXT, wkb BLOB, preview TEXT, detail TEXT)"
            )
            db.execute("CREATE TABLE inputs(manifest TEXT)")
            db.execute("INSERT INTO inputs VALUES(?)", (encode(sources),))
            for loc, polygon, preview, detail in boundaries(locations, path):
                loc["neighbours"] = sorted(loc["neighbours"])

                def geometry(g):
                    return shapely.to_geojson(shapely.set_precision(g, 0.0000001))

                db.execute(
                    "INSERT INTO shape VALUES(?,?,?,?,?)",
                    (
                        loc["sal"],
                        encode(loc),
                        polygon.wkb,
                        geometry(preview),
                        geometry(detail),
                    ),
                )
            db.commit()
        finally:
            db.close()
        os.link(temp.name, Path(temp.name + ".ready"))
        os.replace(temp.name + ".ready", folder / "boundaries.sqlite")
    print(f"{len(locations):,} checked boundaries")
