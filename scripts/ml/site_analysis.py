"""Build the site query index from frozen local registers, without changing them.

One row per exact district outline. All polygon overlays and area sums share
the street register's local east/north scale. Use the original WGS84 vertices
for clipping and export. The separate, opt-in study index stays on this host.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import shapely as shp
from shapely.geometry import mapping, shape

from . import flood_study, vicmap_streets
from .flood_planning import polygons
from .street_frontage import X, Y, project
from .street_index import (
    DISTRICT,
    REGISTER,
    SURVEY,
    digest,
    encode,
    generation,
    metadata,
    readonly,
    sha,
)

ROOT = REGISTER.parent
FILES = {
    "register": DISTRICT,
    "explore": DISTRICT.with_name("explore.sqlite"),
    "streets": DISTRICT.with_name("street-frontages.sqlite"),
    "survey": SURVEY,
    "planning": ROOT / "planning.sqlite",
    "elevation": ROOT / "elevation.sqlite",
}


def area(g):
    return None if g is None else g.area * X * Y


def intersection(a, b):
    return None if a is None or b is None else area(a.intersection(b))


def polygonal(g):
    if g.geom_type in {"Polygon", "MultiPolygon"}:
        return g
    return shp.union_all(list(polygons(g)))


def geometry(g):
    return mapping(shp.orient_polygons(g))


def terms(group):
    """Sparse inclusion-exclusion. Each intersection is counted once per
    increasing tuple of site IDs. A term applies only if every ID is selected.
    Guard against exponential growth if a new register contains dense stacks.
    """
    if len(group) < 2:
        return
    ids = sorted(group)
    shapes = np.array([group[i] for i in ids])
    left, right = shp.STRtree(shapes).query(shapes, predicate="intersects")
    keep = left < right
    left, right = left[keep], right[keep]
    pairs = shp.intersection(shapes[left], shapes[right])
    forward = defaultdict(set)
    for j in np.flatnonzero(shp.area(pairs) * X * Y > 1e-9):
        forward[int(left[j])].add(int(right[j]))

    def visit(members, region, candidates):
        if len(members) > 8:
            raise ValueError("Overlapping site stack too deep for sparse totals")
        for j in sorted(candidates):
            clip = region.intersection(shapes[j])
            if area(clip) <= 1e-9:
                continue
            expanded = [*members, ids[j]]
            yield expanded, area(clip) * (1 if len(expanded) % 2 else -1), polygonal(clip)
            yield from visit(expanded, clip, candidates & forward[j])

    for i, g in enumerate(shapes):
        yield from visit([ids[i]], g, forward[i])


class StreetEvidence:
    def __init__(self, streets):
        roads, source = vicmap_streets.read()
        if source != meta(streets, "sources"):
            raise ValueError("Road data differs from the frontage release")
        self.reserves = {str(r["properties"]["pfi"]): shape(r["geometry"]) for r in roads["road_casement_polygon"]}
        trails = []
        self.roads = []
        for r in roads["tr_road"]:
            p = r["properties"]
            if p["road_status"] != "O":
                continue
            if p["feature_type_code"] == "trail":
                trails.append(shape(r["geometry"]))
            elif p["feature_type_code"] == "road" and p["ezi_road_name_label"]:
                for line in shp.get_parts(shape(r["geometry"])):
                    self.roads.append({
                        "name": p["ezi_road_name_label"], "major": (p["class_code"] or 9) <= 4,
                        "path": [round(v, 7) for xy in line.simplify(0.000008).coords for v in xy],
                    })
        self.trails = shp.STRtree(trails)
        self.streets = streets

    def read(self, key):
        row = self.streets.execute("SELECT details FROM street WHERE key=?", (key,)).fetchone()
        sides = json.loads(row[0]) if row else []
        bands, paths, crossings, evidence, refs = [], [], [], [], set()
        for side in sides:
            item = {
                "road": side["name"], "roadId": side["roadId"], "reserveIds": side["reserveIds"],
                "lengthM": side["length"], "status": side["reading"],
            }
            evidence.append(item)
            strip = side["strip"]
            if not strip:
                continue
            refs.update(side["reserveIds"])
            bands.append(shp.Polygon(strip["outline"]))
            if strip["pathOutline"]:
                paths.append(shp.Polygon(strip["pathOutline"]))
            crossings.extend(shp.Polygon(ring) for ring in strip["crossingOutlines"])
            item.update(widthM=strip["width"], support=strip["support"], areaM2=strip["area"])
        result = {"frontages": evidence, "measuredSides": len(bands)}
        if not bands:
            return result, {}
        verge = shp.union_all(bands)
        casement = shp.union_all([self.reserves[str(k)] for k in sorted(refs)])
        trails = self.trails.geometries.take(self.trails.query(verge, predicate="intersects"))
        lines = shp.union_all(trails).intersection(verge)
        result.update(
            support=min(v["support"] for v in evidence if "support" in v),
            reservePercent=100 * verge.intersection(casement).area / verge.area,
            trailM=project(lines).length, crossings=len(crossings),
        )
        shapes = {"strip": verge}
        # Derive coverage from the exact clipped polygons we export. Merging
        # first can shift slivers where a crossing shares an edge with a path.
        for name, features in (("path", paths), ("crossing", crossings)):
            if features:
                clipped = polygonal(shp.union_all(features).intersection(verge))
                shapes[name] = shp.orient_polygons(clipped)
        shapes["paving"] = shp.union_all([shapes[k] for k in ("crossing", "path") if k in shapes])
        for line in shp.get_parts(lines):
            if line.geom_type == "LineString" and line.length:
                result.setdefault("trails", []).append(mapping(line))
        return result, shapes


def building_evidence(register, surface, lot, study, status):
    rows = register.execute(
        """SELECT i.supported,f.geometry,f.id FROM intersection i
           JOIN footprint f ON f.id=i.footprint WHERE i.surface=? ORDER BY f.id""", (surface,)
    ).fetchall()
    supported = [(shp.from_geojson(raw), fid) for ok, raw, fid in rows if ok]
    if supported:
        g = polygonal(shp.union_all([g for g, _ in supported]).intersection(lot))
        if not g.area:
            raise ValueError("Supported outline does not intersect its site")
        return {"footprint": g}, {"footprintIds": [fid for _, fid in supported]}
    if status == "boundary_review" and rows and study is not None and study.area:
        # This is an ordering aid only. It must never enter building totals.
        candidate = polygonal(shp.union_all([shp.from_geojson(raw) for _, raw, _ in rows]).intersection(lot))
        return {"candidate": candidate}, {"candidateStudyM2": intersection(study, candidate)}
    return {}, {}


def meta(db, key):
    return json.loads(db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()[0])


def flood_evidence(lot, planning, study):
    details, shapes = {}, {}
    if planning:
        plan = shp.union_all([shape(item["geometry"]) for item in planning["controls"]])
        if abs(area(plan) - planning["areaM2"]) > 0.0051 or area(plan.difference(lot)) > 1e-5:
            raise ValueError("Planning area differs from the source register")
        shapes["planning"] = plan
        details["controls"] = [
            {k: item[k] for k in ("code", "ufi", "layer", "name")} for item in planning["controls"]
        ]
    if study is not None:
        extent, details["studies"] = study.for_lot(lot)
        if extent is not None:
            shapes["study"] = extent
            if planning:
                details["commonM2"] = intersection(extent, plan)
                shapes["either"] = shp.union_all([extent, plan])
    return details, shapes


def verified_links(databases):
    """Offer a local model link only when its original pin and outline still match."""
    if "local" not in databases:
        return {}
    links = defaultdict(list)
    local = databases["local"]
    for uuid, local_id, name, lat, lon, pfi in databases["register"].execute(
        "SELECT local_uuid, local_id, full_address, lat, lon, pfi FROM local_link WHERE pfi IS NOT NULL"
    ):
        row = local.execute(
            """SELECT key FROM address JOIN site USING(surface)
               WHERE id=? AND uuid=? AND name=? AND lat=? AND lon=?""",
            (local_id, uuid, name, lat, lon),
        ).fetchone()
        if row:
            links[pfi, row[0]].append({"id": local_id, "uuid": uuid, "name": name})
    return {identity: items[0] for identity, items in links.items() if len(items) == 1}


def district_rows(databases, streets, study):
    src = databases["register"]
    links = verified_links(databases)
    addresses, lookup = defaultdict(list), {}
    for sid, key, pfi, uuid, name, lon, lat, status, metrics in databases["explore"].execute(
        """SELECT surface,key,id,uuid,name,lon,lat,status,metrics FROM address JOIN site USING(surface)
           WHERE suburb='MOOROOLBARK' ORDER BY id"""
    ):
        address = {"id": pfi, "uuid": uuid, "name": name, "lon": lon, "lat": lat}
        if (pfi, key) in links:
            address["local"] = links[pfi, key]
        addresses[sid].append(address)
        lookup.setdefault(sid, (key, status, json.loads(metrics)))
    if not addresses:
        raise ValueError("Empty district register")
    for sid, linked in addresses.items():
        key, status, m = lookup[sid]
        raw, = src.execute("SELECT geometry FROM surface WHERE id=?", (sid,)).fetchone()
        lot = shp.from_geojson(raw)
        if sha(raw) != key or not lot.is_valid or lot.area <= 0:
            raise ValueError(f"Invalid district outline {key}")
        p = databases["planning"].execute(
            "SELECT result FROM lot WHERE key=? AND region='mooroolbark'", (key,)
        ).fetchone()
        flood, shapes = flood_evidence(lot, json.loads(p[0]) if p else None, study)
        buildings, info = building_evidence(src, sid, lot, shapes.get("study"), status)
        footprint = buildings.get("footprint")
        if (footprint is None) != ("built" not in m):
            raise ValueError(f"Building support changed for {key}")
        street, bands = streets.read(key)
        shapes.update(lot=lot, **buildings, **bands)
        record = {
            "key": key, "addresses": linked, "status": status, "groundCoverage": "missing", **info, **flood, **street,
            "planningBuildingM2": intersection(shapes.get("planning"), footprint),
            "studyBuildingM2": intersection(shapes.get("study"), footprint),
            "canopyPercent": m.get("canopy"), "crowns": m.get("crowns"), "surveyTrees": m.get("survey"),
            "streetTrees": m.get("streetTrees"), "frontageM": m.get("frontage"), "stripWidthM": m.get("width"),
            "greenM2": m.get("green"), "darkM2": m.get("dark"),
        }
        e = databases["elevation"].execute(
            "SELECT grade,elevation,relief,bearing FROM lot WHERE key=?", (key,)
        ).fetchone()
        if e:
            record.update(gradePercent=e[0], elevationAhd=e[1], reliefM=e[2], downhillBearing=e[3])
        yield record, shapes


TOTALS = ("lot", "planning", "study", "either", "footprint", "strip", "paving")


def index(db, rows):
    db.execute("PRAGMA user_version=3")
    db.execute("""CREATE TABLE site (
        id INTEGER PRIMARY KEY, key TEXT UNIQUE, info TEXT NOT NULL, lot TEXT NOT NULL,
        layers TEXT NOT NULL, unions TEXT NOT NULL)""")
    db.execute("""CREATE TABLE adjustment (
        metric TEXT NOT NULL, ids TEXT NOT NULL, delta REAL NOT NULL, geometry TEXT NOT NULL)""")
    groups = {name: {} for name in TOTALS}
    for record, shapes in rows:
        pid = record["addresses"][0]["id"]
        for name, group in groups.items():
            if name in shapes:
                g = shapes[name]
                record[name + "M2"] = area(g)
                if not g.is_empty:
                    group[pid] = g
        layers = [
            {"kind": k, "geometry": geometry(g)} for k, g in shapes.items()
            if k not in ("lot", "either", "paving") and not g.is_empty
        ]
        # Store the two derived unions for polygon-restricted measurements.
        # They are internal quantities and never create duplicate display layers.
        unions = {k: geometry(g) for k, g in shapes.items() if k in ("either", "paving") and not g.is_empty}
        db.execute("INSERT INTO site VALUES (?,?,?,?,?,?)", (
            pid, record["key"], encode(record), encode(geometry(shapes["lot"])), encode(layers), encode(unions),
        ))
    for name, group in groups.items():
        db.executemany("INSERT INTO adjustment VALUES (?,?,?,?)", (
            (name + "M2", encode(ids), correction, encode(geometry(clip))) for ids, correction, clip in terms(group)
        ))
        print(name, len(group), flush=True)


def ground_coverage(db, version):
    """Materialise the app's masks once for each district representative."""
    sites = [
        [pid, lon, lat, json.loads(lot)] for pid, lon, lat, lot in db.execute(
            """SELECT id, json_extract(info,'$.addresses[0].lon'), json_extract(info,'$.addresses[0].lat'), lot
               FROM site WHERE json_extract(info,'$.gradePercent') IS NOT NULL ORDER BY id"""
        )
    ]
    result = subprocess.run(
        ["node", "scripts/site-ground.mjs"], cwd=Path(__file__).resolve().parents[2],
        input=encode({"version": version, "sites": sites}), text=True, stdout=subprocess.PIPE, check=True,
    )
    coverage = json.loads(result.stdout)
    updates = []
    for source, (pid, status, *grid) in zip(sites, coverage, strict=True):
        if source[0] != pid or status not in ("slopeOnly", "lotOnly", "buffered"):
            raise ValueError("Terrain coverage does not match the district")
        value = {"groundCoverage": status}
        if status != "slopeOnly":
            step, count = grid
            if step not in (1, 2, 3) or not 4 <= count <= 64 * 64:
                raise ValueError("Invalid terrain sample count or spacing")
            value.update(groundStepM=step, groundSamples=count)
        updates.append((encode(value), pid))
    # A missing or incompatible tile store must not turn the district into a
    # plausible-looking release with every grid unavailable.
    if sites and not any(row[1] != "slopeOnly" for row in coverage):
        raise ValueError("No terrain grids could be verified for the elevation release")
    db.executemany("UPDATE site SET info=json_patch(info,?) WHERE id=?", updates)
    print("terrain grids", sum(row[1] != "slopeOnly" for row in coverage), flush=True)
    return sha(result.stdout)


def build(study_dir=None):
    local = study_dir is not None
    target = ROOT / ("analysis-local.sqlite" if local else "analysis.sqlite")
    files = dict(FILES)
    if REGISTER.exists() and REGISTER.with_name("explore.sqlite").exists():
        files.update(local=REGISTER.with_name("explore.sqlite"), local_register=REGISTER)
    hashes = {k: digest(v) for k, v in files.items()}
    with ExitStack() as stack:
        dbs = {k: stack.enter_context(readonly(file)) for k, file in files.items()}
        if "local" in dbs and meta(dbs["local"], "register") != hashes["local_register"]:
            raise ValueError("Rebuild the local explorer index for the current register")
        for key in ("register", "streets", "survey"):
            if meta(dbs["explore"], key) != hashes[key]:
                raise ValueError(f"Rebuild the district explorer index for the current {key} data")
        if meta(dbs["streets"], "register") != hashes["register"]:
            raise ValueError("Rebuild district frontages for the current register")
        streets = StreetEvidence(dbs["streets"])
        study = flood_study.Study.load(study_dir) if local else None
        planning = meta(dbs["planning"], "sources")["mooroolbark"]
        if not all(planning[layer]["matched"] > 0 for layer in ("plan_zone", "plan_overlay")):
            raise ValueError("Incomplete planning controls")
        versions = {
            "district": "Mooroolbark", "register": hashes["register"][:16],
            "planning": meta(dbs["planning"], "version"), "elevation": meta(dbs["elevation"], "version"),
            "streets": (vicmap_streets.ROOT / "current").read_text().strip(),
            "planningDate": min(p["retrieved"] for p in planning.values())[:10],
            "streetDate": meta(dbs["streets"], "sources")["layers"]["tr_road"]["fetched"][:10],
            "sources": [{"name": name, "date": date[:10], "sha256": h} for name, date, h in
                        dbs["register"].execute("SELECT provider,date,sha256 FROM source ORDER BY id")],
            "study": flood_study.PINS["extents.geojson"] if local else "",
            "studyUrl": flood_study.URL if local else "",
            "bounds": vicmap_streets.BOUNDS, "metresLon": X, "metresLat": Y,
            "credit": meta(dbs["planning"], "credit") + ". Microsoft Global ML Building Footprints."
            + (" Study © Melbourne Water Corporation. Private local review only." if local else ""),
        }
        # Lock paging to both input releases and the exact derivation.
        with generation(target) as out:
            index(out, district_rows(dbs, streets, study))
            coverage = ground_coverage(out, versions["elevation"])
            inputs = [hashes, versions, coverage, digest(Path(__file__)), digest(Path(flood_study.__file__))]
            version = sha(encode(inputs))[:24]
            if hashes != {k: digest(v) for k, v in files.items()}:
                raise ValueError("Sources changed during generation")
            metadata(out, files={str(files[k]): v for k, v in hashes.items()},
                     release={"version": version, **versions}, roads=streets.roads)
        print(target, version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, help="Reviewed private study bundle. Writes only the local index.")
    build(parser.parse_args().study_dir)
