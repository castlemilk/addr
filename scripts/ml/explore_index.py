"""Project local register snapshots into a read-only search index for addr.

All coverage figures refer to the matched site. Keep one row per address,
with one shared surface identifier so property comparisons can deduplicate.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from functools import cache
from math import cos, radians
from pathlib import Path

from shapely import STRtree, from_geojson, points, union_all
from shapely.geometry import Polygon

from .street_index import (
    DISTRICT,
    FRONTAGES,
    REGISTER,
    SURVEY,
    digest,
    encode,
    generation,
    metadata,
    readonly,
    sha,
)
from .vicmap_streets import BOUNDS

INDEX = REGISTER.with_name("explore.sqlite")
ROOFS = Path("public/address-roofs.json")
LAND_USE = Path("docs/mooroolbark-residential/reviewed-land-use.json")
ENRICHMENT = Path("data/reviews/eyes/address-enrichment/addresses")
REPORT = Path("data/reviews/eyes/training/tree-heights/reports/2026-12-12")
RUNS_SHA = "52dfa37776b558fe7b955a6379cd70d0c11d1d50f01ba7a83be33d3eb040357a"
TREE_SHA = "776a246645069753f93c7614e8ec56cf906cc4d0acd485a7ff54980d9a4947e1"


def percent_cover(geometry, features):
    """Union intersecting masks before measuring, preserving holes on both sides."""
    if not geometry.is_valid or geometry.area <= 0:
        return None
    masks = [from_geojson(raw) for (raw,) in features]
    if any(not mask.is_valid for mask in masks):
        return None
    if not masks:
        return 0
    covered = union_all(masks).intersection(geometry).area
    return round(100 * covered / geometry.area, 2)


class TreeSurvey:
    def __init__(self, source):
        rows = source.execute("SELECT ufi,lon,lat,radius,height FROM tree ORDER BY ufi").fetchall()
        self.items = [
            dict(zip(("ufi", "lon", "lat", "radius", "height"), r, strict=True)) for r in rows
        ]
        self.index = STRtree(points([(r[1], r[2]) for r in rows]))

    def inside(self, geometry):
        w, s, e, n = geometry.bounds
        if w < BOUNDS[0] or s < BOUNDS[1] or e > BOUNDS[2] or n > BOUNDS[3]:
            return None
        return [self.items[i] for i in sorted(self.index.query(geometry, predicate="contains"))]


def study(db, src, tree_sha):
    """Pin one development run. No predictions are written into production models."""
    manifest = REPORT / "evidence/runs.json"
    if digest(manifest) != RUNS_SHA or tree_sha != TREE_SHA:
        raise ValueError("The height comparison needs its original sources")
    runs = json.loads(manifest.read_text())

    def checked(label, filename):
        info = runs[label]
        file = Path(info["directory"]) / filename
        if digest(file) != info["files"][filename]:
            raise ValueError("Height comparison input changed")
        return file

    source = json.loads(checked("outlines", "observations.json").read_text())

    def key(r):
        return r["scene"], r["id"]

    def predictions(label):
        with checked(label, "predictions.jsonl").open() as stream:
            return {key(p): p for p in map(json.loads, stream)}

    frame, nearby = predictions("frame"), predictions("neighbourhood")
    bindings = {b["scene"]: (b["image"], b["signature"]) for b in source["bindings"]}
    scans = {
        i: (image, signature) for i, image, signature in src.execute("SELECT * FROM canopy_scene")
    }
    db.execute("""CREATE TABLE comparison (scene TEXT, item TEXT, details TEXT NOT NULL,
        PRIMARY KEY(scene,item)) WITHOUT ROWID""")
    for r in source["outlines"]:
        scene, item = key(r)
        if scans.get(scene) != bindings[scene]:
            continue
        one, group = frame[scene, item], nearby[scene, item]
        if r["prior"] != one["prior"] or r["prior"] != group["prior"]:
            raise ValueError("Unaligned tree estimates")
        image, signature = bindings[scene]
        fields = ("aerial", "geometry", "scaleOnly", "fallback")
        payload = dict(
            image=image,
            signature=signature,
            prior=r["prior"],
            centre=r["centre"],
            radius=r["inputs"]["radius"],
            one={k: one[k] for k in fields if k in one},
            nearby={k: group[k] for k in fields if k in group},
        )
        db.execute("INSERT INTO comparison VALUES(?,?,?)", (scene, item, encode(payload)))
    return db.execute("SELECT count(*) FROM comparison").fetchone()[0]


def roof_records():
    result = {}
    if ROOFS.is_file():
        for row in json.loads(ROOFS.read_text()):
            aid = row["address_id"]
            result[aid] = None if aid in result else row
    return result


def aerial_areas(src, excluded):
    """Keep the original matched scan distinct from any later roof correction."""
    areas = {}
    for pfi, parcel, raw in src.execute(
        """SELECT c.pfi,c.government_property,a.geometry FROM coverage c
        JOIN aerial a ON a.id=c.aerial_id WHERE c.address_result='both_sources'
        AND a.complete=1 AND a.geometry IS NOT NULL"""
    ):
        if (pfi, parcel) in excluded:
            continue
        polygon = from_geojson(raw, on_invalid="ignore")
        if polygon is not None and polygon.is_valid and polygon.area > 0:
            areas[pfi] = round(polygon.area * 111320**2 * cos(radians(polygon.centroid.y)), 2)
    return areas


def saved(address, name, lat, lon, roofs):
    record = roofs.get(address)
    values = {}
    if record and record["full_address"] == name and not record.get("shared_with"):
        pin = record["address_point"]
        if abs(pin["lon"] - lon) < 1e-6 and abs(pin["lat"] - lat) < 1e-6:
            area = record["area_m2"]
            if area > 0:
                values["savedRoof"] = round(area, 1)
    document = ENRICHMENT / f"{address}.json"
    if document.is_file():
        try:
            d = json.loads(document.read_text())
            if (
                d.get("full_address") == name
                and d["address_id"] == address
                and d["allocation"]["status"] == "matched"
            ):
                if d.get("solar", {}).get("count", 0) > 0:
                    values["solar"] = d["solar"]["count"]
                if d.get("pool", {}).get("present") is True:
                    values["pool"] = 1
        except (KeyError, TypeError, AttributeError, ValueError):
            pass
    return values


def street_values(segments, survey):
    if not segments:
        return {}, None
    values = {"frontage": round(sum(s["length"] for s in segments), 2)}
    strips = [s["strip"] for s in segments if s["strip"]]
    if not strips:
        return values, None
    # Sum measured sides only. Never extrapolate to the rest of a corner.
    length = sum(s["length"] for s in segments if s["strip"])
    area = sum(s["area"] for s in strips)
    refs = survey.inside(union_all([Polygon(s["outline"]) for s in strips])) if survey else None
    values.update(
        width=round(area / length, 2),
        strip=round(area, 2),
        remaining=round(sum(s["remaining"] for s in strips), 2),
        green=round(sum(s["green"] for s in strips), 2),
        dark=round(sum(s["dark"] for s in strips), 2),
    )
    if refs is not None:
        values["streetTrees"] = len(refs)
    for key, value in (
        ("paths", sum(s["pathArea"] for s in strips)),
        ("crossings", sum(len(s["crossings"]) for s in strips)),
    ):
        if value:
            values[key] = round(value, 2)
    return values, refs


def surface_details(src, raw, surface, streets, survey):
    area = from_geojson(raw)
    values = {}
    if not area.is_valid or area.area <= 0:
        return values, None, None
    values["lot"] = round(area.area * 111320**2 * cos(radians(area.centroid.y)), 2)
    buildings = src.execute(
        """SELECT f.geometry FROM intersection i JOIN footprint f
        ON f.id=i.footprint WHERE i.surface=? AND i.supported=1""",
        (surface,),
    ).fetchall()
    if buildings:
        values["built"] = percent_cover(area, buildings)
    scan = src.execute(
        "SELECT scene,coverage FROM canopy_scan WHERE surface=?", (surface,)
    ).fetchone()
    if scan and scan[1] == 1:
        crowns = src.execute(
            """SELECT c.geometry, o.centred FROM canopy_overlap o JOIN canopy c
            ON c.scene=o.scene AND c.object_id=o.object_id WHERE o.surface=?""",
            (surface,),
        ).fetchall()
        values["crowns"] = sum(row[1] for row in crowns)
        values["canopy"] = percent_cover(area, [(r[0],) for r in crowns])
    ref = survey.inside(area) if survey else None
    if ref is not None:
        values["survey"] = len(ref)
    road = (
        streets.execute("SELECT details FROM street WHERE key=?", (sha(raw),)).fetchone()
        if streets
        else None
    )
    street, points = street_values(json.loads(road[0]) if road else [], survey)
    return {**values, **street}, ref, points


def build(target, include_study, *, district=False, frontages=None, local_register=REGISTER):
    register = DISTRICT if district else local_register
    frontages = frontages or register.with_name(FRONTAGES.name)
    register_sha = digest(register)
    roofs = {} if district else roof_records()
    counts = Counter()
    with ExitStack() as stack:
        src = stack.enter_context(readonly(register))
        reference = (
            stack.enter_context(readonly(DISTRICT))
            if DISTRICT.is_file() and LAND_USE.is_file()
            else None
        )
        district_sha = digest(DISTRICT) if reference else None
        decisions_sha = digest(LAND_USE) if reference else None
        outlines, links = {}, {}
        if reference:
            excluded = {(r["pfi"], r["property"]) for r in json.loads(LAND_USE.read_text())}
            outlines = aerial_areas(reference, excluded)
            if not district:
                links = {
                    tuple(r[:5]): r[5]
                    for r in reference.execute(
                        "SELECT local_id,local_uuid,full_address,lat,lon,pfi FROM local_link"
                    )
                }
        streets = stack.enter_context(readonly(frontages)) if frontages.exists() else None
        if streets and register_sha != json.loads(
            streets.execute("SELECT value FROM metadata WHERE key='register'").fetchone()[0]
        ):
            raise ValueError("Frontages refer to a different property register")
        tree_sha = digest(SURVEY) if SURVEY.exists() else None
        survey = TreeSurvey(stack.enter_context(readonly(SURVEY))) if tree_sha else None
        db = stack.enter_context(generation(target))
        db.execute("""CREATE TABLE address (id INTEGER PRIMARY KEY, uuid TEXT, name TEXT,
            suburb TEXT, state TEXT, lat REAL, lon REAL, status TEXT, surface INTEGER, metrics TEXT)""")
        db.execute("CREATE INDEX locality ON address(suburb,id)")
        db.execute("CREATE TABLE site (surface INTEGER PRIMARY KEY,key TEXT,lot TEXT,street TEXT)")

        @cache
        def features(surface):
            raw = src.execute("SELECT geometry FROM surface WHERE id=?", (surface,)).fetchone()[0]
            values, lot, road = surface_details(src, raw, surface, streets, survey)
            db.execute(
                "INSERT INTO site VALUES(?,?,?,?)", (surface, sha(raw), encode(lot), encode(road))
            )
            return values

        query = """SELECT r.address_id,r.uuid,r.full_address,r.suburb,r.state,r.lat,r.lon,r.status,
            p.surface,r.footprint_count,r.footprint_coverage FROM record r LEFT JOIN property p
            ON json_array_length(r.property_ids)=1 AND p.id=json_extract(r.property_ids,'$[0]')"""
        if district:
            query += " WHERE r.address_id IN (SELECT pfi FROM official WHERE active AND numbered)"
        for i, row in enumerate(src.execute(query + " ORDER BY r.address_id"), 1):
            aid, _, name, _, _, lat, lon, _, surface, n, complete = row
            values = {} if district else saved(aid, name, lat, lon, roofs)
            pfi = aid if district else links.get((aid, row[1], name, lat, lon))
            if pfi in outlines:
                values["aerialRoof"] = outlines[pfi]
            if surface is not None:
                values.update(features(surface))
                if complete:
                    values["buildings"] = n
                else:
                    # Partial candidates cannot establish coverage of the whole lot.
                    values.pop("built", None)
            values = {k: v for k, v in values.items() if v is not None}
            counts.update(values.keys())
            db.execute(
                "INSERT INTO address VALUES(?,?,?,?,?,?,?,?,?,?)", (*row[:9], encode(values))
            )
            if i % 5000 == 0:
                print(i, "addresses", flush=True)
        comparisons = study(db, src, tree_sha) if include_study else 0
        if not counts or digest(register) != register_sha:
            raise ValueError("A complete, stable source register is required")
        metadata(
            db,
            register=register_sha,
            district=district_sha,
            decisions=decisions_sha,
            survey=tree_sha,
            counts=counts,
            comparisons=comparisons,
            streets=digest(frontages) if streets else None,
            study=RUNS_SHA if comparisons else None,
        )
        print(dict(counts), comparisons, "model comparisons", target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--district",
        action="store_true",
        help="Index active numbered Mooroolbark Vicmap addresses separately",
    )
    parser.add_argument("--frontages", type=Path)
    parser.add_argument(
        "--study", action="store_true", help="Include checksummed local development comparisons"
    )
    args = parser.parse_args()
    target = (DISTRICT if args.district else REGISTER).with_name(INDEX.name)
    build(args.output or target, args.study, district=args.district, frontages=args.frontages)
