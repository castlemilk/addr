"""Build the local Mooroolbark coverage register from official address identities and registered aerial scenes."""

import argparse
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from shapely import STRtree
from shapely.geometry import Point, shape

from . import mooroolbark_support as support
from . import property_register as reg
from . import property_register_canopy as canopy
from .heights_source import quadkey
from .mooroolbark_cover import index_cover
from .mooroolbark_premises import index_premises
from .mooroolbark_zones import index_zones
from .property_register_sources import DEFAULT_DIR, SOURCES, capture_path
from .tiles import iter_tiles, tile_xy_to_lonlat

BASE = Path("data/property-register/mooroolbark")
BOUNDARY = Path("data/suburbs/mooroolbark/boundary.geojson")
SCHEMA = """
CREATE TABLE official(pfi INTEGER PRIMARY KEY REFERENCES record, title TEXT NOT NULL, government_property TEXT NOT NULL,
    street TEXT, number TEXT, unit TEXT, active INTEGER NOT NULL, numbered INTEGER NOT NULL,
    inside_boundary INTEGER NOT NULL, source TEXT NOT NULL REFERENCES source);
CREATE TABLE local_link(local_uuid TEXT PRIMARY KEY, local_id INTEGER, full_address TEXT, lat REAL, lon REAL,
    pfi INTEGER REFERENCES official, reason TEXT NOT NULL);
CREATE INDEX local_by_official ON local_link(pfi);
CREATE TABLE imagery(scene TEXT PRIMARY KEY, image_sha TEXT NOT NULL, signature TEXT NOT NULL, corners TEXT, w INTEGER,h INTEGER,resolution REAL);
CREATE TABLE completed_scan(scene TEXT REFERENCES imagery,kind TEXT,PRIMARY KEY(scene,kind)) WITHOUT ROWID;
CREATE TABLE aerial(id TEXT PRIMARY KEY, scene TEXT REFERENCES imagery, object_id TEXT, geometry TEXT, complete INTEGER, score REAL);
CREATE TABLE aerial_site(surface INTEGER REFERENCES surface, roof TEXT REFERENCES aerial, share REAL, supported INTEGER,
    PRIMARY KEY(surface,roof)) WITHOUT ROWID;
CREATE TABLE shared_roof(surface INTEGER REFERENCES surface, mapped TEXT REFERENCES footprint, aerial TEXT REFERENCES aerial,
    share REAL NOT NULL, relation TEXT NOT NULL DEFAULT 'numbered_units', CHECK ((mapped IS NULL)!=(aerial IS NULL)));
CREATE INDEX shared_by_surface ON shared_roof(surface);
CREATE TABLE roof_graph(roof TEXT PRIMARY KEY REFERENCES aerial, form TEXT, uncertain INTEGER, geometry TEXT);
CREATE TABLE site(surface INTEGER PRIMARY KEY REFERENCES surface, mapped INTEGER, photographed INTEGER, frame_coverage REAL,
    scene TEXT REFERENCES imagery, result TEXT, mapped_id TEXT REFERENCES footprint, aerial_id TEXT REFERENCES aerial, iou REAL, one_frame_coverage REAL);
CREATE TABLE site_graph(surface INTEGER PRIMARY KEY REFERENCES site, roof TEXT NOT NULL REFERENCES roof_graph, agreement REAL NOT NULL);
CREATE TABLE roof_cover(surface INTEGER PRIMARY KEY REFERENCES site, scene TEXT NOT NULL REFERENCES imagery, mapped_ids TEXT NOT NULL,
    aerial_ids TEXT NOT NULL,geometry TEXT NOT NULL,area_m2 REAL NOT NULL,lot_share REAL NOT NULL,agreement REAL NOT NULL,
    review_only INTEGER NOT NULL,minimum_score REAL NOT NULL);
CREATE TABLE site_building(surface INTEGER REFERENCES site, mapped TEXT REFERENCES footprint, aerial TEXT REFERENCES aerial, agreement REAL NOT NULL,
    PRIMARY KEY(surface,mapped), UNIQUE(surface,aerial)) WITHOUT ROWID;
CREATE TABLE premise_roof(id TEXT PRIMARY KEY, mapped TEXT NOT NULL REFERENCES footprint, aerial TEXT NOT NULL REFERENCES aerial,
    whole_agreement REAL NOT NULL, review_only INTEGER NOT NULL, UNIQUE(mapped,aerial));
CREATE TABLE premise_member(roof TEXT REFERENCES premise_roof, pfi INTEGER REFERENCES official, geometry TEXT NOT NULL,
    area_m2 REAL NOT NULL, agreement REAL NOT NULL, PRIMARY KEY(roof,pfi)) WITHOUT ROWID;
CREATE INDEX premise_by_address ON premise_member(pfi);
CREATE TABLE site_zone(surface INTEGER PRIMARY KEY REFERENCES surface, context TEXT NOT NULL, share REAL NOT NULL, codes TEXT NOT NULL, source TEXT NOT NULL REFERENCES source);
CREATE TABLE metadata(name TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE INDEX official_search_street ON official(street,number);
CREATE VIEW coverage AS SELECT o.*,r.lat,r.lon,r.status,r.pin_count,p.surface,
    s.mapped,s.photographed,s.frame_coverage,s.one_frame_coverage,s.scene,s.result,s.mapped_id,s.aerial_id,s.iou,
    c.coverage AS canopy_coverage, z.context AS zone_context, z.codes AS zone_codes, coalesce(h.review_only=0,0) AS partial_cover,
    (coalesce(s.mapped OR s.photographed OR h.review_only=0,0) OR EXISTS(
        SELECT 1 FROM premise_member m JOIN premise_roof g ON g.id=m.roof WHERE m.pfi=o.pfi AND g.review_only=0
    )) AS roof_evidence, coalesce(h.review_only,0) AS cover_proposal,
    CASE WHEN o.unit<>'' AND s.result IN ('aerial_only','mapped_only') THEN 'site_only'
         WHEN o.active AND o.numbered AND r.status IN ('one_building_candidate','several_buildings','no_building_observed','boundary_review') THEN s.result
         ELSE 'site_only' END AS address_result
    FROM official o JOIN record r ON r.address_id=o.pfi LEFT JOIN property p ON p.id=o.government_property AND o.active
    LEFT JOIN site s ON s.surface=p.surface LEFT JOIN canopy_scan c ON c.surface=p.surface
    LEFT JOIN site_zone z ON z.surface=p.surface LEFT JOIN roof_cover h ON h.surface=p.surface;
"""


def parts(p, prefix, n):
    number = p.get(f"{prefix}_number_{n}" if prefix == "house" else f"{prefix}_id_{n}")
    if number is None:
        return ""
    return f"{p.get(f'{prefix}_prefix_{n}') or ''}{number}{p.get(f'{prefix}_suffix_{n}') or ''}"


def official_key(p):
    def pair(prefix):
        return "-".join(v for n in (1, 2) if (v := parts(p, prefix, n)))

    number, unit = pair("house"), pair("blg_unit")
    if unit:
        unit = f"{p.get('blg_unit_type') or 'UNIT'} {unit}"
    street = " ".join(p[k] for k in ("road_name", "road_type", "road_suffix") if p.get(k))
    key = reg.address_key(p["state"], p["postcode"], p["locality_name"], street, number, unit)
    return key, street, number, unit


def choose_official(matches, point, props):
    active = [(n, pid, xy) for n, pid, xy, current in matches if current]
    contained = [
        n
        for n, pid, _ in active
        if pid in props.surface_of and props.shapes[props.surface_of[pid]].covers(point)
    ]
    if len(contained) == 1 and all(pid in props.surface_of for _, pid, _ in active):
        return contained[0], "name_and_property"
    if len(active) > 1:
        return None, "ambiguous_name"
    candidates = active or [(n, pid, xy) for n, pid, xy, _ in matches]
    if len(candidates) == 1:
        n, _, xy = candidates[0]
        metres = 111_320 * math.hypot(
            (xy.x - point.x) * math.cos(math.radians(point.y)), xy.y - point.y
        )
        if metres <= 2:
            return n, "name_and_pin" if active else "proposed_name_and_pin"
        if active:
            return None, "position_conflict"
    return None, "no_exact_active_name"


def local_matches(db, geo, props, by_key):
    for a in geo.execute(
        "SELECT * FROM addresses WHERE state='VIC' AND suburb='MOOROOLBARK' ORDER BY id"
    ):
        k = reg.address_key(
            a["state"], a["postcode"], a["suburb"], a["street"], a["number"], a["unit"]
        )
        pfi, reason = choose_official(by_key.get(k, ()), Point(a["lon"], a["lat"]), props)
        db.execute(
            "INSERT INTO local_link VALUES (?,?,?,?,?,?,?)",
            (a["uuid"], a["id"], a["full_address"], a["lat"], a["lon"], pfi, reason),
        )


def register_names(features, props):
    active_properties = Counter()
    for f in features:
        p = f["properties"]
        if p["property_status"] != "A":
            continue
        pid = f"VIC:{p['property_pfi']}"
        active_properties[pid] += 1
        key, *_ = official_key(p)
        if key:
            props.names[pid].add(key)
        if p.get("floor_type") or p.get("floor_no_1") is not None:
            props.vertical.add(pid)
    return active_properties


def index_addresses(
    db,
    features,
    props,
    buildings,
    footprints,
    links,
    read_area,
    boundary,
    filename,
    active_properties,
):
    counts = Counter(
        tuple(f["geometry"]["coordinates"][:2])
        for f in features
        if f["properties"]["property_status"] == "A"
    )
    by_key = defaultdict(list)
    ftree = STRtree(buildings)
    for f in features:
        p = f["properties"]
        if (
            p["locality_name"] != "MOOROOLBARK"
            or p["state"] != "VIC"
            or f["geometry"]["type"] != "Point"
        ):
            raise ValueError("Unexpected locality or address geometry")
        n = int(p["pfi"])
        xy = tuple(f["geometry"]["coordinates"][:2])
        point = Point(*xy)
        key, street, number, unit = official_key(p)
        pid = f"VIC:{p['property_pfi']}"
        active = p["property_status"] == "A"
        numbered = bool(number and p["address_class"] == "S")
        known = [pid] if active and pid in props.surface_of else []
        count = counts[xy] if active else 0
        hits = sorted(footprints[int(i)] for i in ftree.query(point, predicate="covered_by"))
        in_tile = read_area.covers(point)
        status, _, size = reg.assess_properties(
            props,
            links,
            known,
            point,
            count,
            in_tile,
            hits,
            read_area,
            covered=props.coverage["VIC"].covers(point),
            shared=active_properties[pid] > 1,
        )
        if not active:
            status = "proposed"
        elif not numbered:
            status = "unnumbered_site"
        title = p["ezi_address"]
        db.execute(
            "INSERT INTO record VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                n,
                f"vicmap-addr-{n}",
                title,
                xy[1],
                xy[0],
                "VIC",
                "MOOROOLBARK",
                status,
                count,
                reg.pack(known),
                reg.pack(hits),
                size,
                int(reg.footprint_coverage(props, known, in_tile, read_area)),
            ),
        )
        db.execute(
            "INSERT INTO official VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                n,
                title,
                pid,
                street,
                number,
                unit,
                int(active),
                int(numbered),
                int(boundary.covers(point)),
                filename,
            ),
        )
        if key:
            by_key[key].append((n, pid, point, active))
    return by_key


def build(root, output):
    folder = root / BASE / "sources"
    path = capture_path(folder, "vic-address", "MOOROOLBARK")
    data = reg.read_json(path)
    if (
        data.get("complete") is not True
        or data.get("locality") != "MOOROOLBARK"
        or data.get("count") != len(data["features"])
        or not data["features"]
    ):
        raise ValueError("A complete Mooroolbark address snapshot is required.")
    if len(list(folder.glob("vic-property-*.json.gz"))) != 1:
        raise ValueError("Use one complete property snapshot for this suburb release.")
    boundary = shape(json.loads((root / BOUNDARY).read_text())["features"][0]["geometry"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with (
            closing(sqlite3.connect(tmp)) as db,
            closing(
                sqlite3.connect(f"file:{root / 'data/australia_geo.db'}?mode=ro", uri=True)
            ) as geo,
        ):
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(reg.SCHEMA + canopy.SCHEMA + SCHEMA)
            geo.row_factory = sqlite3.Row
            geo.execute("BEGIN")
            db.execute(
                "INSERT INTO source VALUES (?,?,?,?,?,?)",
                (
                    path.name,
                    "Vicmap Address",
                    data["fetched_at"],
                    SOURCES["vic-address"][0],
                    reg.digest(path),
                    None,
                ),
            )
            props = reg.Properties(db, root, folder, include_legacy=False)
            area = props.coverage["VIC"]
            if not area.covers(boundary):
                raise ValueError(
                    "The property snapshot does not cover the official suburb boundary."
                )
            needed = {
                quadkey(*tile_xy_to_lonlat(x + 0.5, y + 0.5, 9), 9)
                for x, y in iter_tiles(area.bounds, 9)
            }
            buildings, fids, tiles = reg.load_footprints(
                db, root, root / DEFAULT_DIR, [area], wanted_tiles=needed
            )
            if not needed.issubset(tiles):
                raise ValueError("Missing published building tile for Mooroolbark.")
            # Parent evidence uses official names before any containment decisions are cached.
            active_properties = register_names(data["features"], props)
            index_zones(db, folder, props, active_properties, boundary)
            links = reg.intersections(db, props, buildings, fids)
            by_key = index_addresses(
                db,
                data["features"],
                props,
                buildings,
                fids,
                links,
                area,
                boundary,
                path.name,
                active_properties,
            )
            local_matches(db, geo, props, by_key)
            print(
                f"{len(data['features']):,} official addresses indexed. Reading registered source images.",
                flush=True,
            )
            by_building = defaultdict(list)
            for surface, items in links.items():
                for fid, share, strong in items:
                    by_building[fid].append((surface, share, strong))
            for fid, g in zip(fids, buildings, strict=True):
                support.record_shared(db, props, g, by_building[fid], mapped=fid)
            aerial, frames = support.observations(db, props, root, area)
            support.index_commercial_rows(db, props, buildings, fids)
            support.index_sites(
                db,
                props,
                active_properties,
                links,
                dict(zip(fids, buildings, strict=True)),
                aerial,
                frames,
            )
            index_cover(db, props, buildings, fids, frames)
            index_premises(db, props, active_properties, buildings, fids, frames)
            db.execute(
                "INSERT INTO metadata VALUES ('boundary',?)",
                (reg.pack(boundary.__geo_interface__),),
            )
            db.execute(
                "INSERT INTO metadata VALUES ('boundary_sha256',?)",
                (reg.pack(reg.digest(root / BOUNDARY)),),
            )
            if (
                db.execute("SELECT count(*) FROM coverage").fetchone()[0] != data["count"]
                or db.execute("PRAGMA foreign_key_check").fetchone()
            ):
                raise ValueError("Incomplete locality register.")
            db.execute("PRAGMA user_version=1")
            db.commit()
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    args = p.parse_args()
    build(args.root, args.root / BASE / "current.sqlite")


if __name__ == "__main__":
    main()
