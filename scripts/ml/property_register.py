"""Build an indexed local address, official property and building-footprint register."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path

from shapely import STRtree, make_valid, prepare
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import unary_union

from . import property_register_canopy as canopy
from .address_allocation import vicmap_key
from .building_addresses import DATA
from .heights_source import quadkey
from .property_register_sources import DEFAULT_DIR, SOURCES

DEST = Path("data/property-register/current.sqlite")
SCHEMA = """
CREATE TABLE source (id TEXT PRIMARY KEY, provider TEXT, date TEXT, url TEXT, sha256 TEXT, bounds TEXT);
CREATE TABLE surface (id INTEGER PRIMARY KEY, geometry TEXT NOT NULL, titles INTEGER NOT NULL);
CREATE TABLE property (id TEXT PRIMARY KEY, surface INTEGER NOT NULL REFERENCES surface, names INTEGER, source TEXT REFERENCES source);
CREATE TABLE footprint (id TEXT PRIMARY KEY, geometry TEXT NOT NULL, source TEXT REFERENCES source);
CREATE TABLE intersection (surface INTEGER NOT NULL REFERENCES surface, footprint TEXT NOT NULL REFERENCES footprint, share REAL, supported INTEGER,
    PRIMARY KEY(surface,footprint)) WITHOUT ROWID;
CREATE TABLE record (address_id INTEGER PRIMARY KEY, uuid TEXT, full_address TEXT, lat REAL, lon REAL, state TEXT, suburb TEXT,
    status TEXT, pin_count INTEGER, property_ids TEXT, pin_footprints TEXT, footprint_count INTEGER, footprint_coverage INTEGER);
CREATE INDEX by_locality ON record(state,suburb,status);
"""


def pack(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def word(value):
    return " ".join(str(value if value is not None else "").upper().split())


def address_key(state, postcode, suburb, street, number, unit=""):
    parts = tuple(map(word, (state, postcode, suburb, street, number)))
    if not all(parts):
        return None
    return (*parts, word(unit))


def vic_address(p):
    if not p.get("add_pfi") or str(p.get("add_property_pfi")) != str(p["prop_pfi"]):
        return None
    candidate = {k[4:]: v for k, v in p.items() if k.startswith("add_")}
    key = vicmap_key(candidate)
    if not key:
        return None
    unit, number, street, suburb = key
    kind = p.get("add_blg_unit_type") or "UNIT"
    return address_key(
        "VIC", p.get("add_postcode"), suburb, street, number, f"{kind} {unit}" if unit else ""
    )


def nsw_address(p):
    if word(p.get("stateterritory")) != "NSW":
        return None
    street = " ".join(
        str(p[k]) for k in ("streetname", "streettypedescription", "streetsuffix") if p.get(k)
    )
    number = p.get("streetnumber1")
    if number and p.get("streetnumber2"):
        number = f"{number}-{p['streetnumber2']}"
    unit = p.get("complexunitidentifier")
    if unit:
        unit = f"{word(p.get('ss_unittype')) or 'UNIT'} {unit}"
    return address_key("NSW", p.get("postcode"), p.get("localityname"), street, number, unit)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def polygons(path):
    """Group fragments of one title, ignoring repeated join rows. Keep coincident titles distinct."""
    data = read_json(path)
    kind = data.get("source")
    legacy = isinstance(kind, dict)
    kind = "vic-property" if legacy else kind
    if data.get("complete") is not True or (
        not legacy and data.get("count") != len(data["features"])
    ):
        raise ValueError(f"Incomplete property snapshot {path.name}")
    state = "NSW" if kind.startswith("nsw-") else "VIC"
    geometries, aliases, vertical, provider_ids, streets = (
        {},
        defaultdict(set),
        set(),
        {},
        defaultdict(set),
    )
    cut = datetime.fromisoformat(data["fetched_at"]).timestamp() * 1000
    for feature in data["features"]:
        p = feature["properties"]
        if state == "VIC":
            if p.get("prop_status") != "A" or p.get("propv_z_level") not in ("G", "S"):
                continue
            pid = f"VIC:{p['prop_pfi']}"
            key = vic_address(p)
            if key:
                aliases[pid].add(key)
                if p.get("add_floor_type") or p.get("add_floor_no_1") is not None:
                    vertical.add(pid)
            elif p.get("add_pfi") and str(p.get("add_property_pfi")) == str(p["prop_pfi"]):
                street = word(p.get("add_num_road_address"))
                if (
                    street
                    and not street[0].isdigit()
                    and p.get("add_locality_name")
                    and p.get("add_postcode")
                ):
                    streets[pid].add(
                        ("VIC", word(p["add_postcode"]), word(p["add_locality_name"]), street)
                    )
        else:
            if (
                not p.get("gurasid")
                or p.get("changetype") == "D"
                or (p.get("enddate") is not None and p["enddate"] < cut)
            ):
                continue
            pid = f"NSW:{p['gurasid']}"
            provider_ids[pid] = str(p.get("propid") or "")
        geom = feature.get("geometry")
        if geom:
            geometries.setdefault(pid, {})[pack(geom)] = None
    return state, data, geometries, aliases, vertical, provider_ids, streets


def valid_polygon(g):
    if not g.is_valid:
        g = make_valid(g)
    if g.geom_type == "GeometryCollection":
        g = unary_union([p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon")])
    return g.normalize() if g.geom_type in ("Polygon", "MultiPolygon") and g.area > 0 else None


class Properties:
    def __init__(self, db, root, sources, *, include_legacy=True):
        self.by_name = defaultdict(set)
        self.extents = defaultdict(list)
        self.surface_of, self.names, self.vertical = {}, defaultdict(set), set()
        self.shapes, self.titles = [], []
        self.street_only = {}
        grouped, refs, provider_ids = {}, {}, {}
        paths = sorted(sources.glob("vic-property-*.json.gz")) + sorted(
            sources.glob("nsw-property-*.json.gz")
        )
        if include_legacy and (root / DATA).is_file():
            paths.insert(0, root / DATA)
        for path in paths:
            state, data, geoms, names, vertical, ids, streets = polygons(path)
            sid = path.name
            db.execute(
                "INSERT INTO source VALUES (?,?,?,?,?,?)",
                (
                    sid,
                    state + " property",
                    data["fetched_at"],
                    SOURCES["vic-property" if state == "VIC" else "nsw-property"][0],
                    digest(path),
                    pack(data["bounds"]),
                ),
            )
            self.extents[state].append(box(*data["bounds"]))
            for pid, raw in geoms.items():
                # Repeated bounds can contain the same full feature. A newer full snapshot takes precedence.
                if pid in refs and data["fetched_at"] <= refs[pid][0]:
                    continue
                refs[pid] = (data["fetched_at"], sid)
                grouped[pid] = raw
                self.names[pid] = names[pid]
                self.street_only[pid] = streets[pid]
                self.vertical.discard(pid)
                if pid in vertical:
                    self.vertical.add(pid)
                if pid in ids:
                    provider_ids[pid] = ids[pid]
        for path in sorted(sources.glob("nsw-address-*.json.gz")):
            data = read_json(path)
            if data["complete"] is not True or data["count"] != len(data["features"]):
                raise ValueError("Incomplete NSW address snapshot.")
            db.execute(
                "INSERT INTO source VALUES (?,?,?,?,?,?)",
                (
                    path.name,
                    "NSW address",
                    data["fetched_at"],
                    SOURCES["nsw-address"][0],
                    digest(path),
                    pack(data["bounds"]),
                ),
            )
            for feature in data["features"]:
                p = feature["attributes"]
                pid = f"NSW:{p.get('prop_gurasid')}"
                if (
                    pid not in grouped
                    or not p.get("ss_propid")
                    or provider_ids.get(pid) != str(p["ss_propid"])
                ):
                    continue
                key = nsw_address(p)
                if key:
                    self.names[pid].add(key)
                    if p.get("complexlevelnumber") is not None:
                        self.vertical.add(pid)
        by_shape = {}
        for pid, raw in grouped.items():
            parts = [g for text in raw if (g := valid_polygon(shape(json.loads(text)))) is not None]
            if not parts:
                continue
            g = valid_polygon(unary_union(parts)) if len(parts) > 1 else parts[0]
            if g is None:
                continue
            key = g.wkb
            if key not in by_shape:
                by_shape[key] = len(self.shapes)
                self.shapes.append(g)
                self.titles.append([])
            idx = by_shape[key]
            self.titles[idx].append(pid)
            self.surface_of[pid] = idx
            for name in self.names[pid]:
                self.by_name[name].add(pid)
        db.executemany(
            "INSERT INTO surface VALUES (?,?,?)",
            ((i, pack(mapping(g)), len(self.titles[i])) for i, g in enumerate(self.shapes)),
        )
        db.executemany(
            "INSERT INTO property VALUES (?,?,?,?)",
            ((pid, i, len(self.names[pid]), refs[pid][1]) for pid, i in self.surface_of.items()),
        )
        self.tree = STRtree(self.shapes)
        self.parents = {}
        self.coverage = {state: unary_union(extents) for state, extents in self.extents.items()}

    def enclosing_context(self, child, parent):
        """A larger same-site or street-only holding can give context to a numbered title."""
        pair = child, parent
        if pair not in self.parents:
            self.parents[pair] = self._is_parent(child, parent)
        return self.parents[pair]

    def _is_parent(self, child, parent):
        g, outer = self.shapes[child], self.shapes[parent]
        if (
            len(self.titles[child]) != 1
            or len(self.titles[parent]) != 1
            or outer.area < 1.25 * g.area
        ):
            return False
        cp, pp = self.titles[child][0], self.titles[parent][0]
        names, parent_names = self.names[cp], self.names[pp]
        if len(names) != 1:
            return False
        name = next(iter(names))
        exact_site = (
            bool(name[-1]) and parent_names == {(*name[:-1], "")} and not self.street_only.get(pp)
        )
        street_only = not parent_names and self.street_only.get(pp) == {name[:4]}
        return bool((exact_site or street_only) and g.intersection(outer).area >= 0.995 * g.area)


def footprint_windows(geo, props):
    # A pin window is useful for unregistered addresses, but can clip a long
    # lot. Search the entire polygon once, including its outlying parts.
    windows = [
        box(w - 0.002, s - 0.002, e + 0.002, n + 0.002)
        for w, s, e, n in geo.execute("""
            SELECT min(lon),min(lat),max(lon),max(lat) FROM addresses
            GROUP BY state,suburb,CAST(lon*20 AS INTEGER),CAST(lat*20 AS INTEGER)
        """)
    ]
    pin_area = unary_union(windows)
    prepare(pin_area)
    sites = set()
    for row in geo.execute("SELECT state,postcode,suburb,street,number,unit FROM addresses"):
        for pid in props.by_name.get(address_key(*row), ()):
            sites.add(props.surface_of[pid])
    for sid in sorted(sites):
        lot = props.shapes[sid]
        if not pin_area.covers(lot):
            windows.append(lot)
    return windows


def load_footprints(db, root, folder, extents, *, wanted_tiles=None):
    """Keep whole footprints intersecting the requested windows or outlying lots."""
    paths = sorted(folder.glob("ms-*.geojsonl.gz"))
    links = {}
    for path in (root / "data/elevation/raw/ms-buildings").glob("*.csv"):
        with path.open() as f:
            links.update(
                {r["QuadKey"]: r for r in csv.DictReader(f) if r["Location"] == "Australia"}
            )
    shapes, ids, seen, tiles = [], [], set(), set()
    tree = STRtree(extents)
    for path in paths:
        tile = path.name[3:].split(".")[0]
        if wanted_tiles is not None and tile not in wanted_tiles:
            continue
        if tile not in links:
            raise ValueError(f"No Microsoft dataset-index provenance for tile {tile}")
        row = links[tile]
        db.execute(
            "INSERT INTO source VALUES (?,?,?,?,?,?)",
            (
                path.name,
                "Microsoft Global ML Building Footprints",
                row["UploadDate"],
                row["Url"],
                digest(path),
                None,
            ),
        )
        with gzip.open(path, "rt") as stream:
            for line in stream:
                f = json.loads(line)
                g = shape(f["geometry"])
                if not len(tree.query(g)) or (g := valid_polygon(g)) is None:
                    continue
                if not len(tree.query(g, predicate="intersects")):
                    continue
                fid = hashlib.sha256(g.wkb).hexdigest()
                if fid in seen:
                    continue
                seen.add(fid)
                shapes.append(g)
                ids.append(fid)
                db.execute(
                    "INSERT INTO footprint VALUES (?,?,?)", (fid, pack(mapping(g)), path.name)
                )
        tiles.add(tile)
    return shapes, ids, tiles


def property_intersections(properties, footprint):
    overlaps = []
    for i in properties.tree.query(footprint, predicate="intersects"):
        g = properties.shapes[int(i)]
        share = min(1.0, g.intersection(footprint).area / footprint.area)
        if share >= 0.05:
            overlaps.append((int(i), share))
    substantial = [j for j, share in overlaps if share > 0.15]
    for i, share in overlaps:
        state = properties.titles[i][0].split(":", 1)[0]
        supported = (
            share >= 0.85
            and properties.coverage[state].covers(footprint)
            and all(j == i or properties.enclosing_context(i, j) for j in substantial)
        )
        yield i, share, supported


def intersections(db, properties, buildings, ids):
    links = defaultdict(list)
    for fid, footprint in zip(ids, buildings, strict=True):
        for i, share, supported in property_intersections(properties, footprint):
            links[i].append((fid, share, supported))
            db.execute("INSERT INTO intersection VALUES (?,?,?,?)", (i, fid, share, int(supported)))
    return links


def assess(props, links, key, point, pin_count, in_tile, pin_hits, read_area):
    state = key[0] if key else ""
    covered = any(b.covers(point) for b in props.extents[state])
    pids = sorted(props.by_name.get(key, ())) if covered else []
    return assess_properties(
        props, links, pids, point, pin_count, in_tile, pin_hits, read_area, covered=covered
    )


def footprint_coverage(props, pids, in_tile, read_area):
    # Shared sites still need complete coverage, regardless of address status.
    return in_tile and all(read_area.covers(props.shapes[props.surface_of[pid]]) for pid in pids)


def assess_properties(
    props, links, pids, point, pin_count, in_tile, pin_hits, read_area, *, covered, shared=False
):
    shapes = {props.surface_of[p] for p in pids}
    connected = {fid for i in shapes for fid, _, _ in links[i]}
    if not pids:
        return (
            ("no_named_property" if covered else "outside_property_coverage"),
            pids,
            len(pin_hits),
        )
    if len(pids) > 1:
        return "multiple_titles", pids, len(connected)
    pid = pids[0]
    i = props.surface_of[pid]
    if not props.shapes[i].covers(point):
        return "address_point_outside", pids, len(connected)
    if (
        len(props.titles[i]) > 1
        or len(props.names[pid]) > 1
        or pid in props.vertical
        or pin_count > 1
        or shared
    ):
        return "shared_site", pids, len(connected)
    if not footprint_coverage(props, pids, in_tile, read_area):
        return "incomplete_building_coverage", pids, len(connected)
    # An importer can have several houses, sheds or wings on a site. No largest-roof promotion.
    supported = [fid for fid, _, ok in links[i] if ok]
    if len(supported) == 1:
        return "one_building_candidate", pids, len(connected)
    if len(supported) > 1:
        return "several_buildings", pids, len(connected)
    return ("boundary_review" if connected else "no_building_observed"), pids, len(connected)


def build(root, output):
    root, output = Path(root), Path(output)
    folder = root / DEFAULT_DIR
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with (
            closing(sqlite3.connect(temp)) as db,
            closing(
                sqlite3.connect(f"file:{root / 'data/australia_geo.db'}?mode=ro", uri=True)
            ) as geo,
        ):
            db.executescript(SCHEMA + canopy.SCHEMA)
            db.execute("PRAGMA foreign_keys=ON")
            geo.row_factory = sqlite3.Row
            geo.execute("BEGIN")
            count = geo.execute("SELECT count(*) FROM addresses").fetchone()[0]
            counts = {
                (lon, lat): n
                for lon, lat, n in geo.execute(
                    "SELECT lon,lat,count(*) FROM addresses GROUP BY lon,lat HAVING count(*)>1"
                )
            }
            props = Properties(db, root, folder)
            print(f"{len(props.surface_of):,} property identifiers loaded", flush=True)
            extents = footprint_windows(geo, props)
            buildings, fids, tiles = load_footprints(db, root, folder, extents)
            print(f"{len(fids):,} candidate building outlines", flush=True)
            from .tiles import tile_xy_to_lonlat

            tile_bounds = []
            for tile in tiles:
                x = y = 0
                for digit in tile:
                    x = 2 * x + (int(digit) & 1)
                    y = 2 * y + (int(digit) >> 1)
                west, north = tile_xy_to_lonlat(x, y, len(tile))
                east, south = tile_xy_to_lonlat(x + 1, y + 1, len(tile))
                tile_bounds.append(box(west, south, east, north))
            # footprint_windows already searches every matched lot. Test the
            # original lot against the downloaded tiles directly. Unioning a
            # lot back into overlapping pin windows can introduce slivers.
            read_area = unary_union(tile_bounds)
            prepare(read_area)
            ftree = STRtree(buildings)
            links = intersections(db, props, buildings, fids)
            for a in geo.execute("SELECT * FROM addresses ORDER BY id"):
                key = address_key(
                    a["state"], a["postcode"], a["suburb"], a["street"], a["number"], a["unit"]
                )
                xy = a["lon"], a["lat"]
                pt = Point(*xy)
                pin_count = counts.get(xy, 1)
                tile = quadkey(*xy, 9) in tiles
                pin_hits = sorted(fids[int(i)] for i in ftree.query(pt, predicate="covered_by"))
                status, pids, n = assess(
                    props, links, key, pt, pin_count, tile, pin_hits, read_area
                )
                db.execute(
                    "INSERT INTO record VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        a["id"],
                        a["uuid"],
                        a["full_address"],
                        a["lat"],
                        a["lon"],
                        a["state"],
                        a["suburb"],
                        status,
                        pin_count,
                        pack(pids),
                        pack(pin_hits),
                        n,
                        int(footprint_coverage(props, pids, tile, read_area)),
                    ),
                )
            canopy.index_canopy(db, props, root)
            if (
                count != db.execute("SELECT count(*) FROM record").fetchone()[0]
                or db.execute("PRAGMA foreign_key_check").fetchone()
            ):
                raise ValueError("Register failed its completeness check.")
            db.execute("PRAGMA user_version=3")
            db.commit()
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


def report(path):
    with closing(sqlite3.connect(path)) as db:
        status = dict(db.execute("SELECT status,count(*) FROM record GROUP BY status"))
        localities = [
            dict(
                state=st,
                locality=loc,
                addresses=n,
                named_property=named,
                building_candidates=single,
            )
            for st, loc, n, named, single in db.execute("""SELECT state,suburb,count(*),sum(property_ids!='[]'),
                      sum(status='one_building_candidate') FROM record GROUP BY state,suburb ORDER BY state,suburb""")
        ]
        return {
            "addresses": sum(status.values()),
            "status": status,
            "localities": localities,
            "named_property": db.execute(
                "SELECT count(*) FROM record WHERE property_ids!='[]'"
            ).fetchone()[0],
            "with_building_tile": db.execute(
                "SELECT sum(footprint_coverage) FROM record"
            ).fetchone()[0],
            "distinct_pins": db.execute(
                "SELECT count(*) FROM (SELECT lon,lat FROM record GROUP BY lon,lat)"
            ).fetchone()[0],
            "at_shared_pin": db.execute("SELECT count(*) FROM record WHERE pin_count>1").fetchone()[
                0
            ],
            "registered_canopy_scenes": db.execute("SELECT count(*) FROM canopy_scene").fetchone()[
                0
            ],
            "canopy_surfaces": db.execute("SELECT count(*) FROM canopy_scan").fetchone()[0],
            "canopy_full_surfaces": db.execute(
                "SELECT count(*) FROM canopy_scan WHERE coverage=1"
            ).fetchone()[0],
            "canopy_repeat_full_surfaces": db.execute("""SELECT count(*) FROM
                (SELECT surface FROM canopy_view WHERE coverage=1 GROUP BY surface HAVING count(*)>1)""").fetchone()[
                0
            ],
            "canopy_disagreement_surfaces": db.execute("""SELECT count(*) FROM
                (SELECT surface FROM canopy_view WHERE coverage=1 GROUP BY surface HAVING min(crowns)!=max(crowns))""").fetchone()[
                0
            ],
            "canopy_address_records": db.execute("""SELECT count(*) FROM record r JOIN property p ON p.id=json_extract(r.property_ids,'$[0]')
                   JOIN canopy_scan cs ON p.surface=cs.surface WHERE json_array_length(r.property_ids)=1""").fetchone()[
                0
            ],
            "building_outlines": db.execute("SELECT count(*) FROM footprint").fetchone()[0],
            "sources": [
                dict(zip(("provider", "date", "url", "sha256", "bounds"), row, strict=True))
                for row in db.execute(
                    "SELECT provider,date,url,sha256,bounds FROM source ORDER BY id"
                )
            ],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    path = args.out or args.root / DEST
    build(args.root, path)
    result = report(path)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("localities", "sources")}))
