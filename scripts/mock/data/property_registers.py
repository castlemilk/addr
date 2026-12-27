"""The registers behind every property page, made by addr's own builders from made-up source files."""

import hashlib
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from scripts.ml import explore_index, mooroolbark_register, street_index, vicmap_streets
from scripts.ml import property_register as reg
from scripts.ml import property_register_canopy as canopy
from scripts.ml.heights_source import quadkey
from scripts.ml.property_register_sources import DEFAULT_DIR, SOURCES
from scripts.ml.street_frontage import Frontage
from scripts.ml.street_surface import STEP
from scripts.ml.tiles import iter_tiles, tile_xy_to_lonlat

from .property import (
    CREDIT,
    EXTRAS,
    HOMES,
    PLAN,
    ROOT,
    at,
    box_ring,
    dice,
    metres,
    packed,
    polygon,
    save,
    stamp,
    text,
)
from .property_captures import UNSEEN_TREES, layout

BOUNDS = list(vicmap_streets.BOUNDS)
WHERE = "https://mock.invalid/"  # No link of a made-up source leads anywhere.
CORNER = "CORNER LANE"
EDGE = 5.5  # From a lot's front to the middle of its road. Two roads share the ground between two rows of lots.


def number(value):
    digits = "".join(c for c in value if c.isdigit())
    return {"house_number_1": int(digits)} if digits else {}


def official():
    """One government address for each home, then the awkward ones: shops, townhouses, a reserve and a proposal."""
    for h in HOMES:
        yield h, h["pfi"], h["title"], h["official"], h["point"], "A", h.get("unit")
    for e in EXTRAS:
        yield (
            e,
            e["pfi"],
            e["title"],
            e["official"],
            e["point"],
            "P" if e["kind"] == "proposed" else "A",
            e.get("unit"),
        )


def addresses():
    rows = []
    for home, pfi, title, name, point, status, unit in official():
        *road, kind = home["street"].split(" ")
        rows.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": point},
                "properties": {
                    "OBJECTID": len(rows) + 1,
                    "pfi": str(pfi),
                    "property_pfi": str(title),
                    "property_status": status,
                    "address_class": "S",
                    "ezi_address": name,
                    "state": "VIC",
                    "postcode": "3138",
                    "locality_name": PLAN["suburb"],
                    "road_name": " ".join(road),
                    "road_type": kind,
                    **number(home["number"]),
                    **(
                        {"blg_unit_type": "UNIT", "blg_unit_id_1": unit.split(" ")[1]}
                        if unit
                        else {}
                    ),
                },
            }
        )
    return rows


def titles():
    """Property outlines, one row for each address on them, as the government service returns them."""
    rows = []
    for home, pfi, title, name, _, status, unit in official():
        ring = home.get("lot") if "index" in home else home.get("ring")
        if not ring or status == "P":
            continue
        rows.append(
            {
                "type": "Feature",
                "geometry": polygon(ring),
                "properties": {
                    "OBJECTID": len(rows) + 1,
                    "prop_pfi": title,
                    "prop_status": "A",
                    "propv_z_level": "G",
                    "add_pfi": pfi,
                    "add_property_pfi": title,
                    "add_ezi_address": name,
                    "add_num_road_address": (home["number"] + " " if home["number"] else "")
                    + home["street"],
                    "add_locality_name": PLAN["suburb"],
                    "add_postcode": "3138",
                    **(
                        {"add_blg_unit_type": "UNIT", "add_blg_unit_id_1": unit.split(" ")[1]}
                        if unit
                        else {}
                    ),
                },
            }
        )
    return rows


def zones():
    """Planning zones: two residential ones, shops, a school and parkland. One line runs through a row of lots."""
    shapes = [
        ("GRZ1", "GRZ", box_ring(-600, -900, 740, 855)),
        ("NRZ1", "NRZ", box_ring(-600, -45, 740, 900)),
        ("C1Z", "C1Z", box_ring(140, -20, 48, 58)),
        ("PPRZ", "PPRZ", box_ring(140, 38, 66, 120)),
        ("C1Z", "C1Z", box_ring(206, 38, 94, 120)),
        ("GRZ1", "GRZ", box_ring(188, -20, 112, 58)),
    ]
    return [
        {
            "type": "Feature",
            "geometry": polygon(ring),
            "properties": {
                "OBJECTID": i + 1,
                "PFI": str(63000001 + i),
                "SCHEME_CODE": "MOCK",
                "ZONE_CODE": code,
                "ZONE_STATUS": "g",
                "ZONE_DESCRIPTION": "MOCK ZONE " + code,
                "ZONE_CODE_GROUP": group,
            },
        }
        for i, (code, group, ring) in enumerate(shapes)
    ]


def snapshot(source, features, **more):
    return text(
        {
            "source": source,
            "url": SOURCES[source][0],
            "bounds": BOUNDS,
            "complete": True,
            "count": len(features),
            "fetched_at": stamp(6),
            "features": features,
            **more,
        }
    )


def footprints():
    """Mapped buildings. A few are missing, and some lots have a second one."""
    roll, shapes, seen = dice("footprints"), [], set()
    for h in HOMES:
        if h["lotSpot"] in seen or not h["house"]:
            continue
        seen.add(h["lotSpot"])
        house = h["house"]
        if h["index"] % 23 != 11:
            dx, dy = roll.uniform(-0.3, 0.3, 2)
            shapes.append(box_ring(house["x"] + dx, house["y"] + dy, house["w"], house["h"]))
        if h["shed"] and h["index"] % 5 == 2:
            shapes.append(box_ring(h["shed"]["x"], h["shed"]["y"], h["shed"]["w"], h["shed"]["h"]))
    shapes += [
        box_ring(150, 4, 35, 20),
        box_ring(191, 8, 34, 16),
        box_ring(233, 11, 11, 15),
        box_ring(-300, 20, 22, 14),
        box_ring(264, 8, 19, 16),
        box_ring(212, 48, 21, 18),
    ]
    return "".join(
        text({"type": "Feature", "geometry": polygon(r), "properties": {}}) + "\n" for r in shapes
    )


def roads():
    """A road along the front of each row of lots, its reserve, and a footpath beside some of them."""
    casements, lines = [], []

    def reserve(name, ring):
        k = len(casements)
        casements.append(
            {
                "type": "Feature",
                "id": f"road_casement_polygon.{k}",
                "geometry": polygon(ring),
                "properties": {
                    "ufi": 64000001 + k,
                    "pfi": 64000001 + k,
                    "z_level": "G",
                    "intersection": "N",
                    "mock": name,
                },
            }
        )

    def line(name, points, kind="road"):
        k = len(lines)
        lines.append(
            {
                "type": "Feature",
                "id": f"tr_road.{k}",
                "geometry": {"type": "LineString", "coordinates": [at(*p) for p in points]},
                "properties": {
                    "ufi": 65000001 + k,
                    "pfi": 65000001 + k,
                    "road_status": "O",
                    "feature_type_code": kind,
                    "ezi_road_name": name if kind == "road" else None,
                    "ezi_road_name_label": name.title() if kind == "road" else None,
                    "road_seal": "1",
                    "vehicular_access": "1",
                    "div_rd": None,
                    "class_code": 5 if kind == "road" else 12,
                },
            }
        )

    names = PLAN["streets"][:8]
    for row in range(9):
        south = (row - 4) * 92
        reserve(names[min(row, 7)], box_ring(-125, south - 10, 250, 10))
    for row, name in enumerate(names):
        south, north = (row - 4) * 92 - EDGE, (row - 4) * 92 + 82 + EDGE
        # Each street loops around its own block.
        line(name, [(-124, south), (124, south)])
        line(name, [(-124, north), (124, north)])
        if row % 3 != 2:
            line(name, [(-124, south + EDGE - 1.5), (124, south + EDGE - 1.5)], "trail")
    reserve(PLAN["streets"][8], box_ring(140, -12, 150, 12))
    line(PLAN["streets"][8], [(141, -6.5), (289, -6.5)])
    reserve(CORNER, box_ring(248, 0, 12, 60))  # The last lot is on a corner.
    line(CORNER, [(254.5, 1), (254.5, 59)])
    return casements, lines


class Photos:
    """What a photo of the roadside would show: grass, a path, driveways, then a kerb and asphalt. Some sides stay unread."""

    source = {
        "layer": CREDIT,
        "zoom": 20,
        "licence": CREDIT,
        "attribution": CREDIT,
        "captureDate": None,
        "use": "mock environment only",
    }
    used = {}

    def sample(self, edge: Frontage):
        roll = dice("verge " + str(edge.start.round(2).tolist()))
        if roll.random() < 0.12 or edge.name == CORNER:
            return None  # No photo here.
        across, along = np.arange(-1, edge.distance + 3, STEP), np.arange(-5, edge.length + 5, STEP)
        clear = roll.random() > 0.1
        rgb = np.empty((len(across), len(along), 3), dtype=np.float32)
        rgb[:] = (116, 138, 96)
        rgb += roll.normal(0, 4, rgb.shape)
        dry = roll.random(3) * 0.8
        rgb[:, (along > edge.length * dry[0]) & (along < edge.length * dry[0] + 4)] += (22, 6, 8)
        shade = roll.uniform(0, edge.length)
        rgb[(across > 1.8) & (across < 3.2)][:, (along > shade) & (along < shade + 3)] = (
            34,
            40,
            30,
        )
        kerb = edge.distance - 2.2 + roll.uniform(-0.3, 0.3)
        if edge.trail is not None:
            rgb[(across > edge.trail - 0.6) & (across < edge.trail + 0.6)] = (168, 167, 166)
        drive = roll.uniform(1, edge.length - 5)
        rgb[(across > -1) & (across < kerb)][:, (along > drive) & (along < drive + 3)] = (
            170,
            168,
            166,
        )
        part = np.ix_((across > -1) & (across < kerb), (along > drive) & (along < drive + 3))
        rgb[part] = (170, 168, 166)
        part = np.ix_((across > 1.6) & (across < 2.8), (along > shade) & (along < shade + 3))
        rgb[part] = (34, 40, 30)
        rgb[(across >= kerb) & (across < kerb + 0.3)] = (205, 204, 202)
        rgb[across >= kerb + 0.3] = (104, 106, 110)
        rgb += roll.normal(0, 1.5, rgb.shape)
        if not clear:
            rgb[:] = (120, 122, 118) + roll.normal(0, 9, rgb.shape)
        return along, across, rgb.clip(0, 255).astype(np.float32)


def trees():
    """The historical tree survey: most crowns, a little off their centres, and some along the road."""
    roll, rows = dice("tree survey"), []

    def put(x, y, radius, height):
        lon, lat = at(x, y)
        rows.append(
            (
                hashlib.md5(f"mock tree {len(rows)}".encode()).hexdigest(),
                lon,
                lat,
                radius,
                height,
                None,
                None,
            )
        )

    seen = set()
    for h in HOMES:
        if h["lotSpot"] in seen:
            continue
        seen.add(h["lotSpot"])
        for tree in h["trees"]:
            if roll.random() < 0.8 or h["index"] == UNSEEN_TREES:
                dx, dy = roll.uniform(-0.3, 0.3, 2)
                known = roll.random() < 0.9
                put(
                    tree["x"] + dx,
                    tree["y"] + dy,
                    tree["radius"] if known else None,
                    round(tree["height"] * roll.uniform(0.7, 1), 1) if known else None,
                )
        if h["index"] % 6 == 0:
            x, y = h["lotXY"]
            put(x + 12, y - 2.4 if h["front"]["side"] == "south" else y + 38.4, 1.6, 4.5)
    for k in range(9):
        put(155 + 5.5 * k, 52 + 7 * (k % 4), 2.6 + 0.4 * (k % 5), 5.0 + k)
    file = ROOT / "data/vicmap/tree-urban-mooroolbark.sqlite"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.unlink(missing_ok=True)
    with closing(sqlite3.connect(file)) as db, db:
        db.executescript("""PRAGMA user_version=1; CREATE TABLE provenance (details TEXT NOT NULL);
            CREATE TABLE tree (ufi TEXT PRIMARY KEY,lon REAL NOT NULL,lat REAL NOT NULL,radius REAL,height REAL,x_m REAL,y_m REAL);
            CREATE INDEX location ON tree(lon,lat);""")
        # The reader accepts this survey by its identifiers and dates, so they are repeated here. The attribution isn't theirs.
        db.execute(
            "INSERT INTO provenance VALUES (?)",
            (
                text(
                    {
                        "source": "https://discover.data.vic.gov.au/dataset/vicmap-vegetation-tree-urban-point",
                        "attribution": CREDIT,
                        "licence": CREDIT,
                        "created": stamp(9),
                        "bounds": BOUNDS,
                        "pages": [],
                        "sourceId": "ANZVI0008103701",
                        "sourceDates": ["2019-10-23", "2019-11-05"],
                        "heightId": "ANZVI0008103503",
                        "heightDates": ["2017-11-28", "2018-10-27"],
                    }
                ),
            ),
        )
        db.executemany("INSERT INTO tree VALUES (?,?,?,?,?,?,?)", rows)


def relabel(file):
    """The builders write each source's own name and address. Say here that ours are made up."""
    with closing(sqlite3.connect(file)) as db, db:
        db.execute(
            "UPDATE source SET provider=? || ' (' || provider || ')', url=? || replace(replace(id,'.json.gz',''),'.geojsonl.gz','')",
            (CREDIT, WHERE),
        )


def ours(frames):
    """Only the street photos. The scenes made for the workbench may or may not be there yet, and would change the counts."""
    return lambda root: (
        frame for frame in frames(root) if frame[0]["id"].startswith("mock_street_")
    )


def build():
    layout()
    canopy.registered_frames = ours(canopy.registered_frames)
    folder, district = DEFAULT_DIR, mooroolbark_register.BASE / "sources"
    for old in (folder, district):
        shutil.rmtree(ROOT / old, ignore_errors=True)
    outlines = snapshot("vic-property", titles())
    packed(folder / "vic-property-mock.json.gz", outlines)
    packed(district / "vic-property-mock.json.gz", outlines)
    packed(district / "vic-zone-mock.json.gz", snapshot("vic-zone", zones()))
    path = mooroolbark_register.capture_path(district, "vic-address", PLAN["suburb"])
    packed(path, snapshot("vic-address", addresses(), locality=PLAN["suburb"]))
    save(
        mooroolbark_register.BOUNDARY,
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "Mooroolbark", "source": CREDIT},
                    "geometry": polygon(box_ring(-1200, -1000, 3200, 3600)),
                }
            ],
        },
    )
    links = ["Location,QuadKey,Url,Size,UploadDate"]
    for i, (x, y) in enumerate(iter_tiles(BOUNDS, 9)):
        key = quadkey(*tile_xy_to_lonlat(x + 0.5, y + 0.5, 9), 9)
        packed(folder / f"ms-{key}.geojsonl.gz", footprints() if i == 0 else "")
        links.append(f"Australia,{key},{WHERE}buildings/{key},1,{stamp(30)[:10]}")
    save("data/elevation/raw/ms-buildings/mock.csv", "\n".join(links) + "\n")
    trees()
    raw = Path(ROOT / "data/mock/roads")
    casements, lines = roads()
    for layer, features in (("road_casement_polygon", casements), ("tr_road", lines)):
        save(
            raw / (layer + ".json"),
            {
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
                "numberMatched": len(features),
                "numberReturned": len(features),
                "timeStamp": stamp(5),
                "features": features,
            },
        )
    vicmap_streets.CREDIT = CREDIT
    vicmap_streets.fetch(vicmap_streets.ROOT, raw)
    for register, local in (
        (reg.DEST, True),
        (mooroolbark_register.BASE / "current.sqlite", False),
    ):
        (reg.build if local else mooroolbark_register.build)(ROOT, ROOT / register)
        relabel(ROOT / register)
    for district_only in (False, True):
        register = street_index.DISTRICT if district_only else street_index.REGISTER
        street_index.build(
            register,
            register.with_name(street_index.FRONTAGES.name),
            Photos(),
            district=district_only,
        )
    # The district comes last. Its digest is part of the local index.
    for district_only in (False, True):
        register = street_index.DISTRICT if district_only else street_index.REGISTER
        explore_index.build(
            register.with_name(explore_index.INDEX.name), False, district=district_only
        )
    print(
        "lots",
        len({h["title"] for h in HOMES}),
        "pins",
        len({tuple(metres(*h["point"])) for h in HOMES}),
    )
