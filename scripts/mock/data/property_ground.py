"""The ground under the made-up streets, its planning controls and its title records, through addr's own builders."""

import hashlib
import math
import shutil
import tempfile
from pathlib import Path

from scripts.ml import (
    elevation_index,
    flood_planning,
    site_analysis,
    site_constraints,
    vicmap_elevation,
    vicmap_streets,
)
from scripts.ml import vicmap_constraints as vic
from scripts.ml.street_index import encode, sha

from .property import CREDIT, EXTRAS, HOMES, ROOT, at, box_ring, dice, metres, polygon, save, stamp

CRS = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::4326"}}
COUNCIL = "YARRA RANGES"  # The links to scheme pages are listed by council.


def collection(rows, crs=CRS):
    return {
        "type": "FeatureCollection",
        "crs": crs,
        "numberMatched": len(rows),
        "numberReturned": len(rows),
        "timeStamp": stamp(8),
        "features": rows,
    }


def height(x, y):
    """A hillside that falls to the south, steeply at the bottom, with a near-level street and a shallow gully. Metres above sea level."""
    steep = 0.075 * 25 * math.log1p(math.exp((-250 - y) / 25))
    level = 0.018 * 8 * (math.log1p(math.exp((y - 85) / 8)) - math.log1p(math.exp((y - 185) / 8)))
    return (
        104
        + 0.033 * (y + 420)
        - steep
        - level
        + 0.006 * x
        - 1.3 * math.exp(-(((x - 30) / 45) ** 2)) * (0.8 + 0.2 * math.sin(y / 60))
    )


def contours():
    """One line for each metre of height. The northernmost lots have none, so their ground is unknown."""
    rows, xs = [], range(-480, 466, 15)
    for z in range(60, 140):
        points = []
        for x in xs:
            low, high = -620.0, 326.0
            if not height(x, low) < z < height(x, high):
                if len(points) > 1:
                    rows.append((z, points))
                points = []
                continue
            for _ in range(40):
                mid = (low + high) / 2
                low, high = (mid, high) if height(x, mid) < z else (low, mid)
            points.append(at(x, low))
        if len(points) > 1:
            rows.append((z, points))
    return rows


def elevation():
    roll = dice("spot heights")
    lines = [
        {
            "type": "Feature",
            "id": f"contour.{i}",
            "geometry": {"type": "LineString", "coordinates": p},
            "properties": {"ufi": 66000001 + i, "altitude": z},
        }
        for i, (z, p) in enumerate(contours())
    ]
    spots = []
    for i in range(40):
        x, y = roll.uniform(-300, 300), roll.uniform(-450, 280)
        spots.append(
            {
                "type": "Feature",
                "id": f"spot.{i}",
                "geometry": {"type": "Point", "coordinates": at(x, y)},
                "properties": {
                    "ufi": 66500001 + i,
                    "altitude": round(height(x, y) + roll.normal(0, 0.12), 2),
                },
            }
        )
    root = vicmap_elevation.ROOT / "mooroolbark"
    shutil.rmtree(root, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "data/mock") as folder:
        folder = Path(folder)
        for layer, rows in ((vicmap_elevation.CONTOURS, lines), (vicmap_elevation.SPOTS, spots)):
            save(folder / f"{layer}-0.json", collection(rows))
        _, about = vicmap_elevation.snapshot(folder, bounds=vicmap_elevation.REGIONS["mooroolbark"])
        keep(folder, root, about, indent=2)
    elevation_index.write(elevation_index.TARGET, ["mooroolbark"])


def keep(folder, root, about, indent=None):
    """The same frozen layout the downloaders leave behind."""
    import json

    raw = json.dumps(about, indent=indent, separators=None if indent else (",", ":")).encode()
    version = hashlib.sha256(raw).hexdigest()[:16]
    root.mkdir(parents=True, exist_ok=True)
    (folder / "sources.json").write_bytes(raw)
    shutil.copytree(folder, root / version)
    (root / "current").write_text(version)


def control(i, code, ring, name, date="2025-03-14Z"):
    return {
        "type": "Feature",
        "id": f"plan.{i}",
        "geometry": polygon(ring),
        "properties": {
            "ufi": 67000001 + i,
            "zone_code": code,
            "zone_status": "g",
            "zone_description": "MOCK " + name,
            "lga": COUNCIL,
            "gaz_begin_date": date,
        },
    }


def wavy(west, east, south, north):
    """A flood overlay with an uneven edge. It follows no real map."""
    xs = [west + (east - west) * i / 24 for i in range(25)]
    top = [at(x, north + 9 * math.sin(x / 31)) for x in xs]
    bottom = [at(x, south + 7 * math.sin(x / 23 + 1)) for x in reversed(xs)]
    return [*bottom, *top, bottom[0]]


def planning():
    zones = [
        ("GRZ1", box_ring(-600, -900, 740, 855), "GENERAL RESIDENTIAL ZONE"),
        ("NRZ1", box_ring(-600, -45, 740, 900), "NEIGHBOURHOOD RESIDENTIAL ZONE"),
        ("C1Z", box_ring(140, -20, 48, 58), "COMMERCIAL 1 ZONE"),
        ("PPRZ", box_ring(140, 38, 66, 120), "PUBLIC PARK AND RECREATION ZONE"),
        ("C1Z", box_ring(206, 38, 94, 120), "COMMERCIAL 1 ZONE"),
        ("GRZ1", box_ring(188, -20, 112, 58), "GENERAL RESIDENTIAL ZONE"),
    ]
    overlays = [
        ("SBO", wavy(-70, 90, -205, -165), "SPECIAL BUILDING OVERLAY"),
        ("LSIO", wavy(-130, -20, -400, -350), "LAND SUBJECT TO INUNDATION OVERLAY"),
        (
            "SBO",
            box_ring(-108, 127.97, 18, 0.5),
            "SPECIAL BUILDING OVERLAY",
        ),  # A sliver under a square metre.
        ("SLO22", box_ring(-600, -900, 900, 1755), "SIGNIFICANT LANDSCAPE OVERLAY"),
        ("BMO1", box_ring(-600, 180, 740, 675), "BUSHFIRE MANAGEMENT OVERLAY"),
        ("DDO8", box_ring(20, -100, 160, 121), "DESIGN AND DEVELOPMENT OVERLAY"),
        ("DDO8", box_ring(60, 21, 60, 60), "DESIGN AND DEVELOPMENT OVERLAY"),
        (
            "HO900",
            HOMES[40]["lot"],
            "HERITAGE OVERLAY WITH A VERY LONG AND COMPLETELY INVENTED SCHEDULE NAME THAT HAS TO WRAP",
        ),
        ("ESO1", box_ring(107.9, -60, 40, 200), "ENVIRONMENTAL SIGNIFICANCE OVERLAY"),
    ]
    flood_planning.CREDIT = CREDIT
    shutil.rmtree(flood_planning.CACHE, ignore_errors=True)
    local = ROOT / "data/mock/planning"
    for region, (west, south, east, north) in flood_planning.REGIONS.items():
        whole = [
            [west - 0.01, south - 0.01],
            [east + 0.01, south - 0.01],
            [east + 0.01, north + 0.01],
            [west - 0.01, north + 0.01],
            [west - 0.01, south - 0.01],
        ]
        other = [("GRZ1", whole, "GENERAL RESIDENTIAL ZONE")]
        for layer, rows in (
            ("plan_zone", zones if region == "mooroolbark" else other),
            ("plan_overlay", overlays if region == "mooroolbark" else other),
        ):
            save(
                local / f"{region}-{layer}.json",
                collection([control(i, *row) for i, row in enumerate(rows)]),
            )
    flood_planning.freeze(local=local)
    flood_planning.build()


def cadastre():
    """Parcels, their edges and the join to properties. Some lots are two parcels, one has moved, one has no edges."""
    parcels, edges, links, drawn = [], [], [], set()
    places = {}
    for home in [*HOMES, *EXTRAS]:
        ring = home.get("lot") if "index" in home else home["ring"]
        if ring:
            places.setdefault(home["title"], (home, ring))
    for n, (title, (home, ring)) in enumerate(sorted(places.items())):
        x, y = metres(*ring[0])
        w, h = (b - a for a, b in zip((x, y), metres(*ring[2]), strict=True))
        pieces = (
            [box_ring(x, y, w / 2, h), box_ring(x + w / 2, y, w / 2, h)] if n % 31 == 9 else [ring]
        )
        if n % 43 == 21:
            pieces = [box_ring(x + 1.1, y, w, h)]
        front = home["front"]["side"] if "front" in home else "south"
        for piece in pieces:
            k = len(parcels)
            pid = str(68000001 + k)
            parcels.append(
                {
                    "type": "Feature",
                    "id": f"parcel.{k}",
                    "geometry": polygon(piece),
                    "properties": {
                        "parcel_ufi": 68500001 + k,
                        "parv_ufi": 1,
                        "parcel_pfi": pid,
                        "status": "A",
                        "spi": f"{k + 1}\\MOCK1",
                        "z_level": "S" if home["kind"] == "townhouse" else "G",
                        "horiz_pos_uncertainty": 0.05 if n % 3 else 0.4,
                    },
                }
            )
            links.append(
                {
                    "type": "Feature",
                    "id": f"link.{k}",
                    "geometry": None,
                    "properties": {
                        "ufi": 68700001 + k,
                        "property_pfi": str(title),
                        "parcel_pfi": pid,
                    },
                }
            )
            for side, (a, b) in enumerate(zip(piece[:-1], piece[1:], strict=True)):
                if n % 37 == 12 and side == (2 if front == "south" else 0):
                    continue
                if frozenset((tuple(a), tuple(b))) in drawn:
                    continue  # Neighbours share one line.
                drawn.add(frozenset((tuple(a), tuple(b))))
                m = len(edges)
                road = side == (0 if front == "south" else 2)
                ends = {}
                for name, (lon, lat) in (("from", a), ("to", b)):
                    ends |= (
                        {
                            f"{name}_survey_x": lon - 0.0000072,
                            f"{name}_survey_y": lat - 0.0000085,
                            f"{name}_pfi": str(69000001 + 2 * m + (name == "to")),
                        }
                        if n % 4 == 0
                        else {
                            f"{name}_survey_x": None,
                            f"{name}_survey_y": None,
                            f"{name}_pfi": None,
                        }
                    )
                edges.append(
                    {
                        "type": "Feature",
                        "id": f"edge.{m}",
                        "geometry": {"type": "LineString", "coordinates": [list(a), list(b)]},
                        "properties": {
                            "ufi": 68900001 + m,
                            "pfi": str(68900001 + m),
                            "parcel": "Y",
                            "road_align": "Y" if road else "N",
                            "survey_disparity": "Y" if n % 29 == 5 and side == 1 else "N",
                            "horiz_pos_uncertainty": 0.05 if n % 3 else 0.4,
                            **ends,
                        },
                    }
                )
    return parcels, edges, links


def constraints():
    parcels, edges, links = cadastre()
    layers = {
        vic.PARCEL: parcels,
        vic.BOUNDARY: edges,
        vic.BPA: [
            {
                "type": "Feature",
                "id": "bpa.1",
                "geometry": polygon(box_ring(-600, 60, 900, 800)),
                "properties": {
                    "lga_code": 1,
                    "lga_name": COUNCIL,
                    "plan_number": "MOCK/1",
                    "gazettal_date": "14/03/2025",
                },
            }
        ],
        vic.HERITAGE: [
            {
                "type": "Feature",
                "id": "vhr.1",
                "geometry": polygon(HOMES[40]["lot"]),
                "properties": {"ufi": 1, "site_name": "MOCK HERITAGE HOUSE", "vhr_num": "H0000"},
            }
        ],
    }
    vic.CREDIT = CREDIT
    vicmap_streets.CREDIT = CREDIT
    shutil.rmtree(vic.CACHE, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "data/mock") as folder:
        folder = Path(folder)
        for layer, rows in layers.items():
            for start in range(0, len(rows), vic.PAGE):
                page = rows[start : start + vic.PAGE]
                save(
                    folder / f"{layer}-{start}.json",
                    {**collection(page), "numberMatched": len(rows)},
                )
        _, about = vic.snapshot(folder)
        keep(folder, vic.CACHE, about)
    with tempfile.TemporaryDirectory(dir=ROOT / "data/mock") as folder:
        folder = Path(folder)
        ids = sorted({row["properties"]["property_pfi"] for row in links})
        for start in range(0, len(ids), vic.BATCH):
            batch = set(ids[start : start + vic.BATCH])
            save(
                folder / f"{vic.LINKS}-{start}.json",
                collection([r for r in links if r["properties"]["property_pfi"] in batch]),
            )
        _, about = vic.relationship_pages(folder)
        keep(folder, vic.CACHE / vic.LINKS, about)
    site_constraints.build()


def build():
    elevation()
    planning()
    site_analysis.build()
    constraints()
    print("ground", sha(encode([len(HOMES)]))[:8])
