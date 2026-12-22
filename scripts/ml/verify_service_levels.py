"""Compare every local sewer record with an independent level screen.

Use the original GeoPackage geometries, a KD-tree instead of the reader's
R-tree and a separate interpolation of the Vicmap tile pixels. Do not
publish asset values, infer connections or change the source files.
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
import zlib
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

PACKAGE = Path("data/infrastructure/mooroolbark/2026-12-13/Mooroolbark.gpkg")
ELEVATION = Path("data/property-register/elevation.sqlite")
DISTRICT = Path("data/property-register/analysis.sqlite")
SOURCE_LIMIT = Decimal("0.02")


def read(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def path_points(blob):
    assert blob[:3] == b"GP\x00" and blob[3] in (1, 3) and int.from_bytes(blob[4:8], "little") == 4326
    shape = shapely.from_wkb(blob[40 if blob[3] == 3 else 8:])
    assert not shape.is_empty and shape.is_valid
    if shape.geom_type == "MultiLineString":
        assert len(shape.geoms) == 1
        shape = shape.geoms[0]
    return shape.coords


class Surface:
    def __init__(self, db):
        self.tiles = {
            (x, y): np.frombuffer(zlib.decompress(raw), dtype="<i2").reshape(256, 256)
            for x, y, raw in db.execute("SELECT x,y,raw FROM tile WHERE z=16 AND raw IS NOT NULL")
        }

    def __call__(self, pt):
        # Centre-based Web Mercator grid. The 2×2 stencil may span four tiles.
        lon, lat = pt
        n = 2**24
        x = (lon / 360 + .5) * n - .5
        y = (.5 - math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) / (2 * math.pi)) * n - .5
        i, j = math.floor(x), math.floor(y)
        level = 0
        for u in (i, i + 1):
            for v in (j, j + 1):
                tile = self.tiles.get((u // 256, v // 256))
                if tile is None or tile[v % 256, u % 256] == -32768:
                    return None
                level += int(tile[v % 256, u % 256]) * (1 - abs(x - u)) * (1 - abs(y - v))
        return level / 100


def numbers(row, fields):
    return [Decimal(row[f]) if row[f] is not None else None for f in fields]


def unusable(values):
    if None in values:
        return "missing"
    if min(values) <= 0:
        return "nonpositive"
    return None


def terrain_check(ground, pairs, branch=False):
    heights = [ground(p) for p, _ in pairs]
    if None in heights:
        return "unavailable"
    errors = [abs(h - float(value)) for h, (_, value) in zip(heights, pairs, strict=True)]
    if max(errors) <= 5:
        return "within_limit"
    return "mixed" if branch and min(errors) <= 5 else "outside_limit"


def verify(source, ground, scale, expected):
    points = []
    covers = []
    counts = Counter()

    def record(layer, row, status, terrain="not_checked"):
        check = expected["yvw_sewer_" + layer].pop(row["source_id"])
        review = status in ("nonpositive", "disagrees") or terrain in ("mixed", "outside_limit")
        assert check == {"sourceStatus": status, "terrainStatus": terrain, "review": review}, (
            row["source_id"], check, status, terrain)
        counts[layer, status, terrain] += 1

    for row in source.execute("SELECT * FROM yvw_sewer_access"):
        pt = path_points(row["geom"])[0]
        points.append(pt)
        cover, = numbers(row, ["COVER_LEVEL"])
        covers.append(cover)
        if issue := unusable([cover]):
            record("access", row, issue)
        else:
            record("access", row, "single", terrain_check(ground, [(pt, cover)]))

    access = cKDTree(np.asarray(points) * scale)
    unique = Counter()
    for row in source.execute("SELECT * FROM yvw_sewer_pipes"):
        if row["cut_to_window"]:
            record("pipes", row, "clipped")
            continue
        line = path_points(row["geom"])
        xy = np.asarray([line[0], line[-1]]) * scale
        # Sensitivity to rounding of the saved coordinates, independent of asset accuracy.
        for distance in (.001, .01, .1):
            hits = access.query_ball_point(xy, distance)
            if len(hits[0]) == len(hits[1]) == 1 and hits[0] != hits[1]:
                unique[distance] += 1
        a, b = access.query_ball_point(xy, .01)
        fields = numbers(row, ["UPSTREAM_INVERT", "DOWNSTREAM_INVERT", "ESTIMATED_UPSTREAM_DEPTH",
                               "ESTIMATED_DOWNSTREAM_DEPTH"])
        if issue := unusable(fields):
            record("pipes", row, issue)
        elif max(len(a), len(b)) > 1 or (a and a == b):
            record("pipes", row, "ambiguous")
        elif not a or not b:
            record("pipes", row, "unmatched")
        elif issue := unusable([covers[a[0]], covers[b[0]]]):
            record("pipes", row, issue)
        else:
            # Sort numeric pairs. The test must not assign a direction of flow.
            u, d, up, down = fields
            endpoints = [(points[k], covers[k]) for k in [a[0], b[0]]]
            measured = sorted(c for _, c in endpoints)
            predicted = sorted([u + up, d + down])
            if any(abs(x - y) > SOURCE_LIMIT for x, y in zip(measured, predicted, strict=True)):
                record("pipes", row, "disagrees")
            else:
                record("pipes", row, "agrees", terrain_check(ground, endpoints))

    for row in source.execute("SELECT * FROM yvw_sewer_branches"):
        if row["cut_to_window"]:
            record("branches", row, "clipped")
            continue
        values = numbers(row, ["SURF_LEV_AT_BR_EP", "INVERT_LEVEL_OF_BR", "DEPTH_TO_BR_EP_IL"])
        surface, invert, depth = values
        if issue := unusable(values):
            record("branches", row, issue)
        elif abs(surface - invert - depth) > SOURCE_LIMIT:
            record("branches", row, "disagrees")
        else:
            coords = path_points(row["geom"])
            pairs = [(coords[i], surface) for i in (0, -1)]
            record("branches", row, "agrees", terrain_check(ground, pairs, branch=True))

    assert not any(expected.values())
    print("Distinct access records at both ends by coordinate tolerance (m)", dict(unique))
    for layer in ("access", "branches", "pipes"):
        selected = {(a, b): n for (kind, a, b), n in counts.items() if kind == layer}
        print(layer, sum(selected.values()), selected)
    print("Checked", sum(counts.values()), "source records. No depth or connection inferred.")


def main():
    expected = json.loads(Path(sys.argv[1]).read_bytes())
    with read(DISTRICT) as db:
        release = json.loads(db.execute("SELECT value FROM metadata WHERE key='release'").fetchone()[0])
    with read(ELEVATION) as db:
        assert release["elevation"] == json.loads(db.execute("SELECT value FROM metadata WHERE key='version'").fetchone()[0])
        ground = Surface(db)
    with read(PACKAGE) as db:
        verify(db, ground, [release["metresLon"], release["metresLat"]], expected)


if __name__ == "__main__":
    main()
