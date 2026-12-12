"""Build the optional terrain tiles and lot profiles used by the map and Explorer."""

from __future__ import annotations

import argparse
import io
import json
import math
import zlib
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import shapely as shp
from PIL import Image
from scipy.ndimage import distance_transform_edt
from shapely.geometry import LineString

from .street_index import DISTRICT, REGISTER, encode, generation, metadata, readonly, sha
from .terrain import TILE, ZOOM, mpp, project, surface, to_lonlat
from .vicmap_elevation import REGIONS, read

TARGET = REGISTER.with_name("elevation.sqlite")
VOID = -32768


def profile(lot, grid, centre, direction, street=None):
    """Use one continuous in-lot transect. Never bridge a courtyard or another parcel."""
    unit = mpp(centre[1])
    direction = np.asarray(direction) / np.linalg.norm(direction)
    reach = np.linalg.norm(np.subtract(lot.bounds[2:], lot.bounds[:2])) + 1
    line = LineString([centre - direction * reach, centre + direction * reach])
    parts = [g for g in shp.get_parts(lot.intersection(line)) if g.length * unit >= 5]
    if not parts:
        return None
    p = shp.Point(centre)
    segment = min(parts, key=lambda part: part.distance(p))
    a, b = np.asarray(segment.coords)[[0, -1]]
    if street:
        if np.linalg.norm(a - centre) > np.linalg.norm(b - centre):
            a, b = b, a
        if np.linalg.norm(a - centre) * unit > 1:
            return None
    elif np.dot(b - a, direction) < 0:
        a, b = b, a
    length = float(np.linalg.norm(a - b) * unit)
    heights = grid.sample(np.linspace(a, b, min(129, max(11, math.ceil(length / unit) + 1))))
    if not np.all(np.isfinite(heights)):
        return None
    return {
        "ends": to_lonlat([a, b]),
        "length": round(length, 2),
        "samples": heights.round(2).tolist(),
        "street": street,
    }


def lot_elevation(lot, grid, contours, streets):
    """Grade is a least-squares trend across the lot. Range also samples the perimeter."""
    if lot.geom_type != "Polygon" or not lot.is_valid or lot.is_empty:
        return None
    x0, y0, x1, y1 = lot.bounds
    h, w = grid.values.shape
    if x0 < grid.x or y0 < grid.y or x1 > grid.x + w or y1 > grid.y + h:
        return None
    if (x1 - x0) * (y1 - y0) > 120_000:
        return None
    y, x = np.mgrid[math.floor(y0) : math.ceil(y1), math.floor(x0) : math.ceil(x1)] + 0.5
    inside = shp.contains_xy(lot, x, y)
    xy = np.column_stack((x[inside], y[inside]))
    if len(xy) < 8:
        return None
    rim = shp.get_coordinates(shp.segmentize(lot.boundary, 1))
    z = grid.values[y[inside].astype(int) - grid.y, x[inside].astype(int) - grid.x].astype(float)
    sampled = np.r_[z, grid.sample(rim)]
    if not np.all(np.isfinite(sampled)):
        return None
    lo, hi = float(min(sampled)), float(max(sampled))
    # A patch of constant height inside a single contour is unbracketed.
    # A level interpolator in a data void is not evidence for a level site.
    if hi - lo < 0.05:
        return None
    centre = xy.mean(axis=0)
    unit = mpp(centre[1])
    axis = (xy - centre) * unit
    trend, _, rank, spread = np.linalg.lstsq(axis, z - z.mean(), rcond=None)
    # Even a rank-2 fit is unstable on a sliver. Require roughly three
    # sample rows across the narrow axis and limit elongation to 16:1.
    if rank != 2 or spread[1] < max(0.75 * unit * len(axis) ** 0.5, spread[0] / 16):
        return None
    grade = float(np.linalg.norm(trend))
    fit = float(np.var(axis @ trend) / np.var(z)) if np.var(z) > 1e-8 else 0
    # Pixel rows grow southward. Compass bearings run clockwise from north.
    bearing = None
    if grade >= 0.015 and fit >= 0.55 and hi - lo >= 1:
        bearing = round(math.degrees(math.atan2(-trend[0], trend[1]))) % 360
    profiles = []
    if streets:
        edge = max(streets, key=lambda r: r["length"])
        front = project(LineString(edge["front"]))
        a, b = np.array(front.coords)[[0, -1]]
        dx, dy = b - a
        if front.length > 0:
            section = profile(lot, grid, (a + b) / 2, [-dy, dx], edge["name"])
            if section:
                profiles.append(section)
    if not lot.contains(shp.Point(centre)):
        centre = np.asarray(lot.representative_point().coords[0])
    if bearing is not None:
        section = profile(lot, grid, centre, -trend)
        if section:
            profiles.append(section)
    if not profiles and bearing is None:
        # A transect is still useful without a trusted downhill bearing.
        # Take the longer of the centred east-west and north-south sections.
        options = [profile(lot, grid, centre, d) for d in ([1, 0], [0, 1])]
        if any(options):
            profiles.append(max((p for p in options if p), key=lambda p: p["length"]))
    return {
        "low": round(lo, 2),
        "high": round(hi, 2),
        "mean": round(float(z.mean()), 2),
        "grade": round(grade * 100, 2),
        "bearing": bearing,
        "profiles": profiles,
        "contours": contours.clipped(lot),
    }


def sites(db, register, regions, visited):
    counts = Counter()
    with readonly(register) as src:
        fronts = register.with_name("street-frontages.sqlite")
        with readonly(fronts) if fronts.exists() else nullcontext() as streets:
            for (raw,) in src.execute("SELECT geometry FROM surface"):
                key = sha(raw)
                if key in visited:
                    continue
                visited.add(key)
                counts["boundaries"] += 1
                lot = project(shp.from_geojson(raw))
                match = next((r for r in regions if r[0].covers(lot)), None)
                if not match:
                    continue
                _, grid, contours = match
                row = (
                    streets
                    and streets.execute("SELECT details FROM street WHERE key=?", (key,)).fetchone()
                )
                data = lot_elevation(lot, grid, contours, json.loads(row[0]) if row else [])
                if data is None:
                    continue
                counts["covered"] += 1
                counts["direction"] += int(data["bearing"] is not None)
                counts["frontage"] += int(any(p["street"] for p in data["profiles"]))
                db.execute(
                    "INSERT INTO lot VALUES(?,?,?,?,?,?)",
                    (
                        key,
                        data["mean"],
                        round(data["high"] - data["low"], 2),
                        data["grade"],
                        data["bearing"],
                        encode(data),
                    ),
                )
    return dict(counts)


def png(z):
    """MapLibre raster-dem, Mapbox encoding in decimetres."""
    code = np.rint(100000 + z * 10).astype("uint32")
    rgb = np.stack((code >> 16, code >> 8, code), axis=-1).astype("uint8")
    with io.BytesIO() as stream:
        Image.fromarray(rgb).save(stream, format="PNG", compress_level=3)
        return stream.getvalue()


def tiles(db, grid):
    h, w = grid.values.shape
    if np.nanmax(np.abs(grid.values)) >= 327:
        raise ValueError("Ground range exceeds signed centimetre storage")
    # WebGL terrain cannot contain NaNs. Extend the closest edge height
    # for drawing only. Never feed this display padding into a site profile.
    unknown = ~np.isfinite(grid.values)
    nearest = distance_transform_edt(unknown, return_distances=False, return_indices=True)
    visual = grid.values[tuple(nearest)]
    del nearest
    size = TILE * 4
    x0, y0 = grid.x // size - 1, grid.y // size - 1
    x1, y1 = math.ceil((grid.x + w) / size) + 1, math.ceil((grid.y + h) / size) + 1
    for z in range(ZOOM, ZOOM - 3, -1):
        step = 2 ** (ZOOM - z)
        factor = 4 // step
        for tx in range(x0 * factor, x1 * factor):
            x = (tx * TILE + np.arange(TILE)) * step + step // 2 - grid.x
            for ty in range(y0 * factor, y1 * factor):
                y = (ty * TILE + np.arange(TILE)) * step + step // 2 - grid.y
                indices = np.ix_(y.clip(0, h - 1), x.clip(0, w - 1))
                data = None
                if z == ZOOM:
                    # Preserve the original support mask for the analysis and Studio.
                    inside = np.outer((y >= 0) & (y < h), (x >= 0) & (x < w))
                    if inside.any():
                        valid = inside & ~unknown[indices]
                        values = np.where(valid, np.rint(100 * grid.values[indices]), VOID)
                        data = zlib.compress(values.astype("<i2").tobytes(), 3)
                db.execute(
                    "INSERT INTO tile VALUES(?,?,?,?,?)", (z, tx, ty, png(visual[indices]), data)
                )


def write(target, names):
    sources, checked, discarded, regions = {}, {}, {}, []
    with generation(target) as db:
        db.execute(
            "CREATE TABLE lot(key TEXT PRIMARY KEY, elevation REAL, relief REAL, grade REAL, bearing INTEGER, details TEXT) WITHOUT ROWID"
        )
        # The study areas are disjoint even with a one-tile display margin at z14.
        # A primary-key collision must fail the build rather than mix two surface fits.
        db.execute(
            "CREATE TABLE tile(z INTEGER,x INTEGER,y INTEGER,png BLOB,raw BLOB,PRIMARY KEY(z,x,y)) WITHOUT ROWID"
        )
        for name in names:
            layers, sources[name] = read(region=name)
            bounds = REGIONS[name]
            contours, grid, checked[name] = surface(layers, bounds)
            discarded[name] = contours.discarded
            tiles(db, grid)
            regions.append((project(shp.box(*bounds)), grid, contours))
            print(name, checked[name], flush=True)
        visited = set()
        counts = {}
        for register in [DISTRICT, REGISTER]:
            if register.exists():
                counts[str(register)] = sites(db, register, regions, visited)
        if not db.execute("SELECT 1 FROM lot LIMIT 1").fetchone():
            raise ValueError("No elevation profiles matched a registered site")
        version = sha(encode(sources) + "/terrain-v3")[:16]
        metadata(
            db,
            sources=sources,
            version=version,
            validation=checked,
            counts=counts,
            collapsed=discarded,
            zoom=ZOOM,
        )
    print(json.dumps({"version": version, "check": checked, "counts": counts}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TARGET)
    parser.add_argument("--region", action="append", choices=list(REGIONS))
    args = parser.parse_args()
    write(args.output, sorted(set(args.region or REGIONS)))
