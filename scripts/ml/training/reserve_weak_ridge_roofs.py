"""Reserve Christchurch roofs by footprint alone, before reading any fold labels or model results."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy.spatial import cKDTree
from shapely.affinity import affine_transform
from shapely.geometry import box, shape
from shapely.ops import unary_union

from .. import roof_stepped_ridges as steps
from ..scene_training import atomic_json
from . import reserve_stepped_ridges as previous
from . import teacher_outlines as outlines
from . import train_fold_retrace as nz
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved

WORK = Path(".run/weak-ridges-v20")
REPORT = Path("docs/mooroolbark-residential/weak-ridges-v20")
MANIFEST = previous.MANIFEST.with_name("christchurch-weak-ridge-shapes.json")
SHAPES = MANIFEST.with_suffix(".geojson.gz")


def prior_extent():
    areas = [
        box(*w["bounds"])
        for p in MANIFEST.parent.glob("christchurch*.json")
        if p != MANIFEST
        for w in read(p).get("windows", {}).values()
        if "bounds" in w
    ]
    for p in (nz.IMAGERY / "windows").glob("*.json"):
        meta = read(p)
        x, dx, _, y, _, dy = meta["transform"]
        h, w = meta["shape"][:2]
        areas.append(box(x, y + h * dy, x + w * dx, y))
    return unary_union(areas).buffer(12)


def geometry_pixels(geometry, bounds, g):
    x, _, _, y = bounds
    return affine_transform(geometry, [1 / g, 0, 0, -1 / g, -x / g - 0.5, y / g - 0.5])


def inventory(path):
    cache = WORK / "footprint-inventory" / (path.stem + ".json.gz")
    if cache.is_file():
        return saved(cache)
    with rasterio.open(path) as ds:
        bounds = ds.bounds
    data = outlines.query(
        outlines.LINZ_OUTLINES, outlines.envelope_lonlat({"crs": "EPSG:2193"}, bounds), 2193
    )
    if data.get("properties", {}).get("exceededTransferLimit") or len(data["features"]) >= 2000:
        raise ValueError("The footprint provider returned an incomplete tile")
    features = [(str(f["properties"]["building_id"]), f["geometry"]) for f in data["features"]]
    compressed(cache, features)
    return features


def properties(path, features, covered, excluded, seen):
    selected = []
    with rasterio.open(path) as ds:
        for uid, geometry in sorted(features):
            roof = shape(geometry)
            if (
                uid in seen
                or roof.geom_type != "Polygon"
                or not roof.is_valid
                or not 35 <= roof.area <= 1600
            ):
                continue
            minx, miny, maxx, maxy = roof.bounds
            col, row = ~ds.transform * ((minx + maxx) / 2, (miny + maxy) / 2)
            side = 25 * int(np.ceil((max(maxx - minx, maxy - miny) + 10) / ds.res[0] / 25))
            win = Window(int(round(col - side / 2)), int(round(row - side / 2)), side, side)
            bounds = ds.window_bounds(win)
            footprint = box(*bounds)
            if (
                not box(*ds.bounds).covers(footprint)
                or footprint.intersects(excluded)
                or not covered.covers(footprint.buffer(3))
            ):
                continue
            size = (side // 25) * 12
            g = (bounds[2] - bounds[0]) / size
            poly = geometry_pixels(roof, bounds, g)
            if steps.eave_groups(poly, g):
                seen.add(uid)
                selected.append(
                    dict(
                        id=uid,
                        tile=path.name,
                        window=[int(win.col_off), int(win.row_off), side, side],
                        bounds=list(bounds),
                        size=size,
                        geometry=geometry,
                    )
                )
    return selected


def partition(rows):
    centers = np.array([shape(r["geometry"]).centroid.coords[0] for r in rows])
    near = cKDTree(centers).query_ball_tree(cKDTree(centers), 250)
    visited = set()
    clusters = []
    for i in range(len(rows)):
        if i in visited:
            continue
        group, pending = set(), [i]
        while pending:
            j = pending.pop()
            if j not in group:
                group.add(j)
                pending.extend(k for k in near[j] if k not in group)
        visited.update(group)
        members = [rows[j] for j in sorted(group)]
        name = min(r["id"] for r in members)
        clusters.append(
            (hashlib.sha256(("2026-stepped-shapes:" + name).encode()).hexdigest(), name, members)
        )
    # Balance the independent neighbourhoods by building count only.
    shares = {"development": 0.26, "validation": 0.23, "test": 0.51}
    assigned = dict.fromkeys(shares, 0)
    for _, name, members in sorted(clusters):
        split = min(shares, key=lambda s: assigned[s] / shares[s])
        assigned[split] += len(members)
        for member in members:
            member.update(split=split, cluster=name)
    return assigned


def reserve():
    if MANIFEST.exists():
        if digest(SHAPES) != read(MANIFEST)["shapesSha256"]:
            raise ValueError("Reserved footprints changed")
        return
    excluded = prior_extent()
    elevation = []
    for p in sorted((nz.ELEVATION / "dsm").glob("*.tiff")):
        with rasterio.open(p) as ds:
            elevation.append(box(*ds.bounds))
    covered = unary_union(elevation)
    paths = []
    for p in sorted((nz.IMAGERY / "tiles").glob("*.tiff")):
        with rasterio.open(p) as ds:
            bbox = box(*ds.bounds)
            if (
                ds.crs.to_epsg() == 2193
                and covered.intersection(bbox).difference(excluded).area >= 900
            ):
                paths.append(p)
    seen = {
        r["id"]
        for r in saved(previous.REPORT / "held-out-roofs.json.gz")
        if r["region"] == "Christchurch"
    }
    rows = []
    with ThreadPoolExecutor(6) as pool:
        for i, (p, features) in enumerate(zip(paths, pool.map(inventory, paths), strict=True), 1):
            rows.extend(properties(p, features, covered, excluded, seen))
            if i % 30 == 0:
                print(i, "source tiles,", len(rows), "unseen stepped footprints", flush=True)
    counts = partition(rows)
    rows.sort(key=lambda r: r["id"])
    compressed(SHAPES, rows)
    files = {r["tile"] for r in rows}
    atomic_json(
        MANIFEST,
        dict(
            source=outlines.LINZ_OUTLINES["catalogue"],
            licence=outlines.LINZ_OUTLINES["licence_url"],
            shapesSha256=digest(SHAPES),
            previousModel=digest(steps.REGISTRATION),
            imagery={p.name: digest(p) for p in paths if p.name in files},
            priorClearanceM=12,
            clusterSeparationM=250,
            elevationManifest=digest(nz.ELEVATION.parent / "manifest.json"),
            counts=counts,
            neighbourhoods=len({r["cluster"] for r in rows}),
            sourceTilesInspected=len(paths),
        ),
    )
    print("Frozen before scoring:", counts, flush=True)


@cache
def verified_tile(name, expected):
    path = nz.IMAGERY / "tiles" / name
    if digest(path) != expected:
        raise ValueError("Source tile changed")
    return path


def photo_case(row, registry):
    path = verified_tile(row["tile"], registry["imagery"][row["tile"]])
    return crop_photo(path, row)


def crop_photo(path, row):
    with rasterio.open(path) as ds:
        win = Window(*row["window"])
        bounds = ds.window_bounds(win)
        if not np.allclose(bounds, row["bounds"], rtol=0, atol=0.00001):
            raise ValueError("Frozen source grid changed")
        size = row["size"]
        pixels = ds.read(
            (1, 2, 3), window=win, out_shape=(3, size, size), resampling=Resampling.average
        )
    g = (bounds[2] - bounds[0]) / size
    return (
        Image.fromarray(np.moveaxis(pixels, 0, 2)),
        geometry_pixels(shape(row["geometry"]), bounds, g),
        g,
    )


if __name__ == "__main__":
    reserve()
