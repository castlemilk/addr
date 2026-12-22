"""Reserve 80 stepped roofs by footprint in previously unused Christchurch neighbourhoods."""

from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
import rasterio
from shapely.geometry import box, shape
from shapely.ops import unary_union

from .. import roof_stepped_ridges as steps
from .. import roof_verified_ridges as baseline
from ..scene_training import atomic_json
from . import reserve_ridge_confirmation as previous
from . import reserve_weak_ridge_roofs as source
from . import teacher_outlines as outlines
from . import weak_ridge_heights as heights
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved

MANIFEST = source.MANIFEST.with_name("christchurch-point-plane-roofs.json")
SHAPES = MANIFEST.with_suffix(".geojson.gz")
SIZE = 80


def footprint_tile(choice):
    name, area = choice
    path = source.WORK / "footprint-inventory" / (name + ".json.gz")
    if not path.exists():
        data = outlines.query(
            outlines.LINZ_OUTLINES,
            outlines.envelope_lonlat({"crs": "EPSG:2193"}, area.bounds),
            2193,
        )
        if len(data["features"]) >= 2000 or data.get("properties", {}).get("exceededTransferLimit"):
            raise ValueError("Incomplete footprint catalogue")
        compressed(
            path, [(str(f["properties"]["building_id"]), f["geometry"]) for f in data["features"]]
        )
    features = saved(path)
    for _, geometry in features:
        roof = shape(geometry)
        if (
            roof.geom_type == "Polygon"
            and roof.is_valid
            and 35 <= roof.area <= 1600
            and area.covers(roof)
            and steps.eave_groups(source.geometry_pixels(roof, area.bounds, 0.15625), 0.15625)
        ):
            return name, area, features
    return name, area, []


def reserve():
    if MANIFEST.exists():
        roster()
        return
    first = saved(source.SHAPES)
    old = saved(previous.SHAPES)
    # Exclude entire tiles represented on the preceding 64-roof panel, as well as
    # every older training/testing image window and every crop in the 138-roof reservation.
    past_tiles = []
    for name, sha in read(previous.MANIFEST)["imagery"].items():
        with rasterio.open(previous.registered_path(name, sha)) as ds:
            past_tiles.append(box(*ds.bounds))
    blocked = unary_union(
        [source.prior_extent(), *past_tiles, *(box(*r["bounds"]) for r in first)]
    ).buffer(250)
    covered = unary_union(
        [box(*r["bounds"]) for r in read(heights.HEIGHTS)["assets"] if r["role"] == "dsm"]
    )
    choices = previous.neighbours(blocked, covered, radius=14, separation=None)
    seen = {r["id"] for r in first + old}
    rows, sources = select_areas(choices, blocked, covered, seen, SIZE, "point-plane-test")
    compressed(SHAPES, sorted(rows, key=lambda r: r["id"]))
    atomic_json(
        MANIFEST,
        dict(
            baseline=digest(baseline.REGISTRATION),
            previous=digest(previous.MANIFEST),
            shapesSha256=digest(SHAPES),
            surveys=digest(heights.HEIGHTS),
            roofs=len(rows),
            areas=len(sources),
            clearanceMetres=250,
            imagery=sources,
        ),
    )


def select_areas(choices, blocked, covered, seen, size, split):
    rows = []
    accepted_areas = []
    sources = {}
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(choices), 12):
            batch = [
                c
                for c in choices[start : start + 12]
                if all(c[1].distance(a) > 250 for a in accepted_areas)
            ]
            for name, bounds, features in pool.map(footprint_tile, batch):
                if not features or any(bounds.distance(a) <= 250 for a in accepted_areas):
                    continue
                path, sha = previous.download(name)
                with rasterio.open(path) as ds:
                    if ds.crs.to_epsg() != 2193 or not np.allclose(
                        bounds.bounds, ds.bounds, rtol=0, atol=0.002
                    ):
                        raise ValueError(
                            "Image georeferencing differs from the footprint inventory"
                        )
                eligible = source.properties(path, features, covered, blocked, seen)
                if eligible:
                    accepted_areas.append(bounds)
                for row in sorted(eligible, key=lambda r: previous.order(r["id"]))[
                    : min(4, size - len(rows))
                ]:
                    row.update(split=split, cluster=name)
                    rows.append(row)
                    sources[path.name] = sha
                if len(rows) == size:
                    break
            print(len(rows), "footprints in", len(sources), "new areas", flush=True)
            if len(rows) == size:
                break
    if len(rows) != size:
        raise ValueError(
            f"Expected {size} geographically disjoint footprints, reserved {len(rows)}"
        )
    return rows, sources


@cache
def roster():
    reg = read(MANIFEST)
    if (
        reg["baseline"] != digest(baseline.REGISTRATION)
        or reg["previous"] != digest(previous.MANIFEST)
        or reg["shapesSha256"] != digest(SHAPES)
        or reg["surveys"] != digest(heights.HEIGHTS)
    ):
        raise ValueError("Point-plane confirmation registration changed")
    rows = saved(SHAPES)
    if len({r["id"] for r in rows}) != reg["roofs"] or len(rows) != SIZE:
        raise ValueError("Incomplete point-plane reservation")
    return reg, rows


def image(row):
    reg, _ = roster()
    return source.crop_photo(
        previous.registered_path(row["tile"], reg["imagery"][row["tile"]]), row
    )


if __name__ == "__main__":
    reserve()
