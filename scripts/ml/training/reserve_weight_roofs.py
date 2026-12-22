"""Reserve unseen stepped roofs by footprint, with 250 m clearance from every prior crop."""

import argparse
import hashlib
from functools import cache

import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely.geometry import GeometryCollection, box
from shapely.ops import unary_union

from .. import roof_fold_junctions as baseline
from ..scene_training import atomic_json
from . import reserve_junction_roofs as last
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved

prior = last.previous.prior
MANIFEST = last.MANIFEST.with_name("christchurch-valley-weight-roofs-v24.json")
SHAPES = MANIFEST.with_suffix(".geojson.gz")
EARLY = MANIFEST.with_name("christchurch-valley-weight-returns-v24.json")
LATE = MANIFEST.with_name("christchurch-valley-weight-judge-v24.json")
SIZE = 96


@cache
def roster():
    card = last.read(MANIFEST)
    rows = saved(SHAPES)
    if (
        card["shapes"] != digest(SHAPES)
        or card["parent"] != digest(baseline.REGISTRATION)
        or len({r["id"] for r in rows}) != SIZE
        or len(rows) != SIZE
    ):
        raise ValueError("The reserved valley-weight panel changed")
    return card, {r["id"]: r for r in rows}


def reserve():
    if MANIFEST.exists():
        roster()
        return
    panels = [prior.source, prior.previous, prior, last.previous, last]
    old = [r for panel in panels for r in saved(panel.SHAPES)]
    old_tiles = {r["tile"] for r in old}
    excl = unary_union([prior.source.prior_extent(), *(box(*r["bounds"]) for r in old)]).buffer(250)
    covered = unary_union(
        [
            box(*r["bounds"])
            for r in last.read(prior.heights.HEIGHTS)["assets"]
            if r["role"] == "dsm"
        ]
    )
    choices = [
        (name, area)
        for name, area in prior.previous.neighbours(
            GeometryCollection(), covered, radius=100, separation=None
        )
        if name + ".tiff" not in old_tiles and not excl.covers(area)
    ]
    choices.sort(key=lambda v: hashlib.sha256(("valley-weight-v24/" + v[0]).encode()).digest())
    rows, photos = prior.select_areas(
        choices, excl, covered, {r["id"] for r in old}, SIZE, "unseen"
    )
    if any(box(*r["bounds"]).intersects(excl) for r in rows) or old_tiles.intersection(photos):
        raise ValueError("Previously used roof or imagery tile")
    compressed(SHAPES, sorted(rows, key=lambda r: r["id"]))
    atomic_json(
        MANIFEST,
        dict(
            shapes=digest(SHAPES),
            parent=digest(baseline.REGISTRATION),
            prior=[digest(panel.MANIFEST) for panel in panels],
            imagery=photos,
            clearanceM=250,
            roofs=len(rows),
            areas=len(photos),
        ),
    )
    roster()


def inputs(uid, *, original=False):
    card, rows = roster()
    r = rows[uid]
    path = prior.previous.registered_path(r["tile"], card["imagery"][r["tile"]])
    im, roof, g = prior.source.crop_photo(path, r)
    result = (im, roof, g, r["bounds"])
    if not original:
        return result
    with rasterio.open(path) as ds:
        pixels = ds.read((1, 2, 3), window=Window(*r["window"]))
    return *result, Image.fromarray(pixels.transpose(1, 2, 0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "earlier", "later"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.stage == "reserve":
        reserve()
    elif args.stage == "earlier":
        last.raw.prepare(
            args.workers,
            roofs={k: r["bounds"] for k, r in roster()[1].items()},
            register=EARLY,
            reservation=MANIFEST,
        )
    else:
        last.verification.prepare(
            args.workers, rows=list(roster()[1].values()), register=LATE, reservation=MANIFEST
        )
