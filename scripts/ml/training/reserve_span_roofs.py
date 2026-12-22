"""Reserve an independent stepped-roof comparison and cache the two registered point surveys."""

import argparse
import hashlib
from functools import cache

import rasterio
from shapely.geometry import box
from shapely.ops import unary_union

from .. import roof_point_folds as baseline
from ..scene_training import atomic_json
from . import christchurch_roof_returns as raw
from . import reserve_plane_roofs as prior
from . import roof_return_judge_data as verification
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compressed, saved

MANIFEST = prior.MANIFEST.with_name("christchurch-crest-span-roofs-v22.json")
SHAPES = MANIFEST.with_suffix(".geojson.gz")
EARLY = MANIFEST.with_name("christchurch-crest-span-returns-v22.json")
LATE = MANIFEST.with_name("christchurch-crest-span-judge-v22.json")
SIZE = 72


def reserve():
    if MANIFEST.exists():
        roster()
        return
    reserve_panel(
        MANIFEST,
        SHAPES,
        [prior.previous, prior],
        baseline.REGISTRATION,
        SIZE,
        radius=22,
        seed="crest-endpoints-v22",
    )


def reserve_panel(
    manifest, shapes, previous_panels, checkpoint, size, *, radius, seed, clear_whole_tiles=True
):
    old = saved(prior.source.SHAPES)
    previous_areas = []
    for panel in previous_panels:
        old.extend(saved(panel.SHAPES))
        if clear_whole_tiles:
            for name, sha in read(panel.MANIFEST)["imagery"].items():
                with rasterio.open(prior.previous.registered_path(name, sha)) as ds:
                    previous_areas.append(box(*ds.bounds))
    blocked = unary_union(
        [prior.source.prior_extent(), *previous_areas, *(box(*r["bounds"]) for r in old)]
    ).buffer(250)
    covered = unary_union(
        [box(*v["bounds"]) for v in read(prior.heights.HEIGHTS)["assets"] if v["role"] == "dsm"]
    )
    choices = prior.previous.neighbours(blocked, covered, radius=radius, separation=None)
    choices.sort(key=lambda r: hashlib.sha256((seed + "/" + r[0]).encode()).digest())
    rows, imagery = prior.select_areas(
        choices, blocked, covered, {r["id"] for r in old}, size, "unseen"
    )
    compressed(shapes, sorted(rows, key=lambda r: r["id"]))
    atomic_json(
        manifest,
        dict(
            baseline=digest(checkpoint),
            previous=digest(previous_panels[-1].MANIFEST),
            shapesSha256=digest(shapes),
            surveys=digest(prior.heights.HEIGHTS),
            roofs=len(rows),
            areas=len(imagery),
            clearanceMetres=250,
            imagery=imagery,
        ),
    )


@cache
def roster():
    reg = read(MANIFEST)
    rows = saved(SHAPES)
    if (
        reg["baseline"] != digest(baseline.REGISTRATION)
        or reg["previous"] != digest(prior.MANIFEST)
        or reg["shapesSha256"] != digest(SHAPES)
        or reg["surveys"] != digest(prior.heights.HEIGHTS)
        or len(rows) != SIZE
        or len({r["id"] for r in rows}) != SIZE
    ):
        raise ValueError("The frozen endpoint confirmation cohort has changed")
    return reg, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["reserve", "earlier", "later"])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.action == "reserve":
        reserve()
    elif args.action == "earlier":
        raw.prepare(
            args.workers,
            roofs={r["id"]: r["bounds"] for r in roster()[1]},
            register=EARLY,
            reservation=MANIFEST,
        )
    else:
        verification.prepare(args.workers, rows=roster()[1], register=LATE, reservation=MANIFEST)
