"""Reserve a geographically separate Christchurch challenge from footprints alone."""

import argparse
import hashlib
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely import prepare
from shapely.geometry import box, shape
from shapely.ops import unary_union

from .. import roof_gable_abutments as model
from ..scene_training import atomic_json
from . import evaluate_gable_abutments as previous
from . import reserve_weight_roofs as src
from .prepare_parallel_folds import compressed, saved

OUT = previous.OUT.parent / "unseen-gable-valley-roofs"
WORK = Path(".run/unseen-gable-valley-roofs")
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
INVENTORY = OUT / "source-tiles.json"
EARLY = OUT / "earlier-flight.json"
LATE = OUT / "independent-flight.json"
PRIOR = (src.prior.source, src.prior.previous, src.prior, src.last.previous, src.last, src)
COUNTS = {"offset": 84, "return": 36}
WEIGHT_HISTORY = previous.edit.REPORT / "training-and-validation.json.gz"


@cache
def prior_weight_ids():
    data = saved(WEIGHT_HISTORY)
    return {
        str(uid)
        for group in (data["fit"]["ids"], data["selection"]["validation"])
        for region, uid in group
        if region != "Bern"
    }


def order(value):
    return hashlib.sha256(("separate-abutting-gables-and-valleys/" + value).encode()).hexdigest()


def outline_score(roof):
    # Compare the cross-sections of the footprint with two end-to-end, offset rectangles.
    # A match reserves the roof for inspection. It supplies no label about the roof surface.
    outline = roof.simplify(0.38, preserve_topology=True)
    p = np.asarray(outline.exterior.coords)[:, :2]
    p = p - p.mean(0)
    sides = np.diff(p, axis=0)
    lengths = np.linalg.norm(sides, axis=1)
    u = sides[np.argmax(lengths)] / lengths.max()
    v = np.array([-u[1], u[0]])
    best = None
    for along, across in ((u, v), (v, u)):
        x, y = p @ along, p @ across
        length = np.ptp(x)
        if length < 9:
            continue
        stations = x.min() + length * (np.arange(18) + 0.5) / 18
        crossed = (x[:-1, None] > stations) != (x[1:, None] > stations)
        if not (crossed.sum(0) == 2).all():
            continue
        offsets = np.divide(
            stations - x[:-1, None], np.diff(x)[:, None], out=np.zeros(crossed.shape), where=crossed
        )
        hits = y[:-1, None] + np.diff(y)[:, None] * offsets
        spans = np.stack(
            (np.where(crossed, hits, np.inf).min(0), np.where(crossed, hits, -np.inf).max(0)),
            axis=1,
        )
        for split in range(5, 14):
            ends = np.array([np.median(part, axis=0) for part in (spans[:split], spans[split:])])
            a, b = np.diff(ends, axis=1).ravel()
            deltas = ends[1] - ends[0]
            overlap = ends[:, 1].min() - ends[:, 0].max()
            if (
                min(a, b) < 3.7
                or max(a, b) > 17
                or abs(deltas.mean()) < 1.15
                or deltas.prod() <= 0
                or min(abs(deltas)) < 0.62
                or overlap < 0.38 * min(a, b)
            ):
                continue
            predicted = np.repeat(ends, (split, 18 - split), axis=0)
            error = np.mean(abs(spans - predicted)) / min(a, b)
            if error > 0.065:
                continue
            score = 1 - error + 0.025 * min(min(abs(deltas)) / max(abs(deltas)), 1)
            best = max(score, best or 0)
    if best is not None:
        return "offset", round(best, 3)
    solidity = roof.area / roof.convex_hull.area
    if 0.65 <= solidity < 0.94 and 6 <= len(p) - 1 <= 22:
        return "return", 0
    return None


def crop_row(uid, geometry, tile, ds):
    roof = shape(geometry)
    a, b, c, d = roof.bounds
    col, row = ~ds.transform * ((a + c) / 2, (b + d) / 2)
    side = 25 * int(np.ceil((max(c - a, d - b) + 10) / ds.res[0] / 25))
    win = Window(round(col - side / 2), round(row - side / 2), side, side)
    return dict(
        id=uid,
        tile=tile,
        bounds=list(ds.window_bounds(win)),
        window=[int(win.col_off), int(win.row_off), side, side],
        size=side // 25 * 12,
        geometry=geometry,
    )


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        roster()
        return
    historical = [r for p in PRIOR for r in saved(p.SHAPES)]
    used_ids = {r["id"] for r in historical}
    used_ids.update(prior_weight_ids())
    used_ids.update(r["id"] for r in saved(previous.OUT / "per-roof.json.gz"))
    banned = {r["tile"] for r in historical}
    source = src.prior.source
    banned.update(p.name for p in (source.nz.IMAGERY / "tiles").glob("*.tiff"))
    history = unary_union([source.prior_extent(), *(box(*r["bounds"]) for r in historical)])
    excluded = history.buffer(250)
    covered = unary_union(
        [
            box(*a["bounds"])
            for a in src.last.read(src.prior.heights.HEIGHTS)["assets"]
            if a["role"] == "dsm"
        ]
    )
    prepare(excluded)
    prepare(covered)
    if not INVENTORY.exists():
        sources = {}
        for p in sorted(src.prior.previous.TILES.glob("*.tiff")):
            inventory = source.WORK / "footprint-inventory" / (p.stem + ".json.gz")
            if p.name not in banned and inventory.exists():
                asset = src.last.read(p.with_suffix(".json"))["assets"]["visual"]
                sources[p.name] = dict(
                    inventory=src.digest(inventory),
                    aerial=src.prior.previous.teacher_sources.multihash_sha256(
                        asset["file:checksum"]
                    ),
                )
        atomic_json(INVENTORY, sources)
    sources = src.last.read(INVENTORY)
    candidates = {}
    for tile, meta in sources.items():
        if tile in banned:
            raise ValueError("Source area previously used")
        name = Path(tile).stem
        inventory = source.WORK / "footprint-inventory" / (name + ".json.gz")
        path = src.prior.previous.registered_path(tile, meta["aerial"])
        if not inventory.is_file():
            source.inventory(path)
        if src.digest(inventory) != meta["inventory"]:
            raise ValueError("Footprint inventory changed")
        with rasterio.open(path) as ds:
            tile_box = box(*ds.bounds)
            if (
                ds.crs.to_epsg() != 2193
                or not covered.intersects(tile_box)
                or excluded.covers(tile_box)
            ):
                continue
            for uid, geom in saved(inventory):
                if uid in used_ids or uid in candidates:
                    continue
                roof = shape(geom)
                if (
                    roof.geom_type != "Polygon"
                    or not roof.is_valid
                    or len(roof.interiors)
                    or not 65 <= roof.area <= 550
                ):
                    continue
                row = crop_row(uid, geom, tile, ds)
                window = box(*row["bounds"])
                if (
                    not tile_box.covers(window)
                    or excluded.intersects(window)
                    or not covered.covers(window.buffer(3))
                ):
                    continue
                score = outline_score(roof)
                if score is not None:
                    row["stratum"], row["shapeScore"] = score
                    candidates[uid] = row
    chosen = []
    tile_count = Counter()
    windows = []
    for group, count in COUNTS.items():
        group_rows = [r for r in candidates.values() if r["stratum"] == group]
        ordered = sorted(group_rows, key=lambda r: (-r["shapeScore"], order(r["id"])))
        n = 0
        for row in ordered:
            win = box(*row["bounds"])
            if tile_count[row["tile"]] >= 4 or any(win.intersects(old) for old in windows):
                continue
            windows.append(win)
            tile_count[row["tile"]] += 1
            chosen.append(row)
            n += 1
            if n == count:
                break
        if n != count:
            raise ValueError(f"Only {n} independent examples for {group}, require {count}")
    compressed(SHAPES, sorted(chosen, key=lambda r: r["id"]))
    atomic_json(
        MANIFEST,
        dict(
            footprints=src.digest(SHAPES),
            inventory=src.digest(INVENTORY),
            previous=[src.digest(p.MANIFEST) for p in PRIOR],
            earlierWeights=src.digest(model.earlier.REGISTRATION),
            editedWeights=src.digest(model.weighted.REGISTRATION),
            gableCheck=src.digest(model.REGISTRATION),
            fit=src.digest(WEIGHT_HISTORY),
            counts=COUNTS,
            eligible=dict(Counter(r["stratum"] for r in candidates.values())),
            areas=len(tile_count),
            clearanceM=250,
            closestPriorCropM=round(min(win.distance(history) for win in windows), 3),
            imagery={k: sources[k]["aerial"] for k in sorted(tile_count)},
        ),
    )
    print(len(chosen), "reserved before opening any roof photographs or predictions", flush=True)


@cache
def roster():
    card = src.last.read(MANIFEST)
    if (
        card["footprints"] != src.digest(SHAPES)
        or card["inventory"] != src.digest(INVENTORY)
        or card["fit"] != src.digest(WEIGHT_HISTORY)
        or card["gableCheck"] != src.digest(model.REGISTRATION)
        or card["earlierWeights"] != src.digest(model.earlier.REGISTRATION)
        or card["editedWeights"] != src.digest(model.weighted.REGISTRATION)
    ):
        raise ValueError("Changed roofs or weights")
    rows = {r["id"]: r for r in saved(SHAPES)}
    if (
        rows.keys() & prior_weight_ids()
        or Counter(r["stratum"] for r in rows.values()) != card["counts"]
    ):
        raise ValueError("The reserved comparison overlaps training or calibration, or lost a roof")
    return card, rows


def inputs(uid):
    card, rows = roster()
    r = rows[uid]
    path = src.prior.previous.registered_path(r["tile"], card["imagery"][r["tile"]])
    im, roof, g = src.prior.source.crop_photo(path, r)
    with rasterio.open(path) as ds:
        pixels = ds.read((1, 2, 3), window=Window(*r["window"]))
    return im, roof, g, r["bounds"], Image.fromarray(np.moveaxis(pixels, 0, -1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("reserve", "earlier", "later"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.stage == "reserve":
        reserve()
    elif args.stage == "earlier":
        src.last.raw.prepare(
            args.workers,
            roofs={k: r["bounds"] for k, r in roster()[1].items()},
            register=EARLY,
            reservation=MANIFEST,
        )
    else:
        src.last.verification.prepare(
            args.workers, rows=list(roster()[1].values()), register=LATE, reservation=MANIFEST
        )
