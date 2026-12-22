"""Reserve previously unused Christchurch roofs from footprint shape before rendering predictions."""

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import box, shape
from shapely.ops import unary_union

from ..scene_training import atomic_json
from . import endpoint_roofs as old
from .prepare_parallel_folds import compressed, saved

OUT = old.OUT.parent / "offset-gable-steps-v26"
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
EARLY = OUT / "earlier-flight.json"
LATE = OUT / "confirmation-flight.json"
source = old.src.prior.previous
order = old.previous.order
digest = old.src.digest


def reserve():
    if MANIFEST.exists():
        return roster()
    archived = [r for p in (*old.previous.PRIOR, old.previous, old) for r in saved(p.SHAPES)]
    used = {r["tile"] for r in archived} | {
        p.name for p in (source.nz.IMAGERY / "tiles").glob("*.tiff")
    }
    ids = {r["id"] for r in archived} | old.previous.prior_weight_ids()
    history = unary_union(
        [old.src.prior.source.prior_extent(), *(box(*r["bounds"]) for r in archived)]
    )
    excluded = history.buffer(250)
    covered = unary_union(
        [
            box(*a["bounds"])
            for a in old.src.last.read(old.src.prior.heights.HEIGHTS)["assets"]
            if a["role"] == "dsm"
        ]
    )
    origins = {}
    for path in sorted(source.TILES.glob("*.tiff")):
        sheet = path.stem.split("_")[0]
        if sheet not in origins:
            with rasterio.open(path) as ds:
                origins[sheet] = source.teacher_sources.sheet_origin_from_tile(
                    path.stem, ds.bounds.left, ds.bounds.top
                )
    files = sorted(
        (source.src.WORK / "footprint-inventory").glob("*.json.gz"),
        key=lambda p: order("v26/" + p.name),
    )
    chosen, windows, tiles, counts = [], [], set(), Counter()
    for inv in files:
        name = inv.name.split(".")[0]
        tile = name + ".tiff"
        if tile in used or name.split("_")[0] not in origins:
            continue
        area = box(*source.teacher_sources.tile_bounds(name, origins))
        if not covered.intersects(area) or excluded.covers(area):
            continue
        transform = from_origin(area.bounds[0], area.bounds[3], 0.075, 0.075)
        candidates = []
        for uid, geom in saved(inv):
            roof = shape(geom)
            if (
                uid in ids
                or roof.geom_type != "Polygon"
                or not roof.is_valid
                or roof.interiors
                or not 75 <= roof.area <= 580
            ):
                continue
            if not area.covers(roof) or excluded.intersects(roof):
                continue
            bounds = roof.bounds
            side = 25 * int(
                math.ceil((max(bounds[2] - bounds[0], bounds[3] - bounds[1]) + 10) / 0.075 / 25)
            )
            col, row = ~transform * ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
            win = Window(round(col - side / 2), round(row - side / 2), side, side)
            b = rasterio.windows.bounds(win, transform)
            w = box(*b)
            if not area.covers(w) or excluded.intersects(w) or not covered.covers(w.buffer(3)):
                continue
            score = old.previous.outline_score(roof)
            if score and counts[score[0]] < {"offset": 36, "return": 12}[score[0]]:
                candidates.append(
                    (
                        score,
                        dict(
                            id=uid,
                            tile=tile,
                            bounds=list(b),
                            geometry=geom,
                            window=[int(win.col_off), int(win.row_off), side, side],
                            size=side // 25 * 12,
                            stratum=score[0],
                        ),
                    )
                )
        n = 0
        for score, r in sorted(
            candidates, key=lambda v: (v[0][0] != "offset", -v[0][1], order(v[1]["id"]))
        ):
            w = box(*r["bounds"])
            if counts[score[0]] >= {"offset": 36, "return": 12}[score[0]] or any(
                w.intersects(p) for p in windows
            ):
                continue
            chosen.append(r)
            ids.add(r["id"])
            windows.append(w)
            tiles.add(name)
            counts[score[0]] += 1
            n += 1
            if n == 3:
                break
        if len(chosen) == 48:
            break
    if len(chosen) != 48:
        raise ValueError(f"Insufficient disjoint sites: {counts}")
    OUT.mkdir(parents=True, exist_ok=True)
    print("Reserved", counts, "on", len(tiles), "tiles", flush=True)
    with ThreadPoolExecutor(10) as pool:
        images = {p.name: sha for p, sha in pool.map(source.download, sorted(tiles))}
    compressed(SHAPES, sorted(chosen, key=lambda r: r["id"]))
    atomic_json(
        MANIFEST,
        dict(
            shapes=digest(SHAPES),
            imagery=images,
            previous=digest(old.MANIFEST),
            clearanceM=round(min(w.distance(history) for w in windows), 3),
        ),
    )


@cache
def roster():
    meta = old.src.last.read(MANIFEST)
    if meta["shapes"] != digest(SHAPES) or meta["previous"] != digest(old.MANIFEST):
        raise ValueError("Fresh gable reservation changed")
    return meta, {r["id"]: r for r in saved(SHAPES)}


def inputs(uid):
    from PIL import Image

    meta, rows = roster()
    r = rows[uid]
    path = source.registered_path(r["tile"], meta["imagery"][r["tile"]])
    photo, roof, g = source.src.crop_photo(path, r)
    with rasterio.open(path) as ds:
        if (
            max(
                abs(a - b)
                for a, b in zip(ds.window_bounds(Window(*r["window"])), r["bounds"], strict=True)
            )
            > 0.002
        ):
            raise ValueError("Original aerial does not share the reserved footprint coordinates")
        native = Image.fromarray(ds.read((1, 2, 3), window=Window(*r["window"])).transpose(1, 2, 0))
    return photo, roof, g, r["bounds"], native


def prepare(stage, workers=10):
    if stage == "reserve":
        return reserve()
    rows = list(roster()[1].values())
    if stage == "earlier":
        return old.src.last.raw.prepare(
            workers,
            roofs={r["id"]: r["bounds"] for r in rows},
            register=EARLY,
            reservation=MANIFEST,
        )
    if not (OUT / "drawing-seal.json").is_file():
        raise ValueError("Seal the drawings before opening the confirmation flight")
    return old.src.last.verification.prepare(
        workers, rows=rows, register=LATE, reservation=MANIFEST
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["reserve", "earlier", "later"])
    prepare(parser.parse_args().stage)
