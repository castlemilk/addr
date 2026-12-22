"""Reserve separate Christchurch fitting and confirmation roofs before reading their surfaces."""

import argparse
from collections import Counter
from functools import cache
from pathlib import Path

import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely.geometry import box, shape
from shapely.ops import unary_union

from . import reserve_gable_valley_roofs as previous
from .prepare_parallel_folds import compressed, saved

OUT = previous.OUT.parent / "surveyed-endpoints-v25"
WORK = Path(".run/surveyed-endpoints-v25")
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
EARLY = OUT / "earlier-flight.json"
TRAIN_LATE = OUT / "training-flight.json"
TEST_LATE = OUT / "confirmation-flight.json"
src = previous.src


def reserve():
    if MANIFEST.exists():
        roster()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    inventories = src.last.read(previous.INVENTORY)
    earlier = [r for module in (*previous.PRIOR, previous) for r in saved(module.SHAPES)]
    old_tiles = {r["tile"] for r in earlier}
    seen = previous.prior_weight_ids() | {r["id"] for r in earlier}
    seen.update(r["id"] for r in saved(previous.previous.OUT / "per-roof.json.gz"))
    history = unary_union([src.prior.source.prior_extent(), *(box(*r["bounds"]) for r in earlier)])
    excluded = history.buffer(250)
    covered = unary_union(
        [
            box(*a["bounds"])
            for a in src.last.read(src.prior.heights.HEIGHTS)["assets"]
            if a["role"] == "dsm"
        ]
    )
    candidates = []
    for tile, meta in sorted(inventories.items()):
        if tile in old_tiles:
            continue
        path = src.prior.previous.registered_path(tile, meta["aerial"])
        inventory = src.prior.source.WORK / "footprint-inventory" / (path.stem + ".json.gz")
        if src.digest(inventory) != meta["inventory"]:
            raise ValueError("Footprint source changed")
        with rasterio.open(path) as ds:
            tile_box = box(*ds.bounds)
            if not covered.intersects(tile_box) or excluded.covers(tile_box):
                continue
            for uid, geom in saved(inventory):
                roof = shape(geom)
                if (
                    uid in seen
                    or roof.geom_type != "Polygon"
                    or not roof.is_valid
                    or len(roof.interiors)
                    or not 65 <= roof.area <= 550
                ):
                    continue
                row = previous.crop_row(uid, geom, tile, ds)
                win = box(*row["bounds"])
                if (
                    not tile_box.covers(win)
                    or excluded.intersects(win)
                    or not covered.covers(win.buffer(3))
                ):
                    continue
                score = previous.outline_score(roof)
                if score:
                    row["stratum"], row["shapeScore"] = score
                    candidates.append(row)
    chosen = []
    windows = []
    tiles = {}
    for group, target in (("offset", 10), ("return", 22)):
        for split in ("fit", "confirm"):
            n = 0
            ordered = sorted(
                (r for r in candidates if r["stratum"] == group),
                key=lambda r: (
                    (1 if split == "fit" else -1) * r["bounds"][0],
                    -r["shapeScore"],
                    previous.order("endpoints/" + split + r["id"]),
                ),
            )
            for r in ordered:
                tile = r["tile"]
                w = box(*r["bounds"])
                if r["id"] in seen or (
                    tile in tiles and (tiles[tile][0] != split or tiles[tile][1] >= 4)
                ):
                    continue
                if any(
                    w.intersects(other) or (prior != split and w.distance(other) <= 250)
                    for prior, other in windows
                ):
                    continue
                seen.add(r["id"])
                tiles[tile] = (split, tiles.get(tile, (split, 0))[1] + 1)
                windows.append((split, w))
                chosen.append(dict(r, split=split))
                n += 1
                if n == target:
                    break
            if n != target:
                raise ValueError(f"Reserved {n} of {target} for {split}/{group}")
    compressed(SHAPES, sorted(chosen, key=lambda r: r["id"]))
    previous.atomic_json(
        MANIFEST,
        dict(
            shapes=src.digest(SHAPES),
            previous=src.digest(previous.MANIFEST),
            source=src.digest(previous.INVENTORY),
            priorWeights=src.digest(previous.WEIGHT_HISTORY),
            imagery={t: inventories[t]["aerial"] for t in sorted(tiles)},
            clearancePriorM=round(min(w.distance(history) for _, w in windows), 3),
            clearanceSplitM=round(
                min(a.distance(b) for x, a in windows for y, b in windows if x != y), 3
            ),
        ),
    )
    print(Counter(x["split"] for x in chosen), len(tiles), "aerial tiles", flush=True)


@cache
def roster():
    meta = src.last.read(MANIFEST)
    if meta["shapes"] != src.digest(SHAPES) or meta["previous"] != src.digest(previous.MANIFEST):
        raise ValueError("Endpoint comparison reservation changed")
    return meta, {r["id"]: r for r in saved(SHAPES)}


def inputs(uid):
    meta, rows = roster()
    r = rows[uid]
    path = src.prior.previous.registered_path(r["tile"], meta["imagery"][r["tile"]])
    im, roof, g = src.prior.source.crop_photo(path, r)
    with rasterio.open(path) as ds:
        native = Image.fromarray(ds.read((1, 2, 3), window=Window(*r["window"])).transpose(1, 2, 0))
    return im, roof, g, r["bounds"], native


def prepare(stage, workers):
    if stage == "reserve":
        return reserve()
    rows = list(roster()[1].values())
    if stage == "earlier":
        return src.last.raw.prepare(
            workers,
            roofs={r["id"]: r["bounds"] for r in rows},
            register=EARLY,
            reservation=MANIFEST,
        )
    fit = stage == "train-flight"
    if not fit and not (OUT / "drawing-seal.json").is_file():
        raise ValueError("Seal the confirmation predictions before loading the later survey")
    src.last.verification.prepare(
        workers,
        rows=[r for r in rows if r["split"] == ("fit" if fit else "confirm")],
        register=TRAIN_LATE if fit else TEST_LATE,
        reservation=MANIFEST,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["reserve", "earlier", "train-flight", "test-flight"])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    prepare(args.stage, args.workers)
