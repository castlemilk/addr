"""Reserve new neighbourhoods by footprint shape before viewing imagery or survey results."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial
from types import SimpleNamespace

import rasterio
from PIL import Image
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import box, shape
from shapely.ops import unary_union

from ..scene_training import atomic_json
from . import offset_gable_roofs as parent
from .prepare_parallel_folds import compressed, saved

OUT = parent.OUT.parent / "roof-topologies-v27"
MANIFEST = OUT / "roster.json"
SHAPES = OUT / "footprints.json.gz"
EARLY = OUT / "earlier-flight.json"
LATE = OUT / "confirmation-flight.json"
digest = parent.digest
read = parent.old.src.last.read
source = parent.source


def stratum(roof):
    score = parent.old.previous.outline_score(roof)
    if score and score[0] == "offset":
        return "offset"
    rectangle = roof.minimum_rotated_rectangle
    fill = roof.area / rectangle.area
    if fill > 0.94:
        return "rectangular"
    if score and score[0] == "return" and fill < 0.84:
        return "reentrant"
    return None


def reserve_set(manifest=MANIFEST, shapes=SHAPES, *, prior=(), tag="topology-v27/", per_group=18):
    if manifest.exists():
        return
    old = parent.old
    previous = [
        r for p in (*old.previous.PRIOR, old.previous, old, parent) for r in saved(p.SHAPES)
    ]
    for earlier_panel in prior:
        previous.extend(saved(earlier_panel))
    used = {r["tile"] for r in previous} | {
        p.name for p in (source.nz.IMAGERY / "tiles").glob("*.tiff")
    }
    ids = {r["id"] for r in previous} | old.previous.prior_weight_ids()
    history = unary_union(
        [old.src.prior.source.prior_extent(), *(box(*r["bounds"]) for r in previous)]
    )
    excluded = history.buffer(250)
    covered = unary_union(
        [
            box(*a["bounds"])
            for a in read(old.src.prior.heights.HEIGHTS)["assets"]
            if a["role"] == "dsm"
        ]
    )
    origins = {}
    for p in sorted(source.TILES.glob("*.tiff")):
        sheet = p.stem.split("_")[0]
        if sheet not in origins:
            with rasterio.open(p) as ds:
                origins[sheet] = source.teacher_sources.sheet_origin_from_tile(
                    p.stem, ds.bounds.left, ds.bounds.top
                )
    chosen, windows, tiles, counts = [], [], set(), Counter()
    files = sorted(
        (source.src.WORK / "footprint-inventory").glob("*.json.gz"),
        key=lambda p: parent.order(tag + p.name),
    )
    for path in files:
        name = path.name.split(".")[0]
        tile = name + ".tiff"
        if tile in used or name.split("_")[0] not in origins:
            continue
        area = box(*source.teacher_sources.tile_bounds(name, origins))
        if not covered.intersects(area) or excluded.covers(area):
            continue
        transform = from_origin(area.bounds[0], area.bounds[3], 0.075, 0.075)
        grid = SimpleNamespace(
            transform=transform,
            res=(0.075, 0.075),
            window_bounds=partial(rasterio.windows.bounds, transform=transform),
        )
        candidates = []
        for uid, geom in saved(path):
            roof = shape(geom)
            if (
                uid in ids
                or roof.geom_type != "Polygon"
                or not roof.is_valid
                or roof.interiors
                or not 75 <= roof.area <= 540
                or not area.covers(roof)
                or excluded.intersects(roof)
            ):
                continue
            row = old.previous.crop_row(uid, geom, tile, grid)
            win = box(*row["bounds"])
            if (
                not area.covers(win)
                or excluded.intersects(win)
                or not covered.covers(win.buffer(3))
            ):
                continue
            group = stratum(roof)
            if group and counts[group] < per_group:
                candidates.append((group, row, win))
        n = 0
        for group, row, win in sorted(
            candidates, key=lambda a: (counts[a[0]], parent.order(a[1]["id"]))
        ):
            if (
                counts[group] >= per_group
                or row["id"] in ids
                or any(win.intersects(w) for w in windows)
            ):
                continue
            chosen.append(dict(row, stratum=group))
            windows.append(win)
            ids.add(row["id"])
            tiles.add(name)
            counts[group] += 1
            n += 1
            if n == 3:
                break
        if len(chosen) == 3 * per_group:
            break
    if len(chosen) != 3 * per_group:
        raise ValueError(f"Could only reserve {counts}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    print("Reserved", dict(counts), "on", len(tiles), "tiles", flush=True)
    with ThreadPoolExecutor(8) as pool:
        imagery = {p.name: sha for p, sha in pool.map(source.download, sorted(tiles))}
    compressed(shapes, sorted(chosen, key=lambda r: r["id"]))
    atomic_json(
        manifest,
        dict(
            shapes=digest(shapes),
            previous=digest(parent.MANIFEST),
            **({"excludedShapes": [digest(p) for p in prior]} if prior else {}),
            imagery=imagery,
            clearanceM=round(min(w.distance(history) for w in windows), 3),
        ),
    )


@cache
def roster(manifest=MANIFEST, shapes=SHAPES):
    m = read(manifest)
    if m["shapes"] != digest(shapes) or m["previous"] != digest(parent.MANIFEST):
        raise ValueError("Topology comparison area changed")
    return m, {r["id"]: r for r in saved(shapes)}


def inputs(uid, *, manifest=MANIFEST, shapes=SHAPES):
    m, rows = roster(manifest, shapes)
    r = rows[uid]
    p = source.registered_path(r["tile"], m["imagery"][r["tile"]])
    im, roof, g = source.src.crop_photo(p, r)
    win = Window(*r["window"])
    with rasterio.open(p) as ds:
        if max(abs(a - b) for a, b in zip(ds.window_bounds(win), r["bounds"], strict=True)) > 0.002:
            raise ValueError("Roof and aerial do not share a source frame")
        original = Image.fromarray(ds.read((1, 2, 3), window=win).transpose(1, 2, 0))
    return im, roof, g, r["bounds"], original


def prepare(stage):
    if stage == "reserve":
        return reserve_set()
    rows = list(roster()[1].values())
    if stage == "earlier":
        return parent.old.src.last.raw.prepare(
            10, roofs={r["id"]: r["bounds"] for r in rows}, register=EARLY, reservation=MANIFEST
        )
    if not (OUT / "drawing-seal.json").is_file():
        raise ValueError("Seal the comparison drawings before opening the later flight")
    parent.old.src.last.verification.prepare(12, rows=rows, register=LATE, reservation=MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["reserve", "earlier", "later"])
    prepare(parser.parse_args().stage)
