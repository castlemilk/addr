"""Geographically separated aerials for learning roof family and visible terrace boundaries."""

import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from . import cover_registration_trial as earlier
from . import roof_cover_return_batch as bank
from .small_eave_returns import digest, read, write

WORK = Path(".run/terrace-routing")
OUT = earlier.OUT.parent / "terrace-routing"
TRAIN = (
    "2611-1267",
    "2612-1267",
    "2613-1266",
    "2665-1211",
    "2664-1211",
    "2645-1248",
    "2613-1212",
    "2577-1183",
    "2593-1246",
    "2696-1245",
    "2695-1245",
    "2696-1261",
    "2561-1204",
)
CALIBRATE = ("2665-1258", "2666-1258", "2688-1283", "2585-1221")
FRESH = ("2618-1170", "2682-1224", "2709-1268", "2745-1254")
CONFIRM = ("2576-1183", "2667-1257", "2696-1246", "2689-1283")
FINAL = ("2664-1259", "2592-1246", "2613-1268")
GROUPS = dict(train=TRAIN, validation=CALIBRATE, fresh=FRESH)


def surface_label(tri):
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = abs(normal[:, 2])
    low = area >= np.cos(np.deg2rad(5)) * np.linalg.norm(normal, axis=1)
    share = area[low].sum() / max(area.sum(), 1e-9)
    return ("low" if share >= 0.9 else "pitched" if share <= 0.10 else "mixed"), float(share)


@lru_cache(maxsize=8)
def survey(tile):
    specs = bank.source_sets()
    spec = specs[tile]
    folder = Path(spec["folder"])
    file = folder / (tile + ".roofs.json")
    seal = read(folder / "survey-partitions.json")
    if seal["source"] != spec["survey"]["sha256"] or digest(file) != seal["partitions"][tile]:
        raise ValueError("The surveyed training source changed")
    return dict(read(file))


def reserved():
    # Keep every building in the published diagnostic and earlier attachment panels separate.
    old = {
        r["roof"]
        for split in ("development", "diagnostic", "heldout")
        for r in read(earlier.OUT / f"v2-{split}.json")["rows"]
    }
    for split in ("fresh", "controls"):
        for f in (earlier.WORK / split).glob("*/inputs.json"):
            old.update(r["id"] for r in read(f))
    return old


def new_tile(job, *, quotas=None, select_outline=None):
    """Select separately surveyed buildings, then crop original pixels in the shared map frame."""
    split, tile, excluded = job
    cv2.setNumThreads(1)
    dest = WORK / split / tile
    dest.mkdir(parents=True, exist_ok=True)
    spec = bank.source_sets()[tile]
    primary = Path(spec["folder"]) / (tile + ".tif")
    secondary = bank.aerial.WORK / "second" / primary.name
    bank.aerial.survey.verify(primary, spec["primary"])
    bank.aerial.survey.verify(secondary, spec["second"])
    rows, answers, counts = [], {}, Counter()
    # Include simple, planted and stepped low roofs, pitched roofs and mixed buildings.
    attachments = split.startswith("annex")
    caps = (
        dict(low=50, mixed=35, pitched=40)
        if attachments
        else dict(low=20)
        if split in ("steptrain", "stepvalidation")
        else dict(low=27, mixed=16, pitched=42)
        if split == "train"
        else dict(low=22, mixed=15, pitched=40)
        if split == "validation"
        else dict(low=36, mixed=24, pitched=80)
        if split == "calibrationextra"
        else dict(low=6, mixed=8, pitched=17)
    )
    if quotas is not None:
        caps = quotas
    g = bank.aerial.G
    with rasterio.open(primary) as first, rasterio.open(secondary) as second:
        if first.transform != second.transform or first.shape != second.shape:
            raise ValueError("Aerial pair uses different coordinates")
        ordered = sorted(
            survey(tile).items(),
            key=lambda row: hashlib.sha256(("roof-form-v1/" + row[0]).encode()).digest(),
        )
        for uid, raw in ordered:
            if uid in excluded or len(raw) > 240:
                continue
            tri = np.asarray(raw)
            label, _ = surface_label(tri)
            if counts[label] >= caps.get(label, 0):
                continue
            if split in ("steptrain", "stepvalidation"):
                from .stepped_roof_samples import seam_labels

                if np.ptp(tri[:, :, 2]) < 0.6 or not any(y == 2 for _, y in seam_labels(tri)):
                    continue
            rim = union_all([Polygon(t[:, :2]) for t in tri])
            if rim.geom_type != "Polygon" or not rim.is_valid or not 45 < rim.area < 900:
                continue
            if select_outline is not None and not select_outline(rim):
                continue
            xy = np.asarray(rim.exterior.coords)
            if not ((xy > 6) & (xy < 994)).all() or np.ptp(xy, axis=0).max() > 54:
                continue
            if (
                attachments
                and next(bank.roof_end_surfaces.projections(rim.simplify(0.55), 1), None) is None
            ):
                continue
            lo = np.floor((np.array([xy[:, 0].min(), 1000 - xy[:, 1].max()]) - 5) / g)
            hi = np.ceil((np.array([xy[:, 0].max(), 1000 - xy[:, 1].min()]) + 5) / g)
            w, h = (hi - lo).astype(int)
            window = Window(*(lo * g * 10), w * g * 10, h * g * 10)
            arrays = [
                np.moveaxis(
                    r.read(
                        (1, 2, 3), window=window, out_shape=(3, h, w), resampling=Resampling.average
                    ),
                    0,
                    2,
                )
                for r in (first, second)
            ]
            im = Image.fromarray(arrays[0])
            peer, pair = bank.aerial.register(*arrays, g)
            origin = np.array([-lo[0] - 0.5, 1000 / g - lo[1] - 0.5])
            aff = [1 / g, 0, 0, -1 / g]
            origin += bank.aerial.register_eaves(im, affine_transform(rim, [*aff, *origin]), g)
            roof = affine_transform(rim.simplify(0.55, preserve_topology=True), [*aff, *origin])
            path = dest / (uid + ".png")
            im.save(path)
            if pair["accepted"]:
                other = dest / (uid + "-paired.png")
                peer.save(other)
                pair["sha256"] = digest(other)
            rows.append(
                dict(id=uid, tile=tile, g=g, photo=digest(path), pair=pair, **bank.outline(roof))
            )
            answers[uid] = dict(mesh=raw, pixelOrigin=origin.tolist())
            counts[label] += 1
            if all(counts[k] == cap for k, cap in caps.items()):
                break
    write(dest / "inputs.json", rows)
    write(dest / "answers.json", answers)
    return split, tile, dict(counts)


def prepare(extra=False, step_validation=False, annex=False, confirm=False, final=False):
    protected = reserved()
    if annex:
        jobs = [
            ("annex" + s, t, protected)
            for s, tiles in (("train", TRAIN), ("validation", CALIBRATE))
            for t in tiles
        ]
        with ProcessPoolExecutor(max_workers=4) as pool:
            for result in pool.map(new_tile, jobs):
                print(*result, flush=True)
        return
    if extra or step_validation:
        part, tiles = ("validation", CALIBRATE) if step_validation else ("train", TRAIN)
        protected.update(r["id"] for f in (WORK / part).glob("*/inputs.json") for r in read(f))
        with ProcessPoolExecutor(max_workers=4) as pool:
            for result in pool.map(new_tile, [("step" + part, tile, protected) for tile in tiles]):
                print(*result, flush=True)
        return
    archived = bank.previous_roofs() | protected
    for split in bank.REGIONS:
        for f in (bank.WORK / split).glob("*/inputs.json"):
            archived.update(r["id"] for r in read(f))
    groups = {k: set(v) for k, v in GROUPS.items()}
    if len(set.union(*groups.values(), set(earlier.FRESH), {"2613-1177"})) != (
        sum(map(len, groups.values())) + len(earlier.FRESH) + 1
    ):
        raise ValueError("Training, calibration and evaluation must use different source tiles")
    if final:
        if set(FINAL) & set.union(*groups.values(), set(earlier.FRESH), set(CONFIRM)):
            raise ValueError("Final tiles overlap a previous split")
        jobs = [("final", tile, archived) for tile in FINAL]
    elif confirm:
        if set(CONFIRM) & set.union(*groups.values(), set(earlier.FRESH)):
            raise ValueError("Confirmation tiles overlap an earlier study split")
        used = archived | {
            r["id"]
            for part in ("validation", "stepvalidation", "annexvalidation")
            for f in (WORK / part).glob("*/inputs.json")
            for r in read(f)
        }
        jobs = [("calibrationextra", tile, used) for tile in CALIBRATE] + [
            ("confirmation", tile, archived) for tile in CONFIRM
        ]
    else:
        jobs = [
            (s, tile, archived if s == "fresh" else protected)
            for s, tiles in GROUPS.items()
            for tile in tiles
        ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(new_tile, jobs):
            print(*result, flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--more-steps", action="store_true")
    cli.add_argument("--step-validation", action="store_true")
    cli.add_argument("--annexes", action="store_true")
    cli.add_argument("--confirmation", action="store_true")
    cli.add_argument("--final", action="store_true")
    args = cli.parse_args()
    prepare(args.more_steps, args.step_validation, args.annexes, args.confirmation, args.final)
