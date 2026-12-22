"""Register separate Swiss and Christchurch source imagery for the stepped-ridge checks."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry import box
from shapely.ops import unary_union

from .. import fold_retrace, roof_valley_recovery
from . import fresh_fold_roofs as west
from . import heldout_linz_branches as laser
from . import train_fold_retrace as nz
from . import valley_review_confirmation as confirmation
from .evaluate_roof_crests import read
from .prepare_fold_consensus import records
from .reserve_roof_axes import MANIFEST as PREVIOUS
from .reserve_roof_axes import reserve_sources

WORK = Path(".run/stepped-ridges-v19")
REPORT = Path("docs/mooroolbark-residential/stepped-ridges-v19")
TILES = ("2595-1202", "2596-1202")
MANIFEST = PREVIOUS.with_name("bern-2021-stepped-ridges.json")
NZ_MANIFEST = MANIFEST.with_name("christchurch-stepped-ridges.json")
FINAL_MANIFEST = NZ_MANIFEST.with_name("christchurch-stepped-ridges-confirmation.json")
NZ_ROOT = WORK / "confirmation-christchurch"


def cases(tile, prepare=False):
    return records(tile, prepare, work=WORK, directory=WORK / "swiss-sources", manifest=MANIFEST)


def draw(tile):
    cv2.setNumThreads(1)
    print(tile, sum(1 for _ in cases(tile, True)), flush=True)


def reserve():
    reserve_sources(
        TILES,
        MANIFEST,
        WORK / "swiss-sources",
        template=west.MANIFEST,
        source_directory=west.DIRECTORY,
    )
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(draw, TILES))


def confirmation_windows(manifest):
    """Choose eight geographically distinct 180 m squares without using roof labels or model output."""
    previous = [
        box(*w["bounds"])
        for path in NZ_MANIFEST.parent.glob("christchurch*.json")
        if path != manifest
        for w in read(path).get("windows", {}).values()
    ]
    for path in (nz.IMAGERY / "windows").glob("*.json"):
        meta = read(path)
        x, dx, _, y, _, dy = meta["transform"]
        h, w = meta["shape"][:2]
        previous.append(box(x, y + h * dy, x + w * dx, y))
    excluded = unary_union(previous).buffer(12)
    height = []
    for path in (nz.ELEVATION / "dsm").glob("*.tiff"):
        with rasterio.open(path) as ds:
            height.append(box(*ds.bounds))
    covered = unary_union(height)
    choices = []
    for path in sorted((nz.IMAGERY / "tiles").glob("*.tiff")):
        with rasterio.open(path) as ds:
            if ds.crs.to_epsg() != 2193:
                continue
            side = 3 * ds.width // 4
            for col in {0, (ds.width - side) // 2, ds.width - side}:
                for row in {0, (ds.height - side) // 2, ds.height - side}:
                    bounds = ds.window_bounds(Window(col, row, side, side))
                    area = box(*bounds)
                    if area.intersects(excluded) or not covered.covers(area.buffer(3)):
                        continue
                    key = f"step-{path.stem.lower()}-{col}-{row}"
                    choices.append((hashlib.sha256(key.encode()).digest(), key, path, row, bounds))
    selected = []
    for _, key, path, row, bounds in sorted(choices):
        if all(box(*bounds).distance(box(*v[-1])) >= 400 for v in selected):
            selected.append((key, path, row, bounds))
        if len(selected) == 8:
            return selected
    raise ValueError("Insufficient disjoint Christchurch source areas")


def reserve_nz():
    for manifest in (NZ_MANIFEST, FINAL_MANIFEST):
        confirmation.christchurch(
            registry=manifest,
            root=NZ_ROOT,
            source_windows=lambda manifest=manifest: confirmation_windows(manifest),
        )


def nz_cases(key, manifest):
    ids = set(read(manifest)["windows"][key]["buildings"])
    for im, roof, g, mask, offset, surface, ground, _, row in laser.reference_roofs(
        (key, "test", ids, None), root=NZ_ROOT
    ):

        def classify(lines, mask=mask, offset=offset, g=g, surface=surface, ground=ground):
            points = np.asarray(lines).reshape(-1, 2, 2)
            return (
                nz.height_labels(points, mask, offset, g, surface, ground)
                if len(points)
                else np.empty(0, int)
            )

        pts, _ = fold_retrace.extract(im, roof, g)
        classes = classify(pts)
        refs = {k: pts[classes == n].tolist() for n, k in enumerate(("ridge", "hip", "valley"), 1)}
        yield (
            str(row["building"]),
            im,
            roof,
            g,
            refs,
            classify,
            roof_valley_recovery.predict(im, roof, g),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("bern", "christchurch"))
    args = parser.parse_args()
    if args.only != "christchurch":
        reserve()
    if args.only != "bern":
        reserve_nz()
