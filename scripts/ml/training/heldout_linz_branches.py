"""Score visible drawings on the fixed LiDAR-measurable Christchurch lines, using identical before/after denominators."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import shape

from .. import fold_retrace as base
from .. import valley_branch_model as algorithm
from .. import valley_branches as branch
from ..evaluate_valley_branches import OUT, marks, read, review_queue, total
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import train_fold_retrace as nz
from .train_valley_branches import CACHE


def release_drawings(photo, roof, g):
    old = base.predict(photo, roof, g, branches=False)
    new = algorithm.refine(old, photo, roof, g)
    views = {}
    for name, trace in (("before", old), ("after", new)):
        typed, possible = marks(trace["lines"], trace)
        views[name + "Auto"] = typed
        views[name + "WithReview"] = review_queue(typed, possible, g)
    return views


def reference_roofs(job, *, root=None):
    wid, _, ids, _ = job
    cv2.setNumThreads(1)
    root = nz.IMAGERY if root is None else root
    meta = read(root / "windows" / (wid + ".json"))
    src = root / "windows" / (wid + ".png")
    if hashlib.sha256(src.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Held-out aerial changed")
    x, rx, _, y, _, _ = meta["transform"]
    n = nz.SIZE
    g = rx * meta["shape"][1] / n
    with Image.open(src) as im:
        photo = im.convert("RGB").resize((n, n), Image.Resampling.LANCZOS)
    bounds = (
        int(np.floor(x)) - 3,
        int(np.floor(y - n * g)) - 3,
        int(np.ceil(x + n * g)) + 3,
        int(np.ceil(y)) + 3,
    )
    height = nz.height_grid(nz.ELEVATION / "dsm", bounds)
    ground = nz.height_grid(nz.ELEVATION / "dem", bounds)
    offset = np.array([x - bounds[0] - 0.5, bounds[3] - y - 0.5])
    for feat in read(root / "outlines" / (wid + ".geojson"))["features"]:
        ident = feat["properties"]["building_id"]
        if ident not in ids:
            continue
        roof = affine_transform(
            shape(feat["geometry"]), [1 / g, 0, 0, -1 / g, -x / g - 0.5, y / g - 0.5]
        )
        pts, _ = base.extract(photo, roof, g)
        if not len(pts):
            continue
        mask = np.zeros((n, n), np.uint8)
        for i, r in enumerate((roof.exterior, *roof.interiors)):
            cv2.fillPoly(mask, [np.rint(r.coords).astype(np.int32)], int(i == 0))
        ref_type = nz.height_labels(pts, mask, offset, g, height, ground)
        if not (ref_type >= 0).any():
            continue
        refs = (pts[ref_type == 3] * g).tolist()
        row = dict(
            building=ident, window=wid, marked=len(refs), measurable=int((ref_type >= 0).sum())
        )
        yield photo, roof, g, mask, offset, height, ground, refs, row


def score_window(job, drawings=release_drawings):
    output = []
    for photo, roof, g, mask, offset, height, ground, refs, row in reference_roofs(job):
        for variant, lines in drawings(photo, roof, g).items():
            lines = np.asarray([r["points"] for r in lines]).reshape(-1, 2, 2)
            pairs = line_match_pairs(refs, (lines * g).tolist())
            used = {j for _, j in pairs}
            extra = np.asarray([line for j, line in enumerate(lines) if j not in used]).reshape(
                -1, 2, 2
            )
            categories = (
                nz.height_labels(extra, mask, offset, g, height, ground)
                if len(extra)
                else np.empty(0, int)
            )
            row[variant] = dict(
                matched=len(pairs),
                missed=len(refs) - len(pairs),
                drawn=len(lines),
                unmatched=len(extra),
                confirmedFalsePositives=int(np.isin(categories, (0, 1, 2)).sum()),
                unmatchedOnTrough=int((categories == 3).sum()),
                unresolved=int((categories < 0).sum()),
            )
        output.append(row)
    return output


if __name__ == "__main__":
    jobs = [j for j in nz.jobs_for(CACHE, 55) if j[1] == "test"]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = [r for grid in pool.map(score_window, jobs) for r in grid]
    result = dict(
        roofs=len(rows),
        nativeMeasurableSegments=sum(r["measurable"] for r in rows),
        referenceValleys=sum(r["marked"] for r in rows),
        checkpointSha256=branch.checkpoint()[1],
        policySha256=branch.selection_policy()[1],
        windows=[j[0] for j in jobs],
        perRoof=rows,
        totals=total(rows, ("beforeAuto", "afterAuto", "beforeWithReview", "afterWithReview")),
    )
    if (result["roofs"], result["nativeMeasurableSegments"], result["referenceValleys"]) != (
        407,
        1789,
        116,
    ):
        raise ValueError("Christchurch reference set differs from the previous release")
    atomic_json(OUT / "christchurch.json", result)
    print("Christchurch", result["totals"], flush=True)
