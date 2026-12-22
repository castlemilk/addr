"""Supervise an aerial model with visible surveyed planes, creases and independent peaks."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage

from ..direct_valleys import SIDE, roof_chip
from . import prepare_direct_valleys as valleys
from . import prepare_roof_crests as crests
from . import roof_faces_roster as panel
from . import swiss_valley_labels as swiss
from .heldout_valley_roofs import surveyed_valleys
from .prepare_direct_valleys import digest

GRID = SIDE // 2
KINDS = ("ridge", "hip", "valley", "apex")
FOLDER = panel.WORK / "tiles"


def chip_xy(roof_chip_origin, step, size):
    y, x = np.mgrid[:size, :size]
    return roof_chip_origin + ((np.stack((x, y), -1) + 0.5) * (SIDE / size) - 0.5) * step


def measured_surface(origin, step, size, g, shift, tri):
    xy = (chip_xy(origin, step, size) - shift + 0.5) * g
    xy[..., 1] = 1000 - xy[..., 1]
    height, grade = swiss.roof_heights(xy, tri)
    grade[..., 1] *= -1
    return height, grade


def swiss_lines(tri, g, shift):
    raw = {**crests.surveyed_crests(tri), "valley": surveyed_valleys(tri)}
    out = {}
    for key, vals in raw.items():
        xy = np.asarray(vals, dtype=float).reshape(-1, 2)
        xy[:, 1] = 1000 - xy[:, 1]
        p = xy / g - 0.5 + shift
        out[key] = (p if key == "apex" else p.reshape(-1, 2, 2)).tolist()
    return out


def heatmaps(refs):
    images = []
    for kind in KINDS:
        canvas = np.zeros((GRID, GRID), np.uint8)
        for item in refs.get(kind) or []:
            coords = np.rint((np.asarray(item) - 0.5) / 2 * 16).astype(np.int32)
            if kind == "apex":
                cv2.circle(canvas, tuple(coords), 8, 255, -1, cv2.LINE_AA, 4)
            else:
                cv2.line(canvas, tuple(coords[0]), tuple(coords[1]), 255, 1, cv2.LINE_AA, 4)
        if canvas.any():
            d = ndimage.distance_transform_edt(canvas < 45)
            img = np.exp(-0.5 * (d / (1.05 if kind == "apex" else 0.67)) ** 2)
        else:
            img = canvas
        images.append(img)
    return np.asarray(images, np.float32)


def training_tile(arg):
    split, job = arg
    cv2.setNumThreads(1)
    tile, group = job
    path = FOLDER / split / (tile + "-" + group + ".npz")
    if path.exists():
        return
    chips = []
    targets = []
    ids = []
    source = {}
    if group == "bern":
        folder, spec = crests.bern_sets()[tile]
        source = dict(image=spec["sha256"], geometry=digest(folder / (tile + ".roofs.json")))
        for uid, im, roof, g, shift, tri in crests.registered_roofs(folder, tile, spec):
            chip, origin, step = roof_chip(im, roof, g)
            height, grade = measured_surface(origin, step, GRID, g, shift, tri)
            valid = np.isfinite(height)
            if valid.sum() < 20:
                continue
            local = {
                k: ((np.asarray(v, float).reshape(-1, 2) - origin) / step).reshape(
                    -1, 2 if k == "apex" else 4
                )
                for k, v in swiss_lines(tri, g, shift).items()
            }
            ref = {
                k: (v if k == "apex" else v.reshape(-1, 2, 2)).tolist() for k, v in local.items()
            }
            heat = heatmaps(ref)
            above = np.where(valid, (height - np.percentile(height[valid], 8)) / 4.0, 0.0)
            grade = np.clip(grade, -1.6, 1.6)
            space = cv2.dilate(valid.astype(np.uint8), np.ones((3, 3), np.uint8))
            y = np.concatenate(
                (
                    np.moveaxis(grade, -1, 0),
                    above[None],
                    heat,
                    valid[None],
                    space[None],
                    space[None],
                ),
                axis=0,
            )
            chips.append(chip)
            targets.append(y.astype(np.float16))
            ids.append(str(uid))
    else:
        # The two existing registered training sets share image coordinates. Only
        # independently laser-classified lines supply positive or negative pixels.
        fp = crests.WORK / split / (tile + "-" + group + ".npz")
        vp = valleys.WORK / split / (tile + "-" + group + ".npz")
        source = dict(crests=digest(fp), valleys=digest(vp))
        with np.load(fp, allow_pickle=False) as cf, np.load(vp, allow_pickle=False) as vf:
            ls = json.loads(str(cf["rows"]))
            vs = json.loads(str(vf["rows"]))
            lookup = {r["roof"]: i for i, r in enumerate(vs)}
            vchips = vf["chips"]
            cchips = cf["chips"]
            for i, c in enumerate(ls):
                j = lookup.get(c["id"])
                if j is None:
                    continue
                if not np.array_equal(cchips[i], vchips[j]):
                    raise ValueError("Misaligned training images")
                v = vs[j]
                segs = {k: c[k] for k in ("ridge", "hip")}
                segs["valley"] = v["lines"]
                y = np.zeros((10, GRID, GRID), np.float16)
                y[3:7] = heatmaps(segs)
                known = np.zeros((GRID, GRID), np.uint8)
                for line in c["known"] + v["negatives"] + v["lines"]:
                    p = np.rint((np.asarray(line) - 0.5) / 2 * 16).astype(np.int32)
                    cv2.line(known, tuple(p[0]), tuple(p[1]), 1, 3, shift=4)
                y[8] = known
                chips.append(cchips[i])
                targets.append(y)
                ids.append(str(c["id"]))
    if not ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(tmp, ids=ids, source=json.dumps(source), chips=chips, targets=targets)
    os.replace(tmp, path)
    print(split, tile, len(ids), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=9, type=int)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(
            pool.map(
                training_tile, [(s, j) for s in ("train", "validation") for j in crests.jobs(s)]
            )
        )
