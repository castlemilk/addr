"""Prepare separate aerial and survey targets for whole-roof line training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import roof_line_field as model
from . import drainage_roof_samples as aerial
from . import roof_face_labels as labels
from .small_eave_returns import digest, read, write
from .train_valley_junctions import registered_roofs

OUT = Path("docs/mooroolbark-residential/roof-line-field")
WORK = Path(".run/roof-line-field")
SOURCES = Path("docs/mooroolbark-residential/raised-step-valleys/sources.json")
FRESH = ("line-basel-west", "line-uster-west", "line-baden-west")


def heat(mask, sigma):
    if not mask.any():
        return mask
    distance = cv2.distanceTransform(np.uint8(mask < 40), cv2.DIST_L2, 5)
    return np.uint8(np.rint(255 * np.exp(-0.5 * (distance / sigma) ** 2)))


def targets(ref, tri, origin, step, shift, g):
    size = model.SIZE
    heatmaps = np.zeros((4, size, size), np.uint8)
    axes = np.full((size, size, 2), 128, np.uint8)
    for n, kind in enumerate(model.KINDS):
        for p in (np.asarray(ref[kind], float).reshape(-1, 2, 2) - origin) / step:
            a, b = np.rint(p * 16).astype(np.int32)
            cv2.line(heatmaps[n], tuple(a), tuple(b), 255, 1, cv2.LINE_AA, 4)
            for pt in (a, b):
                cv2.circle(heatmaps[3], tuple(pt), 7, 255, -1, cv2.LINE_AA, 4)
            dx, dy = p[1] - p[0]
            angle = 2 * np.arctan2(dy, dx)
            direction = tuple(
                np.rint(127.5 * (1 + np.array([np.cos(angle), np.sin(angle)]))).astype(int).tolist()
            )
            cv2.line(axes, tuple(a), tuple(b), direction, 5, cv2.LINE_8, 4)
    soft = np.stack([heat(v, 1.55 if i == 3 else 1.25) for i, v in enumerate(heatmaps)])
    # The roof survey supplies signed slopes only during fitting. Upper roof faces take precedence.
    normal = np.full((size, size, 2), 128, np.uint8)
    valid = np.zeros((size, size), np.uint8)
    for t in tri[np.argsort(tri[:, :, 2].mean(axis=1))]:
        basis = t[1:, :2] - t[:1, :2]
        if abs(np.linalg.det(basis)) < 0.08:
            continue
        gradient = np.linalg.solve(basis, t[1:, 2] - t[0, 2]) * [1, -1]
        coords = ((t[:, :2] * [1, -1] + [0, 1000]) / g - 0.5 + shift - origin) / step
        pts = np.rint(coords * 16).astype(np.int32)
        val = tuple(np.rint((np.clip(gradient, -1.5, 1.5) / 1.5 + 1) * 127.5).astype(int).tolist())
        cv2.fillConvexPoly(normal, pts, val, shift=4)
        cv2.fillConvexPoly(valid, pts, 255, shift=4)
    return np.concatenate((soft, axes.transpose(2, 0, 1), normal.transpose(2, 0, 1), valid[None]))


def training_tile(job):
    tile, s = job
    cv2.setNumThreads(1)
    folder = Path(s["folder"])
    receipt = read(folder / "survey-partitions.json")
    assert receipt["source"] == s["survey"]["sha256"] and receipt["partitions"][tile] == digest(
        folder / (tile + ".roofs.json")
    )
    xs, ys, rows = [], [], []
    for uid, photo, roof, g, shift, tri in registered_roofs(folder, tile, s["primary"], fine=True):
        if len(tri) > 240 or max(np.asarray(roof.bounds[2:]) - roof.bounds[:2]) * g > 48:
            continue
        seed = roof.simplify(0.85 / g, preserve_topology=True)
        if seed.geom_type != "Polygon" or not seed.is_valid or seed.is_empty:
            continue
        pixels, origin, step = model.chip(photo, seed, g)
        ref = labels.swiss_lines(tri, g, shift)
        y = targets(ref, tri, origin, step, shift, g)
        xs.append(pixels)
        ys.append(y)
        rows.append(dict(id=uid, g=g * step, marks={k: len(ref[k]) for k in model.KINDS}))
    path = WORK / (tile + ".npz")
    np.savez(path, x=np.array(xs), y=np.array(ys))
    write(WORK / (tile + ".json"), rows)
    print(tile, len(rows), flush=True)
    return tile, dict(
        rows=len(rows),
        array=digest(path),
        ids=digest(WORK / (tile + ".json")),
        photo=s["primary"]["sha256"],
        survey=s["survey"]["sha256"],
    )


def prepare():
    dev = {t: s for t, s in read(SOURCES).items() if s["split"] in ("fit", "rankfit")}
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = dict(pool.map(training_tile, dev.items()))
    write(OUT / "training-sources.json", result)


def fresh(manifest="fresh-sources.json"):
    src = read(OUT / manifest)
    for tile, s in src.items():
        aerial.QUOTAS[s["split"]] = (40, 22, 18)
        rows, answers = aerial.sample(tile, s)
        write(aerial.WORK / s["split"] / "inputs.json", rows)
        write(aerial.WORK / s["split"] / "answers.json", answers)
        print(s["split"], len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("train", "fresh", "confirmation"))
    action = cli.parse_args().action
    if action == "train":
        prepare()
    else:
        fresh("confirmation-sources.json" if action == "confirmation" else "fresh-sources.json")
