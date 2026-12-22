"""Fit footprint membership, surface separation and attachment scores on survey roofs using unaltered aerials.

Membership tests inside and outside a surveyed footprint. Separation tests a
known roof patch against the particular visible surface it touches.
The attachment specialist compares secondary surfaces to background.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from ..roof_footprint_parts import contact_order, describe
from ..roof_level_support import mag, segments
from ..roof_missing_wings import proposals, unit
from .train_wing_continuity import (
    LEVELS,
    digest,
    image,
    infer,
    roster,
    write,
)
from .train_wing_continuity import (
    OUT as PREV,
)
from .train_wing_continuity import (
    WORK as CACHE,
)

OUT = PREV / "footprints"
WORK = CACHE / "footprints"
GROUPS = ["train", "calibration", "survey", "repeat", "confirmation", "unseen"]


def components(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for p in geom.geoms:
            yield from components(p)


def batch(job):
    group, idx, s = job
    cv2.setNumThreads(1)
    r = s["input"]
    q = s["reference"]
    if q["policy"] not in ("separate", "intact"):
        return
    g = r["metresPerPixel"]
    main = shape(q["levels"][0]["outline"])
    if main.interiors or not main.is_valid or main.area * g * g < 30:
        return
    rgb = np.asarray(image(r))
    lines = segments(rgb, g)
    other = unary_union([shape(p["outline"]).buffer(0) for p in q["levels"][1:]]).difference(main)
    rng = np.random.default_rng(10579 + idx)
    strips = []
    meta = []

    def add(pts, source):
        if (pts <= 1).any() or (pts >= np.array(rgb.shape[:2][::-1]) - 1).any():
            return
        part = Polygon(pts)
        if not part.is_valid or part.area * g * g < 1:
            return
        m = main.intersection(part).area / part.area
        o = other.intersection(part).area / part.area if not other.is_empty else 0.0
        if m + o < 0.20:
            label = 0
        elif m >= 0.8:
            label = 1
        elif o >= 0.75:
            label = 2
        else:
            return
        strips.append(pts)
        meta.append([idx, label, source, m, o, part.area * g * g])

    # Expose true components to the classifier as candidate quadrilaterals.
    # Their outlines and survey elevations are never features.
    for p in components(other):
        if p.area * g * g < 2:
            continue
        rect = np.array(p.minimum_rotated_rectangle.exterior.coords[:-1])
        if len(rect) != 4:
            continue
        z, contact = contact_order(rect, main, g)
        if contact < 1.2:
            continue
        add(z, 1)
        if group == "train":
            u, v = z[3] - z[0], z[1] - z[0]
            for j in range(6):
                start, end = sorted(rng.uniform(0, 0.4, 2))
                left, right = start, 1 - end
                if j % 2 == 0:
                    left, right = 0.0, 1.0
                a = z[0] + left * u
                b = z[0] + right * u
                d = v * rng.uniform(0.65, 1.08)
                add(np.array([a, a + d, b + d, b]) + rng.uniform(-0.28, 0.28, 2) / g, 2)
    # Pairs of inside cuts and outside distractors on the same eave.
    roof = main.simplify(0.12 / g)
    pts = np.array(roof.exterior.coords[:-1])
    if not roof.exterior.is_ccw:
        pts = pts[::-1]
    for j in rng.permutation(len(pts))[:6]:
        a, b = pts[j], pts[(j + 1) % len(pts)]
        if mag(b - a) * g < 2:
            continue
        along = unit(b - a)
        outward = along[::-1] * [1, -1]
        d = outward * rng.uniform(0.85, 5.5) / g
        if rng.random() < 0.45:
            b = a + (b - a) * rng.uniform(0.45, 1)
        shift = rng.uniform(-0.2, 0.2, 2) / g if group == "train" else 0
        add(np.array([a - d, a, b, b - d]) + shift, 3)
        add(np.array([a, a + d, b + d, b]) + shift, 4)
    # Hard negatives and real partial attachments from the image search.
    for opt in proposals(rgb, roof, g):
        if opt.kind == "wing" and (group != "train" or not other.is_empty or rng.random() < 0.25):
            add(opt.points, 5)
    if strips:
        return describe(rgb, g, strips, lines), meta


def extract(groups):
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(5) as pool:
        for group in groups:
            mat = []
            meta = []
            src = roster(group)
            for i, b in enumerate(pool.map(batch, [(group, i, s) for i, s in src], chunksize=12)):
                if b:
                    mat.append(b[0])
                    meta.extend(b[1])
                if i % 2000 == 1999:
                    print(group, i + 1, flush=True)
            x, t = np.vstack(mat), np.asarray(meta)
            if not np.isfinite(x).all():
                raise ValueError("Invalid feature")
            np.savez(WORK / (group + ".npz"), x=x, t=t, ids=digest(LEVELS / (group + "-ids.json")))
            print(group, x.shape, Counter(t[:, 1].astype(int).tolist()), flush=True)


def data(group):
    with np.load(WORK / (group + ".npz")) as arr:
        if str(arr["ids"]) != digest(LEVELS / (group + "-ids.json")):
            raise ValueError("Roster changed")
        return arr["x"], arr["t"]


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .train_interior_valleys import export

    x, t = data("train")
    vx, v = data("calibration")
    on = t[:, 1] > 0
    extra = t[:, 1] == 2
    info = dict(
        examples=len(t),
        roofs=len(np.unique(t[:, 0])),
        differentRoofSurfaces=int(extra.sum()),
        multiSurfaceRoofs=len(np.unique(t[extra, 0])),
        labels={str(k): int((t[:, 1] == k).sum()) for k in [0, 1, 2]},
        heads={},
        trainingIds=digest(LEVELS / "train-ids.json"),
        calibrationIds=digest(LEVELS / "calibration-ids.json"),
    )
    pred = {}
    for name, use, target, cost in [
        ("footprint", np.ones(len(t), bool), on, np.where(extra, 4.0, 1.0)),
        ("separate", on, extra, np.where(extra, 4.0, 1.0)),
        ("attachment", extra | ~on, extra, np.where(extra, 4.0, 1.0)),
    ]:
        model = HistGradientBoostingClassifier(
            max_iter=108,
            max_leaf_nodes=14,
            learning_rate=0.095,
            min_samples_leaf=25,
            l2_regularization=2,
            random_state=715,
            early_stopping=False,
        )
        model.fit(x[use], target[use], sample_weight=cost[use])
        weights = export(model)
        path = OUT / (name + ".npz")
        np.savez_compressed(path, **weights)
        info["heads"][name] = digest(path)
        prob = infer(vx, weights)
        np.testing.assert_allclose(prob, model.predict_proba(vx)[:, 1], atol=1.0e-6)
        pred[name] = prob
        print(name, flush=True)
    # Calibrate each decision on real surfaces and hard distractors only.
    a, b = pred["footprint"], pred["separate"]
    info["calibrationRoofs"] = len(np.unique(v[:, 0]))
    info["memberFloor"] = float(np.quantile(a[v[:, 1] == 0], 0.99, method="higher"))
    info["splitFloor"] = float(np.quantile(b[v[:, 1] == 1], 0.975, method="higher"))
    # Separately score new secondary surfaces against exterior distractors.
    # Reserve at most 1% of negatives for the combined specialist decision.
    other = pred["attachment"]
    joint = np.where(b >= info["splitFloor"], other, 0)
    info["attachFloor"] = float(np.quantile(joint[v[:, 1] == 0], 0.99, method="higher"))
    write(OUT / "model.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "fit", "train", "test"])
    op = ap.parse_args().stage
    if op in ("prepare", "train"):
        extract(GROUPS[:2])
    if op in ("fit", "train"):
        fit()
    if op == "test":
        extract(GROUPS[2:])
