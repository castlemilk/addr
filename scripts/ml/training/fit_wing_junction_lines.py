"""Learn the direction of a valley at an intersecting pitch on separate survey and Vicmap roofs."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import wing_junction_lines as model
from ..intersecting_pitch_evidence import units
from ..roof_terrace_evidence import RoofImage
from . import mooroolbark_vicmap_corpus as local
from .fit_roof_shapes import arrays
from .small_eave_returns import digest
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import CORPUS, splits
from .train_vicmap_long_folds import enrollment, local_marks


def example(uid, labels, g, views):
    rng = np.random.default_rng(int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16))
    curves, ys = [], []
    for q in labels:
        if q["kind"] != "valley":
            continue
        p = np.array(q["points"])
        d = p[1] - p[0]
        if np.linalg.norm(d) * g < 0.85:
            continue
        u = units(d)
        normal = u[::-1] * [-1, 1]
        # Include the annotated ray, nearby parallel shadows, rotated rays,
        # shortened returns and branches which extend beyond the visible outlet.
        n = 57
        perp = rng.uniform(-1.20, 1.20, (n, 2))
        along = rng.uniform(-1.20, 1.20, (n, 2))
        perp[:8] *= 0.12
        along[:8] *= 0.15
        perp[8:30, 0] *= 0.14
        along[8:30, 0] *= 0.15
        perp[0] = along[0] = 0
        proposed = p[None] + (perp[:, :, None] * normal + along[:, :, None] * u) / g
        quality = np.exp(
            -(np.max(abs(perp), axis=1) ** 2) / (2 * 0.34**2)
            - np.mean(abs(along), axis=1) ** 2 / (2 * 0.85**2)
        )
        curves.append(proposed)
        ys.append(quality)
    if not curves:
        return None
    paths, y = np.concatenate(curves), np.concatenate(ys)
    return np.vstack(
        [model.features(v, paths[i : i + 256]) for v in views for i in range(0, len(paths), 256)]
    ), np.tile(y, len(views))


def survey(row):
    cv2.setNumThreads(1)
    _, g, _, _, views = photographed(row)
    return example(row["id"], row["internalLines"], g, views)


def run():
    rows = [r for r in splits()["train"] if any(q["kind"] == "valley" for q in r["internalLines"])]
    with ProcessPoolExecutor(6) as pool:
        training = [a for a in pool.map(survey, rows, chunksize=4) if a is not None]
    native = 0
    for role, r in enrollment()["fit"]:
        labels = local_marks(role, r)
        src = local.WORK / "chips" / (r["id"] + ".png")
        if digest(src) != r["chipSha256"]:
            raise ValueError("Native training photo changed")
        with Image.open(src) as im:
            reader = RoofImage(im, Polygon(r["rings"][0], r["rings"][1:]), r["g"])
        xy = example(r["id"], labels, r["g"], [reader])
        if xy is not None:
            training.append(xy)
            native += 1
    x = np.vstack([a for a, _ in training])
    y = np.concatenate([b for _, b in training])
    forest = ExtraTreesRegressor(
        n_estimators=56,
        max_depth=15,
        min_samples_leaf=6,
        max_features=0.75,
        n_jobs=6,
        random_state=2774,
    )
    forest.fit(x, y)
    dest = model.MODEL.with_suffix(".npz")
    np.savez_compressed(dest, **arrays(forest))
    card = dict(
        version=model.MODEL.name,
        sha256=digest(dest),
        fitManifest=digest(CORPUS / "train.jsonl"),
        surveyRoofs=len(training) - native,
        nativeRoofs=native,
        examples=len(x),
    )
    model.MODEL.with_suffix(".json").write_text(json.dumps(card, indent=2) + "\n")
    print(card, flush=True)


if __name__ == "__main__":
    run()
