"""Use independent native roofs to discriminate pitched crests from flat steps and other visible lines."""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import LineString
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import boundary_crest_relief as relief
from .. import boundary_ridges as model
from . import boundary_ridge_cases as cases
from . import learn_boundary_ridges as train
from .terrace_step_reference import surveyed_steps


def row_samples(row):
    cv2.setNumThreads(1)
    g = row["metresPerPixel"]
    mesh = np.asarray(cases.meshes(row["spatialGroup"])[row["id"]])
    orig = np.asarray(row["pixelOrigin"]) * g
    with Image.open(row["image"]["path"]) as im:
        frame = model.base.core.parent.Frame(im, model.previous.footprint(row["eave"]), g)
        gray = np.array(im.convert("L"))
    ridges = [np.array(p) * [1.0, -1.0] + orig for p in cases.surveyed_crests(mesh)["ridge"]]
    steps = surveyed_steps(mesh, row["pixelOrigin"], g) * g
    # Mine visible, physically level strips even on roofs without a surveyed crease.
    local = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    optical = []
    if local is not None:
        for p in sorted(local.reshape(-1, 2, 2) * g, key=lambda q: -np.linalg.norm(q[1] - q[0])):
            if np.linalg.norm(p[1] - p[0]) < 2.6:
                break
            if frame.roof.buffer(-0.30).covers(LineString(p)):
                optical.append(p)
            if len(optical) == 18:
                break
    candidates = {}

    def add(p):
        if np.linalg.norm(p[1] - p[0]) >= 2:
            candidates.setdefault(tuple(np.rint(p.ravel() / 0.09).astype(int)), p)

    for p in [*ridges, *steps, *optical]:
        add(p)
        u = p[1] - p[0]
        n = model.normal(model.unit(u))
        for lo, hi, off in (
            (0.09, 0.73, 0.13),
            (0.33, 0.94, -0.24),
            (0.07, 0.87, 0.48),
            (0.08, 0.9, -0.65),
        ):
            add(p[0] + np.array([lo, hi])[:, None] * u + off * n)
    if not candidates:
        return None
    paths = list(candidates.values())
    y = [int(train.measured_faces(p, mesh, orig)) for p in paths]
    return relief.describe(frame, paths), np.asarray(y), len(steps), len(optical)


def main():
    data = cases.data
    reg = cases.old.read(cases.OUT / "registration.json")
    used = {p[k] for rows in reg.values() for p in rows for k in ("source", "peer")}
    train_cells = {p["tile"] for p in reg["train"]}
    groups = {}
    for r in data.data.data.photos("train"):
        if r["id"] not in used and r["spatialGroup"] in train_cells:
            groups.setdefault(r["spatialGroup"], []).append(dict(source=r["id"], peer=r["id"]))
    with ProcessPoolExecutor(6) as pool:
        rows = [
            r
            for group in pool.map(
                data.single_crops, [("surface-train", t, pairs) for t, pairs in groups.items()]
            )
            for r in group
        ]
    cases.old.corpus.save(cases.OUT / "surface-training-photos.json", rows)
    with ProcessPoolExecutor(6) as pool:
        parts = [res for res in pool.map(row_samples, rows, chunksize=3) if res is not None]
    x = np.vstack([q[0] for q in parts])
    y = np.concatenate([q[1] for q in parts])
    classifier = HistGradientBoostingClassifier(
        max_iter=190,
        learning_rate=0.078,
        max_leaf_nodes=27,
        max_depth=6,
        min_samples_leaf=21,
        l2_regularization=3.5,
        early_stopping=False,
        random_state=2194,
    ).fit(x, y)
    weights = train.fit.previous.prior.trees.export(classifier)
    if not np.allclose(
        relief.probability(weights, x[::27]), classifier.predict_proba(x[::27])[:, 1], atol=1e-7
    ):
        raise ValueError("Surface classifier changed on export")
    path = cases.OUT / "surface.npz"
    np.savez_compressed(path, **weights)
    record = dict(
        roofs=len(rows),
        skippedSplitOutlines=sum(map(len, groups.values())) - len(rows),
        rowsWithSegments=len(parts),
        examples=len(y),
        bilateralCrests=int(y.sum()),
        opticalLines=sum(p[3] for p in parts),
        surveyedSteps=sum(p[2] for p in parts),
        weights=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    cases.old.corpus.save(cases.OUT / "surface-training.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
