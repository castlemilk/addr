"""Fit on separate surveyed roofs and native Vicmap traces; use calibration to choose the cutoff."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import pitched_wing_routing as model
from ..roof_shape_model import estimates
from ..roof_terrace_evidence import RoofImage
from . import mooroolbark_vicmap_corpus as local
from .fit_roof_shapes import arrays
from .small_eave_returns import digest
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import CORPUS, splits
from .train_vicmap_long_folds import enrollment, local_marks

WORK = Path(".run/cambridge-pitch-corners")


def sample(r):
    cv2.setNumThreads(1)
    _, _, _, _, views = photographed(r)
    x = [a for v in views if (a := model.design(v)) is not None]
    folds = {q["kind"] for q in r["internalLines"]}
    junction = "valley" in folds and ("ridge" in folds or "hip" in folds)
    pitched = r["roofFamily"] != "low" and bool(folds & {"ridge", "hip", "valley"})
    return r["id"], x, int(pitched), junction


def native_examples():
    out = []
    for role, r in enrollment()["fit"]:
        marks = local_marks(role, r)
        kinds = {q["kind"] for q in marks}
        if not ("ridge" in kinds and kinds & {"hip", "valley"}):
            continue
        file = local.WORK / "chips" / (r["id"] + ".png")
        if digest(file) != r["chipSha256"]:
            raise ValueError("Native training photograph has changed")
        with Image.open(file) as im:
            v = RoofImage(im, Polygon(r["rings"][0], r["rings"][1:]), r["g"])
        x = model.design(v)
        if x is not None:
            out.append((r["id"], [x], 1, "valley" in kinds))
    return out


def run():
    WORK.mkdir(exist_ok=True, parents=True)
    parts = splits()
    collected = {}
    for part in ("train", "calibration"):
        with ProcessPoolExecutor(6) as pool:
            collected[part] = list(pool.map(sample, parts[part], chunksize=8))
    local_rows = native_examples()
    rows = collected["train"] + local_rows
    x, y, weight = [], [], []
    local_ids = {s[0] for s in local_rows}
    for uid, views, target, junction in rows:
        for v in views:
            x.append(v)
            y.append(target)
            weight.append((3 if junction else 1) * (3 if uid in local_ids else 1) / len(views))
    forest = ExtraTreesRegressor(
        n_estimators=72,
        max_depth=16,
        min_samples_leaf=3,
        max_features=0.7,
        n_jobs=6,
        random_state=461,
    )
    forest.fit(np.asarray(x), np.asarray(y), sample_weight=weight)
    head = arrays(forest)
    np.testing.assert_allclose(estimates(x[:24], head).ravel(), forest.predict(x[:24]), atol=1e-6)
    dest = model.MODEL.with_suffix(".npz")
    np.savez_compressed(dest, **head)
    checks = [
        [uid, float(estimates(views, head).mean()), y, bool(junction)]
        for uid, views, y, junction in collected["calibration"]
        if views
    ]
    # Allow at most one in forty calibration roofs without surveyed folds to
    # reach the (independent) crease-location check. No test cases choose a cut.
    negatives = [s for _, s, y, _ in checks if not y]
    cut = float(np.quantile(negatives, 0.975, method="higher"))
    inspect = float(
        np.quantile([s for _, s, _, junction in checks if junction], 0.02, method="lower")
    )
    card = dict(
        version=model.VERSION,
        sha256=digest(dest),
        cut=cut,
        inspectCut=inspect,
        trainRoofs=len(collected["train"]),
        nativeRoofs=len(local_rows),
        intersectingTrainingRoofs=sum(int(r[3]) for r in rows),
        calibrationRoofs=len(checks),
        calibrationNegatives=len(negatives),
        calibrationNegativePass=sum(s >= cut for s in negatives),
        calibrationJunctions=sum(j for _, _, _, j in checks),
        calibrationJunctionPass=sum(j and s >= cut for _, s, _, j in checks),
        fitManifest=digest(CORPUS / "train.jsonl"),
        calibrationManifest=digest(CORPUS / "calibration.jsonl"),
    )
    model.MODEL.with_suffix(".json").write_text(json.dumps(card, indent=2) + "\n")
    (WORK / "routing-calibration.json").write_text(json.dumps(checks))
    print(json.dumps(card), flush=True)


if __name__ == "__main__":
    run()
