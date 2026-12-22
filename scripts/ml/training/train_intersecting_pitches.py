"""Fit and calibrate aerial valley decisions on roofs disjoint from the two evaluation sets."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..intersecting_pitch_evidence import sample
from .terrace_rim_learning import photographed, reference_pairs

CORPUS = Path("data/training/roof-surfaces/c4bb1dc7b0c99fad")
WORK = Path(".run/intersecting-pitch-valleys")
FEATURES = WORK / "junction-features"
MODEL = Path("scripts/ml/data/fold-model/intersecting-pitch-valleys-v1")


def rows(part):
    with (CORPUS / (part + ".jsonl")).open() as f:
        return list(map(json.loads, f))


def footprints(group):
    return [
        {r["id"] for r in group},
        {r["spatialGroup"] for r in group},
        {v["sha256"] for r in group for v in (r["image"], r.get("registeredPhoto")) if v},
    ]


def splits():
    groups = {p: rows(p) for p in ("train", "calibration", "test", "human-evaluation")}
    dev = [footprints(groups[k]) for k in ("train", "calibration")]
    evaluation = footprints(groups["test"] + groups["human-evaluation"])
    if any(
        x & y
        for a, b in ((dev[0], dev[1]), (dev[0], evaluation), (dev[1], evaluation))
        for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("Training, calibration or evaluation overlap by roof, tile or photograph")
    return groups


def extract(task):
    cv2.setNumThreads(1)
    part, row = task
    dest = FEATURES / part / (row["id"] + ".npz")
    if dest.is_file():
        return
    roof, g, _, _, views = photographed(row)
    ref = np.array([q["points"] for q in row["internalLines"] if q["kind"] == "valley"]).reshape(
        -1, 2, 2
    )
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:8], "little")
    )
    extra = []
    if part == "train":
        for q in row["internalLines"]:
            pts = np.asarray(q["points"], float)
            if pts.shape != (2, 2):
                continue
            extra.append(pts)
            if q["kind"] == "valley" and np.linalg.norm(pts[1] - pts[0]) * g > 0.55:
                extra.extend(pts + rng.normal(0, 0.16 / g, (5, 2, 2)))
    paths, x = sample(roof, g, views, extra=extra)
    match = reference_pairs(paths * g, ref * g)
    if len(paths):
        y = match.any(1)
        if part == "train":
            pos = np.flatnonzero(y)
            neg = np.flatnonzero(~y)
            # The nearest corners and distinctly photographed creases are the hard negatives.
            hard = neg[(x[neg, 5] < 0.6) | (x[neg, 44] > 0.5)]

            def take(indices, n):
                return rng.choice(indices, min(len(indices), n), replace=False)

            keep = np.unique(np.r_[take(pos, 150), take(neg, 36), take(hard, 48)])
            x, y = x[keep], y[keep]
            np.savez_compressed(dest, x=x, y=y)
            return
    if part == "train":
        np.savez_compressed(dest, x=x, y=np.zeros(0, bool))
    else:
        np.savez_compressed(dest, x=x, p=paths * g, matches=match, ref=ref * g)


def collect():
    groups = splits()
    for part in ("train", "calibration"):
        (FEATURES / part).mkdir(parents=True, exist_ok=True)
        population = groups[part]
        with ProcessPoolExecutor(6) as pool:
            for i, _ in enumerate(
                pool.map(extract, [(part, r) for r in population], chunksize=2), 1
            ):
                if i % 200 == 0:
                    print(part, i, flush=True)
        print("complete", part, len(population), flush=True)


def local_training():
    from PIL import Image
    from shapely.geometry import Polygon

    from ..roof_terrace_evidence import RoofImage
    from . import mooroolbark_vicmap_corpus as local
    from .train_vicmap_long_folds import enrollment, local_marks

    population = enrollment()["fit"]
    examples = []
    for role, row in population:
        path = local.WORK / "chips" / (row["id"] + ".png")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["chipSha256"]:
            raise ValueError("Local training chip changed")
        with Image.open(path) as im:
            roof, g = Polygon(row["rings"][0], row["rings"][1:]), row["g"]
            view = RoofImage(im, roof, g)
        labels = local_marks(role, row)
        if not labels:
            continue
        rng = np.random.default_rng(int(row["pfi"]))
        extra = [
            p
            for q in labels
            for p in (np.asarray(q["points"]) + rng.normal(0, 0.14 / g, (8, 2, 2)))
        ]
        p, x = sample(roof, g, [view], extra=extra)
        ref = np.array([q["points"] for q in labels]) * g
        match = reference_pairs(p * g, ref)
        positive = np.array([q["kind"] == "valley" for q in labels])
        # Unmarked areas of partial AI traces have unknown labels.
        y = match[:, positive].any(1)
        use = y | match[:, ~positive].any(1)
        examples.append((x[use], y[use]))
    return examples


def fit():
    from sklearn.ensemble import ExtraTreesRegressor

    from ..roof_shape_model import estimates
    from .fit_roof_shapes import arrays

    group = splits()["train"]
    xs, ys = [], []
    for r in group:
        with np.load(FEATURES / "train" / (r["id"] + ".npz")) as z:
            if len(z["y"]):
                xs.append(z["x"])
                ys.append(z["y"])
    local = local_training()
    w = np.r_[np.ones(sum(map(len, ys))), np.full(sum(len(y) for _, y in local), 2.0)]
    x, y = np.vstack(xs + [x for x, _ in local]), np.concatenate(ys + [y for _, y in local])
    forest = ExtraTreesRegressor(
        n_estimators=72,
        min_samples_leaf=4,
        max_depth=19,
        max_features=0.75,
        random_state=391,
        n_jobs=5,
    )
    forest.fit(x, y.astype(float), sample_weight=w)
    head = arrays(forest)
    np.testing.assert_allclose(estimates(x[:128], head).ravel(), forest.predict(x[:128]), atol=1e-6)
    np.savez_compressed(MODEL.with_suffix(".npz"), **head)
    print("fit", len(group), "roofs", len(y), "lines", int(y.sum()), "positive", flush=True)


def parent_ids():
    return [
        r
        for r in splits()["calibration"]
        if any(q["kind"] == "valley" for q in r["internalLines"])
        or int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) % 6 == 0
    ]


def parent(row):
    from .. import roof_cover_registration, roof_form_router
    from .roof_cover_drawings import pitched_input

    cv2.setNumThreads(1)
    dest = WORK / "calibration-graphs" / (row["id"] + ".json")
    if dest.is_file():
        return
    roof, g, im, opts, _ = photographed(row)

    def pitched():
        args = {"g": g, "photo": row["image"]["sha256"], **row["eave"]}
        return roof_cover_registration.resolve(
            im, roof, g, pitched_input(args, im, roof), optics=opts
        )

    graph = roof_form_router.draw(im, roof, g, pitched, optics=opts, include_intersections=False)
    dest.write_text(json.dumps(graph, separators=(",", ":")) + "\n")


def parents():
    (WORK / "calibration-graphs").mkdir(parents=True, exist_ok=True)
    selection = parent_ids()
    with ProcessPoolExecutor(7) as pool:
        for i, _ in enumerate(pool.map(parent, selection), 1):
            if i % 50 == 0:
                print("calibration parents", i, "/", len(selection), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["collect", "fit", "parents"])
    args = parser.parse_args()
    {"collect": collect, "fit": fit, "parents": parents}[args.stage]()
