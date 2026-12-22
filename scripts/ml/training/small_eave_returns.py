"""Fit the aerial eave head on human training roofs; freeze separate predictions before scoring."""

import argparse
import hashlib
import json
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely import contains_xy
from shapely.affinity import scale as resize_polygon
from shapely.geometry import Polygon

from .. import small_roof_elbows as model
from ..harnessing import cases

OUT = Path("docs/mooroolbark-residential/small-eave-returns")
WORK = Path(".run/roof-small-elbows")
DATA = (Path("data/harness/cases"), Path("data/harness/cases-fieldwork"))
PICTURED = "a1622e674e939083"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shell(obj):
    return Polygon(obj["ring"], obj.get("holes", []))


def records(split):
    for dataset in DATA:
        for key, meta in sorted(cases.load_index(dataset).items()):
            if (meta["split"], meta["kind"], meta["task"]) != (split, "building", "outline"):
                continue
            case = cases.load_case(dataset, key)
            if case["object_id"] != PICTURED:
                yield dataset, key, case


def reference(dataset, key, case):
    ref = cases.load_heldout(dataset, key) or {}
    origin = ref.get("reference_origin")
    if not origin and case.get("fieldwork", {}).get("rings_verified"):
        origin = cases.FIELDWORK_OUTLINE_ORIGINS.get(ref.get("human_status"))
    if origin in ("human", "human-edited") and ref.get("boundary_reference", True):
        poly = shell(ref["reference_outline_pixels"])
        if isinstance(poly, Polygon) and poly.is_valid and not poly.is_empty:
            return poly
    return None


def split_identities(split):
    return {(c["image_sha256"], c["object_id"], c["scene_id"]) for _, _, c in records(split)}


def overlaps(case, identities):
    return any(
        a == case["image_sha256"] or b == case["object_id"] or c == case["scene_id"]
        for a, b, c in identities
    )


def train():
    # Never fit on a scene, identical source aerial or object represented in either scoring split.
    excluded = split_identities("val") | split_identities("test")
    design, target, training = [], [], []
    seen = set()
    for dataset, key, case in records("train"):
        ident = case["scene_id"], case["object_id"]
        if ident in seen or overlaps(case, excluded):
            continue
        truth = reference(dataset, key, case)
        if truth is None:
            continue
        path = dataset / key / "source" / case["image"]
        assert digest(path) == case["image_sha256"]
        g = case["pixel_size_m"]
        source = shell(case["start_outline_pixels"])
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
        pixels = views = 0
        with Image.open(path) as im:
            for target_g in (g, max(g, 0.13), max(g, 0.236)):
                factor = g / target_g
                w, h = (max(2, round(n * factor)) for n in im.size)
                photo = im.resize((w, h), Image.Resampling.BOX) if (w, h) != im.size else im

                resized = partial(
                    resize_polygon, xfact=w / im.width, yfact=h / im.height, origin=(0, 0)
                )

                ref = resized(truth)
                # Real detector errors plus clipped eave corners and competing fascia edges.
                # Only training references enter these augmentations.
                shapes = [
                    source,
                    truth.simplify(0.85 / g),
                    truth.buffer(1.12 / g, join_style="mitre").simplify(0.65 / g),
                    truth.buffer(-0.82 / g, join_style="mitre").simplify(0.65 / g),
                ]
                for shape in shapes:
                    if not isinstance(shape, Polygon) or shape.is_empty:
                        continue
                    f = model.frame(photo, resized(shape), target_g)
                    if f is None:
                        continue
                    mask, x = model.features(f)
                    pts = f["xy"][mask]
                    y = contains_xy(ref, pts[:, 0], pts[:, 1]).astype(np.int32)
                    if len(np.unique(y)) != 2:
                        continue
                    idx = rng.choice(len(y), min(2200, len(y)), replace=False)
                    design.append(x[idx])
                    target.append(y[idx])
                    pixels += len(idx)
                    views += 1
        if not pixels:
            continue
        training.append(
            dict(
                case=key,
                scene=ident[0],
                object=ident[1],
                image=case["image_sha256"],
                pixels=pixels,
                trainingViews=views,
            )
        )
        seen.add(ident)
    from sklearn.ensemble import HistGradientBoostingClassifier

    depth = 5
    tree = HistGradientBoostingClassifier(
        max_depth=depth,
        max_leaf_nodes=20,
        max_iter=65,
        l2_regularization=2.0,
        min_samples_leaf=50,
        early_stopping=False,
        learning_rate=0.09,
        random_state=4289,
    )
    x, y = np.concatenate(design), np.concatenate(target)
    tree.fit(x, y)
    # Export numerical splits only. The prediction service can run without sklearn.
    nodes = [estimators[0].nodes for estimators in tree._predictors]
    arrays = {}
    for key, field, dtype in (
        ("feature", "feature_idx", int),
        ("threshold", "num_threshold", float),
        ("left", "left", int),
        ("right", "right", int),
        ("value", "value", float),
    ):
        table = np.zeros((len(nodes), max(map(len, nodes))), dtype=dtype)
        for i, n in enumerate(nodes):
            vals = n[field].copy()
            if key in ("left", "right"):
                leaf = n["is_leaf"].astype(bool)
                vals[leaf] = np.flatnonzero(leaf)
            table[i, : len(n)] = vals
        arrays[key] = table
    arrays.update(depth=np.array(depth), bias=tree._baseline_prediction.flatten()[0])
    pred = model.probabilities(x[::31], arrays)
    np.testing.assert_allclose(pred, tree.predict_proba(x[::31])[:, 1], atol=1e-7)
    np.savez_compressed(model.WEIGHTS, **arrays)
    write(
        model.WEIGHTS.with_suffix(".json"),
        dict(
            version=model.VERSION,
            weightsSha256=digest(model.WEIGHTS),
            trainingRoofs=len(training),
            trainingPixels=sum(map(len, target)),
        ),
    )
    write(
        OUT / "training.json",
        dict(roofs=training, weights=digest(model.WEIGHTS), pixelCount=sum(map(len, target))),
    )
    print("trained", len(training), sum(map(len, target)), flush=True)


def corners(poly, g):
    return model.small_corners(poly, g)


def metric(truth, pred, g):
    a, b = corners(truth, g), corners(pred, g)
    dist = np.linalg.norm(a[:, None] - b[None], axis=2) * g
    # Maximize feasible pairs before using distance to break ties.
    i, j = linear_sum_assignment(np.where(dist <= 0.75, dist, 10000.0))
    hits = int(np.sum(dist[i, j] <= 0.75))
    return dict(
        iou=truth.intersection(pred).area / truth.union(pred).area,
        marked=len(a),
        drawn=len(b),
        hits=hits,
        misses=len(a) - hits,
        extras=len(b) - hits,
    )


def freeze(split, trial=False):
    rows = []
    for dataset, key, case in records(split):
        path = dataset / key / "source" / case["image"]
        assert digest(path) == case["image_sha256"]
        base = shell(case["start_outline_pixels"])
        if base.is_empty or not base.is_valid:
            continue
        with Image.open(path) as im:
            if trial:
                options = model.alternatives(im, base, case["pixel_size_m"])
            else:
                shape, audit = model.refine(im, base, case["pixel_size_m"])
                options = [(shape, audit)]
        rows.append(
            dict(
                folder=str(dataset),
                case=key,
                source=case["image_sha256"],
                scene=case["scene_id"],
                object=case["object_id"],
                options=[
                    dict(ring=list(poly.exterior.coords)[:-1], audit=log) for poly, log in options
                ],
            )
        )
    file = WORK / (split + ("-options" if trial else "-frozen") + ".json")
    doc = dict(engine=digest(Path(model.__file__)), weights=digest(model.WEIGHTS), rows=rows)
    if not trial and file.exists() and read(file) != json.loads(json.dumps(doc)):
        raise ValueError("A different set of predictions was already frozen")
    write(file, doc)
    return file


def grade(file):
    doc = read(file)
    rows = []
    seen = set()
    for row in doc["rows"]:
        dataset = Path(row["folder"])
        key = row["case"]
        case = cases.load_case(dataset, key)
        truth = reference(dataset, key, case)
        ident = case["scene_id"], case["object_id"]
        if truth is None or ident in seen:
            continue
        base = shell(case["start_outline_pixels"])
        g = case["pixel_size_m"]
        orig = metric(truth, base, g)
        result = []
        for opt in row["options"]:
            fit = Polygon(opt["ring"], base.interiors)
            result.append(dict(**metric(truth, fit, g), audit=opt["audit"]))
        rows.append(dict(case=key, scene=ident[0], object=ident[1], before=orig, options=result))
        seen.add(ident)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["train", "val", "test"])
    args = ap.parse_args()
    if args.stage == "train":
        train()
    else:
        path = freeze(args.stage, trial=args.stage == "val")
        scored = grade(path)
        write(WORK / (args.stage + "-outlines.json"), scored)
        print(len(scored), "independent human roofs", Counter(bool(r["options"]) for r in scored))
