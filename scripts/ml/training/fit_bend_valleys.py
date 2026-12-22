"""Fit a native-photo trough verifier using disjoint, registered survey buildings."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from PIL import Image
from shapely import affinity
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import roof_bend_valleys as model
from ..scene_training import atomic_json
from . import bend_valley_development as dev
from . import fit_bend_valley_shapes as shapes_model
from .fit_valley_edge_routes import agreement
from .train_fold_retrace import save_arrays
from .train_valley_branches import export


def sample(r):
    im = Image.open(dev.WORK / "training-photos" / (r["id"] + ".png")).convert("RGB")
    if model.DIGEST(dev.WORK / "training-photos" / (r["id"] + ".png")) != r["image"]:
        raise ValueError("Changed native photo")
    g = r["g"]
    origin = np.array(r["origin"])
    shapes = [Polygon(f["ring"], f["holes"]) for f in r["current"]["roofFaces"]]
    if not shapes:
        return []
    roof = shapely.union_all(shapes).buffer(0.002 / g).buffer(-0.002 / g)
    if roof.geom_type != "Polygon":
        roof = max(roof.geoms, key=lambda p: p.area)
    roof = affinity.translate(roof, -origin[0], -origin[1])
    field = model.parent.parent.plane.field_model.infer(im, roof, g)
    photo = model.ValleyPhoto(im, roof, g, field)
    refs = np.array(r["ref"]["valley"]).reshape(-1, 2, 2) - origin
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(r["id"].encode()).digest()[:8], "big")
    )
    samples = []
    shape_x = []
    for name in ("current", "early", "base"):
        shapes_x = model.shape_features(im, roof, g, field, r[name], origin)
        for i, q in enumerate(q for q in r[name]["lines"] if q["kind"] == "valley"):
            shape_x.append(shapes_x[i])
            p = np.array(q["points"]) - origin
            novel = (
                model.parent.aligned(p + origin, model.parent.points(r["base"], "valley"), g) < 0.68
            )
            samples.append((p, name + " new" if novel else name + " incumbent"))
    # Survey positives, neighbouring ridges/hips, and displaced or misdirected troughs
    # train the optical decision independently of which earlier detector produced a line.
    for p in refs:
        if np.linalg.norm(p[1] - p[0]) * g < 0.8:
            continue
        t, n = model.bend.axes(p)
        samples.extend(
            [
                (p, "survey"),
                (p + rng.normal(0, 0.12, (2, 2)) / g, "survey jitter"),
                (p + n * rng.choice([-1, 1]) * rng.uniform(0.65, 1.4) / g, "offset"),
                (p + np.array([n * rng.uniform(0.9, 1.8) / g, [0, 0]]), "wrong end"),
            ]
        )
    for name in ("ridge", "hip"):
        arr = r["ref"][name]
        for i in rng.choice(len(arr), min(4, len(arr)), replace=False):
            samples.append((np.array(arr[i]) - origin, name))
    if not samples:
        return []
    y = agreement(refs * g, np.array([s[0] for s in samples]) * g).max(0, initial=0) >= 0.5
    return [
        (photo.sample(p), int(target), source, shape_x[i] if i < len(shape_x) else np.zeros(39))
        for i, ((p, source), target) in enumerate(zip(samples, y, strict=True))
    ]


def fit():
    groups = dev.split()
    data = {}
    for k, rows in groups.items():
        dst = dev.WORK / f"valley-features-{k}.npz"
        signature = (
            model.DIGEST(__file__)
            + model.DIGEST(model.__file__)
            + model.DIGEST(model.bend.__file__)
        )
        if dst.exists():
            with np.load(dst) as f:
                if str(f["signature"]) == signature:
                    data[k] = dict(f)
                    continue
        with ProcessPoolExecutor(7, initializer=dev.roster.init) as pool:
            examples = [a for a in pool.map(sample, rows, chunksize=4)]
        flat = [s for batch in examples for s in batch]
        x, y, s, z = zip(*flat, strict=True)
        data[k] = dict(
            x=np.array(x).astype("f4"),
            y=np.array(y),
            source=np.array(s),
            shape=np.array(z).astype("f4"),
            signature=signature,
        )
        save_arrays(dst, **data[k])
        print(k, len(rows), len(flat), sum(y), flush=True)
    tr, va = data["train"], data["calibration"]
    weights = np.array(
        [
            3.0 if k.startswith("current") else 1.0 if k.startswith(("base", "early")) else 0.75
            for k in tr["source"]
        ]
    )
    head = HistGradientBoostingRegressor(
        max_leaf_nodes=11,
        max_iter=115,
        min_samples_leaf=25,
        learning_rate=0.06,
        l2_regularization=3,
        random_state=42,
        early_stopping=False,
    )
    with threadpool_limits(1):
        head.fit(tr["x"], tr["y"], sample_weight=weights)
        scores = head.predict(va["x"])
    shape_head, shape_stats = shapes_model.train()
    shape_prob = model.tree_scores(va["shape"], shape_head)
    gates = shapes_model.gate(scores, shape_prob, va["y"], va["source"])
    print("separate shape fit", shape_stats, "calibrated gates", gates, flush=True)
    audit = {}
    for name in (
        "current new",
        "current incumbent",
        "early new",
        "early incumbent",
        "base incumbent",
    ):
        mask = va["source"] == name
        truth = va["y"][mask].astype(bool)
        s = scores[mask]
        cut, geo = gates["restoredGate" if "new" in name else "incumbentGate"]
        keep = (s >= cut) | (shape_prob[mask] >= geo)
        audit[str(name)] = dict(
            n=int(mask.sum()),
            positives=int(truth.sum()),
            falseRemoved=int((~truth & ~keep).sum()),
            hitsLost=int((truth & ~keep).sum()),
        )
    print(
        "independent final drawings",
        {k: v for k, v in audit.items() if k.startswith("current")},
        flush=True,
    )
    policy = json.loads((dev.WORK / "bend-head.json").read_bytes())
    policy.update(gates)
    policy["drainJunction"], junctionCount = shapes_model.drainage_rule(groups["train"])
    print("Native drainage junctions", junctionCount, policy["drainJunction"], flush=True)
    with np.load(dev.WORK / "bend-head.npz") as bf:
        arrays = {"bend_" + k: v for k, v in bf.items()}
    arrays.update({"valley_" + k: v for k, v in export(head).items()})
    arrays.update({"shape_" + k: v for k, v in shape_head.items()})
    save_arrays(model.WEIGHTS, **arrays)
    atomic_json(model.CARD, dict(version=model.VERSION, policy=policy, sha256=model.identity()))
    training = dict(
        trainingIds=[r["id"] for r in groups["train"]],
        validationIds=[r["id"] for r in groups["calibration"]],
        surveyRows={k: len(v["x"]) for k, v in data.items()},
        valleyCalibration=audit,
        bendCalibration=policy,
        ridgeSamples={},
        surfaceTraining=shape_stats,
        drainageTraining=junctionCount,
    )
    for k in groups:
        with np.load(dev.WORK / f"bend-features-{k}.npz") as f:
            training["ridgeSamples"][k] = {
                str(s): int((f["kind"] == s).sum()) for s in np.unique(f["kind"])
            }
    atomic_json(dev.OUT / "training.json", training)


if __name__ == "__main__":
    fit()
