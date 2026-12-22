"""Train paired side wings from other tiles. The baseline sees the same candidates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_layer_evidence as core
from .. import roof_side_pitches as parent
from . import train_joint_pitches as earlier
from . import train_pitch_meetings as data
from .layered_pitch_sources import OUT, WORK, digest, read, write

MODEL = parent.MODEL.with_name("layered-pitches-v1")
BANK = WORK / "examples"


def observe(row, meta):
    rgb = data.image(row)
    g = row["metresPerPixel"]
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    reg = core.geo.image.edge.planes.registration.locate(rgb, roof, g)
    return core.geo.image.context(
        rgb, roof, g, np.array(reg["offset"] if reg else [0.0, 0.0]), meta["family"] == "mixed"
    )


def extract(job):
    row, meta = job
    ctx = observe(row, meta)
    options = core.bank(ctx)
    if not options:
        return
    uid = row["id"]
    path = BANK / (uid + ".npz")
    refs = data.survey_lines(row, "valley")
    crests = data.survey_lines(row, "ridge")
    bodies = np.vstack([np.repeat(w.front[None], len(q), axis=0) for w, q, _, _ in options])
    options = (
        np.vstack([q for w, q, _, _ in options]),
        np.vstack([x for _, _, x, _ in options]),
        np.vstack([y for _, _, _, y in options]),
    )
    q, x, y = options
    paths = q[:, [0, 1, 0, 2]].reshape(-1, 2, 2)
    matches = data.reference_pairs(paths, refs)
    targets = matches.any(1).reshape(-1, 2)
    good = targets.all(1)
    if len(refs):
        good &= matches.reshape(len(q), 2, -1).any(1).sum(1) >= 2
    hits = data.reference_pairs(np.stack([q[:, 0], bodies], 1), crests).any(1)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid features")
    data.write_atomic_npz(path, dict(q=q, x=x, y=y, good=good, one=targets.any(1), crest=hits))
    return dict(
        id=uid,
        tile=row["spatialGroup"],
        family=meta["family"],
        examples=len(q),
        positives=int(good.sum()),
        one=int(targets.any(1).sum()),
        sha=digest(path),
    )


def index():
    BANK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = earlier.WORK / "examples/index.json"
    if digest(path) != parent.parent.joint.weights()[0]["index"]:
        raise ValueError("Changed splits")
    base = read(path)
    result = dict(source=digest(path), features=digest(Path(core.__file__)))
    with ProcessPoolExecutor(4, initializer=data.initialise_runtime) as pool:
        for split, rows in zip(("train", "calibration"), data.groups(), strict=True):
            meta = {r["id"]: r for r in base[split]["records"]}
            batch = []
            jobs = [(r, meta[r["id"]]) for r in rows if r["id"] in meta]
            for i, r in enumerate(pool.map(extract, jobs, chunksize=5), 1):
                if r:
                    batch.append(r)
                if i % 200 == 0:
                    print(
                        split,
                        i,
                        len(batch),
                        sum(r["examples"] for r in batch),
                        sum(r["positives"] > 0 for r in batch),
                        flush=True,
                    )
            result[split] = batch
    if result["features"] != digest(Path(core.__file__)):
        raise ValueError("Changed features")
    write(BANK / "index.json", result)


def fit():
    src = BANK / "index.json"
    meta = read(src)
    if meta["features"] != digest(Path(core.__file__)):
        raise ValueError("Stale features")
    batches = []
    for row in meta["train"]:
        path = BANK / (row["id"] + ".npz")
        if digest(path) != row["sha"]:
            raise ValueError("Changed fit data")
        with np.load(path, allow_pickle=False) as r:
            batches.append(dict(r))
    x = np.vstack([b["x"] for b in batches])
    y = np.vstack([b["y"] for b in batches])
    truth = np.concatenate([b["good"] for b in batches])
    crest = np.concatenate([b["crest"] for b in batches])
    one = np.concatenate([b["one"] for b in batches])
    cost = np.where(truth, 5.0 + 2 * crest, 1.0 + 1.25 * one)
    weights = {}
    for key, features in (("native", x), ("detail", np.column_stack([x, y]))):
        tree = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=13,
            max_depth=5,
            min_samples_leaf=22,
            l2_regularization=2.7,
            learning_rate=0.075,
            random_state=210,
            early_stopping=False,
        )
        tree.fit(features, truth, sample_weight=cost)
        w = data.export(tree)
        np.testing.assert_allclose(
            parent.base.planes.parent.parent.parent.probability(features[::17], w),
            tree.predict_proba(features[::17])[:, 1],
            atol=1e-6,
        )
        weights.update({key + "_" + k: v for k, v in w.items()})
    path = MODEL.with_suffix(".npz")
    data.write_atomic_npz(path, weights)
    card = dict(
        version=MODEL.name,
        sha256=digest(path),
        parent=digest(parent.MODEL.with_suffix(".json")),
        index=digest(src),
        features=meta["features"],
        baseColumns=x.shape[1],
        extraColumns=y.shape[1],
    )
    for role in ["train", "calibration"]:
        records = meta[role]
        card[role] = dict(
            tiles=sorted({r["tile"] for r in records}),
            roofs=len(records),
            pitched=sum(r["family"] == "pitched" for r in records),
            positiveRoofs=sum(r["positives"] > 0 for r in records),
            examples=sum(r["examples"] for r in records),
            positive=sum(r["positives"] for r in records),
        )
    print(card, flush=True)
    write(OUT / "trained.json", card)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["index", "fit", "all"])
    action = p.parse_args().action
    if action != "fit":
        index()
    if action != "index":
        fit()
