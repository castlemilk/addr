"""Fit the measured face-intersection verifier on development roofs and freeze its threshold."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import measured_valley_branches as model
from ..scene_training import atomic_json
from . import fit_missing_valleys as fit
from . import laser_valley_data as data
from .prepare_parallel_folds import compressed, saved

OUT = data.OUT
TRAIN = ("scorer", "scorer-west")
EVAL = ("confirmation", "fresh", data.AREA)
DIGEST = model.raw.edge.digest


def paths(area, t):
    root = data.WORK / "branches"
    return root / (area + "-" + t + ".json.gz"), root / (area + "-" + t + ".npz")


def prepare(job):
    area, t = job
    sources = json.loads(data.DSM.read_bytes())["tiles"]
    height_file = data.WORK / "heights" / (t + ".tif")
    if DIGEST(height_file) != sources[t]["sha256"]:
        raise ValueError("Elevations changed")
    with rasterio.open(height_file) as ds:
        z = ds.read(1, masked=True).filled(np.nan)
        cell = ds.res[0]
    frame = data.data.base(area, t)
    truth = (
        {u: vals for u, _, _, _, vals in data.data.references(area, t)}
        if area in (*TRAIN, "calibration")
        else {}
    )
    rows = []
    xs = []
    ys = []
    ties = data.footprint_ties(area, t)
    for uid, im, roof, g in data.frames(area, t):
        b = frame[uid]
        if data.data.old.run.batch.fingerprint(im, roof, g) != b["input"]:
            raise ValueError("Photograph frame changed")
        origin = data.grid_origin(ties[uid], roof, g, cell)
        opts, x = model.features(z, roof, g, origin, cell, b["base"], b["candidates"])
        points = np.asarray([q["points"] for q in opts]).reshape(-1, 2, 2) * g
        row = dict(id=uid, input=b["input"], tile=t, area=area, g=g, options=opts)
        if truth:
            base = [
                (np.asarray(q["points"]) * g).tolist()
                for q in b["base"]["lines"]
                if q["kind"] == "valley"
            ]
            row.update(truth=truth[uid].tolist(), base=base)
            weight = fit.geometry.agreement(truth[uid], points).max(0, initial=0)
            target = np.stack([weight > 0, weight >= 0.9], axis=1)
            if area in TRAIN and len(truth[uid]):
                patch = model.roof_patch(z, roof, g, origin, cell)
                if patch is not None:
                    zz, mask, ref = patch
                    actual = truth[uid]
                    v = actual[:, 1] - actual[:, 0]
                    u = v / np.maximum(0.01, np.linalg.norm(v, axis=1, keepdims=True))
                    normal = np.stack([-u[:, 1], u[:, 0]], axis=1)[:, None]
                    examples = []
                    for off in (0, 0.18, -0.18, 0.72, -0.72, 1.35, -1.35):
                        for extent in (1, 0.68) if abs(off) < 0.25 else (1,):
                            mid = actual.mean(1, keepdims=True)
                            examples.extend(mid + (actual - mid) * extent + off * normal)
                    ex = np.asarray(examples)
                    agreement = fit.geometry.agreement(actual, ex).max(0)
                    feat = model.height_features(
                        zz, mask, (ex - ref * g) / cell, cell, np.ones(len(ex))
                    )
                    tx = np.stack([agreement > 0, agreement >= 0.9], 1)
                    # The same physical examples also teach the verifier of earlier aerial lines.
                    copy = feat.copy()
                    copy[:, 1] = 0
                    xs.extend([feat, copy])
                    ys.extend([tx, tx])
            ys.append(target)
        if len(x):
            xs.append(x)
        rows.append(row)
    p, n = paths(*job)
    p.parent.mkdir(parents=True, exist_ok=True)
    compressed(
        p,
        dict(
            code=DIGEST(model.__file__),
            registration=DIGEST(data.__file__),
            elevation=sources[t]["sha256"],
            roofs=rows,
        ),
    )
    np.savez_compressed(
        n,
        x=np.concatenate(xs) if xs else np.empty((0, 0), np.float32),
        y=np.concatenate(ys) if ys else np.empty((0, 2)),
    )
    print(
        "Measured branch proposals",
        job,
        len(rows),
        sum(len(q["options"]) for q in rows),
        flush=True,
    )


def read(area, t):
    p, n = paths(area, t)
    record = saved(p)
    if (
        record["code"] != DIGEST(model.__file__)
        or record["registration"] != DIGEST(data.__file__)
        or record["elevation"] != json.loads(data.DSM.read_bytes())["tiles"][t]["sha256"]
    ):
        raise ValueError("Measured proposals changed")
    with np.load(n) as f:
        return record["roofs"], f["x"], f["y"]


def train():
    xs = []
    ys = []
    ids = []
    for area in TRAIN:
        for job in data.jobs(area):
            rows, x, y = read(*job)
            xs.append(x)
            ys.append(y)
            ids.extend(r["id"] for r in rows)
    if len(ids) != len(set(ids)) or set(ids) != set(
        json.loads((data.roster.OUT / "ranker-fit.json").read_bytes())["trainingIds"]
    ):
        raise ValueError("Training roofs differ from the disjoint development roster")
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    weights = {}
    for j, k in enumerate(("match", "full")):
        target = y[:, j].astype(bool)
        weight = np.where(target, np.sqrt((~target).sum() / target.sum()), 1)
        clf = HistGradientBoostingClassifier(
            max_iter=145,
            max_leaf_nodes=13,
            max_depth=5,
            min_samples_leaf=17,
            learning_rate=0.061,
            l2_regularization=7,
            early_stopping=False,
            random_state=3741 + j,
        )
        with threadpool_limits(limits=4):
            clf.fit(x, target, sample_weight=weight)
            head = fit.export(clf)
            if not np.allclose(
                clf.predict_proba(x[::37])[:, 1], model.raw.edge.probabilities(x[::37], head)
            ):
                raise ValueError("Export differs from fitted model")
        weights.update({k + "_" + name: v for name, v in head.items()})
    fit.save_arrays(model.WEIGHTS, **weights)
    atomic_json(
        OUT / "fit.json",
        dict(
            roofs=len(ids),
            ids=sorted(ids),
            options=len(x),
            positives=y.sum(0).tolist(),
            weights=DIGEST(model.WEIGHTS),
            code=DIGEST(model.__file__),
            trainingCode=DIGEST(__file__),
        ),
    )
    print("Fitted", len(ids), len(x), y.sum(0), flush=True)


def calibrate():
    fit_record = json.loads((OUT / "fit.json").read_bytes())
    with np.load(model.WEIGHTS) as f:
        w = dict(f)
    inputs = []
    ids = []
    for job in data.jobs("calibration"):
        rows, x, _ = read(*job)
        score = model.probabilities(x, w)
        per = np.split(score, np.cumsum([len(r["options"]) for r in rows])[:-1])
        inputs.extend(
            (r, s, fit.measure(r["truth"], r["base"])) for r, s in zip(rows, per, strict=True)
        )
        ids.extend(r["id"] for r in rows)
    if len(ids) != len(set(ids)) or set(ids) & set(fit_record["ids"]):
        raise ValueError("Calibration roofs were used for fitting")
    trials = []
    prev = {}
    for th in np.arange(0.05, 0.971, 0.025):
        vals = []
        for i, (r, score, base) in enumerate(inputs):
            sel = tuple(model.raw.select(r["options"], score, r["g"], th, 10))
            if not sel:
                continue
            if (i, sel) not in prev:
                pts = (np.asarray([r["options"][j]["points"] for j in sel]) * r["g"]).tolist()
                prev[i, sel] = fit.geometry.metric.delta(
                    base, fit.measure(r["truth"], r["base"] + pts)
                )
            vals.append(prev[i, sel])
        hits, fp, full, ends, length, extra, loss = sum(vals, np.zeros(7))
        trials.append(
            dict(
                threshold=round(float(th), 4),
                hits=int(hits),
                false=int(fp),
                full=int(full),
                coveredM=round(float(length), 2),
                lost=int(loss),
            )
        )
    # Select on the separate development area. Seek meaningful recovery before comparing
    # the false-line cost of thresholds that cover comparable numbers of marked branches.
    acceptable = [q for q in trials if q["hits"] >= 2 and not q["lost"]]
    if not acceptable:
        raise ValueError("No measured detector operating point recovered two validation marks")
    peak = max(q["hits"] for q in acceptable)
    candidates = [q for q in acceptable if q["hits"] >= max(2, 0.33 * peak)]
    budget = min(
        k
        for k in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 10000.0)
        if any(q["false"] <= k * q["hits"] for q in candidates)
    )
    best = max(
        (q for q in candidates if q["false"] <= budget * q["hits"]),
        key=lambda q: (
            q["hits"] + 0.8 * q["full"] + 0.095 * q["coveredM"] - 0.68 * q["false"],
            q["threshold"],
        ),
    )
    cfg = dict(
        version=model.VERSION,
        parent=DIGEST(model.raw.previous.CARD),
        code=DIGEST(model.__file__),
        weights=DIGEST(model.WEIGHTS),
        limit=10,
        threshold=best["threshold"],
    )
    atomic_json(model.CARD, cfg)
    atomic_json(
        OUT / "calibration.json",
        dict(
            roofs=len(ids), ids=sorted(ids), selected=best, trials=trials, card=DIGEST(model.CARD)
        ),
    )
    print("Calibrated", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "train", "calibrate"))
    p.add_argument("--areas", nargs="+", default=[*TRAIN, "calibration", *EVAL])
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if (OUT / "drawing-seal.json").exists():
        raise ValueError("This model has a sealed test")
    if a.stage == "prepare":
        with ProcessPoolExecutor(a.workers, initializer=data.data.old.run.train.dev.init) as pool:
            list(pool.map(prepare, [j for area in a.areas for j in data.jobs(area)]))
    elif a.stage == "train":
        train()
    else:
        calibrate()
