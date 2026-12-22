"""Learn which physically drawable branches match a surveyed valley, including hard negative crests."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from sklearn.ensemble import ExtraTreesRegressor

from .. import native_valley_model as model
from ..scene_training import atomic_json
from . import fit_aerial_valleys as prior
from . import native_valley_roster as geo
from . import train_aerial_roof_slopes as slopes
from .prepare_parallel_folds import saved
from .roof_face_labels import swiss_lines
from .train_fold_retrace import save_arrays
from .train_valley_branches import matching
from .train_valley_junctions import registered_roofs

WORK, OUT = geo.WORK, geo.OUT


def banks():
    normals = json.loads((geo.earlier.ROOT / "slope-training.json").read_bytes())
    allowed = set(normals["trainingIds"]) - set(
        json.loads((prior.OUT / "training.json").read_bytes())["trainingIds"]
    )
    pos = []
    neg = []
    for key in sorted(slopes.sources()):
        with np.load(slopes.WORK / (key + ".npz"), allow_pickle=False) as z:
            for uid, n in zip(z["ids"], z["marks"], strict=True):
                if uid in allowed:
                    (pos if n else neg).append((key, str(uid)))

    def pick(rows, n):
        return sorted(
            rows, key=lambda r: hashlib.sha256(("native-feasible/" + r[1]).encode()).digest()
        )[:n]

    choices = pick(pos, 165) + pick(neg, 65)
    return {key: {u for k, u in choices if k == key} for key in sorted({k for k, _ in choices})}


def sample(uid, im, roof, g, graph, refs):
    rows, form, weak, native, prior_scores = model.prepare(im, roof, g, graph)
    if not rows:
        return [], [], 0
    x = model.evidence(rows, form, native, prior_scores)
    pts = np.asarray([r["points"] for r in rows]) * g
    valleys = np.asarray(refs["valley"]).reshape(-1, 2, 2) * g
    crests = np.asarray(refs["ridge"] + refs["hip"]).reshape(-1, 2, 2) * g
    hits = matching(valleys, pts)
    other = matching(crests, pts)
    joint = np.flatnonzero(hits.any(0))
    neg = np.flatnonzero(~hits.any(0))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "big"))
    hard = neg[np.argsort(-(native[neg, 1] + prior_scores[neg]), kind="stable")[:32]]
    choices = np.unique(np.r_[joint, hard, rng.choice(neg, min(32, len(neg)), replace=False)])
    matrix = []
    ys = []
    reachable = set()
    clean = {**graph, "lines": [q for q in graph["lines"] if q["id"] not in weak]}
    for i in choices:
        row = rows[i]
        if row["uid"]:
            continue
        after = model.base.geometry.attach(clean, row, roof, g, 0.5)
        if after is None or not model.base.previous.previous.valid(after, roof, g):
            continue
        idx = np.flatnonzero(hits[:, i])
        reachable.update(idx.tolist())
        full = 0.0
        if len(idx):
            err = min(
                min(np.linalg.norm(v - p, axis=1).max() for p in (pts[i], pts[i, ::-1]))
                for v in valleys[idx]
            )
            full = float(np.exp(-0.5 * (err / 0.88) ** 2))
        matrix.append(x[i])
        ys.append([float(len(idx) > 0), full, float(other[:, i].any())])
    return matrix, ys, len(reachable)


def jobs():
    return [("prior", j) for j in prior.PARTS() if j[0] != "calibration"] + [
        ("extra", k) for k in banks()
    ]


def file(job):
    mode, k = job
    label = k if mode == "extra" else f"{k[0]}-{k[1]}-{k[2]}"
    return WORK / ("rank-" + label + ".npz")


def packet(job):
    mode, k = job
    x = []
    y = []
    ids = []
    reach = 0
    marks = 0

    def add(uid, im, roof, g, graph, refs):
        nonlocal reach, marks
        matrix, labels, n = sample(uid, im, roof, g, graph, refs)
        x.extend(matrix)
        y.extend(labels)
        ids.append(uid)
        reach += n
        marks += len(refs["valley"])

    if mode == "prior":
        for r in saved(prior.path(k))["rows"]:
            with Image.open(prior.PHOTO / (r["id"] + ".png")) as im:
                add(
                    r["id"],
                    im,
                    Polygon(r["ring"], r["holes"]),
                    r["g"],
                    r["graph"],
                    {"valley": r["ref"], **r["crests"]},
                )
    else:
        chosen = banks()[k]
        folder, spec = slopes.sources()[k]
        for uid, im, roof, g, shift, tri in registered_roofs(folder, k, spec):
            if uid not in chosen:
                continue
            add(
                uid,
                im,
                roof,
                g,
                model.base.previous.predict(im, roof, g),
                swiss_lines(tri, g, shift),
            )
        if set(ids) != chosen:
            raise ValueError("Missing registered fit roof")
    save_arrays(
        file(job),
        x=np.array(x),
        y=np.array(y).reshape(-1, 3),
        ids=np.array(ids),
        reach=reach,
        marks=marks,
    )
    print(
        mode,
        k if mode == "extra" else k[:3],
        len(ids),
        int(np.asarray(y).reshape(-1, 3)[:, 0].sum()),
        reach,
        flush=True,
    )


def fit():
    packets = [np.load(file(j), allow_pickle=False) for j in jobs()]
    try:
        x = np.concatenate([z["x"] for z in packets if len(z["x"])])
        y = np.concatenate([z["y"] for z in packets])
        ids = [uid for z in packets for uid in z["ids"].tolist()]
        reach, sum_marks = (
            sum(int(z["reach"]) for z in packets),
            sum(int(z["marks"]) for z in packets),
        )
    finally:
        for z in packets:
            z.close()
    held = set(json.loads((prior.OUT / "training.json").read_bytes())["calibrationIds"])
    held.update(r["id"] for r in saved(geo.earlier.ROOT / "drawings.json.gz"))
    held.update(r["id"] for rows in saved(OUT / "footprints.json.gz").values() for r in rows)
    if len(ids) != len(set(ids)) or set(ids) & held:
        raise ValueError("Duplicate or test roof during line selection fit")
    weights = np.where(y[:, 0] > 0, 8, np.where(y[:, 2] > 0, 1.45, 1))
    forest = ExtraTreesRegressor(
        n_estimators=128,
        max_depth=14,
        min_samples_leaf=5,
        max_features=0.70,
        random_state=4962,
        n_jobs=4,
    )
    forest.fit(x, y, sample_weight=weights)
    head = prior.old.prep.arrays(forest)
    np.testing.assert_allclose(
        model.base.estimate(x[::32], head), forest.predict(x[::32]), atol=1e-8
    )
    save_arrays(model.WEIGHTS, **head)
    atomic_json(
        OUT / "selection-training.json",
        dict(
            trainingIds=ids,
            surveyedValleys=sum_marks,
            reachable=reach,
            rows=len(y),
            positiveRows=int(y[:, 0].sum()),
            source=model.DIGEST(__file__),
            weights=model.DIGEST(model.WEIGHTS),
        ),
    )
    print(
        "Fit",
        len(ids),
        "roofs",
        len(x),
        "drawable examples",
        int(y[:, 0].sum()),
        "positives",
        reach,
        "reachable marks of",
        sum_marks,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("data", "weights"))
    if p.parse_args().stage == "data":
        with ProcessPoolExecutor(5, initializer=prior.roster.base.data.init) as workers:
            list(workers.map(packet, jobs()))
    else:
        fit()
