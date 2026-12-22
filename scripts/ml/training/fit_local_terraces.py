"""Fit aerial local-slope and step heads with surveyed targets on separate geographic tiles."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from .. import roof_local_terraces as model
from ..roof_terrace_evidence import RoofImage
from . import terrace_samples as data
from .local_terrace_trial import WORK
from .small_eave_returns import read, shell, write
from .swiss_valley_labels import roof_heights
from .terrace_step_reference import aligned_labels, surveyed_steps

PARTS = {
    "train": ("train", "steptrain", "annextrain"),
    "validation": ("validation", "stepvalidation", "annexvalidation", "calibrationextra"),
}


def roster(part):
    rows = {}
    for name in PARTS[part]:
        for f in sorted((data.WORK / name).glob("*/inputs.json")):
            for row in read(f):
                rows.setdefault(row["id"], (part, f.parent, row))
    return list(rows.values())


@lru_cache(maxsize=2)
def answers(folder):
    return read(folder / "answers.json")


def flat_flank(paths, tri, origin, g):
    """A surveyed near-level plane must occupy most stations on at least one side."""
    if not len(paths):
        return np.zeros(0, bool)
    p = (paths - origin) * [g, -g]
    d = p[:, 1] - p[:, 0]
    normal = d[:, ::-1] * [-1, 1] / np.linalg.norm(d, axis=1)[:, None]
    centres = p[:, :1] + np.linspace(0.13, 0.87, 7)[None, :, None] * d[:, None]
    xy = centres[:, :, None] + np.array([-0.62, 0.62])[None, None, :, None] * normal[:, None, None]
    z, grade = roof_heights(xy, tri)
    low = np.isfinite(z) & (np.linalg.norm(grade, axis=3) <= np.tan(np.deg2rad(6)))
    return low.mean(axis=1).max(axis=1) >= 5 / 7


def extract(job):
    part, folder, row = job
    cv2.setNumThreads(1)
    path = WORK / "features" / part / (row["id"] + ".npz")
    if path.exists():
        return
    im, peers = data.bank.aerial.photographs(folder, row)
    g, roof = row["g"], shell(row)
    rs = [RoofImage(p, roof, g) for p in [im, *peers]]
    p, s, x = model.observations(rs, roof, g)
    a = answers(folder)[row["id"]]
    tri, origin = np.asarray(a["mesh"]), np.asarray(a["pixelOrigin"])
    gold = surveyed_steps(tri, origin, g)
    level = flat_flank(p, tri, origin, g)
    y = aligned_labels(p, gold, g).astype(bool) if len(p) else np.array([], bool)
    meta = data.surface_label(tri)[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x=x if x is not None else np.empty((0, 0)),
        p=p * g,
        ref=gold * g,
        s=s,
        level=level,
        y=y,
        family=meta,
    )


def extract_all():
    train, val = roster("train"), roster("validation")
    if {r[2]["id"] for r in train} & {r[2]["id"] for r in val}:
        raise ValueError("Reused calibration roof")
    jobs = train + val
    with ProcessPoolExecutor(max_workers=7) as pool:
        for n, _ in enumerate(pool.map(extract, jobs, chunksize=5), 1):
            if n % 150 == 0:
                print(n, len(jobs), flush=True)


def exported(tree, name):
    # scikit-learn includes the learning rate in the leaf value.
    columns = {k: [] for k in ("feature", "threshold", "left", "right", "value")}
    roots, offset = [], 0
    for stage in tree._predictors:
        nodes = stage[0].nodes
        roots.append(offset)
        columns["feature"].append(np.where(nodes["is_leaf"], -1, nodes["feature_idx"].astype(int)))
        columns["threshold"].append(nodes["num_threshold"])
        columns["left"].append(nodes["left"] + offset)
        columns["right"].append(nodes["right"] + offset)
        columns["value"].append(nodes["value"])
        offset += len(nodes)
    result = {
        name + "_" + k: np.concatenate(v).astype(
            np.int32 if k in ("feature", "left", "right") else np.float64
        )
        for k, v in columns.items()
    }
    result[name + "_roots"] = np.array(roots, dtype=np.int32)
    result[name + "_bias"] = tree._baseline_prediction.ravel()
    return result


def load_rows(part):
    rows = []
    for _, _, r in roster(part):
        with np.load(WORK / "features" / part / (r["id"] + ".npz")) as a:
            rows.append(dict(a, id=r["id"], tile=r["tile"]))
    return rows


def fit():
    from collections import Counter

    from sklearn.ensemble import HistGradientBoostingClassifier

    train, val = load_rows("train"), load_rows("validation")
    rows = [r for r in train if len(r["x"])]
    x = np.concatenate([r["x"] for r in rows])
    flat = np.concatenate([r["level"] for r in rows])
    y = np.concatenate([r["y"] & r["level"] for r in rows])
    source = np.concatenate([r["s"] for r in rows])
    # Prevent a single sizable roof, or one seam proposed at several offsets, dominating the fit.
    weight = np.concatenate([np.full(len(r["x"]), 1 / np.sqrt(max(12, len(r["x"])))) for r in rows])
    weight = weight / weight.mean()
    params = {}
    for name, labels, w in (("flat", flat, weight), ("step", y, weight * np.where(y, 4.0, 1.0))):
        tree = HistGradientBoostingClassifier(
            max_iter=135,
            max_leaf_nodes=23,
            min_samples_leaf=22,
            l2_regularization=1.0,
            learning_rate=0.09,
            early_stopping=False,
            random_state=321,
        )
        tree.fit(x, labels, sample_weight=w)
        params.update(exported(tree, name))
        check = np.concatenate([r["x"] for r in val if len(r["x"])][:20])
        np.testing.assert_allclose(
            model.predict_head(check, params, name), tree.predict_proba(check)[:, 1], atol=1e-9
        )
    np.savez_compressed(WORK / "local-weights.npz", **params)
    info = {}
    for name, group in (("fit", train), ("calibration", val)):
        info[name] = dict(
            roofs=len(group),
            tiles=sorted({r["tile"] for r in group}),
            families=dict(Counter(str(r["family"]) for r in group)),
            ids=sorted(r["id"] for r in group),
            candidates=sum(len(r["p"]) for r in group),
            localPositiveCandidates=sum(int((r["y"] & r["level"]).sum()) for r in group),
            mixedLocalPositiveCandidates=sum(
                int((r["y"] & r["level"]).sum()) for r in group if r["family"] == "mixed"
            ),
        )
    write(WORK / "fit.json", info)
    print("Fit", len(x), int(y.sum()), np.bincount(source[y], minlength=3), flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["fit"]:
        fit()
    else:
        extract_all()
