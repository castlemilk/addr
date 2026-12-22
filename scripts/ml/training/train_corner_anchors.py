"""Fit the same paired endpoint features with and without frozen SAM 3 instance evidence."""

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from shapely.geometry import shape
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_corner_anchors as geom
from . import sam_corner_anchors as sam
from .reserve_local_returns import check
from .sam_corner_anchors import CACHE, LOCAL, PARENT, WORK, digest, read

OUT = PARENT.parent / "corner-anchors"
PRIOR = WORK.parent / "straight-runs"
MODEL = WORK / "detectors.joblib"
FIT = OUT / "fit.json"
SEED = 1620497
SPLIT = LOCAL / "split.json"
MARKS = LOCAL / "annotations.json"
BASE = "da219d2e00a4c2eb75402f68b024b10beec7c89e3f6bdbf22dc1e7966f736b85"


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, separators=(",", ":"), allow_nan=False)


def verify():
    check()
    if digest(PARENT / "decision.json") != BASE:
        raise ValueError("Changed baseline")
    for f in (PARENT / "decision.json", MARKS):
        for item, h in read(f)["files"].items():
            if digest(item) != h:
                raise ValueError(item)
    groups = read(LOCAL / "observations.json")["groups"]
    seen = set()
    for name, count in [("train", 31), ("calibration", 11), ("check", 6), ("local", 190)]:
        current = {x["photo"]["sha256"] for x in groups[name]}
        if len(set(x["code"] for x in groups[name])) != count or current & seen:
            raise ValueError(name)
        seen.update(current)
    return groups


def load(path, key):
    if digest(path) != key:
        raise ValueError(path)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    with np.load(CACHE / (key + ".npz")) as raw:
        if raw["checkpoint"] != sam.WEIGHT or tuple(raw["prompts"]) != sam.PROMPTS:
            raise ValueError(key)
        return rgb, dict(raw)


def cases(role):
    info = read(SPLIT)["rows"]
    for k, r in read(MARKS)["rows"].items():
        if not r["eligible"] or r["role"] != role:
            continue
        row = info[r["source"]]
        if row["role"] != role or row["sha"] != r["sha"]:
            raise ValueError(k)
        rgb, raw = load(row["photo"], r["sha"])
        yield k, shape(r["full"]), row["g"], rgb, raw


def fit():
    rng = np.random.default_rng(SEED)
    examples = [[], []]
    ys = []
    weights = []
    sides = 0
    for _k, p, g, rgb, raw in cases("train"):
        # Crop identity only selects a SAM instance. No polygon raster enters the line features.
        surface = geom.evidence(rgb, p, raw)
        xy, t, n, span = geom.spans(p)
        valid = span * g >= 0.75
        sides += int(valid.sum())
        for _rep in range(2):
            jitter = rng.uniform(-0.055, 0.055, len(xy))
            offsets = geom.DELTA[None, :] + jitter[:, None]
            features = geom.features(surface, p, g, jitter)
            near = np.abs(offsets)
            take = valid[:, None] & ((near < 0.175) | ((near > 0.295) & (near < 2.8)))
            ys.append(near[take] < 0.175)
            weights.append(
                np.where(near[take] < 0.175, 7.0, np.where(near[take] < 0.7, 1.6, 1.0))
            )
            for dest, x in zip(examples, features[:2], strict=True):
                dest.append(x[take])
    labels = np.concatenate(ys)
    print("training", sides, len(labels), labels.sum())
    models = []
    for group in examples:
        x = np.vstack(group)
        if not np.isfinite(x).all():
            raise ValueError("NaN input")
        clf = HistGradientBoostingClassifier(
            max_iter=95,
            learning_rate=0.073,
            l2_regularization=3.5,
            min_samples_leaf=42,
            max_leaf_nodes=13,
            random_state=SEED,
            early_stopping=False,
        )
        models.append(clf.fit(x, labels, sample_weight=np.concatenate(weights)))
    with MODEL.open("xb") as f:
        joblib.dump(models, f, compress=3)
    return dict(
        sides=sides,
        roofs=31,
        rows=len(labels),
        positives=int(labels.sum()),
        features=[m.n_features_in_ for m in models],
    )


def faults(p, g, seed, limit=9):
    """One held side at a time plus a few displaced endpoints. Original pixels stay untouched."""
    a, t, n, span = geom.spans(p)
    rng = np.random.default_rng(seed)
    yield "intact", p
    eligible = np.flatnonzero(span * g >= 1.75)
    count = 0
    for i in rng.permutation(eligible):
        for sign in rng.permutation([-1, 1]):
            d = sign * rng.uniform(0.42, 1.68)
            q = geom.adjust(a, i, d, n, t, g)
            if q is None or (q ^ p).area > 0.115 * p.area:
                continue
            yield ("missing" if sign < 0 else "extra"), q
            count += 1
            if count >= limit:
                return


def diagnose(models, group):
    from .judge_whole_eaves import measure
    from .protect_eave_realign import loss

    results = [[], []]
    for j, (k, p, g, rgb, raw) in enumerate(cases(group)):
        for kind, draft in faults(p, g, SEED + j + 100 * int(group == "check")):
            inp = geom.evidence(rgb, draft, raw)
            features = geom.features(inp, draft, g)
            for i, clf in enumerate(models):
                score = geom.likelihood(clf, features[i])
                offers = geom.actions(draft, g, score)
                value, q, info = offers[0] if offers else (0.0, draft, None)
                out = measure(draft, q, p, g)
                results[i].append(
                    dict(
                        code=k,
                        kind=kind,
                        value=value,
                        proposal=info,
                        **out,
                        lost=loss(draft, q, p, g)["lost"],
                        base=measure(draft, draft, p, g),
                    )
                )
    return results


def summarize(rows, cut):
    keep = [r for r in rows if r["value"] >= cut]
    chosen = [r if r["value"] >= cut else r["base"] for r in rows]
    return dict(
        cut=cut,
        total=len(rows),
        moves=len(keep),
        intact=sum(r["kind"] == "intact" for r in keep),
        missed=sum(r["maxM"] > 0.35 for r in chosen),
        recovered=sum(r["base"]["maxM"] > 0.35 >= r["maxM"] for r in keep),
        falseAdd=sum(r["falseAdd"] for r in keep),
        falseCut=sum(r["falseCut"] for r in keep),
        lost=sum(r["lost"] for r in keep),
        iou=float(np.mean([r["iou"] for r in chosen])),
    )


def choose(rows):
    stats = [
        summarize(rows, t)
        for t in [
            0.08,
            0.13,
            0.18,
            0.23,
            0.28,
            0.33,
            0.38,
            0.43,
            0.48,
            0.53,
            0.58,
            0.63,
            0.68,
            0.73,
            0.78,
            0.83,
            0.88,
            1.1,
        ]
    ]
    safe = [s for s in stats if not sum(s[k] for k in ("intact", "falseAdd", "falseCut", "lost"))]
    selected = min(safe, key=lambda s: (s["missed"], -s["iou"], -s["cut"]))
    return dict(selected=selected, sweep=stats)


def main():
    cv2.setNumThreads(1)
    groups = verify()
    stats = fit()
    logs = diagnose(joblib.load(MODEL), "calibration")
    save(WORK / "validation.json", logs)
    stats.update(arms=[choose(rows) for rows in logs])
    for r in stats["arms"]:
        print(r["selected"])
    files = [
        Path(__file__),
        Path(sam.__file__),
        MODEL,
        PARENT / "decision.json",
        WORK / "validation.json",
        MARKS,
        SPLIT,
    ]
    files.extend(
        CACHE / (k + ".npz")
        for k in sorted(
            {r["photo"]["sha256"] for name in ["train", "calibration"] for r in groups[name]}
        )
    )
    stats["files"] = {str(f): digest(f) for f in files}
    stats["engine"] = digest(geom.__file__)
    save(FIT, stats)


if __name__ == "__main__":
    main()
