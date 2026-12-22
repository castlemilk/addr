"""Fit an aerial summit verifier on separate Victorian roofs with dual-strip supervision."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .. import roof_face_release as release
from ..scene_training import atomic_json
from . import evaluate_roof_faces as prior
from . import victorian_roof_folds as source
from .prepare_parallel_folds import compressed, saved

OUT = source.OUT
ROOT = source.ROOT
TRAIN = ROOT / "apex-examples"


def features(row):
    uid = row["id"]
    ref = release.digest(release.CARD)
    path = TRAIN / (ref[:12] + "-" + uid + ".json.gz")
    if path.exists():
        saved_row = saved(path)
        if saved_row["photo"] == row["photo"]:
            return saved_row
    import onnxruntime as ort

    ort.disable_telemetry_events()
    p = ROOT / "cases" / row["source"] / (uid + ".png")
    if source.digest(p) != row["photo"]:
        raise ValueError("Different Victorian image")
    im = Image.open(p).convert("RGB")
    roof = Polygon(row["ring"], row["holes"])
    g = row["g"]
    base = release.trial.baseline.predict(im, roof, g)
    policy, w = prior.versions()
    raw = release.trial.compute(im, roof, g, base, policy, w)
    _, _, _, opts = release.features(im, roof, g, base, raw, training=True)
    out = dict(
        id=uid,
        split=row["split"],
        photo=row["photo"],
        g=g,
        base=base["apexes"],
        pts=[v["point"] for v, _ in opts["apex"]],
        features=[x.tolist() for _, x in opts["apex"]],
    )
    compressed(path, out)
    return out


def find(truth, points, g):
    if not truth or not points:
        return []
    d = np.linalg.norm(np.asarray(truth)[:, None] - np.asarray(points), axis=2) * g
    ok = d <= 0.50
    i, j = linear_sum_assignment(
        ok * (max(d.shape) + 1) + np.where(ok, 1 - d / 0.50, 0), maximize=True
    )
    return [(int(x), int(y)) for x, y in zip(i, j, strict=True) if ok[x, y]]


def proposal(row, w, t):
    pts = [q["point"] for q in row["base"]]
    x = np.asarray(row["features"])
    if len(x):
        scores = 1 / (
            1 + np.exp(-np.clip(((x - w["mean"]) / w["scale"]) @ w["coef"] + w["bias"], -25, 25))
        )
        for j in np.argsort(-scores, kind="stable"):
            if scores[j] < t:
                break
            p = np.asarray(row["pts"][j])
            if all(np.linalg.norm(p - v) * row["g"] > 0.60 for v in pts):
                pts.append(p.tolist())
    return pts


def measure(rows, truth, weights, t):
    stats = np.zeros(4, int)
    for row in rows:
        pts = proposal(row, weights, t)
        ref = truth[row["id"]]["agreed"]["apex"]
        used = len(find(ref, pts, row["g"]))
        stats += [len(ref), used, len(ref) - used, len(pts) - used]
    return stats


def run():
    release.config()
    data = saved(OUT / "victorian-fold-labels.json.gz")
    truth = {r["id"]: r for r in data}
    split = {s: [] for s in ("train", "validation", "test")}
    with ProcessPoolExecutor(6) as pool:
        for item in pool.map(features, data):
            split[item["split"]].append(item)
    x = []
    y = []
    for r in split["train"]:
        ref = truth[r["id"]]["agreed"]["apex"]
        if not ref:
            continue
        for p, v in zip(r["pts"], r["features"], strict=True):
            d = np.min(np.linalg.norm(np.asarray(ref) - p, axis=1)) * r["g"]
            if d <= 0.5 or d >= 1.2:
                x.append(v)
                y.append(int(d <= 0.5))
    if min(np.bincount(y, minlength=2)) < 2:
        raise ValueError("Fewer than two corroborated examples of either class")
    norm = StandardScaler().fit(x)
    m = LogisticRegression(C=0.18, class_weight="balanced", max_iter=600).fit(norm.transform(x), y)
    w = dict(mean=norm.mean_, scale=norm.scale_, coef=m.coef_[0], bias=m.intercept_[0])
    cands = []
    ref = measure(split["validation"], truth, w, 1.01)
    for t in np.arange(0.40, 1.001, 0.005):
        s = measure(split["validation"], truth, w, t)
        gained = s[1] - ref[1]
        extra = s[3] - ref[3]
        if gained > 0 and gained >= extra:
            cands.append((int(gained - extra), int(gained), float(t)))
    threshold = max(cands)[2] if cands else 1.01
    registration = dict(
        source=source.digest(OUT / "victorian-fold-labels.json.gz"),
        model=source.digest(release.CARD),
        threshold=threshold,
        policy="At least as many additional dual-strip summit matches as additional unmatched predictions on validation",
        fitted=len(x),
        positive=sum(y),
        weights={k: np.asarray(v).tolist() for k, v in w.items()},
    )
    card = OUT / "victorian-apex-verifier.json"
    atomic_json(card, registration)
    # Freeze the predictions before using the summit coordinates from the test tile.
    test = [
        dict(id=r["id"], before=[p["point"] for p in r["base"]], after=proposal(r, w, threshold))
        for r in split["test"]
    ]
    compressed(OUT / "victorian-apex-test.json.gz", test)
    results = {}
    for s in ("validation", "test"):
        results[s] = dict(
            roofs=len(split[s]),
            base=measure(split[s], truth, w, 1.01).tolist(),
            learned=measure(split[s], truth, w, threshold).tolist(),
        )
    # Independent two-pass verification of the available height-assisted path.
    # One strip generates detections and the other supplies the separate reference.
    survey = {}
    for k in source.KINDS:
        rows = [r for r in data if r["split"] == "test"]
        survey[k] = dict(
            proposed=sum(len(r["first"][k]) for r in rows),
            observedOnSecond=sum(len(r["second"][k]) for r in rows),
            matchedAcrossFlightStrips=sum(len(r["agreed"][k]) for r in rows),
        )
    atomic_json(
        OUT / "victorian-apex-results.json",
        dict(
            registration=source.digest(card),
            drawings=source.digest(OUT / "victorian-apex-test.json.gz"),
            columns=["marked", "matched", "missed", "unmatched"],
            aerial=results,
            stripAgreement=survey,
        ),
    )
    print("Threshold", threshold, "scores", results, "survey", survey, flush=True)


if __name__ == "__main__":
    run()
