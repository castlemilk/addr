"""Learn which noisy concave chains can be spanned without filling real returns."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient
from sklearn.ensemble import ExtraTreesRegressor

from .. import roof_eave_gaps as gaps
from . import learn_visible_eaves as pixels
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_visible_eaves import OUT, SEED, WORK, check

FIT = OUT / "bridge.json"
MODEL = WORK / "bridge.joblib"


def notch(y, g, seed):
    rng = np.random.default_rng(seed)
    a = np.array(orient(y).exterior.coords)[:-1]
    vec = np.roll(a, -1, axis=0) - a
    lengths = gaps.norm(vec)
    possible = np.flatnonzero(lengths * g > 3)
    for i in rng.permutation(possible)[:4]:
        dx = vec[i] / lengths[i]
        dy = np.array([-dx[1], dx[0]])
        span = lengths[i]
        width = rng.uniform(1.7, min(9, span * g * 0.9)) / g
        depth = rng.uniform(0.37, min(2.4, width * g * 0.55)) / g
        # Vary the visible shoulders and slant of a canopy interruption.
        pos = rng.uniform(0, span - width)
        t = np.r_[0, np.sort(rng.uniform(0.10, 0.90, rng.integers(1, 7))), 1]
        drift = rng.uniform(-0.14, 0.14, 2) / g
        h = np.sin(np.pi * t) ** rng.uniform(0.45, 1.6) * rng.uniform(0.70, 1.15, len(t))
        h[np.argmax(h)] = 1
        pts = (
            a[i]
            + (pos + width * t[:, None]) * dx
            + (h * depth + np.interp(t, [0, 1], drift))[:, None] * dy
        )
        q = Polygon(np.insert(a, i + 1, pts, axis=0), y.interiors)
        if q.is_valid and q.area > 0.7 * y.area:
            return q
    return y


def build(split, n, seed):
    if split not in ("train", "calibration"):
        raise ValueError("Training inputs only")
    sets = archive.data(split)
    pixels_model = pixels.load()
    out = []
    used = 0
    for j, i in enumerate(np.random.default_rng(seed).permutation(len(sets))[:n]):
        x = sets[i]["input"]
        g = x["metresPerPixel"]
        y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        if y.is_empty or not y.is_valid:
            continue
        rgb = np.asarray(archive.bank.image(x))
        for p in [y, notch(y, g, seed + j)]:
            choices = gaps.proposals(p, g)
            features = gaps.evidence(choices, rgb, g, pixels_model)
            values = [(v.patch.intersection(y).area / v.patch.area) for v in choices]
            out.append((features, values))
        used += 1
        if j % 500 == 0:
            print(split, j)
    return out, used


def load():
    f = read(FIT)
    if any(digest(Path(p)) != s for p, s in f["files"].items()):
        raise ValueError("Bridge changed")
    return joblib.load(MODEL), f["cutoff"]


def fit():
    check()
    if FIT.exists():
        raise ValueError("Already trained")
    cv2.setNumThreads(1)
    entries, n = build("train", 3100, SEED + 10000)
    data = np.vstack([v for v, _ in entries if v])
    y = np.array([z for _, row in entries for z in row])
    clf = ExtraTreesRegressor(
        n_estimators=88, min_samples_leaf=6, max_depth=13, random_state=SEED, n_jobs=3
    )
    clf.fit(data, y)
    clf.n_jobs = 1
    joblib.dump(clf, MODEL, compress=2)
    val, m = build("calibration", 600, SEED + 20000)
    pred = iter(clf.predict(np.vstack([v for v, _ in val if v])).tolist())
    tests = [(row, labels, [next(pred) for _ in labels]) for row, labels in val]
    runs = []
    for cutoff in [0.65, 0.73, 0.8, 0.86, 0.9, 0.94, 0.97, 0.99, 0.999]:
        win = wrong = false = 0
        for j, (vec, values, scores) in enumerate(tests):
            valid = [k for k, s in enumerate(scores) if s >= cutoff]
            if not valid:
                continue
            k = max(
                valid,
                key=lambda k, vec=vec, scores=scores: (
                    (scores[k] - 0.5) * vec[k][1] * min(1, vec[k][0] / 3)
                ),
            )
            win += int(values[k] >= 0.65)
            wrong += int(values[k] < 0.65)
            false += int(not j % 2)
        runs.append(dict(cutoff=cutoff, supported=win, wrong=wrong, intact=false))
    selected = max(runs, key=lambda r: r["supported"] - 16 * r["wrong"] - 50 * r["intact"])
    print(selected)
    save(
        FIT,
        dict(
            n=n,
            m=m,
            patches=len(y),
            cutoff=selected["cutoff"],
            runs=runs,
            files={
                str(p): digest(p)
                for p in [
                    Path(__file__),
                    Path(gaps.__file__),
                    pixels.FIT,
                    Path(gaps.traces.__code__.co_filename),
                    MODEL,
                ]
            },
        ),
    )


if __name__ == "__main__":
    fit()
