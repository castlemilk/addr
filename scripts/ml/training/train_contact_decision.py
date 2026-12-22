"""Fit only on separate roofs and set operating points before opening test labels."""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .. import roof_contact_decision as gate
from .. import roof_section_relief as heights
from .measure_section_relief import relief_bank
from .section_contact_data import DEST, OUT, WORK, digest, manifest, write
from .section_contact_labels import development, load


def train(x, y):
    scale = StandardScaler().fit(x)
    a = np.clip(scale.transform(x), -4, 4)
    positive = y[:, :2].min(1) >= 0.65
    m = LogisticRegression(C=0.07, max_iter=1000).fit(
        a, positive, sample_weight=np.where(positive, 3, 1)
    )
    w = dict(
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coefficient=m.coef_[0].tolist(),
        bias=float(m.intercept_[0]),
        n=len(a),
        matches=int(positive.sum()),
    )
    np.testing.assert_allclose(gate.predict(x, w), m.decision_function(a), atol=1e-4)
    return w


def calibration(x, y, h, scores, span, threshold):
    take = (
        gate.eligible(x, h)
        & (x[:, 19] >= span)
        & (scores >= threshold)
        & (y[:, 2] > 1.25)
        & (y[:, 3] == 0)
    )
    return dict(
        hit=int(np.sum(take & (y[:, :2].min(1) >= 0.65))),
        false=int(np.sum(take & (y[:, 0] < 0.65))),
        draw=int(take.sum()),
    )


def fit(learn, cal, groups, mode):
    x, y, h = learn
    v, r, z = cal
    if mode == "photo":
        h = z = None
    else:
        keep = np.isfinite(h).all(1)
        x, y, h, groups = x[keep], y[keep], h[keep], groups[keep]
    a, b = gate.design(x, h), gate.design(v, z)
    pred = np.zeros(len(x))
    for u, k in GroupKFold(5).split(a, groups=groups):
        pred[k] = gate.predict(a[k], train(a[u], y[u]))
    w = train(a, y)
    out = gate.predict(b, w)
    stats = []
    spans = (0.7, 0.8, 0.9) if mode == "photo" else (0.55, 0.65, 0.75, 0.8, 0.9)
    for span in spans:
        for cut in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            cv = calibration(x, y, h, pred, span, cut)
            valid = calibration(v, r, z, out, span, cut)
            stats.append(dict(span=span, threshold=cut, folds=cv, validation=valid))
    return w, stats


def select(stats):
    # No added validation errors. Require corroborating hits outside each
    # training tile, with at most one false addition per four full recoveries.
    options = [
        q
        for q in stats
        if q["validation"]["false"] == 0
        and q["validation"]["hit"] > 0
        and q["folds"]["hit"] >= max(2, 4 * q["folds"]["false"])
    ]
    if not options:
        return dict(span=1, threshold=1e6)

    def score(q):
        v, k = q["validation"], q["folds"]
        return v["hit"] + k["hit"] - 2 * k["false"], v["hit"], q["threshold"], q["span"]

    return max(options, key=score)


def run():
    def batch(g):
        return *development(g), relief_bank(g)

    learn, cal = batch("fit"), batch("validation")
    groups = np.array([r["tile"] for r in load("fit")[0] if "position" in r])
    meta = {
        key: dict(
            tiles=len(manifest(key)),
            buildings=sum(x[3] for x in manifest(key)),
            rows=sum(x[2] for x in manifest(key)),
            rowsHash=digest(WORK / (key + "-contact.json")),
            surface=digest(WORK / (key + "-relief.json")),
            manifest=digest(WORK / (key + ".json")),
        )
        for key in ("fit", "validation")
    }
    trained = dict(
        baseline=digest(OUT / "scale.json"),
        inputs=meta,
        gate=digest(Path(gate.__file__)),
        relief=digest(Path(heights.__file__)),
        trainer=digest(Path(__file__)),
    )
    choices = {}
    for kind in ("photo", "surface"):
        record, stats = fit(learn, cal, groups, kind)
        w = select(stats)
        print(kind, record["matches"], w)
        trained[kind] = dict(**record, **w)
        choices[kind] = stats
    write(DEST / "calibration.json", choices)
    write(DEST / "model.json", trained)


if __name__ == "__main__":
    run()
