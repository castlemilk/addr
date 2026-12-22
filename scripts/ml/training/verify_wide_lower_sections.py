"""Test a stricter verifier using 15 m of surrounding ground on every side."""

from pathlib import Path

import numpy as np
from shapely import area, from_wkb, from_wkt, intersection, polygons
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_lower_guard as guard
from . import blind_lower_sections as wide
from .calibrate_lower_sections import engine, weights
from .collect_lower_sections import OUT, WORK, digest, read, write
from .select_patch_support import infer
from .train_interior_valleys import export


def arrays(group):
    if group not in ("train", "calibration"):
        raise ValueError("Only development tiles allowed")
    root = WORK / ("wide-" + group)
    info = read(root / "manifest.json")
    if info["source"] != digest(Path(wide.__file__)):
        raise ValueError("Changed wider inputs")
    xs = []
    ys = []
    jobs = []
    for tile, checks, _, _ in info["tiles"]:
        if checks != [digest(root / (tile + t)) for t in (".npy", "-inputs.json", "-labels.json")]:
            raise ValueError("Changed features")
        data = read(root / (tile + "-inputs.json"))
        xs.append(np.load(root / (tile + ".npy")))
        for r, y in zip(data["items"], read(root / (tile + "-labels.json")), strict=True):
            if r["uid"] != y["uid"]:
                raise ValueError("Label mismatch")
            if not r["q"]:
                continue
            if y["kind"] == "intact":
                ys.append(np.zeros((len(r["q"]), 2)))
            else:
                truth = from_wkt(y["reference"]).difference(from_wkt(r["p"]))
                patch = polygons(r["q"])
                hit = area(intersection(patch, truth))
                ys.append(np.column_stack([hit / area(patch), hit / truth.area]))
            if group == "calibration":
                jobs.append((r, data["neighbours"][r["uid"]]))
    return np.vstack(xs), np.vstack(ys), jobs


def fit():
    x, y, _ = arrays("train")
    p, r = y.T
    target = (p >= 0.75) & (r >= 0.4)
    # Use all real lower sections. Sample easy ground to limit class imbalance.
    rng = np.random.default_rng(6501)
    keep = (p > 0) | (x[:, 9] > 0.35) & (x[:, 21] > 0.30) | (rng.random(len(p)) < 0.32)
    clf = HistGradientBoostingClassifier(
        max_iter=135,
        learning_rate=0.09,
        max_leaf_nodes=14,
        min_samples_leaf=25,
        early_stopping=False,
        l2_regularization=3,
        random_state=6107,
    )
    print("Wide training", len(x), int(keep.sum()), int(target.sum()))
    clf.fit(x[keep], target[keep], sample_weight=np.where(target[keep], 15, 1))
    np.savez_compressed(OUT / "context.npz", **export(clf))
    return clf, int(keep.sum()), int(target.sum())


def calibrate():
    clf, count, n = fit()
    model = weights()
    x, y, jobs = arrays("calibration")
    with np.load(OUT / "context.npz") as ck:
        z = infer(x, dict(ck))
    np.testing.assert_allclose(z, clf.predict_proba(x)[:, 1], atol=1e-7)
    scores = engine.rank(x, model)
    i = 0
    rows = []
    for a, links in jobs:
        end = i + len(a["q"])
        pick = guard.reviewed(
            from_wkt(a["p"]),
            a["edges"],
            a["q"],
            scores[i:end],
            0.125,
            model,
            x[i:end],
            None,
            neighbours=[from_wkb(k) for _, k in links],
        )
        if pick and "outline" in pick:
            j = i + pick["index"]
            rows.append([float(z[j]), *y[j].tolist()])
        i = end
    # Conservatively require the score to exceed every wrong calibration winner.
    cut = float(np.ceil(max((s for s, p, r in rows if p < 0.65), default=0) * 100) / 100)
    print("Calibration", cut, np.round(rows, 2))
    write(
        OUT / "context.json",
        dict(
            examples=count,
            positives=n,
            cut=cut,
            validation=rows,
            guard=digest(Path(guard.__file__)),
            code=digest(Path(__file__)),
            weights=digest(OUT / "context.npz"),
            baseline=digest(OUT / "model.json"),
        ),
    )


if __name__ == "__main__":
    calibrate()
