"""Learn the flat-roof check from measured plane slopes on the fitting tiles."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import gable_roof_form as form
from . import learn_joined_gables as fit

data, cases, old = fit.data, fit.cases, fit.old


def row(r):
    cv2.setNumThreads(1)
    mesh = np.asarray(cases.meshes(r["spatialGroup"])[r["id"]])
    norm = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
    area = abs(norm[:, 2])
    slopes = np.linalg.norm(norm[:, :2], axis=1) / np.maximum(1e-12, area)
    fraction = area[slopes > 0.15].sum() / np.maximum(0.001, area.sum())
    shape = cases.prior.footprint(r["eave"])
    with Image.open(r["image"]["path"]) as im:
        x = form.describe(im, shape, r["metresPerPixel"])
    other = data.second(dict(tile=r["spatialGroup"], g=r["metresPerPixel"], window=r["window"]))
    return [x, form.describe(other, shape, r["metresPerPixel"])], int(fraction < 0.11)


def collect():
    sample = {}
    for name in ("surface-training", "train"):
        for r in old.read(data.previous.PARENT / (name + "-photos.json")):
            sample[r["id"]] = r
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(row, sample.values(), chunksize=6))
    x = np.concatenate([v for v, _ in rows])
    y = np.repeat([v for _, v in rows], 2)
    model = HistGradientBoostingClassifier(
        max_iter=125,
        learning_rate=0.064,
        max_leaf_nodes=12,
        max_depth=4,
        l2_regularization=3,
        early_stopping=False,
        random_state=8411,
    )
    model.fit(x, y)
    head = fit.old_fit.fit.previous.prior.trees.export(model)
    file = data.OUT / "flat-roof.npz"
    np.savez_compressed(file, **head)
    if not np.allclose(
        form.parent.base.base.core.prob(head, x[::12]),
        model.predict_proba(x[::12])[:, 1],
        atol=1e-7,
    ):
        raise ValueError("Changed flat-roof model")
    old.corpus.save(
        data.OUT / "flat-roof.json",
        dict(sha256=data.sha(file), buildings=len(sample), measuredFlat=int(y.sum() // 2)),
    )
    print("Fit roof form", len(sample), "roofs", int(y.sum() // 2), "flat", flush=True)


def one(r):
    cv2.setNumThreads(1)
    im = cases.image(r)
    oth = data.second(r)
    a, b = [cases.prior.footprint(r[k]) for k in ("sourceEave", "peerEave")]
    return dict(
        source=r["source"],
        peer=r["peer"],
        single=form.agreement(im, None, a, b, r["g"]),
        dual=form.agreement(im, oth, a, b, r["g"]),
    )


def validation():
    for s in ("dev", "prior-dev"):
        rows = cases.records("dev") if s == "prior-dev" else data.records(s)
        with ProcessPoolExecutor(5) as pool:
            out = list(pool.map(one, rows, chunksize=3))
        old.corpus.save(data.WORK / (s + "-forms.json"), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("train", "validation"))
    s = p.parse_args().stage
    (collect if s == "train" else validation)()
