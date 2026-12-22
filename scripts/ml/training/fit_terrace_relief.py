"""Fit step and local grade heads against independent building surveys and freeze them on calibration tiles."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_local_terraces as model
from .. import roof_terrace_relief as relief
from ..roof_terrace_evidence import RoofImage
from . import terrace_samples as data
from .fit_local_terraces import answers, exported, flat_flank, roster
from .local_terrace_trial import WORK
from .small_eave_returns import read, shell, write


def surface(row):
    path = WORK / "laser-crops" / (row["id"] + ".npz")
    with np.load(path) as a:
        if str(a["photo"]) != row["photo"] or float(a["g"]) != row["g"]:
            raise ValueError("Height crop belongs to a different photograph")
        if not a["h"].size:
            return None
        return (
            a["h"],
            -a["origin"] * 0.5 / row["g"],
            0.5,
            dict(
                source="swissSURFACE3D Raster",
                heightSha256=read(WORK / "height-tiles" / (row["tile"] + ".json"))["sha256"],
            ),
        )


def exact_span(p, ref):
    if not len(ref) or not len(p):
        return np.zeros(len(p), bool)
    a, b = p[:, None, 0], p[:, None, 1]
    c, d = ref[None, :, 0], ref[None, :, 1]
    v, w = b - a, d - c
    lens, lenr = np.linalg.norm(v, axis=2), np.linalg.norm(w, axis=2)

    def distances(point, start, vec, length):
        t = np.sum((point - start) * vec, axis=2) / length**2
        return np.linalg.norm(point - start - np.clip(t, 0, 1)[:, :, None] * vec, axis=2)

    se = np.maximum(distances(a, c, w, lenr), distances(b, c, w, lenr))
    re = np.maximum(distances(c, a, v, lens), distances(d, a, v, lens))
    match = np.where(lens < lenr, se, re) <= 0.5
    match &= abs((v * w).sum(axis=2)) / (lens * lenr) >= np.cos(np.deg2rad(12.0))
    match &= np.minimum(lens, lenr) >= 0.52 * np.maximum(lens, lenr)
    return match.any(axis=1)


def extract(job):
    part, folder, row = job
    cv2.setNumThreads(1)
    dest = WORK / "relief-features" / part / (row["id"] + ".npz")
    if dest.exists():
        return
    surf = surface(row)
    g = row["g"]
    with np.load(WORK / "features" / part / dest.name) as saved:
        p, s, x, ref = saved["p"] / g, saved["s"], saved["x"], saved["ref"]
    if surf is None:
        p, s, z = np.empty((0, 2, 2)), np.empty(0, int), None
    else:
        im, others = data.bank.aerial.photographs(folder, row)
        roof = shell(row)
        r = [RoofImage(v, roof, g) for v in [im, *others]]
        p, s, z = relief.observations(r, roof, g, surf, (p, s, x))
    a = answers(folder)[row["id"]]
    low = flat_flank(p, np.array(a["mesh"]), np.array(a["pixelOrigin"]), g)
    y = exact_span(p * g, ref)
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dest,
        p=p * g,
        s=s,
        x=z if z is not None else np.empty((0, 0)),
        y=y,
        level=low,
        ref=ref,
        family=data.surface_label(np.array(a["mesh"]))[0],
    )


def load(part):
    out = []
    for _, _, row in roster(part):
        with np.load(WORK / "relief-features" / part / (row["id"] + ".npz")) as a:
            out.append(dict(a, id=row["id"]))
    return out


def run():
    jobs = roster("train") + roster("validation")
    with ProcessPoolExecutor(max_workers=7) as pool:
        for i, _ in enumerate(pool.map(extract, jobs, chunksize=6), 1):
            if i % 250 == 0:
                print(i, len(jobs), flush=True)
    train = [r for r in load("train") if len(r["x"])]
    x = np.concatenate([r["x"] for r in train])
    flat = np.concatenate([r["level"] for r in train])
    y = np.concatenate([r["y"] & r["level"] for r in train])
    w = np.concatenate([np.full(len(r["x"]), 1 / np.sqrt(max(12, len(r["x"])))) for r in train])
    w /= w.mean()
    params = {}
    for name, target, weight in (
        ("laserflat", flat, w),
        ("laserstep", y, w * np.where(y, 3.0, 1.0)),
    ):
        est = HistGradientBoostingClassifier(
            max_iter=150,
            max_leaf_nodes=23,
            min_samples_leaf=22,
            l2_regularization=1.5,
            learning_rate=0.09,
            early_stopping=False,
            random_state=174,
        )
        est.fit(x, target, sample_weight=weight)
        params.update(exported(est, name))
        np.testing.assert_allclose(
            model.predict_head(x[:165], params, name), est.predict_proba(x[:165])[:, 1], atol=1e-9
        )
    np.savez_compressed(WORK / "relief-weights.npz", **params)
    write(WORK / "relief-fit.json", dict(roofs=len(train), examples=len(y), positives=int(y.sum())))
    print("fit", len(train), len(y), int(y.sum()), flush=True)


if __name__ == "__main__":
    run()
