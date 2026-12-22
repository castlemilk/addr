"""Train candidate and layout scores from explicitly separate survey annotations."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_form_router
from .. import roof_terrace_rims as model
from ..roof_terrace_evidence import RoofImage
from . import terrace_rim_trial as trial
from .small_eave_returns import digest, read


def reference_pairs(paths, refs):
    """Exact benchmark eligibility before the one-to-one assignment, in metres."""
    p = np.asarray(paths, dtype=float).reshape(-1, 2, 2)
    r = np.asarray(refs, dtype=float).reshape(-1, 2, 2)
    if not len(p) or not len(r):
        return np.zeros((len(p), len(r)), bool)

    def ordered(a, b):
        step = b[:, 1] - b[:, 0]
        size = np.linalg.norm(step, axis=1)
        axis = step / np.maximum(size[:, None], 1e-6)
        delta = a[:, None, :, :] - b[None, :, :1, :]
        along = (delta * axis[None, :, None, :]).sum(3)
        across = (delta * (axis[:, ::-1] * [-1, 1])[None, :, None, :]).sum(3)
        gap = np.maximum(0, np.maximum(-along, along - size[None, :, None]))
        close = np.max(np.hypot(across, gap), axis=2) <= 0.5 + 1e-8
        lo = np.zeros(close.shape)
        hi = np.ones(close.shape)
        for pos, minimum, maximum in ((along, 0, size[None, :]), (across, -0.5, 0.5)):
            d = pos[:, :, 1] - pos[:, :, 0]
            fixed = abs(d) < 1.0e-8
            d = np.where(fixed, 1.0, d)
            lb = (minimum - pos[:, :, 0]) / d
            ub = (maximum - pos[:, :, 0]) / d
            allowed = (pos[:, :, 0] >= minimum - 1e-9) & (pos[:, :, 0] <= maximum + 1e-9)
            lo = np.maximum(lo, np.where(fixed, np.where(allowed, 0, 2), np.minimum(lb, ub)))
            hi = np.minimum(hi, np.where(fixed, 1, np.maximum(lb, ub)))
        return axis, size, close, (hi - lo >= 0.5 - 1e-8)

    ru, rs, pclose, pcover = ordered(p, r)
    pu, ps, rclose, rcover = ordered(r, p)
    return (
        (abs(pu @ ru.T) >= np.cos(np.deg2rad(10)) - 1e-9)
        & np.where(ps[:, None] < rs[None, :], pclose, rclose.T)
        & pcover
        & rcover.T
    )


def photographed(row):
    eave = row["eave"]
    roof = Polygon(eave["ring"], eave["holes"])
    g = row["metresPerPixel"]
    imgs = []
    for v in (row["image"], row.get("registeredPhoto")):
        if v:
            file = Path(v["path"])
            if digest(file) != v["sha256"]:
                raise ValueError("Registered aerial changed")
            with Image.open(file) as src:
                imgs.append(src.convert("RGB"))
    optics = dict(image=imgs[0], views=imgs[1:], origin=(0, 0), factor=1)
    views = roof_form_router.step_readers(RoofImage(imgs[0], roof, g), imgs[0], roof, g, optics)
    return roof, g, imgs[0], optics, views


def baseline(row, im, optics, roof, g):
    from .. import roof_cover_registration
    from .roof_cover_drawings import pitched_input

    r = {"g": g, "photo": row["image"]["sha256"], **row["eave"]}

    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, pitched_input(r, im, roof), optics=optics
        )

    return roof_form_router.draw(im, roof, g, pitched, optics=optics, include_rims=False)


def broad(form):
    return model.suitable(form)


def records(part):
    original = read(trial.BASE_CORPUS)
    if part == "train":
        yield from trial.corpus.load_split(original, "train")
        with (trial.WORK / "train-extension.jsonl").open() as f:
            yield from map(json.loads, f)
    elif part == "calibration":
        yield from trial.corpus.load_split(original, part)
    elif part == "focus":
        for r in trial.corpus.load_split(original, "regression"):
            if r["group"] == "original" or r["group"] == "reported":
                yield r
    else:
        raise ValueError("Unknown development split")


def extract(task):
    cv2.setNumThreads(1)
    part, row = task
    dest = trial.WORK / "features" / part / (row["id"] + ".npz")
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    roof, g, im, optics, views = photographed(row)
    form = model.family_scores(views)
    ref = (
        np.asarray(
            [q["points"] for q in row["internalLines"] if q["kind"] == "terrace-step"]
        ).reshape(-1, 2, 2)
        * g
    )
    common = dict(
        form=form,
        family=row["roofFamily"],
        plane=row["singlePlane"],
        tile=row["spatialGroup"],
        g=g,
        ref=ref,
        photos=len(views),
    )
    if not broad(form):
        np.savez_compressed(dest, ok=False, **common)
        return
    if part == "focus":
        graph = read(trial.previous.WORK / "frozen-drawings/edited" / (row["id"] + ".json"))
    else:
        graph = baseline(row, im, optics, roof, g)
    if not model.eligible(graph):
        np.savez_compressed(dest, ok=False, **common)
        return
    p, x, features = model.observations(views, roof, g, form)
    if not len(p):
        np.savez_compressed(dest, ok=False, **common)
        return
    gold = reference_pairs(p * g, ref)
    existing = np.array([q["points"] for q in graph.get("terraceSteps", [])]).reshape(-1, 2, 2) * g
    occupied = np.array([q["points"] for q in graph.get("lines", [])]).reshape(-1, 2, 2) * g
    np.savez_compressed(
        dest,
        ok=True,
        p=p * g,
        x=features,
        nativeWidth=x.shape[1],
        y=gold.any(axis=1),
        existing=existing,
        occupied=occupied,
        **common,
    )


def collect():
    for part in ("focus", "train", "calibration"):
        rows = list(records(part))
        with ProcessPoolExecutor(7) as pool:
            for i, _ in enumerate(pool.map(extract, [(part, r) for r in rows], chunksize=2), 1):
                if i % 400 == 0:
                    print(part, i, flush=True)
        print("complete", part, len(rows), flush=True)


def dataset(part):
    data = []
    for f in sorted((trial.WORK / "features" / part).glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            if z["ok"]:
                data.append(dict(z, id=f.stem))
    return data


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .fit_local_terraces import exported
    from .fit_notched_surfaces import surgery

    rows = dataset("train")
    x = np.vstack([r["x"] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    # Avoid letting fragmented proposals on one large building dominate the weights.
    w = np.concatenate([np.full(len(r["x"]), 1 / np.sqrt(len(r["x"]))) for r in rows])
    w /= w.mean()
    estimator = HistGradientBoostingClassifier(
        max_iter=155,
        max_leaf_nodes=17,
        min_samples_leaf=32,
        learning_rate=0.065,
        l2_regularization=6,
        early_stopping=False,
        random_state=436,
    )
    estimator.fit(x, y, sample_weight=w * np.where(y, 3.0, 1.0))
    pack = exported(estimator, "rim")
    parent = model.parent.registered()[1]
    width = int(rows[0]["nativeWidth"])
    for penalty in (25, 100):
        edits = surgery(
            "span", x[:, :width], y.astype(float), w * np.where(y, 2.0, 1.0), parent, penalty
        )
        trial_pack = {**pack, **edits}
        np.savez_compressed(trial.WORK / f"candidate-{penalty}.npz", **trial_pack)
    print(
        "fit",
        len(rows),
        "examples",
        len(y),
        "corroborated",
        int(y.sum()),
        "features",
        x.shape[1],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    {"collect": collect, "fit": fit}[sys.argv[1]]()
    os._exit(0)
