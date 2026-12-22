"""Learn when a photograph alone would damage an intact eave.

This experiment is separate from the route with a genuine detector contour.
"""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_eave_steps as model
from . import eave_step_challenge as challenge
from . import train_eave_steps as train
from .check_eave_strips import footprint
from .predict_shadow_eaves import digest, image, write
from .small_eave_returns import metric

WORK = train.WORK
NAME = "eave-photo-check-v1"


def evidence(rgb, side, fit):
    local = (fit.points - side.origin) @ np.stack([side.u, side.v]).T * side.g
    spans = local.reshape(-1, 2, 2)
    depth = spans[:, 0, 1]
    length = spans[:, 1, 0] - spans[:, 0, 0]
    j = abs(depth).argmax()
    geom = [
        min(fit.scores),
        np.mean(fit.scores),
        max(fit.scores),
        len(depth),
        side.width,
        depth.min(),
        depth.max(),
        np.ptp(depth),
        length.min(),
        length.max(),
        length[j],
        length[j] / side.width,
        np.sum(length * abs(depth)),
        np.sum(length * depth),
    ]
    # Compare parallel bands around the original and proposed ledges.
    t = np.linspace(0.08, 0.92, 15)
    along = spans[:, 0, 0, None] + t[None] * length[:, None]
    dy = np.array([-1.1, -0.60, -0.32, -0.14, 0.14, 0.32, 0.6, 1.1])
    cols = []
    for pos in (np.zeros(len(depth)), depth):
        xy = (
            side.origin
            + (
                along[:, :, None, None] * side.u
                + (pos[:, None, None, None] + dy[None, None, :, None]) * side.v
            )
            / side.g
        )
        samples = model.sample(rgb, xy)
        for k in (0, 2, 4, 6):
            chunk = samples[:, :, k : k + 2].mean(2)
            for z in (chunk.mean(2), np.ptp(chunk, axis=2)):
                cols.extend([z[j].mean(), z[j].std(), z.mean()])
        for k in (0, 1, 2, 3):
            delta = samples[:, :, 7 - k] - samples[:, :, k]
            level = np.linalg.norm(delta, axis=2)
            cols.extend(
                [
                    level.mean(),
                    level[j].mean(),
                    level[j].std(),
                    delta[j].mean(),
                    (level[j] > 35).mean(),
                ]
            )
    return np.array(geom + cols, dtype="f4")


def search(im, shape, g, train_mode=False):
    rgb = np.asarray(im).astype("f4")
    found = []
    for side in model.sides(shape, g):
        for penalty in [190, 125, 290] if train_mode else [190]:
            raw = challenge.photo_runs(rgb, side, penalty)
            if len(raw) < 2:
                continue
            fit = model.fit_side(im, side, raw, None)
            if not fit:
                continue
            result = model.apply(shape, g, fit)
            if result is None:
                continue
            found.append((result, fit, evidence(rgb, side, fit)))
    return found


def extract(job):
    cv2.setNumThreads(1)
    part, i, r = job
    photo = image(r)
    g = r["metresPerPixel"]
    original = footprint(r["eave"])
    output = []
    for k, shape in enumerate((original, challenge.flatten(original, g))):
        if shape is None:
            continue
        options = search(photo, shape, g, part == "train")
        if not options:
            continue
        a = metric(original, shape, g)
        for candidate, _, features in options:
            b = metric(original, candidate, g)
            hit = b["hits"] - a["hits"]
            extra = b["extras"] - a["extras"]
            delta = b["iou"] - a["iou"]
            win = hit > 0 and extra <= 0 and delta > 0
            output.append(
                (
                    features,
                    [
                        i,
                        k,
                        int(win),
                        hit,
                        extra,
                        delta,
                        shape.difference(candidate).intersection(original).area * g * g,
                    ],
                )
            )
    return output


def prepare(part):
    rows = [r["input"] for r in train.development(part)]
    with ProcessPoolExecutor(4) as pool:
        items = [
            p
            for batch in pool.map(extract, ((part, i, r) for i, r in enumerate(rows)), chunksize=24)
            for p in batch
        ]
    x, t = map(np.asarray, zip(*items, strict=True))
    np.savez(WORK / (part + "-check.npz"), x=x, t=t)
    print(part, len(rows), len(t), int(t[:, 2].sum()), len(np.unique(t[:, 0])), flush=True)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .train_interior_valleys import export

    with np.load(WORK / "train-check.npz") as a, np.load(WORK / "validation-check.npz") as b:
        x, t, y, z = a["x"], a["t"], b["x"], b["t"]
    clf = HistGradientBoostingClassifier(
        max_iter=95,
        max_depth=4,
        max_leaf_nodes=8,
        learning_rate=0.08,
        l2_regularization=3,
        early_stopping=False,
        min_samples_leaf=18,
        random_state=19,
    )
    clf.fit(x, t[:, 2], sample_weight=np.where(t[:, 2] > 0, 3.0, 1.0))
    arrays = export(clf)
    proba = model.probability(y, arrays)
    np.testing.assert_allclose(proba, clf.predict_proba(y)[:, 1], rtol=1e-8, atol=1e-10)
    for cutoff in [0.25, 0.4, 0.55, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975]:
        for group in (0, 1):
            ix = np.where((proba >= cutoff) & (z[:, 1] == group))[0]
            ix = ix[np.argsort(-proba[ix])]
            ix = ix[np.unique(z[ix, 0], return_index=True)[1]]
            picked = z[ix]
            print(
                cutoff,
                group,
                len(ix),
                picked[:, 2:5].sum(0),
                round(picked[:, 6].sum(), 2),
                flush=True,
            )
    path = WORK / (NAME + ".npz")
    np.savez_compressed(path, **arrays)
    write(
        path.with_suffix(".json"),
        dict(
            version=NAME,
            weights=digest(path),
            reviewOnly=True,
            train=len(t),
            trainRoofs=len(np.unique(t[:, 0])),
            positives=int(t[:, 2].sum()),
            validation=len(z),
        ),
    )


# Fixed after inspection of validation controls. Photo-only proposals stay offline.
CUTOFF = 0.90


def load_weights():
    from .predict_shadow_eaves import read

    path = model.MODEL.with_name(NAME).with_suffix(".npz")
    card = read(path.with_suffix(".json"))
    if (
        card.get("version") != NAME
        or card.get("reviewOnly") is not True
        or card["weights"] != digest(path)
    ):
        raise ValueError("Different photo verification model")
    with np.load(path, allow_pickle=False) as weights:
        return dict(weights)


def predict_photo(row):
    cv2.setNumThreads(1)
    photo = image(row)
    g = row["metresPerPixel"]
    original = footprint(row["eave"])
    output = {"raw": {}, "checked": {}}
    for tag, shape in (("control", original), ("trial", challenge.flatten(original, g))):
        if shape is None:
            continue
        candidates = search(photo, shape, g)
        choices = [None, None]
        if candidates:
            checks = model.probability(np.vstack([v[2] for v in candidates]), load_weights())
            primary = np.argmax([min(fit.scores) for p, fit, x in candidates])
            pick = int(np.argmax(checks))
            for slot, idx in enumerate((primary, pick)):
                if slot and checks[idx] < CUTOFF:
                    continue
                p, fit, x = candidates[idx]
                choices[slot] = dict(
                    shape=model.polygon(p), score=float(checks[idx]), bends=len(fit.scores)
                )
        for collection, drawing in zip(output.values(), choices, strict=True):
            collection[tag] = (
                drawing if tag == "control" else dict(input=model.polygon(shape), drawn=drawing)
            )
    return output


def evaluate(rows, name):
    with ProcessPoolExecutor(4) as pool:
        outputs = {
            r["id"]: out
            for r, out in zip(rows, pool.map(predict_photo, rows, chunksize=10), strict=True)
        }
    write(WORK / (name + "-decisions.json"), outputs)
    stats = {}
    for branch in ("raw", "checked"):
        table = challenge.assess(rows, {k: o[branch] for k, o in outputs.items()})
        stats[branch] = {group: challenge.totals(t) for group, t in table.items()}
        write(WORK / (name + "-" + branch + ".json"), table)
        print(name, branch, stats[branch], flush=True)
    return stats


if __name__ == "__main__":
    from .eave_choice_samples import load

    load()
    for k in ("train", "validation"):
        prepare(k)
    fit()
