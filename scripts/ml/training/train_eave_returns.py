"""Train on photographed roofs, including simulated straightening of real returns."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely import area, intersection
from shapely.geometry import Polygon, shape

from .. import roof_return_corners as model
from . import train_eave_choice as earlier
from .check_eave_strips import footprint
from .eave_return_samples import WORK
from .predict_shadow_eaves import digest, image, write


def bridge(seed, g):
    """Close one real step in the input perimeter. Keep the RGB untouched."""
    ring = np.asarray(seed.exterior.coords[:-1])
    side = np.roll(ring, -1, axis=0) - ring
    n = np.linalg.norm(side, axis=1)
    if n.min() < 1e-5:
        return None
    directions = side / n[:, None]
    back = np.roll(directions, 1, axis=0)
    turns = (back[:, 0] * directions[:, 1] - back[:, 1] * directions[:, 0]) * (
        1 if seed.exterior.is_ccw else -1
    )
    for i in np.argsort(-n * np.roll(n, 1)):
        a, b = sorted(n[[i - 1, i]] * g)
        if not (
            0.98 <= a <= 4.2
            and b <= 6.9
            and a * b >= 3.3
            and a * b < min(39, seed.area * g * g * 0.23)
        ):
            continue
        if turns[i] > -0.996 or min(turns[i - 1], turns[(i + 1) % len(ring)]) < 0.996:
            continue
        pts = np.roll(ring, 1 - i, axis=0)
        merged = Polygon([pts[0] + pts[2] - pts[1], *pts[3:]], seed.interiors)
        if (
            merged.is_valid
            and merged.area > seed.area
            and seed.difference(merged).area * g * g < 0.18
        ):
            return merged
    return None


def sample(job):
    cv2.setNumThreads(1)
    idx, pair = job
    r, z = pair["input"], pair["reference"]
    im = image(r)
    g = r["metresPerPixel"]
    seed = footprint(r["eave"])
    target = shape(z["levels"][0]["outline"])
    cases = []
    for mode, start in enumerate((seed, bridge(seed, g))):
        if start is None:
            continue
        obs = model.options(im, start, g)
        if not obs:
            continue
        corners, k, spans, x = obs
        rects = [corners[t].box(d, 0.30) for t, d in zip(k, spans, strict=True)]
        inside = intersection(start, rects)
        lost = area(intersection(target, inside)) * g * g
        size = area(inside) * g * g
        drawable = (size > 2) & (size >= np.prod(spans - 0.30, axis=1) * 0.90)
        positive = (lost < 1e-6) & drawable & (mode or z["policy"] == "separate")
        ideal = np.array([corners[t].box(d) for t, d in zip(k, spans, strict=True)])
        rawloss = area(intersection(target, intersection(ideal, start))) * g * g
        y = np.column_stack(
            np.broadcast_arrays(idx, mode, k, positive, lost, size, rawloss, drawable)
        )
        cases.append((x, y))
    return cases


def prepare(part):
    data = earlier.development(part)
    with ProcessPoolExecutor(4) as pool:
        pairs = [p for group in pool.map(sample, enumerate(data), chunksize=12) for p in group]
    x, t = (np.vstack(batch) for batch in zip(*pairs, strict=True))
    if not np.isfinite(x).all():
        raise ValueError("non-finite features")
    np.savez(WORK / (part + ".npz"), x=x, t=t)
    print(
        part, len(data), x.shape, int(t[:, 3].sum()), len(np.unique(t[t[:, 3] > 0, 0])), flush=True
    )


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from ..roof_valley_release import probability
    from .train_interior_valleys import export

    with np.load(WORK / "train.npz") as a, np.load(WORK / "validation.npz") as b:
        x, t, y, u = a["x"], a["t"], b["x"], b["t"]
    pos = t[:, 3] > 0
    counts = np.bincount(t[:, 0].astype(int))[t[:, 0].astype(int)]
    weights = np.where(pos, 7.0, np.where(t[:, 4] > 2, 1.6, 1.0)) * np.sqrt(36 / counts)
    clf = HistGradientBoostingClassifier(
        max_iter=145,
        learning_rate=0.08,
        max_leaf_nodes=17,
        max_depth=6,
        l2_regularization=3,
        min_samples_leaf=24,
        early_stopping=False,
        random_state=181,
    )
    clf.fit(x, pos, sample_weight=weights)
    data = export(clf)
    file = WORK / "eave-returns-v1.npz"
    np.savez_compressed(file, **data)
    logit = clf.predict_proba(y)[:, 1]
    parts = np.array_split(y, max(1, len(y) // 4000))
    scores = np.concatenate([probability(batch, data) for batch in parts])
    np.testing.assert_allclose(logit, scores, rtol=1e-8, atol=1e-10)
    write(
        file.with_suffix(".json"),
        dict(
            version=file.stem,
            reviewOnly=True,
            weights=digest(file),
            train=len(earlier.development("train")),
            candidates=len(x),
            positives=int(pos.sum()),
            withOptions=len(np.unique(t[:, 0])),
            validation=len(earlier.development("validation")),
            validationCandidates=len(y),
        ),
    )

    # A second model sees intact upper roofs only. A straightened version
    # and its original always remain in the same split.
    def intact(part, labels):
        data = earlier.development(part)
        return np.array([d["reference"]["policy"] == "intact" for d in data])[
            labels[:, 0].astype(int)
        ]

    mask = intact("train", t)
    special = HistGradientBoostingClassifier(
        max_iter=170,
        max_leaf_nodes=14,
        max_depth=6,
        learning_rate=0.075,
        l2_regularization=3,
        min_samples_leaf=23,
        early_stopping=False,
        random_state=347,
    )
    special.fit(x[mask], pos[mask], sample_weight=np.where(pos[mask], 14.0, 1.0))
    fine = export(special)
    alt = np.concatenate([probability(batch, fine) for batch in parts])
    np.testing.assert_allclose(special.predict_proba(y)[:, 1], alt, rtol=1e-8, atol=1e-10)
    np.savez_compressed(WORK / "special.npz", **fine)
    package()
    for k in [0, 1]:
        ids = np.where(u[:, 1] == k)[0]
        ordered = ids[np.argsort(-scores[ids])]
        best = ordered[np.unique(u[ordered, 0], return_index=True)[1]]
        print(
            "straightened" if k else "original",
            len(best),
            "positive roofs",
            len(np.unique(u[ids][u[ids, 3] > 0, 0])),
        )
        for cut in (0.99, 0.975, 0.95, 0.9, 0.8, 0.65, 0.5, 0.3):
            picked = best[scores[best] >= cut]
            print(
                cut, len(picked), int(u[picked, 3].sum()), round(u[picked, 4].sum(), 1), flush=True
            )


def package():
    """Package the two independent fits together for inference without sklearn."""
    from .predict_shadow_eaves import read

    name = "eave-returns-v1"
    card = read(WORK / (name + ".json"))
    arrays = {}
    for key, src in (("all", name), ("intact", "special")):
        with np.load(WORK / (src + ".npz")) as data:
            arrays.update({key + "_" + k: v for k, v in data.items()})
    target = WORK / "model"
    target.mkdir(exist_ok=True)
    path = target / (name + ".npz")
    np.savez_compressed(path, **arrays)
    with np.load(WORK / "train.npz") as data:
        table = data["t"]
    dev = earlier.development("train")
    keep = np.array([d["reference"]["policy"] == "intact" for d in dev])[table[:, 0].astype(int)]
    card.update(
        weights=digest(path),
        intactCandidates=int(keep.sum()),
        intactPositives=int(table[keep, 3].sum()),
        intactRoofs=len(np.unique(table[keep, 0])),
    )
    write(path.with_suffix(".json"), card)


if __name__ == "__main__":
    from .eave_choice_samples import load

    load()
    for key in ("train", "validation"):
        prepare(key)
    fit()
