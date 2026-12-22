"""Fit an independent check on the ranker's first choice. Never fit on replay cases."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely import area, intersection
from shapely.geometry import shape

from .. import roof_eave_choice as model
from . import check_eave_strips as previous
from . import train_eave_junctions as first
from .eave_choice_samples import OUT, WORK, load, stream


def development(part):
    if part not in ("train", "validation"):
        raise ValueError("Evaluation targets are unavailable here")
    data = first.samples(part)
    for r, z in zip(
        stream(OUT / (part + "-inputs.jsonl.gz")),
        stream(OUT / (part + "-labels.jsonl.gz")),
        strict=True,
    ):
        if (
            z["usage"] != part
            or z["id"] != r["id"]
            or z["photo"] != r["image"]["sha256"]
            or z["policy"] not in ("intact", "separate")
        ):
            raise ValueError("Different training target")
        data.append(dict(input=r, reference=z))
    return data


def extract(job):
    cv2.setNumThreads(1)
    i, s = job
    r, z = s["input"], s["reference"]
    g = r["metresPerPixel"]
    roof = previous.footprint(r["eave"])
    observation = model.inspect(previous.image(r), roof, g)
    if observation is None:
        return
    sides, x, inputs = observation
    target = shape(z["levels"][0]["outline"])
    excess = roof.difference(target)
    labels = []
    for j, side in enumerate(sides):
        d = side.depths - 0.25
        clips = [side.section(v, g) for v in d]
        cuts = area(intersection(roof, clips)) * g * g
        good = area(intersection(excess, clips)) * g * g
        labels.append(
            np.column_stack(
                np.broadcast_arrays(
                    i,
                    j,
                    d,
                    cuts - good,
                    good,
                    excess.area * g * g,
                    float(z["policy"] == "intact"),
                    float(z["light"]["darkExtension"]),
                )
            )
        )
    return inputs, np.vstack(labels)


def prepare(part):
    samples = development(part)
    with ProcessPoolExecutor(4) as pool:
        data = [r for r in pool.map(extract, enumerate(samples), chunksize=14) if r]
    x, t = [np.vstack(v) for v in zip(*data, strict=True)]
    if not np.isfinite(x).all():
        raise ValueError("Missing edge evidence")
    np.savez(WORK / (part + ".npz"), x=x, t=t)
    print(part, len(samples), len(data), x.shape, flush=True)


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .predict_shadow_eaves import digest, write
    from .train_interior_valleys import export

    with np.load(WORK / "train.npz") as a, np.load(WORK / "validation.npz") as b:
        x, t, y = a["x"], a["t"], b["x"]
    idx = t[:, 0].astype(int)
    count = np.bincount(idx)[idx]
    safe = (t[:, 3] <= 1e-6) & (t[:, 4] >= np.maximum(2, 0.30 * t[:, 5])) & (t[:, 6] == 0)
    # The larger roofs supply many near-duplicate cuts. Reduce their influence.
    # Balance dark partial returns against the many well-lit intact controls.
    sample_weight = np.where(safe, 4 + t[:, 7] * 2, 1) * np.sqrt(16 / count)
    clf = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=6,
        max_leaf_nodes=16,
        min_samples_leaf=22,
        l2_regularization=3,
        learning_rate=0.08,
        early_stopping=False,
        random_state=367,
    )
    clf.fit(x, safe, sample_weight=sample_weight)
    weights = export(clf)
    q = model.junctions.probability(y, weights)
    np.testing.assert_allclose(q, clf.predict_proba(y)[:, 1], rtol=1e-8, atol=1e-10)
    path = WORK / "eave-choice-v1.npz"
    np.savez_compressed(path, **weights)
    summary = dict(
        version=path.stem,
        reviewOnly=True,
        weights=digest(path),
        train=len(development("train")),
        validation=len(development("validation")),
        candidates=len(t),
        positives=int(safe.sum()),
        roofs=len(np.unique(idx)),
        validationCandidates=len(y),
        inputs=digest(OUT / "sources.json"),
    )
    write(path.with_suffix(".json"), summary)
    print(summary, flush=True)


if __name__ == "__main__":
    load()
    for group in ("train", "validation"):
        prepare(group)
    fit()
