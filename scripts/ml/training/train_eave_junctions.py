"""Train and calibrate strip junctions on separate roofs from the evaluation."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely import area, intersection
from shapely.geometry import shape

from .. import roof_strip_junctions as engine
from .check_eave_strips import footprint, image
from .eave_junction_samples import OUT, WORK, inherited, stream


def samples(part):
    if part not in ("train", "validation"):
        raise ValueError("Only development sets are available here")
    old = list(inherited(part))
    for r, z in zip(
        stream(OUT / (part + "-inputs.jsonl.gz")),
        stream(OUT / (part + "-labels.jsonl.gz")),
        strict=True,
    ):
        old.append(dict(input=r, reference=z))
    for s in old:
        r, z = s["input"], s["reference"]
        if (
            z["usage"] != part
            or z["policy"] not in {"intact", "separate"}
            or r["id"] != z["id"]
            or r["image"]["sha256"] != z["photo"]
        ):
            raise ValueError("Different target or split")
    return old


def extract(job):
    i, s = job
    cv2.setNumThreads(1)
    r, z = s["input"], s["reference"]
    roof = footprint(r["eave"])
    g = r["metresPerPixel"]
    sides, x = engine.candidates(image(r), roof, g)
    if not sides:
        return
    target = shape(z["levels"][0]["outline"])
    excess = roof.difference(target)
    remaining = excess.area * g * g
    labels = []
    for j, side in enumerate(sides):
        d = side.depths - 0.25
        clips = [side.section(v, g) for v in d]
        cuts = area(intersection(roof, clips)) * g * g
        good = area(intersection(excess, clips)) * g * g
        start = ((np.asarray(target.exterior.coords) * g - side.frame.origin) @ side.frame.basis)[
            :, 0
        ].min()
        labels.append(
            np.column_stack(np.broadcast_arrays(i, j, d, cuts - good, good, remaining, start))
        )
    return x, np.vstack(labels)


def prepare(part):
    data = samples(part)
    print(
        part,
        len(data),
        Counter((r["reference"]["policy"], r["reference"]["light"]["darkExtension"]) for r in data),
        flush=True,
    )
    with ProcessPoolExecutor(4) as pool:
        hits = [p for p in pool.map(extract, enumerate(data), chunksize=12) if p]
    x, t = [np.vstack(a) for a in zip(*hits, strict=True)]
    if not np.isfinite(x).all():
        raise ValueError("Missing geometric features")
    np.savez(WORK / (part + ".npz"), x=x, t=t)
    print(part, len(hits), "roofs with candidates", x.shape, flush=True)


# Chosen on validation after comparing two targets, their averaged scores
# and the upper area lost at several cutoffs. Never tune on the replay.
CUTOFF = 0.75


def validate(data, scores, indices, weights):
    from .check_eave_strips import predict

    counts = Counter()
    for i in np.unique(indices[scores >= CUTOFF]):
        r, z = data[i]["input"], data[i]["reference"]
        prior = predict(r)
        if prior.get("baseline"):
            continue
        g = r["metresPerPixel"]
        b = engine.scan(
            image(r),
            footprint(r["eave"]),
            g,
            prior["proposal"],
            fitted=({"cutoff": CUTOFF}, weights),
        )
        if p := b["proposal"]:
            target = shape(z["levels"][0]["outline"])
            loss = footprint(p["lower"]).intersection(target).area * g * g
            if z["policy"] == "intact" or loss > 1e-6:
                counts["harmful"] += 1
            else:
                counts["safe"] += 1
                counts["safeDark"] += int(z["light"]["darkExtension"])
    return dict(
        safe=counts["safe"],
        safeDark=counts["safeDark"],
        harmful=counts["harmful"],
        dark=sum(
            s["reference"]["policy"] == "separate" and s["reference"]["light"]["darkExtension"]
            for s in data
        ),
    )


def fit():
    from pathlib import Path

    from sklearn.ensemble import HistGradientBoostingClassifier

    from .eave_junction_samples import SOURCE_HASH, checked_inputs, digest, write
    from .train_interior_valleys import export

    checked_inputs()
    train, valid = samples("train"), samples("validation")
    with np.load(WORK / "train.npz") as a, np.load(WORK / "validation.npz") as b:
        x, t, y, u = a["x"], a["t"], b["x"], b["t"]
    index = t[:, 0].astype(int)
    count = np.bincount(index)[index]
    intact = np.array([s["reference"]["policy"] == "intact" for s in train])
    # A small, sound step is useful. No credit for deleting any upper face,
    # even if the removed excess is far larger than the damaged area.
    safe = (t[:, 3] <= 1e-6) & (t[:, 4] >= 2) & ~intact[index]
    clf = HistGradientBoostingClassifier(
        max_iter=130,
        max_leaf_nodes=14,
        max_depth=6,
        min_samples_leaf=26,
        l2_regularization=4,
        learning_rate=0.08,
        random_state=813,
        early_stopping=False,
    )
    clf.fit(x, safe, sample_weight=np.where(safe, 3, 1) * np.sqrt(18 / count))
    weights = export(clf)
    scores = engine.probability(y, weights)
    np.testing.assert_allclose(scores, clf.predict_proba(y)[:, 1], rtol=1e-8, atol=1e-10)
    validation = validate(valid, scores, u[:, 0].astype(int), weights)
    path = WORK / (engine.VERSION + ".npz")
    np.savez_compressed(path, **weights)
    card = dict(
        version=engine.VERSION,
        reviewOnly=True,
        cutoff=CUTOFF,
        weights=digest(path),
        train=len(train),
        validation=len(valid),
        trainCandidates=len(t),
        positive=int(safe.sum()),
        validationCandidates=len(u),
        validationResults=validation,
        source=SOURCE_HASH,
        previous=engine.strips.VERSION,
        trainer=digest(Path(__file__)),
        detector=digest(Path(engine.__file__)),
        strips=digest(Path(engine.strips.__file__)),
    )
    write(path.with_suffix(".json"), card)
    print(card, flush=True)


if __name__ == "__main__":
    from .eave_junction_samples import checked_inputs

    checked_inputs()
    WORK.mkdir(exist_ok=True, parents=True)
    for split in ("train", "validation"):
        prepare(split)
    fit()
