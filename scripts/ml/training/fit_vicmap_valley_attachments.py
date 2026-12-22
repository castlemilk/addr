"""Fit an image-based valley classifier at inward eave returns from separate roof marks."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .. import vicmap_valley_attachments as model
from . import fit_vicmap_valley_conflicts as fit
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as trees
from . import vicmap_valley_alternates as alternates
from . import vicmap_valley_conflict_data as data
from .fit_mooroolbark_vicmap import seed
from .vicmap_valley_conflict_data import OUT


def samples(job):
    k, r = job
    if k not in ("fit", "added-fit", "earlier", "ch-fit"):
        raise ValueError("Wrong training split")
    cv2.setNumThreads(1)
    im, roof, g = field.photo_roof(k, r)
    frame = model.ReturnPhoto(im, roof, g)
    if not len(frame.notches):
        return None
    rng = np.random.default_rng(seed("return-to-notch/" + r["id"]))
    marks = field.labels(k, r)
    targets = fit.Targets(marks, g, k.startswith("ch-"))
    raw = data.input_for(k, r)
    lines = raw["proposals"] + raw["previous"] + alternates.candidates(k, r, raw)
    points = []
    y = []
    w = []
    counts = Counter()
    seen = set()

    def add(path, tag):
        if model.conflict.length(path, g) < 1.4:
            return
        arr = frame.orient(path)
        if arr is None:
            return
        p, c = arr
        # Deduplicate equal optical lines, reflected endpoint order, and repeated training examples per roof.
        key = tuple(np.rint(p.ravel() * g / 0.065).astype(int))
        if key in seen:
            return
        seen.add(key)
        m = p * g
        hit, soft = targets.best(m, targets.near(m, "valley"))
        if hit or soft >= 0.78:
            present = 1
        else:
            opposition = max(
                (targets.best(m, targets.near(m, kind))[0] for kind in ("ridge", "hip", "none")),
                default=0.0,
            )
            if opposition or (k.startswith("ch-") and soft < 0.50):
                present = 0
            else:
                return
        points.append((p, c))
        y.append(present)
        w.append(2.3 if tag == "observed model line" else 1.0)
        counts[(tag, "valley" if present else "other")] += 1

    for q in lines:
        if len(q["points"]) == 2:
            add(np.asarray(q["points"]), "observed model line")
    for m in marks:
        if len(m["points"]) != 2:
            continue
        p = np.asarray(m["points"])
        pair = frame.orient(p)
        if pair is None:
            continue
        p, c = pair
        direction = model.conflict.unit(p)
        normal = direction[::-1] * [-1, 1]
        add(p, "marked line")
        for _ in range(18 if m["kind"] == "valley" else 3):
            q = fit.jitter(p, g, rng, rng.choice([0.20, 0.40, 0.78, 1.35]), 0.40)
            q[0] += direction * rng.uniform(-0.25, 0.85) / g
            q[1] -= direction * rng.uniform(-0.20, 0.85) / g
            add(q, "perturbed mark")
            if m["kind"] == "valley":
                # Negative examples can reach the same eave corner but start on the wrong pitched face.
                q = np.array(
                    [
                        q[0] + normal * rng.choice([-1.0, 1.0]) * rng.uniform(0.60, 2.0) / g,
                        frame.notches[c] + normal * rng.normal(0, 0.24) / g,
                    ]
                )
                add(q, "alternate joint")
    if not y:
        return None
    return (
        r["id"],
        frame.evidence(points),
        np.array(y),
        np.array(w) * (2.7 if not k.startswith("ch-") else 1.0),
        counts,
    )


def train():
    jobs = data.enrollment()["fit"]
    parts = []
    used = []
    counts = Counter()
    with ProcessPoolExecutor(6) as pool:
        for packet in pool.map(samples, jobs, chunksize=2):
            if packet:
                uid, x, y, w, m = packet
                used.append(uid)
                parts.append((x, y, w))
                counts.update(m)
    x, y, w = (np.concatenate(z) for z in zip(*parts, strict=True))
    w *= np.where(y == 1, min(5.0, np.sqrt(w[y == 0].sum() / w[y == 1].sum())), 1.0)
    estimator = HistGradientBoostingClassifier(
        max_iter=140,
        max_depth=4,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=3.0,
        early_stopping=False,
        learning_rate=0.065,
        random_state=11035,
    )
    with threadpool_limits(limits=3):
        estimator.fit(x, y, sample_weight=w)
    packed = trees.export(estimator)
    np.testing.assert_allclose(
        trees.endpoint_score(packed, x[::57]),
        estimator.decision_function(x[::57]),
        rtol=0,
        atol=1.0e-8,
    )
    dest = OUT / "attachment-weights.npz"
    np.savez_compressed(dest, **packed)
    corpus.save(
        OUT / "attachment-training.json",
        dict(
            roofs=sorted(used),
            nativeRoofs=sum(not k.startswith("ch-") and r["id"] in used for k, r in jobs),
            samples=len(y),
            positives=int(y.sum()),
            negatives=int((y == 0).sum()),
            counts={" / ".join(k): v for k, v in counts.items()},
            weights=old.sha(dest),
            source=old.sha(Path(model.__file__)),
            trainer=old.sha(Path(__file__)),
            enrollment=old.sha(OUT / "enrollment.json"),
        ),
    )
    print("Trained valley attachment", len(used), len(y), int(y.sum()), flush=True)


@lru_cache(maxsize=1)
def weights():
    c = json.loads((OUT / "attachment-training.json").read_bytes())
    dest = OUT / "attachment-weights.npz"
    if (
        c["source"] != old.sha(Path(model.__file__))
        or c["trainer"] != old.sha(Path(__file__))
        or c["weights"] != old.sha(dest)
        or c["enrollment"] != old.sha(OUT / "enrollment.json")
    ):
        raise ValueError("Changed attachment model or roster")
    with np.load(dest, allow_pickle=False) as z:
        return dict(z)


if __name__ == "__main__":
    train()
