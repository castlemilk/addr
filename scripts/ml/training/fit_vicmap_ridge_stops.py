"""Learn stop locations on independent Vicmap and surveyed roofs. The Cambridge roster is excluded."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import vicmap_ridge_stops as model
from . import mooroolbark_vicmap_corpus as corpus
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prior
from . import vicmap_junction_sources as sources
from .fit_mooroolbark_vicmap import seed

OUT = Path("docs/mooroolbark-residential/vicmap-ridge-stops")
WORK = Path(".run/vicmap-ridge-stops")
PARENT = sources.PARENT.parent / "36de21f755ac12cb"


def axes(k, r, rng, g):
    marks = [q for q in field.labels(k, r) if q["kind"] in model.KINDS and len(q["points"]) == 2]
    paths = np.array([q["points"] for q in marks], float).reshape(-1, 2, 2)
    kinds = np.array([model.KINDS.index(q["kind"]) for q in marks], int)
    unit = model.units(paths)
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    ids = np.flatnonzero(length >= 2.0)
    rng.shuffle(ids)
    native = sources.load(r["id"])["proposals"] if not k.startswith("ch-") else []
    for i in ids[:24]:
        for end in (0, 1):
            p = paths[i, end]
            u = unit[i] * (1 if end == 1 else -1)
            # A collinear survey subdivision alone does not stop the physical ridge.
            nearby = np.linalg.norm(paths - p, axis=2) * g < 0.23
            neighbors = nearby.any(1) & (np.arange(len(paths)) != i) & (length > 0.7)
            if np.any(neighbors & (kinds == kinds[i]) & (np.abs(unit @ u) > 0.985)) and not np.any(
                neighbors & (np.abs(unit @ u) < 0.94)
            ):
                continue
            yield p, u, kinds[i], length[i], "marked"
            if k.startswith("ch-"):
                continue
            for q in native:
                if q["kind"] != marks[i]["kind"]:
                    continue
                a = np.asarray(q["points"])
                along = (a - p) @ u * g
                edge = (a[1] - a[0]) * g
                size = np.linalg.norm(edge)
                if (
                    size < 2
                    or abs(edge @ u) / size < 0.973
                    or along.min() > -1.4
                    or abs(along.max()) > 2.9
                ):
                    continue
                lateral = u[::-1] * [-1, 1]
                if abs((a - p) @ lateral * g).max() > 0.55:
                    continue
                direction = edge / size * np.sign(edge @ u)
                near = a[np.argmax(along)]
                intercept = near + ((p - near) @ direction) * direction
                yield intercept, direction, kinds[i], length[i], "optical"
                break


def packet(job):
    k, r = job
    if k not in ("fit", "earlier", "added-fit", "ch-fit"):
        raise ValueError("Held-out or tuning roof in fitting")
    cv2.setNumThreads(1)
    im, roof, g = field.photo_roof(k, r)
    frame = model.StopPhoto(im, roof, g)
    rng = np.random.default_rng(seed("ridge-stop-frozen-fit/" + r["id"]))
    centres, directions, kinds, target, weights, tags = [], [], [], [], [], []
    for p, u, kind, length, tag in axes(k, r, rng, g):
        # Narrow and tilted axes reproduce the uncertainty of the actual free-running optical tracer.
        for turn in range(2 if tag == "marked" else 1):
            angle = rng.normal(0.0, 0.07) * turn
            normal = u[::-1] * [-1, 1]
            axis = u * np.cos(angle) + normal * np.sin(angle)
            centre = p + normal * rng.normal(0.0, 0.17) / g * turn
            offsets = np.r_[
                0.0,
                rng.uniform(-0.24, 0.24, 2),
                rng.choice([-1.0, 1.0], 8) * rng.uniform(0.35, 2.85, 8),
            ]
            offsets = offsets[offsets > -length + 0.85]
            if not len(offsets):
                continue
            centres.extend(centre + offsets[:, None] * axis / g)
            directions.extend([axis] * len(offsets))
            kinds.extend([kind] * len(offsets))
            target.extend(np.exp(-0.5 * (offsets / 0.38) ** 2))
            weights.extend(
                [1.0 if k.startswith("ch-") else 7.0 if tag == "marked" else 12.0] * len(offsets)
            )
            tags.append(tag)
    if not len(centres):
        return r["id"], [], [], [], tags
    xx = [
        frame.features(
            np.array(centres[i : i + 420]), np.array(directions[i : i + 420]), kinds[i : i + 420]
        )
        for i in range(0, len(centres), 420)
    ]
    return r["id"], np.concatenate(xx), np.array(target), np.array(weights), tags


def fit():
    stage = sources.groups()
    OUT.mkdir(exist_ok=True, parents=True)
    # The split validator checks local tile and photograph overlap as well as Swiss spatial cells.
    jobs = stage["fit"]
    packets = []
    stats = Counter()
    used = []
    with ProcessPoolExecutor(6) as pool:
        for uid, x, y, w, tags in pool.map(packet, jobs, chunksize=4):
            if len(x):
                packets.append((x, y, w))
                used.append(uid)
                stats.update(tags)
    x, y, w = (np.concatenate(z) for z in zip(*packets, strict=True))
    learner = HistGradientBoostingRegressor(
        max_iter=130,
        max_depth=5,
        max_leaf_nodes=23,
        min_samples_leaf=40,
        l2_regularization=2.0,
        learning_rate=0.085,
        early_stopping=False,
        random_state=57195,
    )
    with threadpool_limits(limits=3):
        learner.fit(x, y, sample_weight=w)
    dest = OUT / "stop-weights.npz"
    packed = prior.export(learner)
    np.testing.assert_allclose(
        prior.endpoint_score(packed, x[::211]), learner.predict(x[::211]), rtol=0, atol=1.0e-8
    )
    np.savez_compressed(dest, **packed)
    native = [r["id"] for k, r in jobs if not k.startswith("ch-")]
    card = dict(
        parent=PARENT.name,
        fitRoofs=sorted(used),
        enrolled=len(jobs),
        nativeUsed=len(set(used) & set(native)),
        surveyUsed=len(set(used) - set(native)),
        samples=len(y),
        features=x.shape[1],
        groups=dict(stats),
        model=old.sha(Path(model.__file__)),
        trainer=old.sha(Path(__file__)),
        weights=old.sha(dest),
        nativeTrainingSource="AI-reviewed Vicmap marks",
        surveyTrainingSource="Surveyed line endpoints",
    )
    corpus.save(OUT / "training.json", card)
    print("Trained", len(used), "roofs,", len(y), "stations", dict(stats), flush=True)


def weights():
    card = json.loads((OUT / "training.json").read_bytes())
    fn = OUT / "stop-weights.npz"
    if (
        card["parent"] != PARENT.name
        or card["model"] != old.sha(Path(model.__file__))
        or card["trainer"] != old.sha(Path(__file__))
        or card["weights"] != old.sha(fn)
    ):
        raise ValueError("Changed endpoint model, fitting recipe or parent")
    with np.load(fn, allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    fit()
