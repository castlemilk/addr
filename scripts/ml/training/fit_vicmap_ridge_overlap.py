"""Learn where to divide staggered ridge observations on development-only roof photographs."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .. import vicmap_ridge_overlap as model
from .. import vicmap_ridge_stops as station
from . import fit_vicmap_stop_distance as observed
from . import mooroolbark_vicmap_corpus as corpus
from . import rank_vicmap_fold_vectors as first
from . import train_vicmap_fold_field as field
from . import train_vicmap_junction_folds as old
from . import train_vicmap_long_folds as prior
from . import vicmap_junction_sources as sources
from .fit_mooroolbark_vicmap import seed
from .fit_vicmap_ridge_stops import OUT


def data(k, r, training):
    if training and k not in ("fit", "added-fit", "earlier", "ch-fit"):
        raise ValueError("Wrong training roof")
    if not training and k not in ("tune", "ch-train", "ch-extra", "ch-gate-dev"):
        raise ValueError("Blind roof in calibration")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed("staggered-ridge/" + r["id"]))
    im, roof, g = field.photo_roof(k, r)
    f = station.StopPhoto(im, roof, g)
    ms = [
        v
        for v in field.labels(k, r)
        if v["kind"] in station.KINDS
        and len(v["points"]) == 2
        and np.linalg.norm(np.diff(v["points"], axis=0)) * g > 2.0
    ]
    paths = np.array([m["points"] for m in ms]).reshape(-1, 2, 2)
    rows = []

    def store(a, b, truth, tag, w):
        option = model.layout(a, b, g)
        if option is not None:
            peer, v = option
            # The label is how much of the overlap belongs beyond this tip's physical end.
            target = np.clip(((a[1] - truth) @ station.units(a[None])[0]) * g, 0, v[2])
            rows.append(((a, peer, v), float(target / v[2]), tag, w))

    for i, m in enumerate(ms):
        a = paths[i]
        for j in (0, 1):
            o = a[[1 - j, j]]
            p = o[1]
            if station.sample(f.eave, p.reshape(1, 1, 2)).item() < 0.45:
                continue
            u = station.units(o[None])[0]
            cross = u[::-1] * [-1, 1]
            neighbors = []
            for n, z in enumerate(paths):
                if n == i:
                    continue
                idx = np.argmin(np.linalg.norm(z - p, axis=1))
                if np.linalg.norm(z[idx] - p) * g < 0.38:
                    v = station.units(z[[idx, 1 - idx]][None])[0]
                    if u @ v > 0.7:
                        neighbors.append(
                            (
                                v,
                                "observed bend"
                                if ms[n]["kind"] == m["kind"]
                                else "observed fold junction",
                            )
                        )
            if not neighbors:
                neighbors = [(u, "perturbed span")]
            for v, tag in neighbors:
                for _ in range(5 if tag != "perturbed span" else 2):
                    # The two independent observations overtrace their own sides of an internal node.
                    overshoot = rng.uniform(0.30, 2.7)
                    back = rng.uniform(-0.20, 1.65)
                    v2 = v + cross * rng.normal(0, 0.085)
                    v2 /= np.linalg.norm(v2)
                    noise = cross * rng.normal(0, 0.32) / g
                    anchor = p + noise
                    primary = np.array(
                        [o[0], p + overshoot * u / g + cross * rng.normal(0, 0.18) / g]
                    )
                    neighbor = np.array(
                        [anchor - back * v2 / g, anchor + rng.uniform(1.5, 4.8) * v2 / g]
                    )
                    store(
                        primary,
                        neighbor,
                        p,
                        tag,
                        4.0
                        if tag == "observed bend"
                        else 1.8
                        if tag == "observed fold junction"
                        else 0.7,
                    )
                    # Real correctly stopped ridge with an unrelated neighboring trace.
                    if rng.random() < 0.42:
                        peer = neighbor + cross * rng.choice([-1, 1]) * rng.uniform(0.52, 1.55) / g
                        store(o, peer, p, "unchanged stop", 1.6)
    # Actual ridge detections on local imagery and predictions in the fitted survey cells.
    if not k.startswith("ch-") or (first.WORK / "vectors/rank" / (r["id"] + ".npz")).is_file():
        raw = [q for q, t, tag in observed.observed(k, r, im, g) if t == "ridge"]
        if not k.startswith("ch-"):
            raw.extend(
                np.array(q["points"])
                for q in sources.load(r["id"])["vicmap"]
                if q["kind"] == "ridge"
            )
        for i, a in enumerate(raw):
            for j in (0, 1):
                p = a[[1 - j, j]]
                u = station.units(p[None])[0]
                length = np.linalg.norm(p[1] - p[0]) * g
                if length < 2:
                    continue
                options = []
                for m, z in zip(ms, paths, strict=True):
                    if m["kind"] != "ridge":
                        continue
                    along = (z - p[0]) @ u * g
                    side = np.abs((z - p[0]) @ (u[::-1] * [-1, 1])) * g
                    share = min(length, along.max()) - max(0.0, along.min())
                    if (
                        share / max(length, np.linalg.norm(z[1] - z[0]) * g) > 0.47
                        and side.max() < 0.52
                        and abs(station.units(z[None])[0] @ u) > 0.976
                    ):
                        options.append((side.mean(), z[along.argmax()]))
                if options:
                    truth = min(options, key=lambda q: q[0])[1]
                    for n, b in enumerate(raw):
                        if i != n:
                            store(p, b, truth, "observed model pair", 9.0)
    if not rows:
        return None
    cases, targets, tags, w = zip(*rows, strict=True)
    x = model.features(f, cases, observed.FIRST())
    common = np.array([c[2][2] for c in cases])
    return (
        r["id"],
        x,
        np.array(targets),
        np.array(w) * (2.3 if not k.startswith("ch-") else 1.0),
        list(tags),
        common,
    )


def packet(job):
    return data(*job, True)


def train():
    used = []
    groups = Counter()
    parts = []
    with ProcessPoolExecutor(6) as pool:
        for result in pool.map(packet, sources.groups()["fit"], chunksize=4):
            if result:
                uid, x, y, w, tags, _ = result
                used.append(uid)
                groups.update(tags)
                parts.append((x, y, w))
    x, y, w = (np.concatenate(part) for part in zip(*parts, strict=True))
    learner = HistGradientBoostingRegressor(
        max_iter=95,
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=22,
        l2_regularization=3.5,
        learning_rate=0.065,
        early_stopping=False,
        random_state=6844,
    )
    with threadpool_limits(limits=3):
        learner.fit(x, y, sample_weight=w)
    pack = prior.export(learner)
    np.testing.assert_allclose(
        prior.endpoint_score(pack, x[::100]), learner.predict(x[::100]), atol=1e-8
    )
    dest = OUT / "overlap-weights.npz"
    np.savez_compressed(dest, **pack)
    corpus.save(
        OUT / "overlap-training.json",
        dict(
            roofs=sorted(used),
            groups=groups,
            samples=len(y),
            source=old.sha(Path(model.__file__)),
            trainer=old.sha(Path(__file__)),
            first=old.sha(OUT / "stop-weights.npz"),
            weights=old.sha(dest),
        ),
    )
    print("Overlap training", len(used), len(y), dict(groups), flush=True)


@lru_cache(maxsize=1)
def weights():
    c = json.loads((OUT / "overlap-training.json").read_bytes())
    dest = OUT / "overlap-weights.npz"
    if (
        c["source"] != old.sha(Path(model.__file__))
        or c["trainer"] != old.sha(Path(__file__))
        or c["weights"] != old.sha(dest)
        or c["first"] != old.sha(OUT / "stop-weights.npz")
    ):
        raise ValueError("Changed overlap model")
    with np.load(dest, allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    train()
