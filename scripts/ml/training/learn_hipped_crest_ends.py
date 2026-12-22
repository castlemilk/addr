"""Learn finite endpoints from the two diagonal hips visible on independent roofs."""

import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .. import hipped_crest_path as expert
from . import learn_joined_gables as fit

data, cases, old = fit.data, fit.cases, fit.old


def geometry(r):
    frames = [
        expert.field.metric(cases.prior.footprint(r[k]), r["g"]) for k in ("sourceEave", "peerEave")
    ]
    return frames, expert.geo.shared_edges(*frames)


def labels(points, c, refs, which):
    q = np.zeros(len(points))
    for r in refs:
        ref = r["source"][::-1] if which == 0 else r["peer"]
        u = expert.geo.unit(ref[1] - ref[0])
        xy = abs((points - ref[1]) @ expert.geo.normal(u))
        delta = abs((points - ref[1]) @ u)
        error = abs((c - ref[0]) @ expert.geo.normal(u))
        quality = np.exp(-0.5 * (np.maximum(xy, error) / 0.48) ** 1.5) * (
            0.22 + 0.78 * np.exp(-0.5 * (delta / 1.15) ** 1.4)
        )
        q = np.maximum(q, quality)
    return q


def sample(r):
    cv2.setNumThreads(1)
    frames, walls = geometry(r)
    if not walls:
        return None
    origin = cases.image(r)
    secondary = data.second(r)
    refs, _ = cases.reference(r)
    rng = np.random.default_rng(zlib.crc32(r["source"].encode()))
    anchors = []
    for ref in refs:
        p = np.stack([ref["source"], ref["peer"]])
        u = expert.geo.unit(p[1, 1] - p[1, 0])
        for sign in (-1, 1):
            offset = sign * rng.uniform(0.12, 0.95)
            off = expert.geo.normal(u) * offset
            z = p + off
            z[0, 0] += rng.uniform(-2.5, 2.5) * u
            z[1, 1] += rng.uniform(-1.8, 2.2) * u
            anchors.append(z)
    # Negatives include apparently regular shared walls that survey planes show have no crossing.
    for a, b, u in walls[:1]:
        c = a + (b - a) * rng.uniform(0.34, 0.66)
        s = expert.geo.side_span(frames[0], c, -u)
        t = expert.geo.side_span(frames[1], c, u)
        if s is not None and t is not None:
            anchors.append(np.stack([s[::-1], t]))
    xs, ys = [], []
    for i, base in enumerate(anchors):
        im = origin if i % 2 == 0 else secondary
        pix = np.asarray(im.convert("RGB"), "float32") / 255
        for c, arms in expert.alternatives(frames, walls, base, pix, r["g"]):
            for k, (ends, x) in enumerate(arms):
                y = labels(ends, c, refs, k)
                xs.append(x)
                ys.append(y)
    if xs:
        return np.concatenate(xs), np.concatenate(ys)


def fit_ends():
    roof_pairs = cases.records("train") + data.records("train")
    if len({tuple(sorted([r["source"], r["peer"]])) for r in roof_pairs}) != len(roof_pairs):
        raise ValueError("Duplicate fitting pair")
    with ProcessPoolExecutor(5) as pool:
        parts = [q for q in pool.map(sample, roof_pairs, chunksize=4) if q is not None]
    x = np.concatenate([v[0] for v in parts])
    y = np.concatenate([v[1] for v in parts])
    w = np.concatenate([np.full(len(v[1]), 1 / np.sqrt(len(v[1]))) for v in parts])
    w *= 0.45 + 1.55 * np.sqrt(y)
    w /= w.mean()
    estimator = HistGradientBoostingRegressor(
        max_iter=170,
        max_leaf_nodes=19,
        max_depth=5,
        learning_rate=0.064,
        min_samples_leaf=35,
        l2_regularization=3,
        random_state=7341,
        early_stopping=False,
    )
    estimator.fit(x, y, sample_weight=w)
    head = fit.old_fit.fit.previous.prior.trees.export(estimator)
    file = data.OUT / "hip-ends.npz"
    if not np.allclose(
        expert.geo.base.core.parent.endpoint_score(head, x[::33]),
        estimator.predict(x[::33]),
        atol=1e-7,
    ):
        raise ValueError("Hip-end weights changed during export")
    np.savez_compressed(file, **head)
    old.corpus.save(
        data.OUT / "hip-ends.json",
        dict(
            sha256=data.sha(file),
            fittingPairs=len(roof_pairs),
            usablePairs=len(parts),
            finiteEnds=len(y),
        ),
    )
    print(len(parts), "usable adjoining pairs,", len(y), "measured end hypotheses", flush=True)


if __name__ == "__main__":
    fit_ends()
