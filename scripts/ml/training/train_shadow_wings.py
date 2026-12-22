"""Learn simultaneous plane intersections using a different set of roofs from evaluation."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier

from .. import roof_plane_intersections as previous
from .. import roof_shadow_wings as model
from . import train_pitch_meetings as prior
from .shadow_plane_sources import OUT, WORK
from .validate_valley_geographies import digest, read, write


def labels(row, p):
    ref = prior.survey_lines(row, "valley")
    paths = p[:, [[0, 1], [0, 2]]].reshape(-1, 2, 2)
    hits = prior.reference_pairs(paths, ref).reshape(len(p), 2, -1)
    single = hits.any(2)
    pair = np.zeros(len(p), bool)
    if len(ref) > 1:
        deltas = np.linalg.norm(ref[:, None, :, None] - ref[None, :, None, :], axis=4).min((2, 3))
        linked = (deltas < 0.52) & (~np.eye(len(ref), dtype=bool))
        pair = (hits[:, 0] @ linked * hits[:, 1]).any(1)
    rivals = np.vstack([prior.survey_lines(row, k) for k in ("ridge", "hip", "step")])
    wrong = prior.reference_pairs(paths, rivals).reshape(len(p), 2, -1).any((1, 2))
    return np.column_stack([pair, single, wrong])


def collect_one(r):
    photo = prior.image(r)
    roof = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    g = r["metresPerPixel"]
    fit = previous.registration.locate(photo, roof, g)
    batch = model.bank(photo, roof, g, np.array(fit["offset"] if fit else [0.0, 0.0]))
    if not batch:
        return
    p, x = batch
    return x, labels(r, p), len(p), bool(fit)


def collect():
    train, _ = prior.groups()
    rows = []
    with ProcessPoolExecutor(5, initializer=prior.initialise_runtime) as pool:
        for i, b in enumerate(pool.map(collect_one, train, chunksize=5), 1):
            if b:
                rows.append(b)
            if i % 100 == 0:
                print(
                    i,
                    len(rows),
                    sum(q[2] for q in rows),
                    sum(q[1][:, 0].sum() for q in rows),
                    flush=True,
                )
    xx, yy, n, aligned = zip(*rows, strict=True)
    x, y = np.vstack(xx), np.vstack(yy)
    target = WORK / "wings.npz"
    np.savez(target, x=x, y=y, n=n)
    write(
        OUT / "wing-bank.json",
        dict(
            sha=digest(target),
            roofs=len(rows),
            roster=len(train),
            aligned=sum(aligned),
            features=x.shape[1],
            rows=len(x),
            pairs=int(y[:, 0].sum()),
            atLeastOne=int(y[:, 1:3].any(1).sum()),
            tiles=sorted({r["spatialGroup"] for r in train}),
            source=digest(prior.src.OUT / "train-annotations.jsonl.gz"),
        ),
    )


def fit():
    summary = read(OUT / "wing-bank.json")
    path = WORK / "wings.npz"
    if digest(path) != summary["sha"]:
        raise ValueError("Training data changed")
    with np.load(path) as b:
        x, y, n = b["x"], b["y"], b["n"]
    if not np.isfinite(x).all():
        raise ValueError("Invalid geometry")
    w = np.where(y[:, 0], 9.0, 1.0 + 1.3 * y[:, 3] + 0.5 * y[:, 1:3].any(1)) / np.maximum(
        1.0, (np.repeat(n, n) / 150) ** 0.55
    )
    clf = HistGradientBoostingClassifier(
        max_iter=105,
        max_leaf_nodes=12,
        max_depth=7,
        learning_rate=0.11,
        l2_regularization=1.7,
        random_state=744,
        early_stopping=False,
    )
    clf.fit(x, y[:, 0], sample_weight=w)
    weights = prior.export(clf)
    np.testing.assert_allclose(
        prior.model.parent.probability(x[::71], weights),
        clf.predict_proba(x[::71])[:, 1],
        atol=1e-6,
    )
    dest = previous.MODEL.with_name("shadow-wings-v1.npz")
    prior.write_atomic_npz(dest, weights)
    info = dict(
        sha256=digest(dest),
        version=dest.stem,
        train=summary,
        parent=previous.weights()[0]["sha256"],
    )
    write(OUT / "wings.json", info)
    print(info["sha256"], summary["pairs"], len(x), flush=True)


if __name__ == "__main__":
    collect()
    fit()
