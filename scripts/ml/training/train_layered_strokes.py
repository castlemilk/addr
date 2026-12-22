"""Learn optical support for individual folds, including near misses on steps."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import train_side_pitches as bank
from .train_layered_pitches import (
    MODEL,
    OUT,
    WORK,
    core,
    data,
    digest,
    observe,
    parent,
    read,
    write,
)

TARGET = MODEL.with_name("pitch-strokes-v1.npz")


def extract(job):
    row, record = job
    path = bank.BANK / (row["id"] + ".npz")
    if digest(path) != record["sha"]:
        raise ValueError("Changed line features")
    ctx = observe(row, record)
    if ctx is None:
        raise ValueError(row["id"])
    with np.load(path, allow_pickle=False) as z:
        p = z["p"]
        profile = core.sample(ctx, core.layers(ctx), p[:, 0], p[:, 1])
        return (
            np.column_stack([z["x"][:, :20], profile]).astype("f4"),
            z["hit"],
            np.where(z["hit"], 4.0, 1.0 + z["hard"] + 0.5 * z["near"]),
        )


def main():
    source = bank.BANK / "index.json"
    if digest(source) != parent.weights()[0]["index"]:
        raise ValueError("Changed split")
    records = {r["id"]: r for r in read(source)["train"]}
    tasks = [(r, records[r["id"]]) for r in data.groups()[0] if r["id"] in records]
    with ProcessPoolExecutor(3, initializer=data.initialise_runtime) as pool:
        rows = []
        for i, q in enumerate(pool.map(extract, tasks, chunksize=8), 1):
            rows.append(q)
            if i % 200 == 0:
                print(i, "roofs", flush=True)
    x = np.vstack([t[0] for t in rows])
    target = np.concatenate([t[1] for t in rows])
    w = np.concatenate([t[2] for t in rows])
    batch = WORK / "strokes.npz"
    data.write_atomic_npz(batch, dict(x=x, target=target, w=w))
    clf = HistGradientBoostingClassifier(
        max_iter=90,
        max_leaf_nodes=15,
        max_depth=5,
        min_samples_leaf=32,
        l2_regularization=3.0,
        learning_rate=0.09,
        random_state=165,
        early_stopping=False,
    )
    clf.fit(x, target, sample_weight=w)
    tree = data.export(clf)
    np.testing.assert_allclose(
        parent.base.planes.parent.parent.parent.probability(x[::137], tree),
        clf.predict_proba(x[::137])[:, 1],
        atol=1e-6,
    )
    data.write_atomic_npz(TARGET, tree)
    result = dict(
        sha256=digest(TARGET),
        features=read(OUT / "trained.json")["features"],
        source=digest(source),
        batch=digest(batch),
        roofs=len(rows),
        lines=len(x),
        positive=int(target.sum()),
    )
    print(result, flush=True)
    write(OUT / "strokes.json", result)


if __name__ == "__main__":
    main()
