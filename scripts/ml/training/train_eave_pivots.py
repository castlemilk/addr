"""Cross-fit a native resolution eave scorer by complete source photo."""

import pickle

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .. import eave_pivots as geom
from . import train_run_offsets as src
from .reserve_eave_pivots import OUT, ROOT, SPLIT, confirm, files, read, seal, verify

META = OUT / "lines.json"


def path(idx):
    return ROOT / f"endpoints-{idx}.pkl"


def load(idx):
    confirm(read(META)["files"])
    return pickle.loads(path(idx).read_bytes())


def main():
    verify()
    cv2.setNumThreads(1)
    rows = src.sources("train")
    valid = src.sources("calibration")
    folds = {sha: i % 3 for i, sha in enumerate(sorted({r["sha"] for r in rows}))}
    split = read(SPLIT)["roles"]
    for label, records in [("train", rows), ("calibration", valid)]:
        if {k for k, v in split.items() if v == label} != {r["id"] for r in records}:
            raise ValueError("Split mismatch")
    samples = []
    rng = np.random.default_rng(261222)
    for r in rows:
        frame = src.photo(r)
        for _, p in src.examples(r):
            x, y = geom.training_lines(p, frame, r["g"], rng)
            samples.append((x, y, folds[r["sha"]]))
    for idx in range(4):
        x = np.concatenate([x for x, y, i in samples if i != idx])
        y = np.concatenate([y for x, y, i in samples if i != idx])
        if not np.isfinite(x).all():
            raise ValueError("Non-finite evidence")
        model = HistGradientBoostingRegressor(
            max_leaf_nodes=16,
            min_samples_leaf=34,
            max_iter=84,
            early_stopping=False,
            l2_regularization=3,
            random_state=223,
        ).fit(x, y)
        file = path(idx)
        if not file.exists():
            file.write_bytes(pickle.dumps(model, protocol=5))
        check = pickle.loads(file.read_bytes())
        np.testing.assert_allclose(model.predict(x), check.predict(x), atol=1e-9)
        print("Model", idx, "samples", len(y))
    seal(
        META,
        dict(
            files=files(SPLIT, __file__, src.META, *[path(i) for i in range(4)]),
            folds=folds,
            train=len(rows),
            validation=len(valid),
            examples=len(samples),
            lines=len(y),
            features=x.shape[1],
            profile_sha=files(geom.__file__)[str(geom.__file__)],
        ),
    )


if __name__ == "__main__":
    main()
