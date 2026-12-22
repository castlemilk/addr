"""Collect new image features for the frozen roof sections on development tiles only."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import Polygon

from .. import roof_eave_shadow_join as model
from . import export_eave_shade as parent
from . import freeze_eave_shade as old
from .reserve_eave_shade import archive, digest, read, save

OUT = old.OUT.parent / "eave-continuity"
WORK = old.WORK.parent / "eave-continuity"
SPLIT = OUT / "split.json"
__all__ = [
    "OUT",
    "WORK",
    "SPLIT",
    "read",
    "save",
    "digest",
    "model",
    "old",
    "parent",
    "archive",
    "feature",
    "source",
]


def source():
    return {
        str(p): digest(p)
        for p in [
            Path(__file__),
            Path(model.__file__),
            SPLIT,
            old.OUT / "train.json",
            old.OUT / "calibration.json",
            old.infer.fit.WEIGHTS,
        ]
    }


def verify():
    if parent.gate.verify() != read(parent.gate.RESULT):
        raise ValueError("Stale comparison")
    for path, expected in read(parent.LOCK).items():
        if digest(Path(path)) != expected:
            raise ValueError("Stale surfaces")
    return dict(
        files={
            str(p): digest(p)
            for p in [
                old.SPLIT,
                old.LOCK,
                old.LEVELS,
                old.LOCAL,
                parent.LOCK,
                parent.REPORT,
                parent.gate.judge.REPORT,
            ]
        },
        groups=read(old.SPLIT)["groups"],
    )


def feature(x):
    g = x["metresPerPixel"]
    p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    items = old.infer.geom.splits(p, g)
    rgb = np.asarray(archive.bank.image(x))
    lines = np.array([z.arc[[0, -1]] for z in items])
    return np.column_stack(
        [old.infer.model.sections(rgb, g, items), model.context(rgb, g, lines)]
    )


def collect(split):
    if split not in ("train", "calibration"):
        raise ValueError("Development only")
    base = old.infer.fit.table(split)["level"]
    ids = np.unique(base[:, 0]).astype(int)
    rows = archive.data(split)
    if not np.array_equal(base[:, 0], np.sort(base[:, 0])):
        raise ValueError("Unexpected order")
    with ProcessPoolExecutor(4, initializer=old.infer.fit.data.fit.init) as pool:
        parts = list(pool.map(feature, (rows[i]["input"] for i in ids), chunksize=18))
    matrix = np.vstack(parts)
    np.testing.assert_array_equal(np.repeat(ids, [len(r) for r in parts]), base[:, 0])
    np.testing.assert_array_equal(matrix[:, : base.shape[1] - 4], base[:, 4:])
    path = WORK / (split + ".npy")
    new = np.column_stack([base[:, :4], matrix])
    if not path.exists():
        np.save(path, new)
    np.testing.assert_array_equal(new, np.load(path))
    save(
        OUT / (split + ".json"),
        dict(source=source(), sha=digest(path), size=list(new.shape), buildings=len(ids)),
    )
    print(split, new.shape, len(ids))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    save(SPLIT, verify())
    for name in ("train", "calibration"):
        collect(name)
