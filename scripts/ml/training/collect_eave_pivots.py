"""Compute examples with independent first-stage training for each photograph fold."""

import pickle

import cv2
from shapely import Polygon

from .. import eave_chains as chains
from . import samples_eave_pivots as samples
from . import train_eave_pivots as first
from .reserve_eave_pivots import OUT, SPLIT, WORK, base, files, read, seal, verify
from .samples_run_offsets import scores

DATA = WORK / "training.pkl"
LOG = OUT / "training.json"


def batch(records, net, actual):
    for r in records:
        frame = first.src.photo(r)

        def record(p, y, mode, scope, r=r, frame=frame):
            g = r["g"]
            proposals = chains.generate(p, frame, g, net)
            return dict(
                key=r["id"],
                mode=mode,
                scope=scope,
                base=scores(p, p, y, g),
                offers=[dict(kind=a.kind, x=a.x, y=scores(p, a.poly, y, g)) for a in proposals],
            )

        for scope, y in first.src.examples(r):
            for mode, p in samples.damaged(y, r["g"], r["id"] + scope + "fit2"):
                yield record(p, y, mode, scope)
        for a in actual:
            if a["id"] == r["id"]:
                yield record(Polygon(*a["start"]), Polygon(*a["truth"]), "native", a["mode"])


def main():
    verify()
    cv2.setNumThreads(1)
    roles = read(SPLIT)["roles"]
    folds = read(first.META)["folds"]
    train = first.src.sources("train")
    calibration = first.src.sources("calibration")
    actual = [
        v
        for v in read(base.CACHE / "actual.json")["rows"]
        if roles[v["id"]] in ("train", "calibration")
    ]
    parts = {"train": [], "validation": []}
    for j in range(4):
        selected = calibration if j == 3 else [r for r in train if folds[r["sha"]] == j]
        group = "validation" if j == 3 else "train"
        for row in batch(selected, first.load(j), actual):
            parts[group].append(row)
            if len(parts[group]) % 150 == 0:
                print(j, len(parts[group]), row["key"])
    meta = {k: [len(z), sum(len(r["offers"]) for r in z)] for k, z in parts.items()}
    if not DATA.exists():
        DATA.write_bytes(pickle.dumps(parts, protocol=5))
    elif pickle.loads(DATA.read_bytes()) != parts:
        raise ValueError("Changed training samples")
    seal(
        LOG,
        dict(
            counts=meta,
            files=files(
                __file__,
                samples.__file__,
                chains.__file__,
                chains.features.__code__.co_filename,
                first.META,
                DATA,
                SPLIT,
            ),
        ),
    )
    print(meta)


if __name__ == "__main__":
    main()
