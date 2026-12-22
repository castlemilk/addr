"""Use out-of-fold scores to learn when moving a complete ring helps on real detector outputs."""

import cv2
import numpy as np
from shapely import Polygon
from sklearn.base import clone

from . import samples_run_offsets as samples
from . import train_run_offsets as fit
from .reserve_run_offsets import CACHE, SPLIT, WORK, digest, read, seal

DEV = WORK / "development.json"


def batch(records, net):
    ids = {r["id"] for r in records}
    actual = [e for e in read(CACHE / "actual.json")["rows"] if e["id"] in ids]
    for r in records:
        frame = fit.photo(r)

        def make(p, y, mode, scope, r=r, frame=frame):
            return samples.development_record(p, y, r["g"], mode, net, frame, r["id"], scope)

        for label, y in fit.examples(r):
            for mode, p in samples.perturb(y, r["g"], r["id"] + label):
                yield make(p, y, mode, label)
        for e in actual:
            if e["id"] == r["id"]:
                yield make(Polygon(*e["start"]), Polygon(*e["truth"]), "native", e["mode"])


def main():
    cv2.setNumThreads(1)
    net = fit.load()
    groups = fit.sources("train")
    frames = sorted({r["sha"] for r in groups})
    assignment = {sha: i % 3 for i, sha in enumerate(frames)}
    train = []
    for fold in range(3):
        part = [r for r in groups if assignment[r["sha"]] == fold]
        other = [r for r in groups if assignment[r["sha"]] != fold]
        if {r["src"] for r in part} & {r["src"] for r in other}:
            raise ValueError("Source collision")
        x, y, w, _ = fit.sample(other)
        if not np.isfinite(x).all():
            raise ValueError("Invalid features")
        detector = clone(net).fit(x, y, sample_weight=w)
        print("Fold", fold, len(part), len(other))
        train += list(batch(part, detector))
    calibration = list(batch(fit.sources("calibration"), net))
    print(len(train), len(calibration), sum(len(r["choices"]) for r in train))
    seal(
        DEV,
        dict(
            train=train,
            calibration=calibration,
            folds=assignment,
            files={
                str(f): digest(f)
                for f in (
                    CACHE / "actual.json",
                    fit.META,
                    SPLIT,
                    samples.__file__,
                    fit.lines.__file__,
                    __file__,
                )
            },
        ),
    )


if __name__ == "__main__":
    main()
