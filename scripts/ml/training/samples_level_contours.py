"""Materialise features exclusively on the build and calibration sites."""

from collections import Counter

import cv2

from .. import level_contours as geom
from . import data_level_contours as d
from .reserve_level_contours import OLD, OUT, WORK, digest, seal


def batch(role):
    rows = d.development(role)
    cases = []
    previous = None
    for r in rows:
        if previous != r["sha"]:
            previous = r["sha"]
            sc = d.scene(r["photo"], previous, r["id"].startswith("prior-"))
        g = r["g"]
        for task, p, y in d.examples(r):
            proposals = []
            for opt, x in geom.generate(sc, p, g):
                delta = opt.shape - p
                hit = delta.intersection(y).area
                proposals.append(
                    dict(
                        kind=opt.kind,
                        x=x,
                        precision=hit / delta.area,
                        hit=hit * g * g,
                        extra=(delta.area - hit) * g * g,
                        loss=(p - opt.shape).area * g * g,
                    )
                )
            cases.append(
                dict(
                    id=r["id"],
                    src=r["src"],
                    task=task,
                    proposals=proposals,
                    missing=(y - p).area * g * g,
                )
            )
    print(
        role,
        len(rows),
        len(cases),
        Counter((q["kind"], q["precision"] > 0.88) for r in cases for q in r["proposals"]),
    )
    return cases


def files():
    return {
        str(f): digest(f)
        for f in [
            geom.__file__,
            d.__file__,
            __file__,
            OLD / "annotations.json",
            OLD / "split.json",
            OUT / "levels.json",
            OUT / "split.json",
        ]
    }


def main():
    cv2.setNumThreads(1)
    seal(
        WORK / "samples.json",
        dict(files=files(), train=batch("train"), calibration=batch("calibration")),
    )


if __name__ == "__main__":
    main()
