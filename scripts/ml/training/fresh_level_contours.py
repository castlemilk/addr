"""Run fixed networks on four new labelled windows. The fifth window was parkland."""

import cv2

from . import (
    corners_level_contours as corner,
)
from . import (
    data_level_contours as d,
)
from . import (
    predict_level_contours as broad,
)
from .reserve_level_contours import OUT, WORK, digest, seal

LOCK = OUT / "hold-lock.json"
PRED = WORK / "hold-predictions.json"
LABEL = OUT / "check-levels.json"


def main():
    cv2.setNumThreads(1)
    first = broad.train.reload()
    state = corner.load()
    fresh = d.annotations(OUT / "hold.json", ("check",))
    seal(LABEL, fresh)
    rows = []
    for r in fresh["rows"]:
        sc = d.scene(r["photo"], r["sha"])
        g = r["g"]
        for task, p, _ in d.examples(r):
            proposal = broad.predict(sc, p, g, *first)
            extras = corner.result(sc, p, g, state, [])
            rows.append(dict(id=r["id"], src=r["src"], g=g, task=task, corner=extras, **proposal))
    seal(PRED, rows)
    seal(
        LOCK,
        dict(files={str(f): digest(f) for f in [__file__, PRED, corner.LOCK, broad.BIND, LABEL]}),
    )
    print(len(rows), "trials")


if __name__ == "__main__":
    main()
