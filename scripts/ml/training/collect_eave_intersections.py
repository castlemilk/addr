"""Only ungraded starting geometry and native masks may be used here."""

import cv2
from shapely import Polygon

from . import samples_eave_intersections as samples
from .reserve_eave_intersections import SPLIT, digest, fresh, prev, read, seal, verify, windows


def main():
    verify()
    cv2.setNumThreads(1)
    windows_by_id = {z["id"]: z for z in read(windows.WINDOWS) + read(fresh.EXT)}
    # A replay of the actual wide detector with its close-crop fallback.
    inputs = {
        r["id"]: r["options"][0]["shape"]
        for path in (prev.WORK / "score-assembly.json", prev.WORK / "extra-assembly.json")
        for r in (read(path)["rows"] if path.name == "score-assembly.json" else read(path))
        if r["role"] != "local"
    }
    rows = []
    for k, t in read(SPLIT)["rows"].items():
        if t["role"] in ("train", "calibration"):
            continue
        w = windows_by_id[k]
        p = w["initial"] if t["role"] == "local" else inputs[k]
        sc = samples.frame(w)
        choices = [samples.encode(z) for z in samples.geom.generate(Polygon(*p), sc, w["g"])]
        rows.append(
            dict(id=k, key=k, role=t["role"], g=w["g"], sha=w["sha"], start=p, opts=choices)
        )
    print(len(rows), sum(len(r["opts"]) for r in rows))
    seal(
        samples.HOLD,
        dict(
            files={
                str(f): digest(f)
                for f in [
                    SPLIT,
                    windows.WINDOWS,
                    fresh.EXT,
                    samples.__file__,
                    __file__,
                    samples.geom.__file__,
                ]
            },
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
