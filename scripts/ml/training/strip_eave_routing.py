"""Run photo-only continuation checks. Record inspected strips separately from edits."""

from pathlib import Path

import cv2
from shapely import Polygon
from shapely.affinity import translate

from .. import roof_eave_continuation as probe
from .extent_eave_routing import OUT, WORK, digest, read, run, save


def main():
    windows = read(OUT / "extent-inputs.json")["windows"]
    if read(OUT / "extent.json")["inputs"] != digest(
        OUT / "extent-inputs.json"
    ) or run.signature() != read(run.LOCK):
        raise ValueError("Different source windows")
    proposals = {}
    for row in read(run.INPUT)["local"]:
        k = row["code"]
        if not (frame := windows.get(k)):
            continue
        path = WORK / "chips" / (k + ".png")
        if digest(path) != frame["chipSha256"]:
            raise ValueError("Wrong photo")
        p = translate(Polygon(row["before"], row["holes"]), frame["pad"], frame["pad"])
        rgb = cv2.imread(str(path))[:, :, ::-1]
        flags = probe.continuation(p, rgb, row["g"])
        proposals[k] = dict(flags=flags, prior=row["action"]["reason"])
        print(k, flags)
    save(
        OUT / "strips.json",
        dict(
            reviewOnly=True,
            source=digest(Path(__file__)),
            probe=digest(Path(probe.__file__)),
            frames=digest(OUT / "extent-inputs.json"),
            observations=proposals,
        ),
    )


if __name__ == "__main__":
    main()
