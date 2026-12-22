"""Additional edge tests from registered heights. No roof labels."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio

from .. import roof_eave_profiles as ext
from .contact_heights import ORIGINS, SOURCES
from .section_rank_data import TESTS, bank
from .student_reference_heights import ROOT
from .student_roof_data import DEST, WORK, digest, prev, read, write


def process(job):
    tile, rows, new = job
    cv2.setNumThreads(1)
    source = read(DEST / "surfaces.json" if new else SOURCES)["tiles"][tile]
    if "path" not in source:
        return []
    if digest(Path(source["path"])) != source["sha256"]:
        raise ValueError("Different elevation data")
    if new:
        # Same locations whose byte-exact photo match is required by student_reference_heights.
        src = next(row for row in read(DEST / "sources.json")["tiles"] if row["tile"] == tile)
        mesh = dict(read(ROOT / src["site"] / (tile + ".roofs.json")))
        loc = {}
        for uid in set(r["uid"] for r in rows):
            b = prev.large.surface(mesh[uid], np.zeros(2), 0.125)[0][2].simplify(0.96)
            loc[uid] = dict(fit=1, lo=np.floor(np.array(b.bounds[:2]) + [0, 8000] - 120))
    else:
        loc = read(ORIGINS / (tile + ".json"))
    out = []
    with rasterio.open(source["path"]) as grid:
        h = grid.read(1, masked=True).astype("f4").filled(np.nan)
    for r in rows:
        v = loc[r["uid"]]
        if v["fit"] < 0.95:
            continue
        a = ext.profiles(h, r["ring"], r["g"], np.array(v["lo"]) * r["g"])
        if a is not None:
            out.append((r["position"], a))
    return out


def build(g, pool):
    rows = read(prev.WORK / "fit-contact.json" if g == "fit" else WORK / (g + "-photo.json"))[
        "rows"
    ]
    by = defaultdict(list)
    photos = read(bank.WORK / (g + "-images.json"))["photos"] if g in TESTS else None
    for r in rows:
        if "position" in r:
            by[photos[r["uid"]]["tile"] if photos else r["tile"]].append(r)
    result = np.full((sum(map(len, by.values())), 38), np.nan, dtype="f4")
    for group in pool.map(process, [(t, r, g == "new") for t, r in by.items()]):
        for i, a in group:
            result[i] = a
    out = WORK / (g + "-sides.npy")
    np.save(out, result)
    write(out.with_suffix(".json"), dict(sha=digest(out), code=digest(Path(ext.__file__))))
    print(g, len(result), int(np.isfinite(result).all(1).sum()), flush=True)


def sides(g):
    f = WORK / (g + "-sides.npy")
    if read(f.with_suffix(".json")) != dict(sha=digest(f), code=digest(Path(ext.__file__))):
        raise ValueError("Different edge measurement")
    return np.load(f)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for g in ("fit", "validation", *TESTS, "fresh", "new"):
            build(g, pool)
