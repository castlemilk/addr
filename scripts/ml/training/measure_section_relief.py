"""Generate optional laser evidence. No labels or ground-truth heights are read."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from shapely import from_wkt

from .. import roof_section_relief as heights
from .collect_contact_rows import load
from .contact_heights import GROUPS, ORIGINS, SOURCES, WORK, digest, frames, read, write


def build(group, tiles):
    rows, base = load(group)
    by = defaultdict(list)
    for r in rows:
        if "position" in r:
            by[tiles[r["uid"]]].append(r)
    a = np.full((len(base), 52), np.nan, dtype="f4")
    src = read(SOURCES)["tiles"]
    for t, items in by.items():
        if not (ORIGINS / (t + ".json")).exists() or "path" not in src[t]:
            continue
        loc = read(ORIGINS / (t + ".json"))
        f = Path(src[t]["path"])
        if digest(f) != src[t]["sha256"]:
            raise ValueError("Wrong grid")
        with rasterio.open(f) as grid:
            h = grid.read(1, masked=True).astype("f4").filled(np.nan)
        for r in items:
            reg = loc[r["uid"]]
            if reg["fit"] < 0.95:
                continue
            g = r["g"]
            vec = heights.relief(h, from_wkt(r["p"]), r["ring"], g, np.array(reg["lo"]) * g)
            if vec is not None:
                a[r["position"]] = vec
    file = WORK / (group + "-relief.npy")
    np.save(file, a)
    n = int(np.isfinite(a).all(1).sum())
    write(
        file.with_suffix(".json"),
        dict(
            source=digest(SOURCES),
            code=digest(Path(heights.__file__)),
            rows=digest(WORK / (group + "-contact.json")),
            n=n,
            total=len(a),
            data=digest(file),
        ),
    )
    print(group, n, len(a))


def relief_bank(g):
    file = WORK / (g + "-relief.npy")
    info = read(file.with_suffix(".json"))
    if (
        info["source"] != digest(SOURCES)
        or info["code"] != digest(Path(heights.__file__))
        or info["data"] != digest(file)
        or info["rows"] != digest(WORK / (g + "-contact.json"))
    ):
        raise ValueError("Changed surface data")
    return np.load(file)


if __name__ == "__main__":
    import sys

    groups = sys.argv[1:] or GROUPS
    tiles = {u: t for t, rows in frames(groups).items() for u, _, _ in rows}
    for g in groups:
        build(g, tiles)
