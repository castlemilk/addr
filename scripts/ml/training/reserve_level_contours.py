"""Reserve unshared local Vicmap areas. No aerial or labels enter selection."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from ..roof_storage import tiles
from . import mooroolbark_vicmap_corpus as vic
from .sam_corner_anchors import digest, read


def seal(file, data):
    data = json.loads(json.dumps(data, allow_nan=False))
    if not file.exists():
        vic.save(file, data)
    if read(file) != data:
        raise ValueError(str(file))


WORK = Path(".run/roof-model-loop/level-contours")
OUT = Path("docs/roof-model-loops/level-contours")
ROOT = Path("data/training/roof-surfaces/20261217-level-contours")
LOCK = OUT.parent / "landmark-eaves/decision.json"
SPLIT = OUT / "split.json"
CAT = WORK / "catalog.json"
BASE = "8d1bbc7917d68e0ada0160656125e831f434bbd2983c85541477b93da6626ed6"
OLD = OUT.parent / "local-returns"
FIXED = WORK.parent / "roof-decoder/catalog.json"
ADDRESS = Path("data/vicmap/vicmap-address-mooroolbark.geojson")


def verify():
    if digest(LOCK) != BASE:
        raise ValueError("Parent")
    for file, h in read(LOCK)["files"].items():
        if digest(file) != h:
            raise ValueError(file)
    for f, h in read(OUT.parent / "eave-pairs/decision.json")["files"].items():
        if digest(f) != h:
            raise ValueError(f)


def blocked():
    used = set()
    for r in read(FIXED):
        x, y = r["origin"]
        used.update(vic.tile_keys([x, y, x + r["w"], y + r["h"]]))
    for r in read(OLD / "split.json")["rows"].values():
        used.update(vic.tile_keys(r["bounds"]))
    for r in read(Path("docs/mooroolbark-residential/roof-redraw/current.json"))["cases"]:
        used.update(tuple(t[:2]) for t in r.get("context", r)["tiles"])
    for r in vic.records(vic.REPORT / "corpus.jsonl"):
        used.update(tuple(t[:2]) for t in r["tiles"])
    return used


def available(records):
    hits = Counter()
    for ft in records:
        p = ft["properties"]
        if " MOOROOLBARK 3138" not in p["ezi_address"] or p["is_primary"] != "Y":
            continue
        lon, lat = ft["geometry"]["coordinates"]
        x = int((lon + 180) * 2**20 / 360)
        y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) * 2**19)
        if 947488 < x < 947663 and 643205 < y < 643397:
            hits[x, y] += 1
    return hits


def reserve(archive):
    old = blocked()
    avoid = {(x + i, y + j) for x, y in old for i in range(-2, 3) for j in range(-2, 3)}
    cells = available(read(ADDRESS)["features"])
    points = sorted(k for k, n in cells.items() if n >= 1)
    rows = {}
    for j in np.random.default_rng(171247).permutation(len(points)):
        x, y = points[j]
        rect = [(x - 1) * 256, (y - 1) * 256, (x + 2) * 256, (y + 2) * 256]
        keys = set(vic.tile_keys(rect))
        if (
            keys & avoid
            or not keys.issubset(archive.index)
            or not 4 <= sum(cells[k] for k in keys) <= 17
        ):
            continue
        n = len(rows)
        role = "train" if n < 16 else "calibration" if n < 21 else "check"
        k = role[0].upper() + str(n + 1).zfill(2) if role != "check" else "H" + str(n + 1)
        lat = math.degrees(math.atan(math.sinh(math.pi * (1 - (y + 0.5) / 2**19))))
        rows[k] = dict(
            id=k,
            role=role,
            bounds=rect,
            g=vic.zoom_mpp(lat, 20),
            photo=str(ROOT / "chips" / (k + ".png")),
        )
        avoid.update((x + i, y + dy) for i in range(-5, 6) for dy in range(-5, 6))
        if len(rows) == 26:
            break
    if len(rows) != 26:
        raise ValueError(len(rows))
    return rows


def main():
    verify()
    vic.ARCHIVE = tiles(required=True)
    print(vic.ARCHIVE)
    store = vic.Archive()
    rows = reserve(store)
    seal(SPLIT, dict(parent=BASE, address=digest(ADDRESS), plan=digest(OUT / "plan.md"), rows=rows))
    for k, r in rows.items():
        p = Path(r["photo"])
        if p.exists():
            if not CAT.exists():
                raise ValueError("Unexpected source " + str(p))
            r.update(read(CAT)[k])
        elif not store.chip(r, workspace=ROOT):
            raise ValueError(k)
        r["sha"] = digest(p)
        if r["chipSha256"] != r["sha"]:
            raise ValueError(k)
    seal(CAT, rows)
    print(Counter(r["role"] for r in rows.values()))


if __name__ == "__main__":
    main()
