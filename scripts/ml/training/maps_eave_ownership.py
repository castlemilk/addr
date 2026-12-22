"""Register other buildings in the chip. Exclude the target shape before any comparison."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import from_wkb

from . import lower_section_neighbours as source
from .reserve_eave_ownership import OUT, PARENT, SPLIT, WORK, bank, digest, foreign, read, save


def index_one(task):
    path, rows = task
    entries = {}
    origins = {}
    for r in rows:
        image = Path(r["image"]["path"])
        with Image.open(image) as photo:
            size = np.array(photo.size)
        if image.parent not in origins:
            origins[image.parent] = {
                key: v["pixelOrigin"] for key, v in read(image.parent / "answers.json").items()
            }
        entries[r["id"]] = (np.array(origins[image.parent][r["id"]]), size, r["metresPerPixel"])
    values, sha = source.mapped(path, entries)
    return values, sha


def index():
    files = source.locations()
    groups = defaultdict(list)
    records = read(SPLIT)
    rows = foreign()
    if [[r["id"], r["tile"], r["image"]["sha256"]] for r in rows] != records["cases"]:
        raise ValueError("Wrong city roster")
    for group in ("train", "calibration", "confirmation", "unseen", "repeat"):
        types = read(PARENT / "replication.json")["eligible"] if group == "repeat" else None
        rows.extend(
            r["input"]
            for i, (_, r) in enumerate(bank.roster(group))
            if types is None or i in types
        )
    for r in rows:
        (path,) = files[r["tile"]]
        groups[path].append(r)
    combined = {}
    seals = {}
    with ProcessPoolExecutor(4) as pool:
        for path, (values, sha) in zip(groups, pool.map(index_one, groups.items()), strict=True):
            if any(
                uid in combined or any(other == uid for other, _ in near)
                for uid, near in values.items()
            ):
                raise ValueError("Self or duplicate record")
            combined.update(values)
            seals[str(path)] = sha
    if len(combined) != len(rows):
        raise ValueError("Missing map entries")
    file = WORK / "peers.json"
    save(file, combined)
    save(
        OUT / "map-inputs.json",
        dict(
            sha=digest(file),
            maps=seals,
            source=digest(Path(source.__file__)),
            roster=digest(SPLIT),
        ),
    )
    print(len(rows), "buildings", len(seals), "sheets")


def peers():
    meta = read(OUT / "map-inputs.json")
    file = WORK / "peers.json"
    if digest(file) != meta["sha"] or meta["roster"] != digest(SPLIT):
        raise ValueError("Stale context")
    return read(file)


def shapes(items):
    return [from_wkb(blob) for _, blob in items]


if __name__ == "__main__":
    index()
