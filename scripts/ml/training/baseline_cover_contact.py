"""Capture the exact earlier draft and vetoes without reading any labels."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cv2
from shapely import from_wkt

from .reserve_cover_contact import CACHE, NAME, OUT, PIN, bank, data, jobs, parent, read, write


@cache
def load():
    return parent.model.load()


def photo(a, folder):
    rgb = cv2.imread(str(folder / (a["uid"] + ".png")))[:, :, ::-1].copy()
    if hashlib.sha256(rgb.tobytes()).hexdigest() != a["sha"]:
        raise ValueError("Different capture")
    return rgb


def path(j):
    return CACHE / ("baseline-" + j[1] + ".json")


def stamp(j):
    return [
        PIN,
        parent.last.digest(Path(__file__)),
        bank.digest(bank.path(j)),
        j[2][1],
        j[-1].get("sha256"),
    ]


def baseline(j):
    cv2.setNumThreads(1)
    dst = path(j)
    if dst.exists():
        if read(dst)["stamp"] != stamp(j):
            raise ValueError("Different baseline inputs")
        return len(read(dst)["rows"])
    items, near, folder = data.inputs(j)
    raw = data.collected(j)
    surface = data.raster(j[-1]) if "path" in j[-1] else None
    rows = []
    for a, b, s in zip(items, bank.load(j), raw, strict=True):
        uid = a["uid"]
        if uid != b["uid"] or s["uid"] != uid or a["sha"] != b["sha"]:
            raise ValueError("Wrong crop")
        # No change is possible on an empty validation candidate list.
        if j[0] == "validation" and not b["parts"]:
            rows.append(None)
            continue
        rgb = photo(a, folder)
        r = parent.model.propose(
            from_wkt(a["p"]),
            rgb,
            data.G,
            load(),
            surface=surface,
            origin=s.get("origin", (0, 0)),
            neighbours=near[uid],
        )
        rows.append(
            None
            if not r
            else {
                k: r[k]
                for k in (
                    "accepted",
                    "footprintReview",
                    "sectionReview",
                    "separateCovers",
                    "wallReview",
                    "action",
                )
                if k in r
            }
        )
    write(dst, dict(stamp=stamp(j), rows=rows))
    return len(rows)


def collect():
    if (OUT / "locked.json").exists():
        raise ValueError("Already frozen")
    with ProcessPoolExecutor(4) as pool:
        for g in ("validation", NAME):
            batch = jobs(g)
            print(g, len(batch), flush=True)
            print(g, sum(pool.map(baseline, batch)), flush=True)


if __name__ == "__main__":
    collect()
