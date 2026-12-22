"""Separate archive replay with no overlapping source tiles. Reuse only location and checksummed native pixels."""

from pathlib import Path
from unittest.mock import patch

from shapely import box

from . import focus_roof_context as focus
from .mooroolbark_vicmap_corpus import tile_keys
from .reserve_roof_context import (
    BASE,
    FIXED,
    FRAMES,
    OLD,
    OUT,
    SPLIT,
    WORK,
    digest,
    read,
    sam,
    seal,
)

EXT = OUT / "extra-windows.json"


def reserve():
    used = set()

    def occupy(b):
        used.update(tile_keys(b))

    for f in [
        *read(OLD / "split.json")["rows"].values(),
        *read(BASE / "split.json")["rows"].values(),
        *read(SPLIT)["groups"]["challenge"],
    ]:
        occupy(f["bounds"])
    for f in read(FIXED):
        a, b = f["origin"]
        occupy([a, b, a + f["w"], b + f["h"]])
    rows = []
    for s in read(FRAMES)["cases"]:
        if s["scope"] != "unlabelled-address" or s["split"] != "train":
            continue
        b = s["context"]["bounds"]
        if used.intersection(tile_keys(b)):
            continue
        d = s["context"]["chipSha256"]
        f = Path(".run/roof-redraw/chips") / (str(s["n"]) + ".png")
        if not f.exists() or digest(f) != d:
            continue
        occupy(b)
        w, h = b[2] - b[0], b[3] - b[1]
        x, y = s["display"][:2]
        if not box(0, 0, w, h).area:
            raise ValueError("invalid frame")
        g = s["g"]
        side = min(w, h, round(34 / g))
        a = min(max(0, int(x - side / 2)), w - side)
        c = min(max(0, int(y - side / 2)), h - side)
        rows.append(
            dict(
                id="X" + str(s["n"]),
                role="external",
                point=[x, y],
                size=[w, h],
                g=g,
                photo=str(f),
                sha=d,
                bounds=b,
                crop=[a, c, a + side, c + side],
                mask=str(WORK / "masks" / (d + ".npz")),
                initial=None,
            )
        )
    print("Reserved", len(rows), [z["id"] for z in rows])
    seal(EXT, rows)


def main():
    reserve()
    rows = read(EXT)
    pairs = [(s["sha"], Path(s["photo"])) for s in rows]
    with patch.object(sam, "CACHE", WORK / "masks"), patch.object(sam, "images", lambda: pairs):
        sam.main()
    with patch.object(focus, "WINDOWS", EXT):
        focus.main()


if __name__ == "__main__":
    main()
