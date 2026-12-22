"""Distinguish a clipped input from a missing edge without fitting to the answer."""

import csv
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, box
from shapely.affinity import translate

from . import freeze_eave_routing as run
from .mooroolbark_vicmap_corpus import Archive
from .reserve_eave_routing import CACHE, OUT, digest, read, save

WORK = CACHE / "extent"


def covers(w, h):
    # A pixel occupies half a pixel either side of its centre.
    return box(-0.5, -0.5, w - 0.5, h - 0.5)


def extra_context(a, size):
    p = Polygon(a["before"])
    w, h = size
    gap = p.distance(covers(w, h).boundary)
    # Reacquire elongated footprints and cropped returns using only the input.
    return max(w, h) > 1.4 * min(w, h) or gap * a["g"] < 5 or not covers(w, h).covers(p)


def extend(rows, frames):
    archive = Archive()
    result = {}
    for a in rows:
        k = a["code"]
        f = frames[k]["frame"]
        if not extra_context(a, f["size"]):
            continue
        path = run.local.parts.PREV / f["src"]
        if digest(path) != f["chipSha256"]:
            raise ValueError("Different aerial")
        native = cv2.imread(str(path))
        w, h = f["size"]
        if native.shape[:2] != (h, w):
            raise ValueError("Wrong dimensions")
        result[k] = None
        for pad in (256, 128, 64):
            wide = dict(id=k, bounds=(np.array(f["bounds"]) + [-pad, -pad, pad, pad]).tolist())
            if not archive.chip(wide, workspace=WORK):
                continue
            rgb = cv2.imread(str(WORK / "chips" / (k + ".png")))
            if not np.array_equal(rgb[pad : pad + h, pad : pad + w], native):
                raise ValueError("Wider archive does not match original pixels")
            result[k] = dict(**wide, pad=pad)
            break
    return result


def main():
    if run.signature() != read(run.LOCK):
        raise ValueError("Different lock")
    rows = read(run.INPUT)["local"]
    parent = run.local.parts.PREV
    frames = read(parent / "predictions.json")["rows"]
    wide = extend(rows, frames)
    save(
        OUT / "extent-inputs.json",
        dict(source=digest(Path(__file__)), parent=digest(run.LOCK), windows=wide),
    )
    labels = run.local.FOLDER / "local-labels.json"
    if digest(labels) != read(OUT / "report.json")["localLabels"]:
        raise ValueError("Wrong references")
    marks = {m["id"]: m for m in read(labels)}
    with (run.local.FOLDER.parent / "roof-redraw/register.csv").open() as fp:
        roster = {r["id"]: r for r in csv.DictReader(fp)}
    audit = []
    for a in rows:
        k = a["code"]
        m = marks[k]
        w, h = frames[k]["frame"]["size"]
        ref = translate(Polygon(m["ring"], m["holes"]), *a["origin"])
        pad = (wide.get(k) or {}).get("pad", 0)

        def outside(d, ref=ref, w=w, h=h, g=a["g"]):
            return round(
                ref.difference(box(-0.5 - d, -0.5 - d, w - 0.5 + d, h - 0.5 + d)).area * g * g, 4
            )

        audit.append(
            dict(
                code=k,
                number=int(roster[k]["number"]) if k in roster else None,
                title=roster[k]["title"] if k in roster else k,
                extraPx=pad,
                group=m["group"],
                outsideM2=outside(0),
                afterM2=outside(pad),
            )
        )
    save(
        OUT / "extent.json",
        dict(inputs=digest(OUT / "extent-inputs.json"), labels=digest(labels), audit=audit),
    )
    print(
        len(audit),
        "audited",
        len(wide),
        "requested",
        sum(map(bool, wide.values())),
        "wider views",
    )
    for a in audit:
        if a["outsideM2"]:
            print(a)


if __name__ == "__main__":
    main()
