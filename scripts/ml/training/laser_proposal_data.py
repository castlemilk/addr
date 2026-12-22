"""Build a survey-free second shortlist. Coordinates are from the frozen photo windows."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely import from_wkt

from .. import roof_laser_proposals as laser
from .collect_return_profiles import CHIPS, DEV, ORIGINS, SOURCES, raster
from .reserve_oblique_roofs import CACHE, NAME, OUT, ROOT, digest, prev, read, write


def tables(g):
    if g in DEV:
        return [(g, t, s, None, read(SOURCES)["tiles"][t]) for t, s, *_ in prev.manifest(g)]
    if g != NAME:
        raise ValueError("Unknown group")
    sites = {r["tile"]: r["site"] for r in read(OUT / "sources.json")["tiles"]}
    return [
        (g, t, s, sites[t], read(OUT / "surfaces.json")["tiles"][t])
        for t, s, *_ in read(OUT / "reserve.json")["tiles"]
    ]


def tile(job):
    g, t, sums, site, src = job
    cv2.setNumThreads(1)
    if site:
        file = ROOT / (t + "-inputs.json")
        if digest(file) != sums[1]:
            raise ValueError("Different inputs")
        items = read(file)["items"]
        mesh = dict(read(ROOT / site / (t + ".roofs.json")))
        lo = {}
        for uid in {r["uid"] for r in items}:
            p = prev.large.surface(mesh[uid], np.zeros(2), 0.125)[0][2].simplify(0.96)
            lo[uid] = np.floor(np.array(p.bounds[:2]) + [0, 8000] - 120)
        folder = CHIPS
    else:
        items, _, _ = prev.inputs(t, sums)
        loc = read(ORIGINS / (t + ".json")) if "path" in src else {}
        lo = {uid: r["lo"] for uid, r in loc.items() if r["fit"] >= 0.95}
        folder = prev.WORK / "chips"
    surface = raster(src) if "path" in src else None
    out = []
    for r in items:
        uid = r["uid"]
        v = []
        if uid in lo and surface is not None:
            with Image.open(folder / (uid + ".png")) as im:
                size = im.size
            v = laser.proposals(
                from_wkt(r["p"]), size[::-1], 0.125, surface, np.array(lo[uid]) * 0.125
            )
        out.append(dict(uid=uid, bank=v))
    return t, out


def versions():
    return [digest(Path(__file__)), digest(Path(laser.__file__)), digest(Path(laser.scan.__file__))]


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for g in [*DEV, NAME]:
            rows = dict(pool.map(tile, tables(g)))
            file = CACHE / (g + "-laser.json")
            write(file, dict(versions=versions(), rows=rows))
            print(
                g,
                sum(len(batch) for batch in rows.values()),
                sum(len(r["bank"]) for batch in rows.values() for r in batch),
            )
