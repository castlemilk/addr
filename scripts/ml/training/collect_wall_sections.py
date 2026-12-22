"""Measure the full proposal set from images and registered heights, without survey labels."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from .. import roof_laser_proposals as laser
from .. import roof_wall_sections as wall
from .laser_proposal_data import CHIPS, DEV, ORIGINS, raster, tables
from .reserve_wall_roofs import CACHE, NAME, OUT, ROOT, digest, older, prev, read, write
from .train_laser_proposals import bank as laser_bank

GROUPS = (*DEV, older.NAME, NAME)


def paths(g):
    if g != NAME:
        return tables(g)
    sites = {r["tile"]: r["site"] for r in read(OUT / "sources.json")["tiles"]}
    return [
        (g, t, s, sites[t], read(OUT / "surfaces.json")["tiles"][t])
        for t, s, *_ in read(OUT / "reserve.json")["tiles"]
    ]


def locate(job):
    g, t, sums, site, src = job
    if site:
        file = ROOT / (t + "-inputs.json")
        if digest(file) != sums[1]:
            raise ValueError("Different inputs")
        items = read(file)["items"]
        # Only the original crop position is recovered using the same formula as the importer.
        mesh = dict(read(ROOT / site / (t + ".roofs.json")))
        lo = {}
        for uid in {r["uid"] for r in items}:
            p = prev.large.surface(mesh[uid], np.zeros(2), 0.125)[0][2].simplify(0.96)
            lo[uid] = np.floor(np.array(p.bounds[:2]) + [0, 8000] - 120)
        folder = CHIPS
    else:
        items = prev.inputs(t, sums)[0]
        loc = read(ORIGINS / (t + ".json")) if "path" in src else {}
        lo = {uid: r["lo"] for uid, r in loc.items() if r["fit"] >= 0.95}
        folder = prev.WORK / "chips"
    return items, lo, folder


def tile(job, existing):
    cv2.setNumThreads(1)
    g, t, sums, site, src = job
    items, lo, folder = locate(job)
    surface = raster(src) if "path" in src else None
    out = []
    for i, r in enumerate(items):
        uid = r["uid"]
        row = dict(uid=uid, tile=t, bank=[])
        out.append(row)
        if uid not in lo or surface is None:
            continue
        origin = np.array(lo[uid]) * 0.125
        rgb = cv2.imread(str(folder / (uid + ".png")))[:, :, ::-1].copy()
        if hashlib.sha256(rgb.tobytes()).hexdigest() != r["sha"]:
            raise ValueError("Changed capture")
        p = from_wkt(r["p"])
        z = wall.grid(rgb, 0.125, surface, origin, 0.5)
        if z is None:
            continue
        if existing is not None:
            if existing[i]["uid"] != uid:
                raise ValueError("Wrong grid")
            data = existing[i]["bank"]
        else:
            data = laser.proposals(p, rgb.shape, 0.125, surface, origin, 0.5)
        colour = [(k, q, "colour") for k, q in zip(r["edges"], r["q"], strict=True)]
        relief = [(a["edge"], a["ring"], "laser") for a in data]
        rows = wall.candidates(p, rgb, 0.125, z, colour, relief)
        for b in rows:
            b["x"] = [round(x, 5) for x in b["x"]]
        row.update(origin=origin.tolist(), bank=rows)
    write(file_for(g, t), dict(rows=out, versions=versions(), source=sums[1]))
    return len(out), sum(len(r["bank"]) for r in out)


def file_for(g, t):
    return CACHE / (g + "-" + t + ".json")


def versions():
    return [digest(Path(m)) for m in (__file__, wall.__file__, laser.__file__)]


def collected(job):
    g, t, s, *_ = job
    record = read(file_for(g, t))
    if record["versions"] != versions() or record["source"] != s[1]:
        raise ValueError("Changed wall features")
    return record["rows"]


if __name__ == "__main__":
    import sys

    with ProcessPoolExecutor(3) as pool:
        for g in sys.argv[1:] or GROUPS:
            start = laser_bank(g) if g != NAME else {}
            futures = [pool.submit(tile, job, start.get(job[1])) for job in paths(g)]
            print(g, np.sum([a.result() for a in futures], axis=0))
