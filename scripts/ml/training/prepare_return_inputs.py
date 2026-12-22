"""Replay the frozen earlier selector on new image tiles without reading the withheld sections."""

from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely import from_wkt

from .confirm_roof_student import CHIPS, cloud, live, network, patch, refine
from .reserve_lower_ends import DEST, GROUPS, PREVIOUS, WORK, digest, prev, read, write


def fresh(g, models):
    folder = DEST / g
    info = read(WORK / (g + ".json"))
    data = WORK / (g + ".npy")
    if (
        info["photo"] != digest(data)
        or info["plan"] != digest(folder / "reserve.json")
        or info["base"] != digest(prev.OUT / "scale.json")
    ):
        raise ValueError("Changed test inputs")
    x = np.load(data)
    groups = defaultdict(list)
    rows = info["rows"]
    for r in rows:
        if "position" in r:
            groups[r["tile"]].append(r)
    sites = {r["tile"]: r["site"] for r in read(folder / "sources.json")["tiles"]}
    heights = {}
    for t, source in read(folder / "surfaces.json")["tiles"].items():
        if "path" not in source:
            continue
        if source["sha256"] != digest(Path(source["path"])):
            raise ValueError("Changed grid")
        for i, h, s in cloud(t, sites[t], groups[t], source, with_edges=True):
            if np.isfinite(h).all():
                heights[i] = (h, s)
    (_, old), w, nets = models
    limit = read(PREVIOUS / "contrast.json")["limit"]
    out = []
    for r in rows:
        i = r.get("position")
        if i is None:
            out.append(dict(pick=r["prior"], draft=None, action="no proposal", score=None))
            continue
        if i in heights:
            h, s = heights[i]
            codes = dict(h=h, sides=s)
        else:
            rgb = cv2.imread(str(CHIPS / (r["uid"] + ".png")))[:, :, ::-1].copy()
            chip = patch.photograph(rgb, patch.window(r["ring"], r["g"]))[None]
            y = {k: network.predict(model, chip)[0] for k, model in nets.items()}
            codes = dict(laser=y["laser"], student=(y["student"] + y["repeat"]) * 0.5)
        _, a = live.apply(
            from_wkt(r["p"]),
            r["edge"],
            r["ring"],
            r["j"],
            r["g"],
            r["prior"],
            x[i],
            old,
            w,
            clearance=r["clearance"],
            complete=True,
            **codes,
        )
        out.append(refine(dict(measured=a), x[i], limit))
    print(g, len(rows), len(heights), Counter(a["action"] for a in out), flush=True)
    write(WORK / (g + "-guarded.json"), out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    models = live.load()
    for g in GROUPS:
        fresh(g, models)
