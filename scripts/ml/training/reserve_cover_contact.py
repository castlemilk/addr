"""Select new tiles by building count. Never use omission labels for allocation."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import check_surface_edges as parent
from . import outer_wall_roofs as outer
from .reserve_surface_edges import ROOT, bank, data, read, trial, write

NAME = "coverContact"
OUT = Path("docs/roof-model-loops/cover-contact")
CACHE = Path(".run/roof-model-loop/cover-contact/v1")
SITES = {**trial.SITES, **{k + "Outer": v for k, v in trial.SITES.items()}}
PIN = "f597970263859ba095a9ee29b6422f44b8338a8b260c7815ab73d3f8df720c81"


def verify_parent():
    if parent.last.digest(parent.LOCK) != PIN:
        raise ValueError("Different surface-edge baseline")
    parent.verify()


def jobs(g):
    if g != NAME:
        return parent.jobs(g)
    with patch.multiple(trial.transfer, NAME=g, OUT=OUT, SITES=SITES):
        with trial.transfer.active(g):
            return data.jobs(g)


def allocate():
    dest = OUT / "allocation.json"
    if dest.exists():
        return
    with patch.dict(outer.SITES, SITES):
        for s in trial.SITES:
            if not (ROOT / (s + "Outer") / "mesh.json").exists():
                outer.extract(s)
    plan = read(data.prev.WORK / "plan.json")
    used = set(plan["tiles"]) | set(plan["oldTiles"])
    train = np.asarray([t.split("-") for t in used], int)
    used.update(f.name[:9] for f in ROOT.glob("*-inputs.json"))
    tiles = []
    for s in sorted(trial.SITES):
        available = []
        for site in (s, s + "Outer"):
            for f in (ROOT / site).glob("*.roofs.json"):
                t = f.name[:9]
                if (
                    t in used
                    or np.linalg.norm(train - np.array(t.split("-"), int), axis=1).min() < 5
                ):
                    continue
                if (n := len(read(f))) >= 35:
                    available.append((-n, site, t))
        for _, site, t in sorted(available)[:5]:
            tiles.append([site, t])
            used.add(t)
    if not tiles:
        raise ValueError("No unused tiles")
    write(dest, {NAME: tiles})


def reserve():
    if (OUT / "locked.json").exists():
        raise ValueError("Already sealed")
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    verify_parent()
    allocate()
    print(read(OUT / "allocation.json"))
    with patch.multiple(trial.transfer, NAME=NAME, OUT=OUT, SITES=SITES):
        if not (outer.DEST / NAME / "reserve.json").exists() or not all(
            data.path(j).exists() for j in jobs(NAME)
        ):
            trial.transfer.reserve()
    with ProcessPoolExecutor(3) as pool:
        for f in (bank.collect, parent.images.collect):
            print("Measurements", sum(pool.map(f, jobs(NAME))), flush=True)


if __name__ == "__main__":
    reserve()
