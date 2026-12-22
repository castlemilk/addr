"""Reserve the next unseen sheets by mapped building count, with no inspection of labels."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import confirm_section_planes as old
from . import outer_wall_roofs as outer
from . import reserve_cover_roofs as cover
from . import reserve_eave_transfer as transfer
from .check_section_planes import ROOT, bank, data, read, write

NAME = "surfaceParts"
OUT = old.trial.OUT / "surfaces"
SITES = {**cover.SITES, **old.allocation.first.SITES}
SITES.update({k + "Outer": v for k, v in list(SITES.items())})


@contextmanager
def active(g):
    if g == NAME:
        with patch.multiple(transfer, NAME=NAME, OUT=OUT, SITES=SITES), transfer.active(g):
            yield
    elif g == old.NAME:
        with patch.multiple(old.allocation, NAME=g, OUT=old.OUT), old.trial.active(g):
            yield
    else:
        with old.trial.active(g):
            yield


def jobs(g):
    with active(g):
        return data.jobs(g)


def allocate():
    if (OUT / "allocation.json").exists():
        return
    prior = read(data.prev.WORK / "plan.json")
    tiles = set(prior["tiles"]) | set(prior["oldTiles"])
    coords = np.array([k.split("-") for k in tiles], int)
    with patch.dict(outer.SITES, SITES):
        for site in old.allocation.first.SITES:
            if not (ROOT / (site + "Outer") / "mesh.json").exists():
                outer.extract(site)
    tiles.update(f.name[:9] for f in ROOT.glob("*-inputs.json"))
    candidates = []
    for site in sorted(SITES):
        for path in (ROOT / site).glob("*.roofs.json"):
            t = path.name[:9]
            if t in tiles or np.linalg.norm(coords - np.array(t.split("-"), int), axis=1).min() < 5:
                continue
            count = len(read(path))
            if count >= 30:
                candidates.append((-count, site, t))
                tiles.add(t)
    if not candidates:
        raise ValueError("No unused tiles")
    write(OUT / "allocation.json", {NAME: [[s, t] for _, s, t in sorted(candidates)[:10]]})


def reserve():
    OUT.mkdir(exist_ok=True, parents=True)
    allocate()
    with patch.multiple(transfer, NAME=NAME, OUT=OUT, SITES=SITES):
        transfer.reserve()
    with active(NAME), ProcessPoolExecutor(3) as pool:
        print(NAME, sum(pool.map(bank.collect, jobs(NAME))))


if __name__ == "__main__":
    reserve()
