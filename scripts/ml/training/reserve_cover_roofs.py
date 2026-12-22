"""Reserve unused photo tiles around the seven previous sites, before judging any covers."""

from unittest.mock import patch

import numpy as np

from . import reserve_extension_check as parent
from .reserve_roof_seams import ROOT, prev, read, write

OUT = parent.OUT / "covers"
CACHE = parent.CACHE / "covers"
NAME = "covers"
SITES = {**parent.first.SITES, **parent.SITES}


def plan():
    if (OUT / "allocation.json").exists():
        return read(OUT / "allocation.json")
    prior = read(prev.WORK / "plan.json")
    used = set(prior["tiles"]) | set(prior["oldTiles"])
    train = np.array([a.split("-") for a in used], int)
    used.update(f.name[:9] for f in ROOT.glob("*-inputs.json"))
    cohort = []
    for site in sorted(SITES):
        options = []
        for f in (ROOT / site).glob("*.roofs.json"):
            t = f.name[:9]
            if t in used or np.linalg.norm(train - np.array(t.split("-"), int), axis=1).min() < 5:
                continue
            n = len(read(f))
            if n >= 40:
                options.append((-n, t))
        # No use of labels, output scores or the proportion of missing sections.
        for _, t in sorted(options)[:2]:
            used.add(t)
            cohort.append([site, t])
    if not cohort:
        raise ValueError("No unused tiles")
    write(OUT / "allocation.json", {NAME: cohort})
    return {NAME: cohort}


def jobs(group):
    if group == NAME:
        with patch.object(parent.previous, "GROUPS", (NAME,)):
            return parent.previous.jobs(group)
    return parent.jobs(group)


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    print(plan(), flush=True)
    with patch.multiple(parent, OUT=OUT, CACHE=CACHE, NAME=NAME, SITES=SITES):
        parent.reserve()


if __name__ == "__main__":
    reserve()
