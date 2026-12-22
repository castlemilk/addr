"""Unused Swiss tiles around the last four towns. Allocate without looking at omissions."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import check_surface_parts as last
from .check_surface_parts import ROOT, bank, data, read, trial, write

NAME = "surfaceEdges"
OUT = last.OUT / "edges"
CACHE = bank.CACHE / "edges"


@contextmanager
def active(g):
    if g == NAME:
        with patch.multiple(trial, NAME=g, OUT=OUT), trial.active(g):
            yield
    else:
        with trial.active(g):
            yield


def jobs(g):
    with active(g):
        return data.jobs(g)


def reserve():
    if (OUT / "locked.json").exists():
        raise ValueError("Preserve scored trial")
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / "allocation.json"
    if not file.exists():
        prior = read(data.prev.WORK / "plan.json")
        used = set(prior["tiles"]) | set(prior["oldTiles"])
        train = np.array([k.split("-") for k in used], int)
        used.update(f.name[:9] for f in ROOT.glob("*-inputs.json"))
        chosen = []
        for site in sorted(trial.SITES):
            counts = []
            for f in (ROOT / site).glob("*.roofs.json"):
                t = f.name[:9]
                if (
                    t in used
                    or np.linalg.norm(train - np.array(t.split("-"), int), axis=1).min() < 5
                ):
                    continue
                if (n := len(read(f))) >= 40:
                    counts.append((-n, t))
            for _, t in sorted(counts)[:4]:
                used.add(t)
                chosen.append([site, t])
        if not chosen:
            raise ValueError("No unseen tiles")
        write(file, {NAME: chosen})
    with patch.multiple(trial, NAME=NAME, OUT=OUT):
        trial.reserve()
    with active(NAME):
        with ProcessPoolExecutor(3) as pool:
            print("parts", sum(pool.map(bank.collect, jobs(NAME))))


if __name__ == "__main__":
    reserve()
