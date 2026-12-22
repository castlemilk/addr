"""Collect a second, geographically distinct test with more buildings than the archive edges."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

from . import reserve_surface_parts as first
from .reserve_surface_parts import ROOT, bank, data, np, read, transfer, write

OUT = first.OUT / "towns"
NAME = "surfaceTowns"
SITES = {
    "Lyss": (2592, 1214, 2021, "1146-14"),
    "Buelach": (2682, 1264, 2025, "1071-21"),
    "Altstaetten": (2758, 1249, 2022, "1095-24"),
    "BadRagaz": (2756, 1208, 2022, "1155-44"),
}


def prepare(name):
    with patch.object(transfer, "SITES", SITES):
        return transfer.setup(name)


@contextmanager
def active(g):
    if g == NAME:
        with patch.multiple(transfer, NAME=NAME, OUT=OUT, SITES=SITES), transfer.active(g):
            yield
    else:
        with first.active(g):
            yield


def jobs(g):
    with active(g):
        return data.jobs(g)


def reserve():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "allocation.json").exists():
        prior = read(data.prev.WORK / "plan.json")
        used = (
            set(prior["tiles"])
            | set(prior["oldTiles"])
            | {p.name[:9] for p in ROOT.glob("*-inputs.json")}
        )
        coords = np.array([a.split("-") for a in used], int)
        chosen = []
        with ProcessPoolExecutor(2) as pool:
            for group in pool.map(prepare, SITES):
                new = [
                    (s, t)
                    for s, t in group
                    if np.linalg.norm(coords - np.array(t.split("-"), int), axis=1).min() >= 5
                ]
                chosen += new[:3]
        if not chosen:
            raise ValueError("No new tiles")
        write(OUT / "allocation.json", {NAME: chosen})
    with patch.multiple(transfer, NAME=NAME, OUT=OUT, SITES=SITES):
        transfer.reserve()
    with active(NAME), ProcessPoolExecutor(3) as pool:
        print(NAME, sum(pool.map(bank.collect, jobs(NAME))))


if __name__ == "__main__":
    reserve()
