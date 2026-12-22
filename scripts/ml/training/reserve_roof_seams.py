"""Reserve two groups of new buildings, isolated from earlier photos and sheets."""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from . import collect_contact_profiles as profiles
from . import reserve_contact_check as previous
from .reserve_contact_check import ROOT, bank, prev, read, write

OUT = previous.OUT / "seam"
CACHE = previous.CACHE / "seam"
SITES = {
    "Grenchen": (2596, 1226, 2024, "1126-23"),
    "Gossau": (2736, 1252, 2022, "1094-21"),
    "Muri": (2666, 1234, 2024, "1110-41"),
    "Rorschach": (2753, 1261, 2022, "1075-23"),
}
WAVES = {"garageWest": ("Grenchen", "Muri"), "garageEast": ("Gossau", "Rorschach")}
GROUPS = tuple(WAVES)


def sheet(name):
    with patch.dict(bank.SITES, SITES):
        return bank.prepare_site(name)


def plan():
    dest = OUT / "allocation.json"
    if dest.exists():
        return read(dest)
    old = read(prev.WORK / "plan.json")
    used = (
        set(old["tiles"]) | set(old["oldTiles"]) | {p.name[:9] for p in ROOT.glob("*-inputs.json")}
    )
    coords = np.array([p.split("-") for p in used], int)
    with ProcessPoolExecutor(3) as pool:
        choices = dict(zip(SITES, pool.map(sheet, SITES), strict=True))
    waves = {}
    for group, sites in WAVES.items():
        waves[group] = []
        for site in sites:
            rows = [
                (name, t)
                for name, t in choices[site]
                if np.linalg.norm(coords - np.array(t.split("-"), int), axis=1).min() >= 5
            ]
            if not rows:
                raise ValueError("No independent tiles for " + site)
            waves[group].extend(rows[:4])
    write(dest, waves)
    return waves


def jobs(group):
    if group in WAVES:
        with patch.object(previous, "GROUPS", GROUPS):
            return previous.jobs(group)
    return profiles.jobs(group)


def reserve():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    plan()
    with (
        patch.dict(bank.SITES, SITES),
        patch.multiple(previous, GROUPS=GROUPS, OUT=OUT, CACHE=CACHE),
    ):
        previous.reserve()
    with ProcessPoolExecutor(3) as pool:
        for g in GROUPS:
            print(g, sum(pool.map(profiles.collect, jobs(g))), flush=True)


if __name__ == "__main__":
    reserve()
