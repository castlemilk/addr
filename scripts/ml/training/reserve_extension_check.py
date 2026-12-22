"""A single confirmation cohort for the follow-up. No calibration on these sites."""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import collect_attachment_seams as measurements
from . import reserve_roof_seams as first
from .reserve_roof_seams import bank, previous

OUT = first.OUT / "confirm"
CACHE = first.CACHE / "confirm"
NAME = "veranda"
SITES = {
    "Duebendorf": (2688, 1249, 2025, "1091-24"),
    "Wetzikon": (2701, 1241, 2025, "1112-21"),
    "Oberwil": (2609, 1261, 2024, "1067-14"),
}


def prepare(name):
    with patch.dict(bank.SITES, SITES):
        return bank.prepare_site(name)


def jobs(g):
    if g != NAME:
        return first.jobs(g)
    with patch.object(previous, "GROUPS", (NAME,)):
        return previous.jobs(g)


def reserve():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    with patch.multiple(
        first,
        OUT=OUT,
        CACHE=CACHE,
        SITES=SITES,
        WAVES={NAME: tuple(SITES)},
        GROUPS=(NAME,),
        sheet=prepare,
    ):
        first.reserve()
    with ProcessPoolExecutor(3) as pool:
        print(NAME, sum(pool.map(measurements.collect, jobs(NAME))))


if __name__ == "__main__":
    reserve()
