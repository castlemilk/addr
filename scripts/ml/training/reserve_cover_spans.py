"""Reserve geographically separate, previously unused sheets before viewing any answers."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import freeze_cover_contact as old
from .reserve_cover_contact import ROOT, data, outer, read, trial, write

OUT = Path("docs/roof-model-loops/cover-spans")
CACHE = Path(".run/roof-model-loop/cover-spans")
NAME = "coverSpans"
REPLAY = old.NAME
PIN = "86f0e402838cf31d0c0144dd8ad0452e830ed9398d7ff13905d1788369e85c00"
SITES = {
    "Schwyz": (2692, 1208, 2022, "1152-33"),
    "Altdorf": (2691, 1192, 2025, "1192-11"),
    "Moutier": (2594, 1236, 2021, "1106-23"),
}
bank = trial.transfer.bank
digest = old.digest


def check_parent():
    if digest(old.LOCK) != PIN:
        raise ValueError("Different predecessor")
    old.verify()


def jobs(group):
    if group != NAME:
        return old.jobs(group)
    sheets = read(OUT / "reserve.json")
    return [(group, t, s, sheets["sites"][t], sheets["grids"][t]) for t, s, *_ in sheets["tiles"]]


def setup(site):
    with patch.dict(bank.SITES, SITES):
        return bank.prepare_site(site)


def allocate():
    target = OUT / "allocation.json"
    if target.exists():
        return read(target)
    previous = read(data.prev.WORK / "plan.json")
    used = (
        set(previous["tiles"])
        | set(previous["oldTiles"])
        | {f.name[:9] for f in ROOT.glob("*-inputs.json")}
    )
    coords = np.array([t.split("-") for t in used], int)
    allocation = []
    with ProcessPoolExecutor(3) as pool:
        for choices in pool.map(setup, SITES):
            fresh = [
                (s, t)
                for s, t in choices
                if np.linalg.norm(coords - np.array(t.split("-"), int), axis=1).min() >= 5
            ]
            if not fresh:
                raise ValueError(("No independent sheets", choices))
            allocation.extend(fresh[:4])
    write(target, allocation)
    return allocation


def reserve():
    if (OUT / "locked.json").exists() or (OUT / "reserve.json").exists():
        raise ValueError("Already reserved")
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    sheets = allocate()
    print(sheets, flush=True)
    with (
        patch.dict(bank.SITES, SITES),
        ThreadPoolExecutor(3) as net,
        ProcessPoolExecutor(3) as pool,
    ):
        sources = list(net.map(bank.image, sheets))
        write(OUT / "sources.json", dict(tiles=sources, attribution="© swisstopo"))
        matched = [(a["site"], a["tile"]) for a in sources if "photo" in a]
        grids = {t: net.submit(outer.obtain, t) for s, t in matched}
        records = list(pool.map(bank.generate, matched))
    grids = {t: v.result() for t, v in grids.items()}
    if not records or any("path" not in v for v in grids.values()):
        raise ValueError("Missing registered capture")
    spec = dict(
        tiles=records,
        sites={t: s for s, t in matched},
        grids=grids,
        source=digest(OUT / "sources.json"),
    )
    fit = read(old.OUT / "fit.json")
    seen = {k: set(fit[k]) for k in ("ids", "tiles", "photos")}
    for g in old.GROUPS:
        old.parent.last.base.first.check_split(
            [r for j in jobs(g) for r in data.inputs(j)[0]], seen
        )
    for t, _s, *_ in records:
        old.parent.last.base.first.check_split(read(ROOT / (t + "-inputs.json"))["items"], seen)
    write(OUT / "reserve.json", spec)
    print("Reserved", len(records), sum(a[3] for a in records))


if __name__ == "__main__":
    reserve()
