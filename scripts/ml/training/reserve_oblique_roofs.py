"""Reserve unused sheets within the existing towns. No reference access for inference."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import collect_return_profiles as collect
from . import reserve_student_roofs as bank
from .reserve_lower_ends import (
    DEST,
    GROUPS,
    PREVIOUS,
    ROOT,
    SHEETS,
    WORK,
    digest,
    obtain,
    prev,
    read,
    write,
)

NAME = "oblique"
OUT = DEST / NAME
CACHE = WORK / NAME


@contextmanager
def include_wave():
    # Register a new split only in this process. Keep earlier manifests byte-identical.
    if NAME in GROUPS or NAME in collect.FOLDERS:
        raise ValueError("Split already registered")
    GROUPS[NAME] = []
    collect.FOLDERS[NAME] = OUT
    try:
        yield
    finally:
        del collect.FOLDERS[NAME]
        del GROUPS[NAME]


def reserve():
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    plan = read(prev.WORK / "plan.json")
    seen = set(plan["excluded"])
    used = set(plan["tiles"]) | set(plan["oldTiles"])
    training = np.array([v.split("-") for v in used], int)
    hashes = set()

    def add(folder, t):
        for r in read(folder / (t + "-inputs.json"))["items"]:
            seen.add(r["uid"])
            hashes.add(r["sha"])
        used.add(t)

    for g in prev.SPLITS:
        for t, *_ in prev.manifest(g):
            add(prev.WORK, t)
    for path in (PREVIOUS, PREVIOUS / "check", DEST / "trial", DEST / "confirm"):
        for t, *_ in read(path / "reserve.json")["tiles"]:
            add(ROOT, t)
    jobs = []
    sites = {**bank.SITES, **SHEETS}
    for town in sorted(sites):
        eligible = []
        for f in (ROOT / town).glob("*.roofs.json"):
            t = f.name[:9]
            if (
                t in used
                or np.linalg.norm(training - np.array(t.split("-"), int), axis=1).min() < 5
            ):
                continue
            n = len(read(f))
            if n >= 30:
                eligible.append((-n, t))
        jobs.extend((town, t) for _, t in sorted(eligible)[:3])
    print("Unused tiles", jobs, flush=True)
    if not jobs:
        raise ValueError("No new tiles")
    with ThreadPoolExecutor(4) as network, ProcessPoolExecutor(3) as pool:
        original = bank.SITES
        try:
            bank.SITES = sites
            photos = list(network.map(bank.image, jobs))
        finally:
            bank.SITES = original
        paths = [(r["site"], r["tile"]) for r in photos if "photo" in r]
        if not paths:
            raise ValueError("Imagery unavailable")
        write(OUT / "sources.json", dict(tiles=photos, attribution="© swisstopo"))
        futures = {t: network.submit(obtain, t) for _, t in paths}
        tiles = list(pool.map(bank.generate, paths))
        grids = {t: f.result() for t, f in futures.items()}
    for t, *_ in tiles:
        items = read(ROOT / (t + "-inputs.json"))["items"]
        if t in used or any(r["uid"] in seen or r["sha"] in hashes for r in items):
            raise ValueError(("Duplicate roof or photo", t))
        add(ROOT, t)
    write(OUT / "surfaces.json", dict(tiles=grids, attribution="© swisstopo"))
    write(
        OUT / "reserve.json",
        dict(
            tiles=tiles,
            prior=digest(prev.WORK / "plan.json"),
            sources=digest(OUT / "sources.json"),
            script=digest(Path(__file__)),
        ),
    )
    print(
        "Reserved",
        len(tiles),
        sum(r[3] for r in tiles),
        "buildings",
        sum(r[2] - r[3] for r in tiles),
        "withheld",
        flush=True,
    )


def baseline():
    from . import (
        blind_student_inputs as blind,
    )
    from . import (
        freeze_return_drawings as freeze,
    )
    from . import (
        prepare_return_inputs as prepare,
    )

    blind.run(OUT, WORK, NAME)
    prepare.fresh(NAME, prepare.live.load())
    with include_wave():
        collect.run([NAME])
        data = freeze.wave(NAME, freeze.fixed())
    write(
        OUT / "baseline.json",
        dict(
            model=digest(DEST / "model.json"),
            data=data,
            plan=digest(OUT / "reserve.json"),
            source=digest(OUT / "surfaces.json"),
        ),
    )


if __name__ == "__main__":
    reserve()
    baseline()
