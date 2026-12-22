"""Extend the untouched wall benchmark from already partitioned sheets in two disjoint waves."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import outer_wall_roofs as outer
from . import reserve_wall_roofs as parent
from .collect_wall_sections import collected, file_for, tile
from .reserve_wall_roofs import DEST, ROOT, WORK, bank, digest, obtain, prev, read, write

OUT = parent.OUT / "contact"
CACHE = parent.CACHE / "contact"
GROUPS = ("abut", "offset")


@contextmanager
def allocation(g):
    if g not in GROUPS:
        raise ValueError(g)
    with patch.multiple(outer, NAME=g, OUT=DEST / g, CACHE=WORK / g), outer.active():
        yield


def jobs(g):
    with allocation(g):
        return outer.tasks()


def plan():
    if (OUT / "allocation.json").exists():
        return read(OUT / "allocation.json")
    plan = read(prev.WORK / "plan.json")
    used = set(plan["tiles"]) | set(plan["oldTiles"])
    train = np.array([k.split("-") for k in used], int)
    used.update(f.name[:9] for f in ROOT.glob("*-inputs.json"))
    waves = {g: [] for g in GROUPS}
    for town in sorted(outer.SITES):
        site = town + "Outer"
        counts = sorted(
            [
                (-len(read(f)), f.name[:9])
                for f in (ROOT / site).glob("*.roofs.json")
                if f.name[:9] not in used
            ]
        )
        for i, (count, t) in enumerate(counts):
            if count > -40:
                break
            if t in used or np.linalg.norm(train - np.asarray(t.split("-"), int), axis=1).min() < 5:
                continue
            used.add(t)
            waves[GROUPS[i % 2]].append([site, t])
    if not all(waves.values()):
        raise ValueError("No untouched allocation")
    write(OUT / "allocation.json", waves)
    return waves


def reserve():
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    waves = plan()
    print(waves, flush=True)
    seen = set(read(prev.WORK / "plan.json")["excluded"])
    photos = set()
    used = set()

    def include(f, check=False):
        tile_id = f.name[:9]
        raw = read(f)["items"]
        if check and (tile_id in used or any(s["uid"] in seen or s["sha"] in photos for s in raw)):
            raise ValueError(("Duplicate", tile_id))
        seen.update(s["uid"] for s in raw)
        photos.update(s["sha"] for s in raw)
        used.add(tile_id)

    for s in prev.SPLITS:
        for t, *_ in prev.manifest(s):
            include(prev.WORK / (t + "-inputs.json"))
    fresh = {t for jobs in waves.values() for _, t in jobs}
    for f in ROOT.glob("*-inputs.json"):
        if f.name[:9] not in fresh:
            include(f)
    with (
        patch.dict(bank.SITES, {k + "Outer": v for k, v in outer.SITES.items()}),
        ThreadPoolExecutor(3) as net,
        ProcessPoolExecutor(3) as pool,
    ):
        for g, work in waves.items():
            folder = DEST / g
            folder.mkdir(exist_ok=True)
            (WORK / g).mkdir(exist_ok=True)
            path = folder / "reserve.json"
            if not path.exists():
                data = list(net.map(bank.image, work))
                write(folder / "sources.json", dict(tiles=data, attribution="© swisstopo"))
                captured = [(r["site"], r["tile"]) for r in data if "photo" in r]
                if not captured:
                    raise ValueError("Missing aerials")
                height = {t: net.submit(obtain, t) for _, t in captured}
                records = list(pool.map(bank.generate, captured))
                write(
                    folder / "surfaces.json",
                    dict(
                        tiles={t: f.result() for t, f in height.items()}, attribution="© swisstopo"
                    ),
                )
                spec = dict(
                    tiles=records,
                    prior=digest(prev.WORK / "plan.json"),
                    sources=digest(folder / "sources.json"),
                    script=digest(Path(__file__)),
                )
            else:
                spec = read(path)
            for t, *_ in spec["tiles"]:
                include(ROOT / (t + "-inputs.json"), True)
            if not path.exists():
                write(path, spec)
            print(
                g,
                len(spec["tiles"]),
                sum(a[3] for a in spec["tiles"]),
                sum(a[2] - a[3] for a in spec["tiles"]),
                flush=True,
            )
    with ProcessPoolExecutor(3) as pool:
        for g in GROUPS:
            with allocation(g):
                if not (DEST / g / "baseline.json").exists():
                    parent.baseline()
            todo = []
            for j in jobs(g):
                if not file_for(g, j[1]).exists():
                    todo.append(pool.submit(tile, j, None))
                else:
                    collected(j)
            for future in todo:
                print(g, future.result())


if __name__ == "__main__":
    reserve()
