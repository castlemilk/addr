"""Reserve unused peripheral sheets from the same archived Swiss survey files."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import reserve_wall_roofs as experiment
from .reserve_wall_roofs import DEST, ROOT, WORK, bank, digest, obtain, older, prev, read, write

NAME = "outer"
OUT = DEST / NAME
CACHE = WORK / NAME
SITES = {**bank.SITES, **older.SHEETS}


def extract(site):
    x, y, *_ = SITES[site]
    old = ROOT / site
    new = ROOT / (site + "Outer")
    new.mkdir(exist_ok=True)
    for source in ("bern.citygml.zip", "bern.citygml.source.json"):
        link = new / source
        if not link.exists():
            link.symlink_to((old / source).resolve())
    keys = [
        f"{u}-{v}"
        for u in range(x - 6, x + 7)
        for v in range(y - 5, y + 6)
        if not (old / f"{u}-{v}.roofs.json").exists()
    ]
    plan = new / "mesh.json"
    write(
        plan,
        dict(
            buildings=read(old / "bern.citygml.source.json"),
            tiles=dict.fromkeys(keys),
            triangulatedSubsetOnly=True,
        ),
    )
    with (
        patch.object(bank.survey, "MANIFEST", plan),
        (new / "partition.log").open("w") as log,
        redirect_stdout(log),
    ):
        bank.survey.ensure_partitions(new)
    return site, sorted([(-len(read(new / (t + ".roofs.json"))), t) for t in keys])


def image(job):
    town, t = job
    with_name = town + "Outer"
    return bank.image((with_name, t))


def reserve():
    if (OUT / "reserve.json").exists():
        raise ValueError("Already reserved")
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    seen = set()
    hashes = set()
    plan = read(prev.WORK / "plan.json")
    seen.update(plan["excluded"])
    used = set(plan["tiles"]) | set(plan["oldTiles"])
    training = np.array([k.split("-") for k in used], int)

    def add(f, new=False):
        t = f.name[:9]
        items = read(f)["items"]
        if new and (t in used or any(r["uid"] in seen or r["sha"] in hashes for r in items)):
            raise ValueError(("Overlapping data", t))
        hashes.update(r["sha"] for r in items)
        seen.update(r["uid"] for r in items)
        used.add(t)

    for g in prev.SPLITS:
        for t, *_ in prev.manifest(g):
            add(prev.WORK / (t + "-inputs.json"))
    for f in ROOT.glob("*-inputs.json"):
        if not (ROOT / (f.name[:9] + "-checks.json")).exists() or not any(
            (ROOT / (s + "Outer") / (f.name[:9] + ".tif")).exists() for s in SITES
        ):
            add(f)
    jobs = []
    with ProcessPoolExecutor(3) as pool:
        for town, frequencies in pool.map(extract, sorted(SITES)):
            for neg, t in frequencies:
                if neg > -55:
                    break
                if (
                    t in used
                    or any(t == n for _, n in jobs)
                    or np.min(np.linalg.norm(training - np.array(t.split("-"), int), axis=1)) < 5
                ):
                    continue
                jobs.append((town, t))
                break
    print("Outer sheets", jobs, flush=True)
    if not jobs:
        return
    with (
        patch.dict(bank.SITES, {s + "Outer": v for s, v in SITES.items()}),
        ThreadPoolExecutor(3) as net,
        ProcessPoolExecutor(3) as pool,
    ):
        sources = list(net.map(image, jobs))
        write(OUT / "sources.json", dict(tiles=sources, attribution="© swisstopo"))
        paths = [(r["site"], r["tile"]) for r in sources if "photo" in r]
        grids = {t: net.submit(obtain, t) for _, t in paths}
        tiles = list(pool.map(bank.generate, paths))
        for t, *_ in tiles:
            add(ROOT / (t + "-inputs.json"), True)
        write(
            OUT / "surfaces.json",
            dict(tiles={t: q.result() for t, q in grids.items()}, attribution="© swisstopo"),
        )
    if tiles:
        write(
            OUT / "reserve.json",
            dict(
                tiles=tiles,
                prior=digest(prev.WORK / "plan.json"),
                sources=digest(OUT / "sources.json"),
                script=digest(Path(__file__)),
            ),
        )
        print(len(tiles), sum(r[3] for r in tiles), sum(r[2] - r[3] for r in tiles))


@contextmanager
def active():
    with patch.multiple(experiment, NAME=NAME, OUT=OUT, CACHE=CACHE):
        yield


def tasks():
    sites = {r["tile"]: r["site"] for r in read(OUT / "sources.json")["tiles"]}
    return [
        (NAME, t, s, sites[t], read(OUT / "surfaces.json")["tiles"][t])
        for t, s, *_ in read(OUT / "reserve.json")["tiles"]
    ]


if __name__ == "__main__":
    from .collect_wall_sections import file_for, tile

    if not (OUT / "reserve.json").exists():
        reserve()
    if (OUT / "reserve.json").exists():
        if not (OUT / "baseline.json").exists():
            with active():
                experiment.baseline()
        with ProcessPoolExecutor(3) as pool:
            jobs = [
                pool.submit(tile, j, None) for j in tasks() if not file_for(NAME, j[1]).exists()
            ]
            for fut in jobs:
                print(fut.result())
