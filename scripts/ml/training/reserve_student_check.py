"""Untouched second wave. Reserve the next three eligible tiles per existing town."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from .contact_heights import obtain
from .reserve_student_roofs import ROOT, SITES, generate, image
from .student_roof_data import DEST, WORK, digest, prev, read, write

CHECK = DEST / "check"


def reserve():
    CHECK.mkdir(exist_ok=True)
    initial = read(DEST / "reserve.json")
    old = read(prev.WORK / "plan.json")
    seen = set(old["excluded"])
    excluded = set(old["tiles"]) | set(old["oldTiles"])
    checksums = set()
    for f in [
        prev.WORK / (t + "-inputs.json") for group in prev.SPLITS for t, *_ in prev.manifest(group)
    ] + [ROOT / (t + "-inputs.json") for t, *_ in initial["tiles"]]:
        for r in read(f)["items"]:
            seen.add(r["uid"])
            checksums.add(r["sha"])
    oldtiles = np.array([t.split("-") for t in excluded], dtype=int)
    used = {r[0] for r in initial["tiles"]}
    jobs = []
    for town in SITES:
        eligible = []
        for f in (ROOT / town).glob("*.roofs.json"):
            tile = f.name[:9]
            if (
                tile in used
                or np.linalg.norm(oldtiles - np.array(tile.split("-"), int), axis=1).min() < 5
            ):
                continue
            n = len(read(f))
            if n >= 30:
                eligible.append((-n, tile))
        jobs.extend((town, t) for _, t in sorted(eligible)[:3])
    print(jobs, flush=True)
    with ThreadPoolExecutor(4) as pool:
        source = list(pool.map(image, jobs))
    landed = [(r["site"], r["tile"]) for r in source if "photo" in r]
    write(CHECK / "sources.json", dict(tiles=source, attribution="© swisstopo"))
    with ThreadPoolExecutor(3) as pool, ProcessPoolExecutor(3) as proc:
        scans = list(pool.submit(obtain, t) for _, t in landed)
        rec = list(proc.map(generate, landed))
        grids = {q.result()["tile"]: q.result() for q in scans}
    for t, *_ in rec:
        rows = read(ROOT / (t + "-inputs.json"))["items"]
        ids = {r["uid"] for r in rows}
        hashes = {r["sha"] for r in rows}
        if ids & seen or hashes & checksums:
            raise ValueError("Repeated building")
        seen.update(ids)
        checksums.update(hashes)
    write(CHECK / "surfaces.json", dict(tiles=grids, attribution="© swisstopo"))
    write(
        CHECK / "reserve.json",
        dict(
            tiles=rec,
            previous=digest(DEST / "reserve.json"),
            prior=digest(prev.WORK / "plan.json"),
            sources=digest(CHECK / "sources.json"),
        ),
    )
    print(len(rec), sum(r[3] for r in rec), flush=True)


if __name__ == "__main__":
    reserve()
    from .blind_student_inputs import run

    run(CHECK, WORK, "check")
