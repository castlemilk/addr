"""Hold out the remaining populated, unused sheets. Keep all older cohorts read-only."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import reserve_oblique_roofs as older
from .reserve_oblique_roofs import (
    DEST,
    GROUPS,
    PREVIOUS,
    ROOT,
    WORK,
    bank,
    collect,
    digest,
    obtain,
    prev,
    read,
    write,
)

NAME = "wall"
OUT = DEST / NAME
CACHE = WORK / NAME


@contextmanager
def register():
    with older.include_wave():
        if NAME in GROUPS or NAME in collect.FOLDERS:
            raise ValueError("Already registered")
        GROUPS[NAME] = []
        collect.FOLDERS[NAME] = OUT
        try:
            yield
        finally:
            del collect.FOLDERS[NAME]
            del GROUPS[NAME]


def reserve():
    if (OUT / "reserve.json").exists():
        raise ValueError("Reuse the existing reservation")
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    plan = read(prev.WORK / "plan.json")
    seen = set(plan["excluded"])
    used = set(plan["tiles"]) | set(plan["oldTiles"])
    training = np.asarray([v.split("-") for v in used], int)
    hashes = set()

    def check(folder, t, require_new=False):
        entries = read(folder / (t + "-inputs.json"))["items"]
        if require_new and (
            t in used or any(r["uid"] in seen or r["sha"] in hashes for r in entries)
        ):
            raise ValueError("Repeated building, aerial or tile")
        seen.update(r["uid"] for r in entries)
        hashes.update(r["sha"] for r in entries)
        used.add(t)

    for g in prev.SPLITS:
        for t, *_ in prev.manifest(g):
            check(prev.WORK, t)
    for path in (PREVIOUS, PREVIOUS / "check", DEST / "trial", DEST / "confirm", older.OUT):
        for t, *_ in read(path / "reserve.json")["tiles"]:
            check(ROOT, t)
    jobs = []
    sites = {**bank.SITES, **older.SHEETS}
    for town in sorted(sites):
        for f in sorted((ROOT / town).glob("*.roofs.json")):
            t = f.name[:9]
            if (
                t not in used
                and np.linalg.norm(training - np.array(t.split("-"), int), axis=1).min() >= 5
                and len(read(f)) >= 30
            ):
                jobs.append((town, t))
    print("New sheets", jobs)
    with ThreadPoolExecutor(4) as network, ProcessPoolExecutor(3) as pool:
        original = bank.SITES
        try:
            bank.SITES = sites
            photos = list(network.map(bank.image, jobs))
        finally:
            bank.SITES = original
        tasks = [(a["site"], a["tile"]) for a in photos if "photo" in a]
        write(OUT / "sources.json", dict(tiles=photos, attribution="© swisstopo"))
        futures = {t: network.submit(obtain, t) for _, t in tasks}
        tiles = [v for v in pool.map(bank.generate, tasks) if v and v[2]]
        grids = {t: f.result() for t, f in futures.items()}
    if not tiles:
        raise ValueError("No new data")
    for t, *_ in tiles:
        check(ROOT, t, True)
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
    print(len(tiles), sum(t[3] for t in tiles), sum(t[2] - t[3] for t in tiles))


def baseline():
    import cv2
    from shapely import from_wkt

    from .. import roof_oblique_detector as ob
    from . import (
        blind_student_inputs as blind,
    )
    from . import (
        freeze_return_drawings as freeze,
    )
    from . import (
        prepare_return_inputs as prepare,
    )
    from .collect_oblique_eaves import bank as fits
    from .collect_oblique_eaves import jobs, raster, records

    blind.run(OUT, WORK, NAME)
    prepare.fresh(NAME, prepare.live.load())
    with register():
        collect.run([NAME])
        data = freeze.wave(NAME, freeze.fixed())
        _, base = records(NAME)
        settings = read(older.OUT / "model.json")
        if ob.versions() != settings["versions"]:
            raise ValueError("Changed model")
        details = read(WORK / (NAME + "-endpoints.json"))
        candidates = {f["index"]: f for f in fits(NAME) if "fitted" in details[str(f["index"])]}
        for _, _, src, _, batch in jobs(NAME):
            z = None
            for i, r, near, photo, _ in batch:
                if i not in candidates:
                    continue
                if z is None:
                    z = raster(src)
                f = candidates[i]
                p = from_wkt(r["p"])
                old = details[str(i)]["fitted"]
                item = old["pick"] or old.get("separate")
                rgb = cv2.imread(str(photo))[:, :, ::-1].copy()
                obs = ob.edges.observe(
                    p,
                    r["edge"],
                    item["part"][:4],
                    rgb,
                    r["g"],
                    surface=z,
                    origin=np.array(f["lo"]) * r["g"],
                    neighbours=near,
                )
                base[i] = ob.correct(p, r["edge"], old, obs, settings)
    write(CACHE / "before.json", base)
    write(
        OUT / "baseline.json",
        dict(
            data=data,
            model=digest(older.OUT / "model.json"),
            prior=digest(CACHE / "before.json"),
            plan=digest(OUT / "reserve.json"),
            heights=digest(OUT / "surfaces.json"),
        ),
    )


if __name__ == "__main__":
    if not (OUT / "reserve.json").exists():
        reserve()
    if not (OUT / "baseline.json").exists():
        baseline()
