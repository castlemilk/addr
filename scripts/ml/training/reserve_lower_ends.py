"""Reserve geographically separate imagery, withholding the survey targets until scoring."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import reserve_student_roofs as bank
from .contact_heights import obtain
from .student_roof_data import DEST as PREVIOUS
from .student_roof_data import WORK as CACHE
from .student_roof_data import digest, prev, read, write

DEST = PREVIOUS / "ends"
WORK = CACHE / "ends"
ROOT = bank.ROOT
SHEETS = {
    "Olten": (2635, 1244, 2024, "1088-44"),
    "Liestal": (2622, 1259, 2024, "1068-31"),
    "Thalwil": (2685, 1239, 2025, "1111-21"),
    "Zofingen": (2638, 1238, 2024, "1109-13"),
}
GROUPS = {"trial": list(SHEETS)[:2], "confirm": list(SHEETS)[2:]}


def sheet(name):
    bank.SITES.update(SHEETS)
    return bank.prepare_site(name)[:5]


def reserve():
    WORK.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    bank.SITES.update(SHEETS)
    plan = read(prev.WORK / "plan.json")
    seen = set(plan["excluded"])
    used = set(plan["tiles"]) | set(plan["oldTiles"])
    photos = set()

    def exclude(folder, t):
        rows = read(folder / (t + "-inputs.json"))["items"]
        seen.update(r["uid"] for r in rows)
        photos.update(r["sha"] for r in rows)
        used.add(t)

    for g in prev.SPLITS:
        for t, *_ in prev.manifest(g):
            exclude(prev.WORK, t)
    for d in (PREVIOUS, PREVIOUS / "check"):
        for t, *_ in read(d / "reserve.json")["tiles"]:
            exclude(ROOT, t)
    past = np.array([k.split("-") for k in used], int)
    with ProcessPoolExecutor(3) as pool:
        jobs = [
            (s, t)
            for rows in pool.map(sheet, SHEETS)
            for s, t in rows
            if np.linalg.norm(past - np.array(t.split("-"), int), axis=1).min() >= 5
        ]
    print("selected", jobs, flush=True)
    with ThreadPoolExecutor(4) as net, ProcessPoolExecutor(3) as proc:
        photos_by_job = {job: net.submit(bank.image, job) for job in jobs}
        for group, places in GROUPS.items():
            folder = DEST / group
            folder.mkdir(exist_ok=True)
            src = [f.result() for (s, t), f in photos_by_job.items() if s in places]
            write(
                folder / "sources.json", dict(tiles=src, attribution="© swisstopo", sheets=places)
            )
            chosen = [(r["site"], r["tile"]) for r in src if "photo" in r]
            heights = [net.submit(obtain, t) for _, t in chosen]
            records = list(proc.map(bank.generate, chosen))
            for t, *_ in records:
                rows = read(ROOT / (t + "-inputs.json"))["items"]
                ids = {r["uid"] for r in rows}
                rgb = {r["sha"] for r in rows}
                if ids & seen or photos & rgb:
                    raise ValueError("Duplicate building or image")
                exclude(ROOT, t)
            grids = {q.result()["tile"]: q.result() for q in heights}
            write(folder / "surfaces.json", dict(tiles=grids, attribution="© swisstopo"))
            write(
                folder / "reserve.json",
                dict(
                    tiles=records,
                    prior=digest(prev.WORK / "plan.json"),
                    sources=digest(folder / "sources.json"),
                    script=digest(Path(__file__)),
                ),
            )
            print(group, len(records), sum(a[3] for a in records), flush=True)
    from .blind_student_inputs import run

    for group in GROUPS:
        run(DEST / group, WORK, group)


if __name__ == "__main__":
    reserve()
