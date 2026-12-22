"""Enroll unaltered survey photographs and reconstruct the previous ridge drawings."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from . import evaluate_canopy_endpoint_selection as parent

old, cases = parent.old, parent.cases
OUT = Path("docs/mooroolbark-residential/vicmap-natural-crest")
WORK = Path(".run/vicmap-natural-crest")
PARENT = parent.roofs.PARENT.parent / "bfb03815ebd583a9"
ROLE = "ch-natural-crest"


def bound(name):
    return cases.bound(PARENT, name)


def clean(row):
    return {k: row[k] for k in ("id", "image", "source", "eave", "metresPerPixel", "spatialGroup")}


def select():
    prior = parent.roofs.known("enrollment.json")
    known = [r for rows in prior.values() for r in rows] + parent.roofs.known(
        "confirmation/enrollment.json"
    )
    known += old.read(cases.bound(cases.PARENT, "paired-end/exposed-end-controls.json"))["photos"]
    known += old.read(bound("fresh-roofs.json")) + old.read(bound("canopy-roofs.json"))
    used = {r["id"] for r in known}
    chips = {r["chip"] for r in known}
    fit_cells = {r["cell"] for r in prior["train"] if r["role"].startswith("ch-")}
    dev_cells = {r["cell"] for r in prior["dev"] if r["role"].startswith("ch-")}
    groups = defaultdict(list)
    for split in ("train", "calibration", "test"):
        for r in old.corpus.records(cases.corpus.SURVEY / (split + ".jsonl")):
            row = clean(r)
            if row["source"] != "Swiss roof survey" or not old.roofs.sources.viable(row):
                continue
            cell = row["spatialGroup"]
            if split == "train" and cell in fit_cells:
                groups["train", cell].append(row)
            elif cell in dev_cells and split in ("train", "calibration"):
                groups["dev", cell].append(row)
            elif (
                split == "test"
                and cell not in dev_cells | fit_cells
                and row["id"] not in used
                and row["image"]["sha256"] not in chips
            ):
                groups["fresh", cell].append(row)
    result = defaultdict(list)
    ids, images = set(), set()
    for (split, _cell), rows in sorted(groups.items()):
        batch = old.roofs.source.order(rows, "native-crest-" + split + "/")
        limit = {"train": 110, "dev": 81, "fresh": 10000}[split]
        n = 0
        for row in batch:
            if row["id"] in ids or row["image"]["sha256"] in images:
                continue
            if n >= limit:
                break
            result[split].append(row)
            n += 1
            ids.add(row["id"])
            images.add(row["image"]["sha256"])
    for a, b in (("train", "dev"), ("train", "fresh"), ("dev", "fresh")):
        if {r["spatialGroup"] for r in result[a]} & {r["spatialGroup"] for r in result[b]}:
            raise ValueError("Roof geography leaked across splits")
    return result


def enroll():
    data = select()
    rows = {
        k: [dict(id=r["id"], chip=r["image"]["sha256"], cell=r["spatialGroup"]) for r in v]
        for k, v in data.items()
    }
    dest = OUT / "enrollment.json"
    if dest.exists() and old.read(dest) != rows:
        raise ValueError("Registration changed")
    old.corpus.save(dest, rows)
    print("Registered", {k: len(v) for k, v in rows.items()}, flush=True)


def photos(split):
    enrolled = {r["id"]: r for r in old.read(OUT / "enrollment.json")[split]}
    result = {}
    for name in ("test",) if split == "fresh" else ("train", "calibration"):
        for r in old.corpus.records(cases.corpus.SURVEY / (name + ".jsonl")):
            if r["id"] in enrolled:
                if r["image"]["sha256"] != enrolled[r["id"]]["chip"]:
                    raise ValueError("Photograph changed")
                result[r["id"]] = clean(r)
    return [result[k] for k in enrolled]


def baseline(row):
    cv2.setNumThreads(1)
    prev = parent.render((ROLE, row, None))
    return dict(id=row["id"], chip=prev["chip"], g=prev["g"], lines=prev["after"])


def prepare(split):
    rows = photos(split)
    jobs = [(ROLE, r) for r in rows]
    old.roofs.source.vectors.make_maps(jobs)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(old.fit.prepared, jobs, chunksize=3))
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(baseline, rows, chunksize=3))
    old.corpus.jsonl(WORK / (split + "-baseline.jsonl"), results)
    print(split, len(results), "drawings from the frozen model", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("enroll", "train", "dev", "fresh"))
    args = p.parse_args()
    if args.split == "enroll":
        enroll()
    else:
        prepare(args.split)
