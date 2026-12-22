"""Reserve disjoint native roof photographs for endpoint fitting, development and two blind checks."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .. import merged_crest as parent
from . import merged_crest_roofs as prior

old, roofs, native = prior.old, prior.roofs, prior.native
OUT = Path("docs/mooroolbark-residential/vicmap-stop-choice")
WORK = Path(".run/vicmap-stop-choice")
PARENT = prior.PARENT.parent / "cf24b0c98af1f092"
SPLITS = ("train", "dev", "fresh", "confirmation", "independent", "blind")


def binding():
    return old.read(PARENT / "manifest.json")


def register():
    if (OUT / "registration.json").exists():
        return
    reg = old.read(roofs.OUT / "enrollment.json")
    eval_cells = sorted(set(prior.TILES) | set(native.TILES) | set(native.FINAL_TILES))
    cells = {k: sorted({r["cell"] for r in reg[k]}) for k in ("train", "dev")}
    cells.update(fresh=eval_cells[::2], confirmation=eval_cells[1::2])
    if len(set.union(*(set(v) for v in cells.values()))) != sum(map(len, cells.values())):
        raise ValueError("Overlap in assigned geography")
    used = set()
    chips = set()
    for r in (q for values in reg.values() for q in values):
        used.add(r["id"])
        chips.add(r["chip"])
    for fn in roofs.cases.corpus.SURVEY.glob("*.jsonl"):
        for q in old.corpus.records(fn):
            used.add(q["id"])
            if "image" in q:
                chips.add(q["image"]["sha256"])
    for q in old.corpus.records(PARENT / "paired-confirmation/drawings.jsonl"):
        used.add(q["id"])
        chips.add(q["chip"])
    for folder, dirs, files in os.walk(".run"):
        if folder.startswith(str(WORK)):
            dirs[:] = []
            continue
        used.update(n[:39] for n in files if n.startswith("ID_"))
    OUT.mkdir(parents=True, exist_ok=True)
    registry = {}
    for k, limit in (("train", 49), ("dev", 36), ("fresh", 40), ("confirmation", 40)):
        p = OUT / (k + "-photos.json")
        rows = native.native_windows(
            cells[k], used, chips, WORK / "originals", "native-stop-choice/" + k + "/", limit
        )
        if not rows:
            raise ValueError("No native photos for " + k)
        old.corpus.save(p, rows)
        ids = [r["id"] for r in rows if old.roofs.sources.viable(r)]
        registry[k] = dict(
            cells=cells[k],
            ids=ids,
            invalidEaves=[r["id"] for r in rows if r["id"] not in ids],
            manifest=parent.whole.sha(p),
        )
        print(k, "captured", len(rows), "eligible", len(ids), flush=True)
    old.corpus.save(OUT / "registration.json", registry)


def register_independent(panel="independent"):
    dest = OUT / (panel + "-registration.json")
    if dest.exists():
        return
    reg = old.read(OUT / "registration.json")
    used_cells = {t for arm in reg.values() for t in arm["cells"]}
    tiles = sorted(set(native.source.bank.source_sets()) - used_cells)
    if panel == "blind":
        # Additional distinct buildings from every evaluation-only cell. Their
        # reference lines are withheld until the final drawings are frozen.
        tiles = sorted(set(tiles) | set(reg["fresh"]["cells"]) | set(reg["confirmation"]["cells"]))
    if not tiles:
        raise ValueError("No separate test geography")
    ids = set()
    chips = set()
    for arm in (*reg, *(("independent",) if panel == "blind" else ())):
        for r in photos(arm):
            ids.add(r["id"])
            chips.add(r["image"]["sha256"])
    for r in old.corpus.records(PARENT / "paired-confirmation/drawings.jsonl"):
        ids.add(r["id"])
        chips.add(r["chip"])
    for f in roofs.cases.corpus.SURVEY.glob("*.jsonl"):
        for r in old.corpus.records(f):
            ids.add(r["id"])
            if "image" in r:
                chips.add(r["image"]["sha256"])
    for _, _, files in os.walk(".run"):
        ids.update(n[:39] for n in files if n.startswith("ID_"))
    rows = native.native_windows(
        tiles,
        ids,
        chips,
        WORK / (panel + "-originals"),
        "final-native-ridge/blind/" if panel == "blind" else "blind-physical-crest-election/",
        25 if panel == "blind" else 46,
    )
    f = OUT / (panel + "-photos.json")
    old.corpus.save(f, rows)
    accepted = [r["id"] for r in rows if old.roofs.sources.viable(r)]
    old.corpus.save(
        dest,
        dict(
            cells=tiles,
            ids=accepted,
            invalidEaves=[r["id"] for r in rows if r["id"] not in accepted],
            manifest=parent.whole.sha(f),
            previousRegistration=parent.whole.sha(OUT / "registration.json"),
        ),
    )
    print(
        "Independent geography",
        len(tiles),
        "cells",
        len(rows),
        "photos",
        len(accepted),
        "eligible",
        flush=True,
    )


def native_rows(k):
    registry = (
        old.read(OUT / (k + "-registration.json"))
        if k in ("independent", "blind")
        else old.read(OUT / "registration.json")[k]
    )
    p = OUT / (k + "-photos.json")
    if registry["manifest"] != parent.whole.sha(p):
        raise ValueError("Original photo registration changed")
    allowed = set(registry["ids"])
    return [r for r in old.read(p) if r["id"] in allowed]


def photos(k):
    fresh = [roofs.clean(r) for r in native_rows(k)]
    return roofs.photos(k) + fresh if k in ("train", "dev") else fresh


def previous(job):
    role, row, b = job
    cv2.setNumThreads(1)
    im, poly, g = old.fit.field.photo_roof(role, row)
    if b["chip"] != old.roofs.source.vectors.chip(role, row) or abs(g - b["g"]) > 1e-8:
        raise ValueError("Photo and prior drawing differ")
    lines, checks, _ = parent.refine(
        im, poly, g, b["upstream"], (b["lines"], b["edits"], b["mapping"])
    )
    return dict(b, lines=lines, terminalChecks=checks)


def prepare(k):
    rows = [roofs.clean(r) for r in native_rows(k)]
    jobs = [(roofs.ROLE, r) for r in rows]
    old.roofs.source.vectors.make_maps(jobs)
    with ProcessPoolExecutor(5) as workers:
        failures = {u: e for u, e in workers.map(prior.prepare_native, jobs, chunksize=2) if e}
    old.corpus.save(OUT / (k + "-upstream-failures.json"), failures)
    with ProcessPoolExecutor(5) as workers:
        raw = {
            r["id"]: r
            for r in workers.map(
                roofs.baseline, [r for r in rows if r["id"] not in failures], chunksize=2
            )
        }
    for r in rows:
        if r["id"] in failures:
            raw[r["id"]] = dict(
                id=r["id"], g=r["metresPerPixel"], chip=r["image"]["sha256"], lines=[]
            )
    with ProcessPoolExecutor(5) as workers:
        base = list(
            workers.map(prior.replay, [(roofs.ROLE, r, raw[r["id"]]) for r in rows], chunksize=2)
        )
    if k in ("train", "dev"):
        rows = roofs.photos(k) + rows
        base = list(old.corpus.records(PARENT / "source-drawings" / (k + ".jsonl"))) + base
    byid = {b["id"]: b for b in base}
    with ProcessPoolExecutor(5) as workers:
        result = list(
            workers.map(previous, [(roofs.ROLE, r, byid[r["id"]]) for r in rows], chunksize=2)
        )
    old.corpus.jsonl(WORK / (k + "-baseline.jsonl"), result)
    print("Replayed", k, len(result), "roofs", len(failures), "upstream failures", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "reserve-independent", "reserve-blind", *SPLITS))
    stage = p.parse_args().stage
    if stage == "register":
        register()
    elif stage in ("reserve-independent", "reserve-blind"):
        register_independent(stage.removeprefix("reserve-"))
    else:
        prepare(stage)
