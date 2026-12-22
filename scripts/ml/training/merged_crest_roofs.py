"""Register native holdout photos and replay the frozen upstream drawing and merge history."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from shapely.errors import GEOSException

from .. import crest_junction as parent_model
from . import crest_confirmation_photos as native
from . import evaluate_crest_junctions as previous

old, roofs = previous.old, previous.roofs
OUT = Path("docs/mooroolbark-residential/vicmap-merged-crest")
WORK = Path(".run/vicmap-merged-crest")
PARENT = roofs.PARENT.parent / "8107dc46b3c12c53"
# All were reserved as evaluation geography in the upstream survey corpus.
TILES = ("2592-1246", "2613-1268", "2625-1199", "2626-1198", "2627-1198", "2631-1197", "2696-1246")


def enrollment(split="fresh"):
    return old.read(OUT / (split + "-photos.json"))


def register(split="fresh"):
    tiles = TILES if split == "fresh" else (*native.TILES, *native.FINAL_TILES)
    if split == "extension":
        tiles = tuple(dict.fromkeys((*TILES, *tiles)))
    if (OUT / (split + "-photos.json")).exists():
        return enrollment(split)
    catalog = old.read(roofs.OUT / "enrollment.json")
    if {r["cell"] for k in ("train", "dev") for r in catalog[k]} & set(tiles):
        raise ValueError("Fresh tile overlaps training or development")
    used = set()
    chips = set()
    for r in [r for v in catalog.values() for r in v]:
        used.add(r["id"])
        chips.add(r["chip"])
    for fname in roofs.cases.corpus.SURVEY.glob("*.jsonl"):
        for r in old.corpus.records(fname):
            used.add(r["id"])
            if "image" in r:
                chips.add(r["image"]["sha256"])
    for group in ("confirmation", "junction-confirmation"):
        for r in native.photos(group):
            used.add(r["id"])
            chips.add(r["image"]["sha256"])
    for r in old.corpus.records(PARENT / "junction/drawings.jsonl"):
        used.add(r["id"])
        chips.add(r["chip"])
    for folder, dirs, files in os.walk(".run"):
        if folder.startswith(str(WORK)):
            dirs[:] = []
            continue
        for name in files:
            if name.startswith("ID_"):
                used.add(name[:39])
    previous_batches = {
        "fresh": (),
        "replication": ("fresh",),
        "extension": ("fresh", "replication"),
    }
    for batch in previous_batches[split]:
        for r in enrollment(batch):
            used.add(r["id"])
            chips.add(r["image"]["sha256"])
    rows = native.native_windows(
        tiles,
        used,
        chips,
        WORK / "originals",
        {
            "fresh": "two-crest-terminals/",
            "replication": "independent-crest-merge/",
            "extension": "finite-crest-union/",
        }[split],
        {"fresh": 30, "replication": 40, "extension": 25}[split],
    )
    if not rows:
        raise ValueError("No fresh roofs")
    OUT.mkdir(exist_ok=True, parents=True)
    old.corpus.save(OUT / (split + "-photos.json"), rows)
    valid = [r["id"] for r in rows if old.roofs.sources.viable(r)]
    old.corpus.save(
        OUT / (split + "-eligibility.json"),
        dict(ids=valid, invalidOutline=[r["id"] for r in rows if r["id"] not in valid]),
    )
    print("Reserved", len(rows), "native windows,", len(valid), "valid roofs", flush=True)
    return rows


def photos(split):
    if split in ("train", "dev"):
        return roofs.photos(split)
    eligible = set(old.read(OUT / (split + "-eligibility.json"))["ids"])
    return [roofs.clean(r) for r in enrollment(split) if r["id"] in eligible]


def replay(job):
    role, r, b = job
    cv2.setNumThreads(1)
    im, shell, g = old.fit.field.photo_roof(role, r)
    if (
        r["id"] != b["id"]
        or abs(g - b["g"]) > 1e-7
        or old.roofs.source.vectors.chip(role, r) != b["chip"]
    ):
        raise ValueError("Drawing and native aerial differ")
    lines, edits, mapping = parent_model.trace(im, shell, g, b["lines"])
    return dict(
        id=r["id"],
        chip=b["chip"],
        g=g,
        upstream=b["lines"],
        lines=lines,
        edits=edits,
        mapping=mapping,
    )


def prepare_native(job):
    try:
        old.fit.prepared(job)
    except GEOSException as error:
        # Count upstream geometry failures as empty drawings in both arms so the
        # enrolled roof and every one of its surveyed misses remain in the score.
        return job[1]["id"], str(error)
    return job[1]["id"], None


def prepare(split):
    if split in ("fresh", "replication", "extension"):
        register(split)
    rows = photos(split)
    if split in ("fresh", "replication", "extension"):
        jobs = [(roofs.ROLE, r) for r in rows]
        old.roofs.source.vectors.make_maps(jobs)
        with ProcessPoolExecutor(5) as pool:
            failed = {
                key: error for key, error in pool.map(prepare_native, jobs, chunksize=2) if error
            }
        old.corpus.save(OUT / (split + "-upstream-failures.json"), failed)
        with ProcessPoolExecutor(5) as pool:
            initial = list(
                pool.map(roofs.baseline, [r for r in rows if r["id"] not in failed], chunksize=2)
            )
        initial.extend(
            dict(
                id=r["id"],
                g=r["metresPerPixel"],
                chip=old.roofs.source.vectors.chip(roofs.ROLE, r),
                lines=[],
            )
            for r in rows
            if r["id"] in failed
        )
    else:
        initial = old.corpus.records(roofs.WORK / (split + "-baseline.jsonl"))
    base = {r["id"]: r for r in initial}
    with ProcessPoolExecutor(5) as pool:
        out = list(pool.map(replay, [(roofs.ROLE, r, base[r["id"]]) for r in rows], chunksize=2))
    old.corpus.jsonl(WORK / (split + "-parent.jsonl"), out)
    print(
        "Replayed",
        split,
        len(out),
        "roofs and",
        sum(e["action"] == "duplicate" for r in out for e in r["edits"]),
        "merged fragments",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("fresh", "replication", "extension", "train", "dev"))
    prepare(p.parse_args().split)
