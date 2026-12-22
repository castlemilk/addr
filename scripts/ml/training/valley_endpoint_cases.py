"""Freeze image-only valley proposals so competing endpoint fits use identical inputs."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2

from .. import fold_retrace, valley_junctions, valley_priority
from ..scene_training import atomic_json
from . import heldout_linz_branches as nz_bench
from . import train_fold_retrace as nz
from .train_valley_branches import CACHE, folders
from .train_valley_junctions import CONFIRM, registered_roofs
from .train_valley_junctions import WORK as PRIOR_WORK
from .valley_junction_lidar import RESERVE

WORK = Path(".run/valley-ends-v5")
FRESH = CONFIRM.with_name("christchurch-endpoint-confirmation.json")
FRESH_BERN = CONFIRM.with_name("bern-2021-endpoint-confirmation.json")


WEST_BERN = CONFIRM.with_name("bern-2021-endpoint-west.json")


def prepare_confirmation():
    """Verify each registered 2021 compartment independently against its own source survey."""
    from . import swiss_valley_labels as survey
    from .train_valley_branches import PRIMARY

    folder = WORK / "confirmation"
    folder.mkdir(parents=True, exist_ok=True)
    linked = folder / "bern.citygml.zip"
    if not linked.exists() and (PRIMARY / "bern.citygml.zip").is_file():
        linked.symlink_to((PRIMARY / "bern.citygml.zip").resolve())
    previous = survey.MANIFEST
    try:
        survey.MANIFEST = FRESH_BERN
        survey.sources(folder, fetch=True)
        survey.ensure_partitions(folder)
        survey.MANIFEST = WEST_BERN
        survey.sources(WORK / "confirmation-west", fetch=True)
        survey.ensure_partitions(WORK / "confirmation-west")
    finally:
        survey.MANIFEST = previous


@lru_cache(maxsize=1)
def nz_sets():
    original = nz.jobs_for(CACHE, 55)
    extra = json.loads(RESERVE.read_bytes())
    more = json.loads(FRESH.read_bytes())
    added = [
        (group, (wid, "test", set(ids), CACHE))
        for group, source in (("additional", extra), ("fresh", more))
        for wid, ids in source.items()
    ]
    return {
        (wid, group): (wid, split, ids, cache)
        for group, (wid, split, ids, cache) in ([("original", j) for j in original] + added)
    }


def reserve():
    used = set().union(*(j[2] for j in nz.jobs_for(CACHE, 55)))
    used.update(i for values in json.loads(RESERVE.read_bytes()).values() for i in values)
    unseen = {}
    for wid, split, ids, _ in nz.jobs_for(CACHE, 10000):
        if split == "test":
            remaining = sorted(ids - used)
            unseen[wid] = remaining
            used.update(remaining)
    if FRESH.exists() and json.loads(FRESH.read_bytes()) != unseen:
        raise ValueError("Frozen confirmation building identities changed")
    atomic_json(FRESH, unseen)
    print("Reserved buildings", sum(map(len, unseen.values())), flush=True)


def bern_sets():
    return {
        k: (folder, spec)
        for folder, m in folders()
        + [
            (PRIOR_WORK, json.loads(CONFIRM.read_bytes())),
            (WORK / "confirmation", json.loads(FRESH_BERN.read_bytes())),
            (WORK / "confirmation-west", json.loads(WEST_BERN.read_bytes())),
        ]
        for k, spec in m["tiles"].items()
    }


def snapshot(photo, roof, gsd):
    old = fold_retrace.predict(photo, roof, gsd, junctions=False)
    tr = valley_junctions.refine(old, photo, roof, gsd)
    incumbent = valley_priority.survey_checks(photo, roof, gsd, [], old["lines"], old)
    current = valley_priority.next_checks(photo, roof, gsd, [], tr["lines"], tr)
    return dict(trace=tr, previousSurvey=incumbent, shortlist=current)


def source_digest(key, group):
    if group == "bern":
        folder, spec = bern_sets()[key]
        return spec["sha256"]
    meta = json.loads((nz.IMAGERY / "windows" / (key + ".json")).read_bytes())
    ids = sorted(nz_sets()[key, group][2])
    return hashlib.sha256(json.dumps([meta["sha256"], ids]).encode()).hexdigest()


def store_cases(job):
    key, group = job
    cv2.setNumThreads(1)
    target = WORK / (key + "-" + group + ".json")
    signature = dict(
        source=source_digest(key, group),
        model=fold_retrace.model_identity(junctions=True, endpoints=False)["checkpointSha256"],
    )
    if target.is_file() and json.loads(target.read_bytes()).get("signature") == signature:
        return
    if group == "bern":
        folder, spec = bern_sets()[key]
        inputs = (
            (ident, im, roof, g) for ident, im, roof, g, _, _ in registered_roofs(folder, key, spec)
        )
    else:
        inputs = (
            (row["building"], im, roof, g)
            for im, roof, g, *_, row in nz_bench.reference_roofs(nz_sets()[key, group])
        )
    rows = {str(ident): snapshot(im, roof, g) for ident, im, roof, g in inputs}
    atomic_json(target, dict(signature=signature, roofs=rows))
    print(key, group, len(rows), flush=True)


def batches(stage):
    fresh_keys = set(json.loads(FRESH_BERN.read_bytes())["tiles"]) | set(
        json.loads(WEST_BERN.read_bytes())["tiles"]
    )
    if stage == "confirmation":
        return [(key, "bern") for key in sorted(fresh_keys)]
    if stage == "heldout":
        return [
            (key, "bern")
            for key, (_, s) in bern_sets().items()
            if s["split"] == "test" and key not in fresh_keys
        ] + [
            (key, group) for (key, group), (_, split, _, _) in nz_sets().items() if split == "test"
        ]
    if stage == "train":
        swiss = sorted(k for k, (_, s) in bern_sets().items() if s["split"] == "train")
        kiwi = sorted(k for k, j in nz_sets().items() if j[1] == "train")
        return [(key, "bern") for key in swiss] + kiwi
    # Calibrate shortlist overrides in the actual two slots on independent validation geography.
    return [(key, "bern") for key, (_, s) in bern_sets().items() if s["split"] == "val"] + [
        (key, group) for (key, group), (_, split, _, _) in nz_sets().items() if split == "val"
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("reserve", "train", "heldout", "validation", "confirmation")
    )
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.stage == "reserve":
        reserve()
    else:
        if args.stage == "confirmation":
            prepare_confirmation()
        WORK.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(store_cases, batches(args.stage)))
