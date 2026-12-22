"""Prepare an extension of the versioned roof corpus and freeze RGB-only control drawings."""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from . import notched_surface_corpus as corpus
from . import notched_surface_trial as previous
from . import terrace_samples as samples
from .small_eave_returns import digest, read, write

WORK = Path(".run/terrace-rims")
OUT = previous.OUT.parent / "interior-terrace-rims"
BASE_CORPUS = previous.CORPUS / "566fa5b0e3df43d7" / "manifest.json"
BASE_RUN = previous.CORPUS / "runs/9af228d53808b212"
FRESH = "terracerimfresh"
TILES = ("2618-1170", "2689-1283", "2592-1246", "2613-1268")
CONFIRM = "terracerimextensionconfirmation"
CONFIRM_TILES = ("2576-1183", "2664-1259", "2709-1268", "2625-1199", "2627-1198", "2631-1197")
FOCUS = ("BC613A5C", "38355239", "09D743D2")


def fresh():
    if set(TILES) & set((*samples.TRAIN, *samples.CALIBRATE)):
        raise ValueError("Held-out tiles cross a fitting boundary")
    source = read(BASE_CORPUS)
    used = previous.previous_ids() | {
        r["id"] for role in source["splits"] for r in corpus.load_split(source, role)
    }
    with ProcessPoolExecutor(4) as pool:
        tasks = list(previous.prior.earlier.pending_tiles(FRESH, TILES, used))
        for result in pool.map(
            partial(samples.new_tile, quotas=dict(low=22, mixed=22, pitched=25)), tasks
        ):
            print(result, flush=True)


def confirmation():
    # The first experiment is the immutable exclusion roster for confirmation.
    manifest = read(previous.CORPUS / "de6286b7e32aeea7" / "manifest.json")
    used = previous.previous_ids() | {
        r["id"] for part in manifest["splits"] for r in corpus.load_split(manifest, part)
    }
    training_regions = {
        r["spatialGroup"]
        for role in ("train", "calibration")
        for r in corpus.load_split(manifest, role)
    }
    if (set(TILES) | training_regions) & set(CONFIRM_TILES):
        raise ValueError("A confirmation region was reused")
    with ProcessPoolExecutor(4) as pool:
        tasks = list(previous.prior.earlier.pending_tiles(CONFIRM, CONFIRM_TILES, used))
        for result in pool.map(
            partial(samples.new_tile, quotas=dict(low=45, mixed=40, pitched=35)), tasks
        ):
            print(result, flush=True)


def extension():
    # Enrich the separate fitting regions for multi-sided platforms. The evaluation buildings
    # and validation regions never enter this selection.
    from collections import defaultdict

    import numpy as np

    from .flat_square_layouts import mesh_file
    from .terrace_step_reference import surveyed_steps

    manifest = read(BASE_CORPUS)
    protected = {r["id"] for role in manifest["splits"] for r in corpus.load_split(manifest, role)}
    collected = defaultdict(list)
    for _, folder, r in previous.prior.learning(previous.prior.TRAIN):
        if r["tile"] in previous.prior.DEV_TILES or r["id"] in protected:
            continue
        tri_info = mesh_file(folder)[r["id"]]
        tri = np.asarray(tri_info["mesh"])
        fam, _ = samples.surface_label(tri)
        if fam == "pitched":
            continue
        n = len(surveyed_steps(tri, tri_info["pixelOrigin"], r["g"]))
        if n >= 3:
            collected[(r["tile"], fam)].append((-n, r["id"], str(folder)))
    picked = [
        (uid, f) for group in sorted(collected) for _, uid, f in sorted(collected[group])[:16]
    ]
    by_folder = defaultdict(set)
    for uid, f in picked:
        by_folder[f].add(uid)
    rows = [
        corpus.swiss(("terrace training extension", Path(folder), r), "train")
        for folder, ids in sorted(by_folder.items())
        for r in read(Path(folder) / "inputs.json")
        if r["id"] in ids
    ]
    rows.sort(key=lambda r: r["id"])
    f = WORK / "train-extension.jsonl"
    f.write_bytes(b"".join(corpus.encoded(row) for row in rows))
    print(
        "additional training roofs",
        len(rows),
        "real terrace steps",
        sum(q["kind"] == "terrace-step" for r in rows for q in r["internalLines"]),
        flush=True,
    )


def old_drawing(job, *, include_rims=False):
    from .. import roof_cover_registration, roof_form_router
    from .aerial_terrace_trial import inputs
    from .roof_cover_drawings import pitched_input

    _, _, r = job
    im, peers, roof, g, views = inputs(job)
    opts = dict(image=im, views=peers, origin=[0, 0], factor=1)

    def pitched():
        return roof_cover_registration.resolve(im, roof, g, pitched_input(r, im, roof), optics=opts)

    return roof_form_router.draw(im, roof, g, pitched, optics=opts, include_rims=include_rims)


def baseline(job):
    row = job[2]
    file = WORK / "before" / (row["id"] + ".json")
    if not file.exists():
        write(file, old_drawing(job))
    return dict(id=row["id"], photo=row["photo"], drawing=digest(file))


def baseline_fresh():
    jobs = [*previous.prior.rows(FRESH), *previous.prior.rows(CONFIRM)]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(baseline, jobs, chunksize=2))
    write(WORK / "fresh-baseline.json", dict(drawings=rows))
    print("baseline", len(rows), flush=True)


if __name__ == "__main__":
    import sys

    WORK.mkdir(exist_ok=True, parents=True)
    {"fresh": fresh, "confirm": confirmation, "extend": extension, "baseline": baseline_fresh}[
        sys.argv[1]
    ]()
    os._exit(0)
