"""Freeze new photographs for one-face training and judge complete drawings separately."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2

from . import aerial_terrace_trial as earlier
from . import terrace_samples as samples
from .small_eave_returns import read, write

WORK = Path(".run/flat-square-faces")
OUT = earlier.OUT.parent / "flat-square-faces"
TRAIN, CALIBRATE, TEST = "planefit", "planecalibrate", "planepitchedtest"
TEST_TILES = ("2709-1268", "2618-1170", "2697-1245", "2664-1259", "2689-1283", "2667-1257")
CONFIRM = "planepitchedconfirm"
CONFIRM_TILES = ("2682-1224", "2613-1268", "2696-1246", "2592-1246", "2576-1183")
DEV_TILES = {"2664-1211", "2695-1245"}
TARGETS = {"ID_9671A74E-8522-48F3-8EC5-1F1DE71E351E", "ID_4F48F25F-FFE5-47C7-93CE-5C917CAA07E0"}


def prior_ids():
    used = samples.reserved() | samples.bank.previous_roofs()
    for root in (samples.WORK, samples.bank.WORK, samples.earlier.WORK):
        for f in root.glob("*/*/inputs.json"):
            if f.parent.parent.name not in (TRAIN, CALIBRATE, TEST, CONFIRM):
                used.update(r["id"] for r in read(f))
    return used


def enroll(split):
    regions, quotas = {
        TRAIN: (samples.TRAIN, dict(low=85, mixed=55, pitched=115)),
        CALIBRATE: (samples.CALIBRATE, dict(low=50, mixed=35, pitched=85)),
        TEST: (TEST_TILES, dict(low=10, pitched=26)),
        CONFIRM: (CONFIRM_TILES, dict(low=24, pitched=36)),
    }[split]
    sets = [set(x) for x in (samples.TRAIN, samples.CALIBRATE, TEST_TILES, CONFIRM_TILES)]
    if sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError("A region crosses the training or evaluation boundary")
    excluded = prior_ids()
    if split == CONFIRM:
        excluded.update(r["id"] for _, _, r in rows(TEST))
    jobs = earlier.pending_tiles(split, regions, excluded)
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(partial(samples.new_tile, quotas=quotas), jobs):
            print(result, flush=True)


def rows(split):
    for f in sorted((samples.WORK / split).glob("*/inputs.json")):
        for r in read(f):
            yield split, f.parent, r


def learning(split):
    from .fit_local_terraces import roster

    stage = "train" if split == TRAIN else "validation"
    yield from ((split, f, r) for _, f, r in roster(stage))
    yield from rows(split)


def study():
    for group, f, r in earlier.all_jobs():
        if group == "original" or r["id"] in TARGETS:
            yield ("original" if group == "original" else "reported"), f, r
    yield from rows(TEST)
    yield from rows(CONFIRM)


def baseline(job):
    cv2.setNumThreads(1)
    group, folder, r = job
    path = WORK / "before" / (r["id"] + ".json")
    if path.is_file():
        return
    if group in ("original", "reported"):
        graph = read(earlier.WORK / "after" / path.name)
    else:
        graph = old_graph(r, folder)[0]
    if graph.get("heightSource"):
        raise ValueError("Aerial benchmark received a measured drawing")
    write(path, graph)


def baseline_all():
    with ProcessPoolExecutor(5) as pool:
        for n, _ in enumerate(pool.map(baseline, study(), chunksize=1), 1):
            if n % 40 == 0:
                print(n, flush=True)


def old_graph(row, folder):
    from .. import (
        roof_aerial_terraces,
        roof_cover_registration,
        roof_form_router,
        roof_local_terraces,
    )
    from .roof_cover_drawings import pitched_input

    im, peers, roof, g, views = earlier.inputs(("baseline", folder, row))
    optic = dict(image=im, views=peers, origin=(0, 0), factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, pitched_input(row, im, roof), optics=optic
        )

    graph = roof_form_router.draw(im, roof, g, pitched, optics=optic, include_local_steps=False)
    if not graph.get("heightSource") and views[0].features() is not None:
        family = graph["roofForm"]["family"]
        graph = roof_local_terraces.revise(graph, family, views, roof, g)
        graph = roof_aerial_terraces.revise(graph, family, views, roof, g)
        if graph["terraceModel"].get("singleSurface"):
            graph["roofForm"] = {**graph["roofForm"], "branch": "single continuous surface"}
    return graph, views, roof, g


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("enroll", "baseline"))
    if parser.parse_args().stage == "enroll":
        for split in (TRAIN, CALIBRATE, TEST, CONFIRM):
            enroll(split)
    else:
        baseline_all()
    os._exit(0)
