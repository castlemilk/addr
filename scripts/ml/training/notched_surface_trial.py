"""Enroll disjoint aerial controls and replay the released one-face model."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from . import flat_square_trial as prior
from . import terrace_samples as samples
from .aerial_terrace_trial import inputs
from .roof_cover_drawings import pitched_input
from .small_eave_returns import digest, read, write

WORK = Path(".run/notched-main-faces")
OUT = prior.OUT.parent / "notched-main-faces"
CORPUS = Path("data/training/roof-surfaces")
FRESH = "notchedsurfacefresh"
TILES = ("2622-1197", "2631-1197", "2618-1205", "2592-1204")
EXTEND = "notchedsurfacefit"
CHALLENGE = "notchedsurfacechallenge"
FIT_TILES = (
    "2611-1267",
    "2612-1267",
    "2613-1266",
    "2645-1248",
    "2561-1204",
    "2696-1261",
    "2593-1246",
    "2613-1212",
)
CHALLENGE_TILES = ("2625-1199", "2627-1198")
CONFIRM = "notchedsurfaceconfirmation"
CONFIRM_TILES = ("2626-1198", "2745-1254")
FINAL = "notchedsurfacereplication"
FINAL_TILES = ("2682-1224", "2667-1257", "2696-1246")
ROSTER = prior.OUT / "notched-roof-training.json"


def previous_ids():
    old = read(prior.WORK / "frozen-roster.json")
    return (
        prior.prior_ids()
        | set(old["test"])
        | set(old["training"])
        | set(old["calibration"])
        | {r["id"] for _, _, r in prior.learning(prior.TRAIN)}
    )


def enroll():
    if set(TILES) & set(
        (*samples.TRAIN, *samples.CALIBRATE, *prior.TEST_TILES, *prior.CONFIRM_TILES)
    ):
        raise ValueError("Review, fit and new evaluation tiles must be separate")
    tasks = list(prior.earlier.pending_tiles(FRESH, TILES, previous_ids()))
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(
            partial(samples.new_tile, quotas=dict(low=25, mixed=25, pitched=35)), tasks
        ):
            print(result, flush=True)


def notched_outline(roof):
    from ..roof_notched_surfaces import notched

    return notched(roof, 1.0)


def extend():
    blocked = previous_ids() | {r["id"] for _, _, r in prior.rows(FRESH)}
    if not set(FIT_TILES) <= set(samples.TRAIN) - prior.DEV_TILES or set(CHALLENGE_TILES) & set(
        (*samples.TRAIN, *samples.CALIBRATE, *TILES, *prior.TEST_TILES, *prior.CONFIRM_TILES)
    ):
        raise ValueError("Targeted tiles cross an evaluation boundary")
    for split, tiles, quota in (
        (EXTEND, FIT_TILES, dict(low=18, mixed=10, pitched=12)),
        (CHALLENGE, CHALLENGE_TILES, dict(low=20, mixed=18, pitched=25)),
    ):
        tasks = list(prior.earlier.pending_tiles(split, tiles, blocked))
        with ProcessPoolExecutor(4) as pool:
            for result in pool.map(
                partial(samples.new_tile, quotas=quota, select_outline=notched_outline), tasks
            ):
                print(result, flush=True)


def confirm(final=False):
    split, tiles, quota = (
        (FINAL, FINAL_TILES, dict(low=16, mixed=20, pitched=26))
        if final
        else (CONFIRM, CONFIRM_TILES, dict(low=25, mixed=25, pitched=40))
    )
    reserved_tiles = {*samples.TRAIN, *samples.CALIBRATE, *TILES, *CHALLENGE_TILES}
    prior_sets = [FRESH, CHALLENGE, EXTEND]
    if final:
        reserved_tiles.update(CONFIRM_TILES)
        prior_sets.append(CONFIRM)
    if set(tiles) & reserved_tiles:
        raise ValueError("Confirmation regions cross a previous development boundary")
    blocked = previous_ids() | {r["id"] for name in prior_sets for _, _, r in prior.rows(name)}
    tasks = list(prior.earlier.pending_tiles(split, tiles, blocked))
    with ProcessPoolExecutor(len(tiles)) as pool:
        for result in pool.map(
            partial(samples.new_tile, quotas=quota, select_outline=notched_outline), tasks
        ):
            print(result, flush=True)


def training():
    allowed = {r["id"] for r in read(ROSTER)["roofs"]}
    yield from (j for j in prior.learning(prior.TRAIN) if j[2]["id"] in allowed)
    yield from prior.rows(EXTEND)


def evaluation(include_confirmation=True):
    for group, folder, row in prior.study():
        yield (
            (
                "original"
                if group == "original"
                else "reported"
                if group == "reported"
                else "prior-heldout"
            ),
            folder,
            row,
        )
    yield from prior.rows(FRESH)
    yield from prior.rows(CHALLENGE)
    if include_confirmation:
        yield from prior.rows(CONFIRM)
        yield from prior.rows(FINAL)


def graph_v1(job):
    from .. import roof_cover_registration, roof_form_router

    im, peers, roof, g, _ = inputs(job)
    opts = dict(image=im, views=peers, origin=(0, 0), factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, pitched_input(job[2], im, roof), optics=opts
        )

    return roof_form_router.draw(im, roof, g, pitched, optics=opts, include_notched=False)


def baseline(job):
    group, _, row = job
    if group not in (FRESH, CHALLENGE, CONFIRM, FINAL):
        return
    file = WORK / "before" / (row["id"] + ".json")
    if not file.exists():
        write(file, graph_v1(job))


def baseline_file(job):
    group, _, row = job
    folder = (
        WORK / "before" if group in (FRESH, CHALLENGE, CONFIRM, FINAL) else prior.WORK / "after"
    )
    return folder / (row["id"] + ".json")


def baseline_all():
    jobs = list(evaluation())
    frozen = {q["roof"]: q["after"] for q in read(prior.WORK / "frozen-drawings.json")["drawings"]}
    assert all(
        digest(baseline_file(j)) == frozen[j[2]["id"]]
        for j in jobs
        if j[0] not in (FRESH, CHALLENGE, CONFIRM, FINAL)
    )
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(baseline, [j for j in jobs if j[0] in (FRESH, CHALLENGE, CONFIRM, FINAL)]))
    print("baselines", len(jobs), flush=True)


if __name__ == "__main__":
    import os
    import sys

    {
        "enroll": enroll,
        "extend": extend,
        "confirm": confirm,
        "replicate": partial(confirm, True),
        "baseline": baseline_all,
    }[sys.argv[1]]()
    os._exit(0)
