"""Collect photo-only features for the retained templates in the train and calibration regions."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .. import roof_notched_surfaces as model
from . import notched_surface_trial as trial
from .aerial_terrace_trial import inputs
from .bench_roof_line_field import accumulated, scored
from .flat_square_layouts import surveyed
from .flat_square_trial import CALIBRATE, learning
from .small_eave_returns import shell


def jobs(part):
    source = trial.training() if part == "fit" else learning(CALIBRATE)
    for _, folder, row in source:
        yield part, folder, row


def extract(job):
    cv2.setNumThreads(1)
    part, folder, r = job
    file = trial.WORK / "features" / part / (r["id"] + ".npz")
    if file.exists():
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    roof, g = shell(r), r["g"]
    if not model.notched(roof, g):
        np.savez_compressed(file, eligible=False)
        return
    graph = trial.graph_v1(job)
    pieces = model.parts(graph, roof, g)
    if pieces is None:
        np.savez_compressed(file, eligible=False)
        return
    _, _, _, _, views = inputs(job)
    main, faces = pieces
    mat, layout, quality = model.features(graph, views, main, faces, g)
    refs, steps, plane, fam = surveyed(r, folder)
    score = accumulated(scored(refs, graph["lines"], g).values())
    from ..roof_panel_visibility import coverage

    card, w = model.parent.registered()
    panels = coverage(views, w, card["visibility"])
    np.savez_compressed(
        file,
        eligible=True,
        mat=mat,
        layout=layout,
        q=quality,
        panels=panels,
        one=plane,
        hasFolds=any(refs.values()),
        hasSteps=bool(steps),
        matched=score["matched"],
        false=score["false"],
        family=fam,
        tile=r["tile"],
        covers=len(faces),
        views=len(views),
    )


def support(j):
    uid = j[2]["id"]
    dest = trial.WORK / "features" / j[0] / (uid + ".npz")
    with np.load(dest) as a:
        if not a["eligible"]:
            return uid, -1
        covers = a["covers"] > 0
    _, _, roof, g, views = inputs(j)
    if covers:
        main, faces = model.parts(trial.graph_v1(j), roof, g)
        views = [v.with_outline(main) for v in views]
    return uid, model.low_slope_support(views)


def run():
    with ProcessPoolExecutor(8) as pool:
        for n, _ in enumerate(
            pool.map(extract, [*jobs("fit"), *jobs("calibrate")], chunksize=2), 1
        ):
            if n % 200 == 0:
                print(n, flush=True)
    for part in ("calibrate", "fit"):
        with ProcessPoolExecutor(6) as pool:
            res = list(pool.map(support, jobs(part), chunksize=5))
        np.savez_compressed(
            trial.WORK / (part + "-support.npz"), ids=[i for i, _ in res], p=[s for _, s in res]
        )


if __name__ == "__main__":
    import os

    run()
    os._exit(0)
