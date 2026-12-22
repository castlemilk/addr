"""Learn when a pitched template fails to explain the photographed roof surface."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from .. import roof_flat_square as model
from ..roof_terrace_evidence import RoofImage
from . import flat_square_trial as trial
from . import terrace_samples as data
from .prepare_roof_crests import surveyed_crests
from .roof_cover_drawings import pitched_input
from .small_eave_returns import read, shell
from .terrace_step_reference import surveyed_steps


@lru_cache(maxsize=4)
def mesh_file(folder):
    return read(folder / "answers.json")


def surveyed(row, folder):
    a = mesh_file(folder)[row["id"]]
    tri = np.array(a["mesh"])
    g = row["g"]
    origin = np.array(a["pixelOrigin"])
    folds = surveyed_crests(tri)
    folds["valley"] = data.bank.aerial.surveyed_valleys(tri)
    refs = {
        k: (np.array(folds[k]).reshape(-1, 2, 2) * [1, -1] + origin * g).tolist()
        for k in ("ridge", "hip", "valley")
    }
    steps = (surveyed_steps(tri, origin, g) * g).tolist()
    z = tri.reshape(-1, 3)
    design = np.column_stack((z[:, :2] - z[:, :2].mean(axis=0), np.ones(len(z))))
    residual = np.abs(z[:, 2] - design @ np.linalg.lstsq(design, z[:, 2], rcond=None)[0])
    plane = not steps and not any(refs.values()) and np.max(residual) < 0.4
    return refs, steps, plane, data.surface_label(tri)[0]


def provisional(graph):
    return [
        line for line in graph.get("lines", []) if line.get("source") == "pitched layout for review"
    ]


def extract(job):
    from .bench_roof_line_field import accumulated, scored

    part, folder, r = job
    cv2.setNumThreads(1)
    dest = trial.WORK / "layouts" / part / (r["id"] + ".npz")
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    roof, g = shell(r), r["g"]
    quality = model.rectangularity(roof, g)
    if quality < 0.72 or len(roof.simplify(0.20 / g).exterior.coords) > 25:
        np.savez_compressed(dest, eligible=False)
        return
    im, peers = data.bank.aerial.photographs(folder, r)

    graph = pitched_input(r, im, roof)
    lines = provisional(graph)
    if not lines:
        np.savez_compressed(dest, eligible=False)
        return
    p = np.array([[v["points"][0], v["points"][-1]] for v in lines])
    readers = [RoofImage(a, roof, g) for a in [im, *peers]]
    desc = np.stack([model.graph_appearance(v, p) for v in readers])
    refs, steps, plane, family = surveyed(r, folder)
    m = accumulated(scored(refs, lines, g).values())
    np.savez_compressed(
        dest,
        eligible=True,
        x=np.r_[desc.mean(axis=0), np.ptp(desc, axis=0), quality],
        one=plane,
        hasSteps=bool(steps),
        hasFolds=any(refs.values()),
        family=family,
        n=len(lines),
        match=m["matched"],
        tile=r["tile"],
    )


def run():
    from .fit_local_terraces import roster

    jobs = [(trial.TRAIN, f, r) for _, f, r in roster("train")]
    with ProcessPoolExecutor(8) as pool:
        for n, _ in enumerate(pool.map(extract, jobs, chunksize=2), 1):
            if n % 250 == 0:
                print(n, flush=True)


def actual_calibration(job):
    from .bench_roof_line_field import accumulated, scored

    _, folder, r = job
    cv2.setNumThreads(1)
    path = trial.WORK / "routed-calibration" / (r["id"] + ".npz")
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    roof, g = shell(r), r["g"]
    if model.rectangularity(roof, g) < 0.72 or len(roof.simplify(0.20 / g).exterior.coords) > 25:
        np.savez_compressed(path, eligible=False)
        return

    graph, readers, _, _ = trial.old_graph(r, folder)
    if not model.eligible(graph, roof, g):
        np.savez_compressed(path, eligible=False)
        return
    lines = graph["lines"]
    p = np.asarray([[v["points"][0], v["points"][-1]] for v in lines])
    x = np.stack([model.graph_appearance(v, p) for v in readers])
    refs, steps, one, fam = surveyed(r, folder)
    m = accumulated(scored(refs, lines, g).values())
    np.savez_compressed(
        path,
        eligible=True,
        x=np.r_[x.mean(axis=0), np.ptp(x, axis=0), model.rectangularity(roof, g)],
        one=one,
        hasSteps=bool(steps),
        hasFolds=any(refs.values()),
        family=fam,
        n=len(lines),
        match=m["matched"],
        tile=r["tile"],
        views=len(readers),
    )


def calibration_all():
    with ProcessPoolExecutor(4) as pool:
        for n, _ in enumerate(
            pool.map(actual_calibration, trial.learning(trial.CALIBRATE), chunksize=2), 1
        ):
            if n % 300 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    import os

    run()
    calibration_all()
    os._exit(0)
