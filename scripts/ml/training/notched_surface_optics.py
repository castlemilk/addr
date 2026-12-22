"""Extract independent image evidence from the main surface during fit and calibration."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import roof_notched_surfaces as model
from ..roof_surface_appearance import appearance
from . import notched_surface_features as data
from . import notched_surface_trial as trial
from .aerial_terrace_trial import inputs


def extract(job):
    part, folder, row = job
    out = trial.WORK / "optics" / part / (row["id"] + ".npz")
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    _, _, roof, g, views = inputs(job)
    path = trial.WORK / "features" / part / out.name
    if path.exists():
        with np.load(path) as z:
            covered = bool(z["eligible"]) and bool(z["covers"])
        if covered:
            main, _ = model.parts(trial.graph_v1(job), roof, g)
            views = [r.with_outline(main) for r in views]
    value = appearance(views)
    if value is None:
        np.savez_compressed(out, ok=False)
        return
    mat = model.parent.material([model.parent.photo_patch(v) for v in views])
    np.savez_compressed(out, ok=True, x=value, mat=mat)


def run():
    with ProcessPoolExecutor(7) as pool:
        for n, _ in enumerate(
            pool.map(extract, [*data.jobs("fit"), *data.jobs("calibrate")], chunksize=5), 1
        ):
            if n % 500 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    import os

    run()
    os._exit(0)
