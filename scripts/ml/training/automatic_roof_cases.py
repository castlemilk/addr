"""Bind the v30.1 drawings and the original photograph used by the two models."""

from concurrent.futures import ProcessPoolExecutor

import cv2

from . import automatic_roof_roster as panel
from . import confirm_seam_valleys as baseline
from .prepare_parallel_folds import compressed, saved

cases = baseline.cases
model = baseline.model


def parent_graph(uid, region, im, roof, g):
    photo_hash = cases.data.input_hash(im, roof, g)
    sha = cases.digest(model.REGISTRATION)
    path = panel.WORK / "parent" / (sha[:12] + "-" + uid + "-" + photo_hash[:14] + ".json.gz")
    if not path.exists():
        layers = cases.base(uid, region, im, roof, g)
        graph = dict(
            **layers["automatic"],
            reviewCrests=layers["review"],
            version=cases.parent.VERSION,
            checkpointSha256=cases.PARENT,
        )
        revised = model.apply(model.parent.apply(im, roof, g, graph), g)
        keep = ("lines", "apexes", "parallelChecks", "disputedPairs", "seamValleyEdits")
        slim = {
            t: {k: layer.get(k, []) for k in keep}
            for t, layer in cases.data.layers(revised).items()
        }
        compressed(path, dict(layers=slim, parent=sha, photo=photo_hash))
    row = saved(path)
    if row["parent"] != sha or row["photo"] != photo_hash:
        raise ValueError("Previous drawing and source differ")
    return row["layers"]


def fresh(job):
    cv2.setNumThreads(1)
    region, key = job
    if region == "Bern":
        for uid, im, roof, g, _ in panel.swiss_cases(key):
            yield uid, region, im, roof, g, dict(tile=key)
    else:
        im, roof, g, _, _ = panel.inputs(key)
        row = panel.roster()[1][key]
        yield key, region, im, roof, g, dict(tile=row["tile"], shape=row["stratum"])


def jobs():
    return [("Bern", k) for k in panel.TILES] + [
        ("Christchurch", k) for k in sorted(panel.roster()[1])
    ]


def prepare(job):
    for uid, city, im, roof, g, _ in fresh(job):
        parent_graph(uid, city, im, roof, g)
    print(*job, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(prepare, jobs()))
