"""Read the source aerial once per frame and cache the exact v33.2 roof comparison."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon

from .. import roof_wing_guard as baseline
from . import collect_wing_axes as development
from . import map_mooroolbark_faces as suburb
from . import valley_endpoint_roster as roster
from .prepare_parallel_folds import compressed, saved


def fingerprint(image, roof, g):
    if "_endpoint_digest" not in image.info:
        state = hashlib.sha256(np.asarray(image.size, dtype="<i4").tobytes())
        state.update(image.tobytes())
        image.info["_endpoint_digest"] = state
    state = image.info["_endpoint_digest"].copy()
    state.update(roof.wkb)
    state.update(np.asarray([g], dtype="<f8").tobytes())
    return state.hexdigest()


def previous(uid, image, roof, g):
    model = baseline.registered()
    key = fingerprint(image, roof, g)
    path = roster.WORK / "baseline" / model[:16] / (uid + "-" + key[:16] + ".json.gz")
    if path.exists():
        item = saved(path)
        if item["input"] != key or item["model"] != model:
            raise ValueError("Cached roof registration changed")
        return item["graph"], key
    graph = baseline.predict(image, roof, g)
    compressed(path, dict(input=key, model=model, graph=graph))
    return graph, key


def inputs(job):
    region, key, targets = job
    if region == "human":
        for uid, image, roof, g in development.prior.frames(("human", "Mooroolbark", "")):
            yield uid, image, roof, g, {}
    elif region == "mapped":
        directory = suburb.ROOT / key
        meta = suburb.trial.old.read(directory / "latest.json")
        image = suburb.scenes.read_source(directory, meta)
        g = suburb.scenes.grid(meta)[1]
        objects = {o["id"]: o for o in meta["objects"] if o["kind"] == "building"}
        for uid, address, pfi in targets:
            o = objects.get(uid)
            roof = Polygon(o["ring"], o.get("holes") or []) if o else None
            info = dict(address=address, pfi=pfi, scene=key, source=meta["image_sha256"])
            if roof is None or roof.is_empty or not roof.is_valid or roof.area * g * g < 1:
                roof = None
            elif (
                min(roof.bounds[:2]) <= 1
                or roof.bounds[2] >= image.width - 1
                or roof.bounds[3] >= image.height - 1
            ):
                roof = None
            yield uid, image, roof, g, info
    else:
        for uid, image, roof, g in roster.frames(region, key):
            yield uid, image, roof, g, {}


def jobs(panel):
    if panel == "mapped":
        return [("mapped", scene, targets) for scene, targets in suburb.inputs()]
    return [
        ("human", "", None),
        *((r, tile, None) for r, (_, tiles) in roster.AREAS.items() for tile in tiles),
    ]


def warm(job):
    n = 0
    for uid, image, roof, g, _ in inputs(job):
        if roof is not None:
            previous(uid, image, roof, g)
            n += 1
    print(job[0], job[1], n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("mapped", "test"))
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    with ProcessPoolExecutor(a.workers, initializer=development.init) as pool:
        list(pool.map(warm, jobs(a.panel)))
