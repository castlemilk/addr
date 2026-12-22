"""Prepare image-only parent drawings and endpoint supervision on the disjoint development split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import roof_crease_roles as parent
from . import fit_roof_crease_roles as fit
from .prepare_parallel_folds import compressed, saved

WORK = Path(".run/roof-valley-face-cuts-v39")
OUT = Path("docs/mooroolbark-residential/valley-face-cuts-v39")
TARGETS = fit.OUT / "development-valley-targets.json.gz"


def prior_drawing(im, roof, g, previous, field):
    planes = parent.joined.plane.predict(im, roof, g, field=field)
    graph = parent.joined.choose(im, roof, g, previous, planes, field)
    return parent.classify(graph, roof, g, field)


def cache_path(job):
    area, tile, index, _ = job
    return WORK / f"parent-{area}-{tile}-{index}.json.gz"


def source_key():
    return [parent.DIGEST(p) for p in (parent.CARD, parent.joined.aerial.CARD, TARGETS, __file__)]


def prepare(job):
    area, t, _, ids = job
    path, key = cache_path(job), source_key()
    if path.exists():
        old = saved(path)
        if old["signature"] == key and set(ids) == {r["id"] for r in old["rows"]}:
            return
    benchmarks = {r["id"]: r for r in saved(TARGETS)}
    bases = fit.roster.prior.data.base(area, t)
    out = []
    for uid, im, roof, g, shift, tri in fit.layout.development_roofs(area, t, set(ids)):
        src = bases[uid]
        signature = fit.layout.first.old.run.batch.fingerprint(im, roof, g)
        if signature != src["input"]:
            raise ValueError("Changed development photograph or outline")
        previous = parent.joined.aerial.compute(im, roof, g, src["base"], src["candidates"])
        field = parent.joined.plane.field_model.infer(im, roof, g)
        graph = prior_drawing(im, roof, g, previous, field)
        truth = fit.layout.first.labels.swiss_lines(tri, g, shift)
        valleys = truth["valley"]
        if area in fit.roster.TRAIN:
            target = benchmarks[uid]
            typed = [[p["pixels"] for p in v["endpoints"]] for v in target["valleys"]]
            if target["input"] != signature or not np.allclose(
                np.asarray(typed).reshape(-1, 2, 2),
                np.asarray(valleys).reshape(-1, 2, 2),
                atol=0.00001,
                rtol=0,
            ):
                raise ValueError("Exported endpoints differ from the independent survey")
            valleys = typed
        elif uid in benchmarks:
            raise ValueError("Validation roof in training targets")
        out.append(
            dict(
                id=uid,
                input=signature,
                g=g,
                previous=fit.layout.first.old.compact(previous),
                graph={
                    k: graph[k]
                    for k in ("lines", "apexes", "roofFaces", "visibleSeams", "faceAudit", "source")
                },
                truth=valleys,
            )
        )
    if set(ids) != {r["id"] for r in out}:
        raise ValueError("Missing development building")
    compressed(path, dict(signature=key, rows=out))
    print(area, t, len(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        a.workers, initializer=fit.layout.first.old.run.train.dev.init
    ) as pool:
        list(pool.map(prepare, fit.batches()))
