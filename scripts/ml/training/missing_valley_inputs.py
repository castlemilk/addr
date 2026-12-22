"""Bind each RGB crop and v36.1 drawing to its source. Test downloads expose only roof outlines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from shapely.geometry import Polygon

from .. import valley_edge_coverage as baseline
from . import missing_valley_roster as roster
from . import valley_edge_data as dev
from .prepare_parallel_folds import compressed, saved

V = ("v36.1", "v37")
old = roster.old


def jobs(area):
    if area == "human":
        return [(area, "Mooroolbark")]
    if area == "calibration":
        return [(area, t) for s, t in dev.jobs() if s == "validation"]
    return [(area, t) for t, roofs in saved(roster.files(area)[2]).items() if roofs]


def frames(area, t):
    if area == "calibration":
        labels = old.run.old.prior.data.labels
        folder, spec = labels.crests.bern_sets()[t]
        ids = dev.splits()["validation"]
        for uid, im, roof, g, *_ in labels.crests.registered_roofs(folder, t, spec):
            if uid in ids:
                yield uid, im, roof, g
    else:
        yield from roster.frames(area, t)


def references(area, t):
    if area not in ("scorer", "scorer-west", "calibration"):
        raise ValueError("Only separate fitting and calibration roofs can supply training labels")
    labels = old.run.old.prior.data.labels
    if area == "calibration":
        folder, spec = labels.crests.bern_sets()[t]
        ids = dev.splits()["validation"]
        outlines = {}
    else:
        folder, manifest, shapes = roster.files(area)
        spec = old.earlier.read(manifest)["tiles"][t]
        outlines = {q["id"]: Polygon(q["ring"], q["holes"]) for q in saved(shapes)[t]}
        ids = set(outlines)
    for uid, im, roof, g, shift, tri in labels.crests.registered_roofs(folder, t, spec):
        if uid in ids:
            registered = outlines.get(uid, roof)
            if not registered.equals(roof) or registered.hausdorff_distance(roof) > 1e-9:
                raise ValueError("Measured and frozen development outlines disagree")
            yield (
                uid,
                im,
                registered,
                g,
                np.asarray(labels.swiss_lines(tri, g, shift)["valley"]).reshape(-1, 2, 2) * g,
            )


@cache
def archived():
    return roster.previous.drawings()


def base_path(area, t):
    return roster.WORK / "baseline" / (area + "-" + t + ".json.gz")


def prepare(job):
    area, t = job
    path = base_path(*job)
    key = baseline.first.digest(baseline.CARD)
    if path.is_file():
        record = saved(path)
        if record["checkpoint"] == key:
            return
    rows = []
    for uid, im, roof, g in frames(*job):
        if area in ("confirmation", "human"):
            source = archived()[area, uid]
            signed = old.run.batch.fingerprint(im, roof, g)
            if signed != source["input"]:
                raise ValueError("Diagnostic source changed")
            base = {**source[V[0]], "faceAudit": {}}
            options = source["candidates"]
        else:
            raw, signed = old.run.batch.previous(uid, im, roof, g)
            base0 = baseline.first.baseline.compute(
                im, roof, g, raw, old.run.options(uid, im, roof, g, raw, signed)
            )
            built, options = baseline.compute(im, roof, g, base0, compare=True)
            base = {**old.compact(built), "faceAudit": built["faceAudit"]}
        rows.append(
            dict(id=uid, input=signed, base=base, candidates=[q["points"] for q in options])
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    compressed(path, dict(checkpoint=key, rows=rows))
    print("Baseline", area, t, len(rows), flush=True)


def base(area, t):
    record = saved(base_path(area, t))
    if record["checkpoint"] != baseline.first.digest(baseline.CARD):
        raise ValueError("Different parent model")
    return {q["id"]: q for q in record["rows"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("areas", nargs="+")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers, initializer=old.run.train.dev.init) as pool:
        list(pool.map(prepare, [j for area in a.areas for j in jobs(area)]))
