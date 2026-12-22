"""Register roof chips, survey endpoints and the 1,191 unresolved training routes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from shapely.geometry import Point

from .. import valley_full_line_guard as baseline
from ..direct_valleys import roof_chip
from ..scene_training import atomic_json
from . import fit_full_valley_lines as fit
from . import valley_edge_roster as roster
from .prepare_parallel_folds import compressed, saved

WORK, OUT = roster.WORK, roster.OUT
PACK = fit.OUT / "training-line-gaps.json.gz"


@cache
def targets():
    if (
        fit.digest(PACK)
        != fit.source.earlier.read(fit.OUT / "training-line-gaps-summary.json")["examples"]
    ):
        raise ValueError("Training gap source changed")
    by = defaultdict(dict)
    for r in saved(PACK):
        if r["search"] == "no matching route":
            by[r["roof"]][r["reference"]] = r
    if sum(map(len, by.values())) != 1191:
        raise ValueError("Expected all missing training routes")
    return by


@cache
def splits():
    s = fit.source.earlier.read(fit.OUT / "training.json")
    if set(s["trainingIds"]) & set(s["validationIds"]):
        raise ValueError("Overlapping development splits")
    return {"train": set(s["trainingIds"]), "validation": set(s["validationIds"])}


def jobs():
    return [
        (split, tile)
        for split in splits()
        for tile in sorted({j[1][0] for j in fit.train.parts(split)})
    ]


def paths(split, tile):
    d = WORK / "development"
    return d / f"{split}-{tile}.npz", d / f"{split}-{tile}.json.gz"


def collect(job):
    split, tile = job
    path, meta = paths(*job)
    labels = fit.train.dev.train.data.labels
    folder, spec = labels.crests.bern_sets()[tile]
    rows = []
    images = []
    for uid, im, roof, g, shift, tri in labels.crests.registered_roofs(folder, tile, spec):
        if uid not in splits()[split]:
            continue
        truth = labels.swiss_lines(tri, g, shift)
        base, key = fit.run.batch.previous(uid, im, roof, g)
        raw = fit.run.options(uid, im, roof, g, base, key)
        graph = baseline.compute(im, roof, g, base, raw)
        chip, origin, step = roof_chip(im, roof, g)

        def local(p, origin=origin, step=step):
            return ((np.asarray(p) - origin) / step).tolist()

        hard = targets().get(uid, {})
        line_targets = []
        for i, pts in enumerate(truth["valley"]):
            if i in hard:
                if hard[i]["input"] != key or not np.allclose(
                    np.asarray(pts) * g, hard[i]["referenceM"], atol=1e-6, rtol=0
                ):
                    raise ValueError("Archived mark and registered image disagree")
            edge = [roof.boundary.distance(Point(p)) * g for p in pts]
            line_targets.append(dict(points=local(pts), edge=edge, hard=i in hard))
        if not set(hard).issubset(range(len(line_targets))):
            raise ValueError("Missing endpoint target")
        rows.append(
            dict(
                id=uid,
                input=key,
                g=g,
                origin=origin.tolist(),
                step=step,
                metres=g * step,
                ring=local(roof.exterior.coords[:-1]),
                holes=[local(h.coords[:-1]) for h in roof.interiors],
                valleys=line_targets,
                creases=[local(p) for kind in ("ridge", "hip") for p in truth[kind]],
                lines=[
                    dict(
                        kind=q["kind"],
                        id=q["id"],
                        points=local(q["points"]),
                        closed=bool(q["faces"]),
                    )
                    for q in graph["lines"]
                ],
                apexes=[local(q["point"]) for q in graph["apexes"]],
            )
        )
        images.append(chip)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, chips=np.asarray(images))
    compressed(meta, rows)
    print(split, tile, len(rows), sum(t["hard"] for r in rows for t in r["valleys"]), flush=True)


def read(split):
    images, rows = [], []
    for job in jobs():
        if job[0] != split:
            continue
        path, meta = paths(*job)
        with np.load(path, allow_pickle=False) as f:
            images.append(f["chips"])
        block = saved(meta)
        rows.extend([{**r, "tile": job[1]} for r in block])
    if len(rows) != len(splits()[split]) or {r["id"] for r in rows} != splits()[split]:
        raise ValueError("Source roster differs from the protected split")
    return np.concatenate(images), rows


def audit():
    _, tr = read("train")
    _, va = read("validation")
    hard = [q for r in tr for q in r["valleys"] if q["hard"]]
    if len(hard) != 1191 or any(q["hard"] for r in va for q in r["valleys"]):
        raise ValueError("Wrong training targets")
    keys = Counter(sum(x <= 0.55 for x in q["edge"]) for q in hard)
    result = dict(
        training=len(tr),
        validation=len(va),
        hard=len(hard),
        hardRoofs=len(targets()),
        hardEndTypes={"bothInterior": keys[0], "oneEdge": keys[1], "bothEdge": keys[2]},
        trainingValleys=sum(len(r["valleys"]) for r in tr),
        validationValleys=sum(len(r["valleys"]) for r in va),
        source=fit.digest(PACK),
        chips={f"{s}/{t}": [fit.digest(p) for p in paths(s, t)] for s, t in jobs()},
    )
    atomic_json(OUT / "training-inputs.json", result)
    print(result["hardEndTypes"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect", "audit"))
    a = p.parse_args()
    if a.stage == "collect":
        with ProcessPoolExecutor(7, initializer=fit.train.dev.init) as pool:
            list(pool.map(collect, jobs()))
    audit()
