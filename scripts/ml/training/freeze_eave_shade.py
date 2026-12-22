"""Run on input photos only. Record forecasts for both held trials and the simpler rule."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from . import infer_eave_shade as infer
from .reserve_eave_shade import (
    OUT,
    PRIOR,
    SPLIT,
    WORK,
    archive,
    digest,
    new,
    prev,
    read,
    reserve,
    save,
)

LOCAL = OUT / "local.json"
LEVELS = WORK / "levels.json"
RISK = WORK / "corners.json"
LOCK = OUT / "lock.json"
BATCHES = (*prev.trial.first.batch.BATCHES, "cities", "additional")


def original(r, frames, wide):
    f = archive.prior.original(r, frames, wide)
    if digest(f) != r["sha"]:
        raise ValueError("Different photo")
    return f


def local():
    infer.load()
    _, guides = archive.prior.run.supervisor.identity()
    frames = read(archive.prior.archive.parts.PREV / "predictions.json")["rows"]
    wide = read(archive.OLD / "wide.json")["id"]
    starts = {r["code"]: r for r in read(archive.PRIOR / "predictions.json")["local"]}
    for r in read(PRIOR):
        k = r["code"]
        rgb = np.asarray(Image.open(original(r, frames, wide)).convert("RGB"))
        a = guides[k]
        off = np.array(starts[k]["origin"]) + r["pad"]
        guide = translate(Polygon(a["ring"], a["holes"]), *off) if a else None
        p = Polygon(r.get("full", r["before"]), r["holes"])
        yield infer.perimeter(r, p, guide, rgb)


def stress(x):
    # Measure false cuts when the incoming guide falsely suggests a recess.
    # Also fill a real concavity when two exposed walls give a unique corner.
    g = x["metresPerPixel"]
    p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    if not p.is_valid or p.is_empty or p.interiors or len(p.exterior.coords) > 50:
        return []
    rows = []
    rgb = np.asarray(archive.bank.image(x))
    rng = np.random.default_rng(int(hashlib.sha256(x["id"].encode()).hexdigest()[:8], 16))
    seen = set()
    for c, d, e, convex in infer.model.inward(p, g):
        kind = "intact" if convex else "squared"
        if kind in seen:
            continue
        if convex:
            if min(infer.geom.mag(d), infer.geom.mag(e)) * g < 4:
                continue
            u = intrude(infer.geom.unit(d), g, rng)
            v = intrude(infer.geom.unit(e), g, rng)
            xy = infer.geom.ccw(p)
            idx = np.argmin(infer.geom.mag(xy - c))
            if infer.geom.mag(xy[idx] - c) > 0.0001:
                continue
            start = p
            guide = Polygon(np.vstack([xy[:idx], c + u, c + u + v, c + v, xy[idx + 1 :]]))
        else:
            if not 1 < abs(np.linalg.det(np.array([d, e]))) * g * g < 6.5:
                continue
            start = p.union(Polygon([c, c + d, c + d + e, c + e]))
            guide = p
            if not isinstance(start, Polygon):
                continue
            start = start.simplify(0.02 / g)
        if not start.is_valid or not guide.is_valid:
            continue
        result = infer.perimeter(
            dict(
                code=x["id"],
                sha=x["image"]["sha256"],
                g=g,
                pad=0,
                holes=[],
                frame="local",
                route="challenge",
                levels=dict(route="unchanged"),
            ),
            start,
            guide,
            rgb,
        )
        if "evidence" in result:
            rows.append(dict(**result, kind=kind))
            seen.add(kind)
        if len(seen) == 2:
            break
    return rows


def intrude(u, g, rng):
    return u * rng.uniform(0.85, 2.55) / g


def source(k):
    if k == "additional":
        return new()
    if k == "cities":
        return prev.trial.sources()
    return prev.trial.first.batch.sources(k)


def task(job):
    x, initial = job
    return infer.survey(x, initial), stress(x) if initial is None else []


def signature():
    if read(SPLIT) != reserve():
        raise ValueError("Changed split")
    files = [
        Path(__file__),
        Path(infer.__file__),
        Path(__file__).with_name("judge_eave_shade.py"),
        Path(archive.prior.run.supervisor.__file__),
        archive.prior.run.supervisor.guides.OUT / "guides.json",
        Path(prev.trial.assess.__file__),
        Path(prev.trial.score.grade.__code__.co_filename),
        PRIOR,
        infer.fit.WEIGHTS,
        LOCAL,
        LEVELS,
        RISK,
    ]
    return {str(f): digest(f) for f in files} | infer.fit.signature()


def main():
    if read(SPLIT) != reserve():
        raise ValueError("Wrong experiment")
    save(LOCAL, list(local()))
    batches = read(prev.trial.first.batch.FORECAST)
    batches["cities"] = read(prev.trial.PRED)["initial"]
    result = {}
    challenges = []
    with ProcessPoolExecutor(4, initializer=infer.load) as pool:
        for name in BATCHES:
            rows = source(name)
            jobs = zip(rows, batches.get(name, [None] * len(rows)), strict=True)
            group = []
            for pred, tests in pool.map(task, jobs, chunksize=16):
                group.append(pred)
                challenges.extend(tests)
            result[name] = group
            print(name, len(group), flush=True)
    save(LEVELS, result)
    save(RISK, challenges)
    save(LOCK, signature())
    print("Sealed", digest(LOCK))


if __name__ == "__main__":
    main()
