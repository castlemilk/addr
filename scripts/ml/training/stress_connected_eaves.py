"""Measure the isolated learned corner stage. Neither the classifier nor its cutoff sees test labels."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import Point, Polygon

from . import reconcile_connected_eaves as run
from .reserve_connected_eaves import OUT, SEED, WORK, check, data, digest, read, save

prior = run.prior
angle = prior.angle
source = run.source
PRED = WORK / "arches.json"
LOCK = OUT / "arches-lock.json"
REPORT = OUT / "arches.json"


def cases(group):
    for i, r in enumerate(data(group)):
        x = r["input"]
        g = x["metresPerPixel"]
        y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        if not y.is_valid or y.interiors:
            continue
        rng = np.random.default_rng(SEED + 80000 + i)
        corner = np.asarray(y.exterior.coords)[rng.integers(0, len(y.exterior.coords) - 1)]
        # Independent mask removes an arc across a randomly chosen corner. Pixels stay intact.
        occluded = y - Point(corner).buffer(rng.uniform(0.60, 2.10) / g, quad_segs=5)
        for k, p in [("clipped", angle.nick(y, g, 90000 + i)), ("arc", occluded)]:
            if (
                p is None
                or p.geom_type != "Polygon"
                or not p.is_valid
                or p.is_empty
                or p.interiors
                or p.area < 0.6 * y.area
            ):
                continue
            if p.hausdorff_distance(y) * g <= 0.35:
                continue
            yield dict(kind=k, group=group, code=x["id"], input=p, photo=x["image"], g=g), y


def trial(job):
    p = job["input"]
    rgb = prior.image(job["photo"])
    q, rating = prior.model.choose(p, rgb, job["g"], prior.forest, prior.limit)
    return dict(
        kind=job["kind"],
        code=job["code"],
        group=job["group"],
        g=job["g"],
        score=rating,
        photo=job["photo"],
        shapes=dict(before=source.dump(p), after=source.dump(q)),
    )


def generate():
    with ProcessPoolExecutor(4, initializer=prior.initialize) as pool:
        return list(
            pool.map(
                trial,
                (job for group in ["unseen", "confirmation"] for job, y in cases(group)),
                chunksize=12,
            )
        )


def signature():
    return {str(f): digest(f) for f in [run.LOCK, PRED, Path(__file__)]}


def evaluate():
    if read(LOCK) != signature():
        raise ValueError("Changed trial")
    grade = prior.first.grade
    scores = {"clipped": [], "arc": []}
    inputs = (item for group in ["unseen", "confirmation"] for item in cases(group))
    for r, (case, y) in zip(read(PRED), inputs, strict=True):
        if any(case[k] != r[k] for k in ("code", "photo", "kind", "group")) or not source.poly(
            r["shapes"]["before"]
        ).equals(case["input"]):
            raise ValueError("Pair")
        scores[r["kind"]].append(grade.score(r, y))
    return {k: grade.metrics(v) for k, v in scores.items()}


if __name__ == "__main__":
    check()
    if not LOCK.exists():
        save(PRED, generate())
        save(LOCK, signature())
    s = evaluate()
    print(s)
    save(REPORT, s)
