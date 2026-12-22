"""Emit the final partition once, after clipping. Remove only numerical retracing."""

from pathlib import Path

import numpy as np
from shapely import GEOSException, Polygon
from shapely.geometry import mapping, shape

from . import gate_eave_shade as gate
from .reserve_eave_shade import OUT, WORK, archive, digest, read, save
from .score_eave_routing import LIMIT, grade

FILE = WORK / "surfaces.json"
LOCK = OUT / "surface-lock.json"
REPORT = OUT / "surface-replay.json"
EPS = 1e-8
AREA = 1e-6


def ring(line):
    pts = list(line.coords)[:-1]
    while len(pts) > 3:
        for j, b in enumerate(pts):
            u = np.subtract(pts[j - 1], b)
            v = np.subtract(pts[(j + 1) % len(pts)], b)
            scale = max(np.linalg.norm(u), np.linalg.norm(v))
            if min(np.linalg.norm(u), np.linalg.norm(v)) <= EPS or (
                u @ v > 0 and abs(u[0] * v[1] - u[1] * v[0]) <= scale * EPS
            ):
                pts.pop(j)
                break
        else:
            break
    return pts


def finish(p):
    if not isinstance(p, Polygon) or p.is_empty or not p.is_valid:
        return p
    q = Polygon(ring(p.exterior), [ring(h) for h in p.interiors if Polygon(h).area > EPS])
    if not q.is_valid or q.is_empty or abs(p.area - q.area) > AREA:
        return p
    try:
        if p.symmetric_difference(q).area > AREA:
            return p
    except GEOSException:
        return p
    return q


def emit(p, output):
    a, b = archive.prior.pieces(p, {**output, "status": "split"})
    upper, lower = finish(a), finish(b)
    if upper is a and lower is b:
        return a, b
    try:
        if (
            upper.intersection(lower).area > AREA
            or upper.union(lower).symmetric_difference(p).area > AREA
        ):
            return a, b
    except GEOSException:
        return a, b
    return upper, lower


def export():
    if gate.verify() != read(gate.RESULT):
        raise ValueError("Wrong baseline")
    stored = {}
    for name, batch in read(gate.judge.run.LEVELS).items():
        wanted = {r["code"]: r["after"] for r in batch if r["after"]["route"] == "split"}
        for x in gate.judge.run.source(name):
            k = x["id"]
            if k not in wanted:
                continue
            p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
            u, lw = emit(p, wanted[k])
            stored[k] = dict(upper=mapping(u), lower=mapping(lw), sha=x["image"]["sha256"])
    save(FILE, stored)
    save(
        LOCK,
        {str(f): digest(f) for f in [FILE, gate.RESULT, Path(__file__), gate.judge.run.LOCK]},
    )
    return read(FILE)


def evaluate():
    surfaces = export()
    base = read(gate.judge.DETAIL)["scores"]
    count = 0
    changes = {}
    for name, rows in base.items():
        by_id = {r["code"]: r for r in rows}
        for ref in gate.judge.targets(name):
            x = ref["input"]
            k = x["id"]
            if k not in surfaces or k not in by_id:
                continue
            if x["image"]["sha256"] != surfaces[k]["sha"]:
                raise ValueError("Unmatched surface")
            count += 1
            p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
            full = shape(surfaces[k]["upper"])
            top, _ = archive.prior.score.fit.truth(ref)
            metrics = grade(p, full, top, x["metresPerPixel"])
            earlier = by_id[k]["values"]["after"]
            if abs(metrics["iou"] - earlier["iou"]) > 1.1e-6:
                raise ValueError("Area moved")
            if metrics["maxM"] != earlier["maxM"]:
                changes[k] = dict(
                    group=name,
                    policy=by_id[k]["policy"],
                    prior=earlier["maxM"],
                    now=metrics["maxM"],
                    iou=metrics["iou"],
                    win=metrics["maxM"] <= LIMIT < earlier["maxM"],
                    lost=earlier["maxM"] <= LIMIT < metrics["maxM"],
                )
    report = dict(lock=digest(LOCK), n=len(surfaces), eligible=count, changes=changes)
    save(REPORT, report)
    print(len(surfaces), count, len(changes), sum(r["lost"] for r in changes.values()))


if __name__ == "__main__":
    evaluate()
