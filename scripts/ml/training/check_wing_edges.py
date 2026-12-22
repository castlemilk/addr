"""Perturb the outline of independent survey roofs, leaving the photos untouched."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shapely.geometry import Polygon

from ..roof_canopy import greenery
from ..roof_level_support import mag, sample, segments
from ..roof_missing_wings import unit
from ..roof_wing_edges import refit
from . import replay_canopy as prior
from .train_wing_edges import OUT, digest, roster, split_check, survey, weights, write


def attempts(p, rgb, g, seed):
    pts = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    rng = np.random.default_rng(seed + 9191)
    # Collapse a genuine staircase into one straight, area-preserving
    # crossbar. Measure every eligible group even when the image is weak.
    for i in range(len(pts)) if len(pts) >= 8 else []:
        z = np.roll(pts, -i, axis=0)
        u = unit(z[1] - z[0])
        basis = np.stack([u, u[::-1] * [-1, 1]])
        q = (z - z[0]) @ basis.T * g
        d = np.diff(q[:6], axis=0)
        if (
            (d[::2, 0] < 1.0).any()
            or (abs(d[::2, 1]) > 0.25).any()
            or d[1, 1] * d[3, 1] < 0.16
            or (abs(d[1::2, 0]) > 0.4).any()
        ):
            continue
        y = np.average(q[:5:2, 1], weights=d[::2, 0])
        flat = np.vstack([[0, y], [q[5, 0], y], q[6:]])
        yield "stairs", i, Polygon(flat @ basis / g + z[0])
    # Damage a long eave with a sloped, irregular cut at its greener
    # end. Vary width, depth, and fragmentation independently.
    for i in range(len(pts)):
        z = np.roll(pts, -i, axis=0)
        length = mag(z[1] - z[0]) * g
        if length < 7:
            continue
        u = unit(z[1] - z[0])
        v = u[::-1] * [-1, 1]
        grid = (
            z[0]
            + (
                u * length * np.linspace(0.45, 0.98, 12)[:, None, None]
                + v * np.linspace(0.1, 2.8, 9)[:, None]
            )
            / g
        )
        if greenery(sample(rgb, grid)).mean() < 0.14:
            continue
        start = rng.uniform(0.24, 0.50) * length
        finish = length * rng.uniform(0.80, 0.96)
        depth = rng.uniform(1.3, min(4.7, 0.7 * (finish - start)))
        turn = start + rng.uniform(0.24, 0.65) * (finish - start)
        t = np.linspace(0.0, 1.0, int(rng.integers(2, 6)))
        edge = np.column_stack([start + (turn - start) * t, depth * t])
        edge[1:-1] += rng.uniform(-0.19, 0.19, edge[1:-1].shape)
        cut = np.vstack([edge, [finish, depth * rng.uniform(0.80, 1.1)], [finish, 0]])
        yield "canopy", i, Polygon(np.vstack([z[0], cut @ np.stack([u, v]) / g + z[0], z[1:]]))


def start():
    global params
    prior.start()
    params = weights()


def case(row):
    info = survey(row)
    if not info or row["reference"]["policy"] not in ("intact", "separate"):
        return []
    p, _, rgb, g, seed = info
    result = []
    lines = None
    for kind, i, crop in attempts(p, rgb, g, seed):
        if (
            not crop.is_valid
            or crop.area < 0.60 * p.area
            or crop.symmetric_difference(p).area * g * g < 1
        ):
            continue
        if lines is None:
            lines = segments(rgb, g)
        _, patches = prior.compare(crop, rgb, g, lines)
        before = prior.base.envelopes(crop, patches)["projected"]
        change = None if patches else refit(crop, rgb, g, params, lines)
        after = change[0] if change else before

        def stats(q):
            missing = p.difference(q).area * g * g
            extra = q.difference(p).area * g * g
            return dict(missing=missing, extra=extra, iou=q.intersection(p).area / q.union(p).area)

        wanted = p.difference(before)
        added = after.difference(before)
        got = added.intersection(wanted).area
        hit = wanted.area > 1e-6 and got >= 0.65 * wanted.area and got >= 0.65 * added.area
        bad = added.area * g * g > 0.01 and got < 0.65 * added.area
        result.append(
            dict(
                id=row["input"]["id"],
                kind=kind,
                vertex=i,
                prior=stats(before),
                new=stats(after),
                route=change[1]["route"] if change else None,
                hit=hit,
                false=bad,
            )
        )
    return result


def check():
    split = split_check()
    trials = []
    with ProcessPoolExecutor(5, initializer=start) as pool:
        for group in prior.base.GROUPS[2:]:
            trials.extend(
                v for t in pool.map(case, (s for _, s in roster(group)), chunksize=12) for v in t
            )
    totals = {}
    for kind in ["canopy", "stairs"]:
        rows = [r for r in trials if r["kind"] == kind]
        totals[kind] = dict(
            trials=len(rows),
            roofs=len({r["id"] for r in rows}),
            changed=sum(bool(r["route"]) for r in rows),
            recovered=sum(r["hit"] for r in rows),
            false=sum(r["false"] for r in rows),
            worse=sum(r["new"]["iou"] < r["prior"]["iou"] - 1e-7 for r in rows),
            iou=[float(np.mean([r[k]["iou"] for r in rows])) for k in ("prior", "new")],
        )
    print(totals)
    write(
        OUT / "challenge.json",
        dict(source=digest(OUT / "model.json"), split=split, totals=totals, trials=trials),
    )


if __name__ == "__main__":
    check()
