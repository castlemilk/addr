"""Blind stress test of lost steps. No original detector trace exists for these tiles.

Remove one set of turns from an input perimeter. Infer parallel edges from RGB
alone on every side, without revealing which side changed or any original turns.
"""

import numpy as np
from shapely.geometry import Polygon

from .. import roof_eave_steps as model
from .check_eave_strips import footprint
from .small_eave_returns import metric


def flatten(shape, g):
    """Join two or more parallel runs to their outermost line."""
    ring = np.array(shape.simplify(0.12 / g).exterior.coords[:-1])
    if len(ring) < 6:
        return None
    candidates = []
    for i in range(len(ring)):
        pts = np.roll(ring, -i, axis=0)
        v = pts[1] - pts[0]
        if np.linalg.norm(v) * g < 1.9:
            continue
        u = v / np.linalg.norm(v)
        normal = u[::-1] * [-1, 1] * (1 if shape.exterior.is_ccw else -1)
        x, y = ((pts - pts[0]) @ np.stack([u, normal]).T * g).T
        for n in range(2, min(5, (len(ring) - 2) // 2) + 1):
            count = 2 * n
            dx = np.diff(x[:count])
            dy = np.diff(y[:count])
            if min(dx[::2]) < 1.9 or max(abs(dy[::2])) > 0.22:
                break
            if max(abs(dx[1::2])) > 0.25 or min(abs(dy[1::2])) < 0.62 or max(abs(dy[1::2])) > 3:
                break
            if x[count - 1] < 6 or x[count - 1] > 35:
                continue
            if abs(x[-1]) > 0.42 or abs(x[count] - x[count - 1]) > 0.42:
                continue
            depth = min(y[:count])
            a = pts[0] + normal * depth / g
            b = pts[count - 1] + normal * (depth - y[count - 1]) / g
            merged = Polygon([a, b, *pts[count:]], shape.interiors)
            if not merged.is_valid or merged.area > shape.area * 1.25 or merged.area <= shape.area:
                continue
            count_lost = metric(shape, merged, g)["misses"]
            if count_lost:
                candidates.append((count_lost, merged))
    return max(candidates, key=lambda z: z[0])[1] if candidates else None


def photo_runs(rgb, s, penalty=190):
    # Shortest cost profile across the edge. Charge for each change so that
    # small specks do not fragment an otherwise straight side.
    n = max(20, round(s.width / 0.22))
    dy = np.arange(-12, 23) * 0.15
    xs = (np.arange(n) + 0.5) * s.width / n
    p = s.origin + (s.u * xs[:, None, None] + s.v * dy[None, :, None]) / s.g
    band = model.sample(rgb, p)
    edge = np.linalg.norm(band[:, 3:] - band[:, :-3], axis=2)
    depth = (dy[3:] + dy[:-3]) / 2
    signal = np.minimum(edge, 96) - np.minimum(abs(depth) * 11, 22)
    best = signal[0].copy()
    trace = []
    for row in signal[1:]:
        last = int(best.argmax())
        switch = best < best[last] - penalty
        trace.append((last, switch))
        best = np.where(switch, best[last] - penalty, best) + row
    k = int(best.argmax())
    path = [k]
    for last, switch in reversed(trace):
        if switch[k]:
            k = last
        path.append(k)
    path = path[::-1]
    breaks = np.r_[0, np.flatnonzero(np.diff(path)) + 1, n]
    return [
        model.Run(a * s.width / n, b * s.width / n, depth[path[a]])
        for a, b in zip(breaks[:-1], breaks[1:], strict=True)
    ]


def assess(rows, outputs):
    tables = {"unaltered": {}, "straightened": {}}
    for r in rows:
        uid = r["id"]
        o = outputs[uid]
        g = r["metresPerPixel"]
        truth = footprint(r["eave"])
        for group, table in tables.items():
            if group == "straightened":
                if "trial" not in o:
                    continue
                initial = footprint(o["trial"]["input"])
                p = o["trial"]["drawn"]
            else:
                initial = truth
                p = o["control"]
            final = footprint(p["shape"]) if p else initial
            a, b = [metric(truth, s, g) for s in (initial, final)]
            table[uid] = dict(
                before=a,
                after=b,
                score=p["score"] if p else None,
                removed=round(initial.difference(final).intersection(truth).area * g * g, 6),
                bends=p["bends"] if p else 0,
            )
    return tables


def totals(table):
    stats = {}
    for when in ("before", "after"):
        data = [r[when] for r in table.values()]
        stats[when] = dict(
            roofs=len(data),
            iou=round(np.mean([d["iou"] for d in data]), 6),
            **{k: sum(d[k] for d in data) for k in ("marked", "misses", "extras", "hits")},
        )
    changed = [q for q in table.values() if q["bends"]]
    stats.update(
        changes=len(changed),
        lossM2=round(sum(q["removed"] for q in changed), 6),
        addedLoss=sum(r["removed"] > 1e-6 for r in changed),
        worseOverlap=sum(r["before"]["iou"] > r["after"]["iou"] for r in changed),
    )
    return stats
