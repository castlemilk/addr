"""A diagnostic on the sealed proposals. Retain actual turns, not merely covered vertices."""

import json
from pathlib import Path

import numpy as np
from shapely import Point, Polygon
from shapely.geometry.polygon import orient

from ..roof_straight_runs import count
from . import judge_corner_anchors as scoring
from . import run_corner_anchors as run
from .judge_whole_eaves import measure
from .run_corner_anchors import OUT, WORK, digest, io, model, read, save

LOCK = OUT / "turns-lock.json"
OUTPUT = WORK / "turns.json"
REPORT = OUT / "turns.json"


def angle(a):
    before = a - np.roll(a, 1, axis=0)
    after = np.roll(a, -1, axis=0) - a
    return np.degrees(
        np.arctan2(
            before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(1)
        )
    )


def chord(previous, free, guarded, g):
    """Insert only the convex corners of the earlier perimeter that the free fit would erase."""
    if previous.interiors or free.interiors or guarded.interiors or guarded.equals(free):
        return guarded, []
    simple = orient(previous.simplify(0.175 / g), 1)
    a, t, n, span = model.spans(free)
    x = np.array(simple.exterior.coords)[:-1]
    turns = angle(x)
    lost = [i for i, u in enumerate(x) if turns[i] > 30 and Point(u).distance(free) * g > 0.35]
    if not lost:
        return guarded, []
    # Each old vertex belongs to a unique facing eave of the new draft.
    groups = {}
    for i in lost:
        off = ((x[i] - a) * n).sum(1)
        pos = ((x[i] - a) * t).sum(1)
        cost = np.hypot(np.maximum.reduce([-pos, pos - span, np.zeros_like(pos)]), off)
        j = int(cost.argmin())
        if off[j] <= 0:
            continue
        groups.setdefault(j, []).append((float(pos[j]), i))
    base = np.asarray(orient(guarded, 1).exterior.coords)[:-1]
    if len(base) != len(a):
        return previous, []
    transformed = base.copy()
    inserted = {}
    for j, pins in groups.items():
        pins.sort()
        k = (j + 1) % len(a)
        if (
            len(pins) >= 2
            and (pins[-1][0] - pins[0][0]) * g > 0.35
            and t[j - 1] @ n[j] > 0.93
            and t[k] @ n[j] < -0.93
        ):
            # Keep the actual tips of a cap. Transfer their parallel displacement only
            # to the two return lips. The neighbouring eaves stay on their original axes.
            for corner, idx, lip in [(j, pins[0][1], j - 1), (k, pins[-1][1], (k + 1) % len(a))]:
                transformed[lip] += t[j] * np.dot(x[idx] - transformed[corner], t[j])
                transformed[corner] = x[idx]
        else:
            # A turn in the middle of a fitted eave requires its own node.
            # Use the two nearest limbs of the old turn where the draft crosses them.
            for _, idx in pins:
                u = x[idx]
                if not (0.0 < (u - a[j]) @ t[j] < span[j]):
                    continue
                along = []
                for step in (-1, 1):
                    pos = idx
                    for _h in range(len(x) - 1):
                        w = x[(pos + step) % len(x)]
                        v = x[pos]
                        left = (v - a[j]) @ n[j]
                        right = (w - a[j]) @ n[j]
                        if right <= 0 < left:
                            junction = v + (w - v) * left / (left - right)
                            projection = np.clip((junction - a[j]) @ t[j], 0, span[j])
                            along.append(a[j] + t[j] * projection)
                            break
                        pos = (pos + step) % len(x)
                if len(along) != 2:
                    continue
                # Take out the midpoint interpolation when it would hide a vertex.
                transformed[j] = a[j]
                transformed[k] = a[k]
                chain = [along[0], u, along[1]]
                inserted.setdefault(j, []).extend(
                    [
                        v
                        for v in chain
                        if min(np.linalg.norm(v - a[j]), np.linalg.norm(v - a[k])) * g > 0.35
                    ]
                )
    pts = []
    for j, u in enumerate(transformed):
        pts.append(u)
        pts.extend(sorted(inserted.get(j, []), key=lambda z: np.dot(z, t[j])))
    q = Polygon(pts)
    # A row of points on a straight line is not a recovered corner.
    if not q.is_valid or q.area < 0.80 * guarded.area or q.area > 1.20 * guarded.area:
        return previous, [int(i) for i in lost]
    z = np.asarray(q.exterior.coords)[:-1]
    bends = angle(z)
    for idx in lost:
        if not ((np.linalg.norm(z - x[idx], axis=1) * g <= 0.001) & (bends > 15)).any():
            return previous, [int(i) for i in lost]
    return q, [int(i) for i in lost]


def predict():
    if digest(run.PRED) != read(run.LOCK)["output"]:
        raise ValueError("Wrong proposals")
    output = []
    for r in read(run.PRED):
        if r["kind"] != "local" or not r["audit"]["pins"]:
            continue
        before, free, guard = [io.poly(r["shapes"][k]) for k in ("before", "free", "anchored")]
        q, protected = chord(before, free, guard, r["g"])
        output.append(
            dict(code=r["code"], points=protected, shape=io.dump(q), fallback=before.equals(q))
        )
    return output


def evaluate():
    # Track distances to the nearest actual turn, including prior-non-matching marks.
    lookup = {r["code"]: r for r in read(run.PRED) if r["kind"] == "local"}
    prior = read(scoring.DETAIL)
    targets = {r["code"]: r for key in ["edited", "accepted"] for r in prior[key]}
    out = []
    for offer in read(OUTPUT):
        k = offer["code"]
        r = lookup[k]
        s = targets[k]
        y = io.poly(s["truth"])
        p = io.poly(r["shapes"]["before"])
        free = io.poly(r["shapes"]["free"])
        g = r["g"]
        marks = np.array(y.exterior.coords)[:-1]
        lost = np.array(
            [Point(x).distance(p) * g <= 0.35 < Point(x).distance(free) * g for x in marks]
        )
        row = dict(
            code=k,
            number=s["number"],
            lost=marks[lost].tolist(),
            fallback=offer["fallback"],
            values={},
        )
        for name, data in [
            ("before", r["shapes"]["before"]),
            ("free", r["shapes"]["free"]),
            ("anchored", r["shapes"]["anchored"]),
            ("graph", offer["shape"]),
        ]:
            q = io.poly(data)
            vertices = np.array(q.exterior.coords)[:-1]
            turns = vertices[abs(angle(vertices)) > 15]
            m = measure(p, q, y, g)
            m.update(
                edges=count(q),
                lostCorners=scoring.corners.loss(p, q, y, g)["lost"],
                tipDistances=[
                    float(np.linalg.norm(turns - x, axis=1).min() * g) if len(turns) else None
                    for x in marks[lost]
                ],
                border=[Point(x).distance(q.boundary) * g for x in marks[lost]],
            )
            row["values"][name] = m
        out.append(row)
    return out


def main():
    if not LOCK.exists():
        save(OUTPUT, predict())
        save(LOCK, {str(p): digest(p) for p in (Path(__file__), OUTPUT, run.LOCK, run.PRED)})
    for path, h in read(LOCK).items():
        if digest(path) != h:
            raise ValueError(path)
    if json.loads(json.dumps(predict())) != read(OUTPUT):
        raise ValueError("Proposal drift")
    rows = evaluate()
    if not REPORT.exists():
        save(REPORT, rows)
    if read(REPORT) != rows:
        raise ValueError("Score drift")
    for r in rows:
        v = r["values"]["graph"]
        print(
            r["number"],
            r["fallback"],
            v["edges"],
            v["iou"],
            v["maxM"],
            np.round(v["tipDistances"], 3),
        )


if __name__ == "__main__":
    main()
