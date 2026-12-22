"""Diagnostic only. Constrain junctions without adding sides to a straight outline."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import nodes_corner_anchors as nodes
from . import run_corner_anchors as run
from .judge_whole_eaves import measure
from .run_corner_anchors import OUT, WORK, digest, io, model, read, save

OUTPUT = WORK / "tips.json"
LOCK = OUT / "tips-lock.json"
REPORT = OUT / "tips.json"


def fit(previous, draft, g, events):
    """One offset per whole line. Each assigned turn constrains two consecutive offsets."""
    if not events or previous.interiors or draft.interiors:
        return previous, []
    a, t, n, span = model.spans(draft)
    x = model.spans(previous.simplify(0.175 / g))[0]
    x = x[nodes.angle(x) > 30]
    offsets, links = {}, []
    m = len(a)
    for event in events:
        i = event["i"]
        k = (i + 1) % m
        start, end = t[i - 1] @ n[i] > 0.93, t[k] @ n[i] < -0.93
        pos = (x - a[i]) @ t[i]
        off = (x - a[i]) @ n[i] * g
        keep = (pos >= -0.025 * span[i]) & (pos <= 1.025 * span[i]) & (off > 0.24) & (off < 1.36)
        if not (start and end):
            keep &= (pos > 0.20 * span[i]) & (pos < 0.8 * span[i])
        idx = np.flatnonzero(keep)
        if len(idx) == 0 or not (start or end):
            continue
        order = idx[np.argsort(pos[idx])]
        ends = []
        if start and end:
            if (pos[order[-1]] - pos[order[0]]) * g < 0.35:
                continue
            ends = [(i, order[0]), (k, order[-1])]
        else:
            ends = [(i if start else k, int(idx[np.argmin(abs(off[idx] - event["distance"]))]))]
        # Solve a single perpendicular offset for the pair even with a noisy middle corner.
        delta = {i: np.mean([off[j] for _, j in ends]) / g}
        for h, j in ends:
            side = (i - 1) % m if h == i else k
            delta[side] = (x[j] - a[side]) @ n[side]
        if any(s in offsets and abs(offsets[s] - v) * g > 0.01 for s, v in delta.items()):
            return previous, []
        offsets.update(delta)
        links.extend((int(h), x[j].tolist()) for h, j in ends)
    if not links:
        return previous, []
    # Intersect the shifted supporting lines, preserving the cyclic order.
    d = np.array([offsets.get(i, 0.0) for i in range(m)])
    frames = np.stack([np.roll(n, 1, axis=0), n], 1)
    if np.min(abs(np.linalg.det(frames))) < 0.93:
        return previous, []
    v = a + np.linalg.solve(frames, np.stack([np.roll(d, 1), d], 1)[..., None])[..., 0]
    q = Polygon(v)
    if (
        not q.is_valid
        or (np.sum((np.roll(v, -1, 0) - v) * t, axis=1) * g < 0.23).any()
        or any(np.linalg.norm(v[h] - w) * g > 0.35 for h, w in links)
        or (q ^ draft).area > 0.125 * draft.area
    ):
        return previous, []
    return q, links


def predict():
    if digest(run.PRED) != read(run.LOCK)["output"]:
        raise ValueError("Wrong offers")
    rows = []
    for r in read(run.PRED):
        events = r["audit"]["pins"]
        if r["kind"] == "local" and events:
            p, free = [io.poly(r["shapes"][k]) for k in ["before", "free"]]
            q, links = fit(p, free, r["g"], events)
            rows.append(dict(code=r["code"], shape=io.dump(q), links=links, fallback=p.equals(q)))
    return rows


def evaluate():
    by_code = {r["code"]: r for r in read(run.PRED) if r["kind"] == "local"}
    detail = read(nodes.scoring.DETAIL)
    edits = {r["code"]: r for k in ["edited", "accepted"] for r in detail[k]}
    targets = {r["code"]: r for r in read(nodes.REPORT)}
    out = []
    for r in read(OUTPUT):
        k = r["code"]
        s = by_code[k]
        g = s["g"]
        old = targets[k]
        y = io.poly(edits[k]["truth"])
        p = io.poly(s["shapes"]["before"])
        q = io.poly(r["shape"])
        values = measure(p, q, y, g)
        v = model.spans(q)[0]
        turns = v[abs(nodes.angle(v)) > 15]
        values.update(
            edges=nodes.count(q),
            tipDistances=[
                float(np.linalg.norm(turns - x, axis=1).min() * g) for x in old["lost"]
            ],
            lostCorners=nodes.scoring.corners.loss(p, q, y, g)["lost"],
        )
        out.append(dict(code=k, number=old["number"], fallback=r["fallback"], values=values))
    return out


def main():
    if not LOCK.exists():
        save(OUTPUT, predict())
        save(
            LOCK,
            {
                str(p): digest(p)
                for p in [Path(__file__), run.PRED, run.LOCK, nodes.REPORT, nodes.LOCK, OUTPUT]
            },
        )
    if any(digest(f) != h for f, h in read(LOCK).items()):
        raise ValueError("Changed files")
    rows = evaluate()
    if not REPORT.exists():
        save(REPORT, rows)
    if rows != read(REPORT):
        raise ValueError("Score drift")
    for r in rows:
        v = r["values"]
        print(
            r["number"],
            r["fallback"],
            v["iou"],
            v["maxM"],
            v["edges"],
            v["falseAdd"],
            v["falseCut"],
            np.round(v["tipDistances"], 3),
        )


if __name__ == "__main__":
    main()
