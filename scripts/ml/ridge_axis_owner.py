"""Compare a crest with nearby parallel strokes using both roof faces along its full length."""

import hashlib
import inspect
import json
from functools import lru_cache

import numpy as np

from . import ridge_stop_choice as core

OUT = core.OUT / "wing"


def optic(frame, axis):
    a, b = axis
    u = core.parent.unit(b - a)
    n = core.parent.geom.normal(u)
    t = np.linspace(0.055, 0.945, 21)
    width = np.array([-1.15, -0.65, -0.33, -0.13, 0, 0.13, 0.33, 0.65, 1.15])
    pos = a + t[:, None, None] * (b - a) + width[None, :, None] * n
    lum = np.log(0.08 + frame.at(frame.light, pos))
    rgb = frame.colour(pos)
    keep = (frame.at(frame.mask, pos) > 0.5) & (frame.at(frame.crown, pos) < 0.5)
    delta = rgb[:, :4] - rgb[:, 5:][:, ::-1]
    out = []
    for idx in (np.arange(21), np.arange(0, 7), np.arange(7, 14), np.arange(14, 21)):
        for j in (0, 1, 2):
            valid = keep[idx, j] & keep[idx, 8 - j]
            diff = (lum[idx, j] - lum[idx, 8 - j])[valid]
            radiance = delta[idx, j][valid]
            if not len(diff):
                diff = np.array([0.0])
                radiance = np.zeros((1, 3))
            med = np.median(diff)
            out.extend(
                [
                    abs(med),
                    np.median(abs(diff)),
                    np.mean(np.sign(diff) == np.sign(med)),
                    np.linalg.norm(np.median(radiance, axis=0)),
                    valid.mean(),
                ]
            )
        plane = (lum[idx, 1] + lum[idx, 7]) * 0.5
        out.extend([np.median(lum[idx, 4] - plane), np.median(abs(lum[idx, 4] - plane))])
    return np.array(out)


def fields(frame, lines):
    entries = {
        i: core.parent.geom.base.path(q) * frame.g
        for i, q in enumerate(lines)
        if q["kind"] == "ridge"
        and len(q["points"]) == 2
        and np.linalg.norm(np.diff(core.parent.geom.base.path(q), axis=0)) * frame.g > 0.80
    }
    optical = {i: optic(frame, p) for i, p in entries.items()}
    results = {}
    for i, p in entries.items():
        u = core.parent.unit(p[1] - p[0])
        n = core.parent.geom.normal(u)
        L = np.linalg.norm(p[1] - p[0])
        nearby = []
        for j, q in entries.items():
            if j == i:
                continue
            d = core.parent.unit(q[1] - q[0])
            cos = abs(u @ d)
            if cos < 0.963:
                continue
            a, b = sorted((q - p[0]) @ u)
            h = min(b, L) - max(a, 0)
            if h < 1.1:
                continue
            rel = h / min(L, np.linalg.norm(q[1] - q[0]))
            # Compare separation at both ends of the shared interval.
            off = (q - p[0]) @ n
            along = (q - p[0]) @ u
            slope = (off[1] - off[0]) / (along[1] - along[0])
            dist = max(abs(off[0] + (x - along[0]) * slope) for x in (max(a, 0), min(b, L)))
            if dist > 1.60 or rel < 0.30:
                continue
            similar = rel * np.exp(-0.76 * dist) * cos**12
            nearby.append(
                (
                    similar,
                    j,
                    np.r_[
                        rel,
                        dist,
                        h / L,
                        (b - a) / L,
                        cos,
                        a / L,
                        (b - L) / L,
                        lines[j].get("score", 0.5),
                    ],
                )
            )
        nearby.sort(key=lambda v: -v[0])
        rival = optical[nearby[0][1]] if nearby else np.zeros_like(optical[i])
        geometry = nearby[0][2] if nearby else np.zeros(8)
        shell = frame.roof
        from shapely.geometry import Point

        mid = Point(p.mean(0))
        shape = [
            L,
            frame.g,
            lines[i].get("score", 0.5),
            shell.area,
            np.linalg.norm(p[0] - p[1]) / np.sqrt(shell.area),
            shell.boundary.distance(mid),
            len(nearby),
            len(entries),
            max((v[0] for v in nearby), default=0.0),
            max((v[2][2] for v in nearby), default=0.0),
            sum(v[2][1] < 0.65 for v in nearby),
        ]
        results[i] = (
            np.r_[optical[i], rival[:17], optical[i][:17] - rival[:17], geometry, shape].astype(
                "float32"
            ),
            nearby,
        )
    return results


def signature():
    return hashlib.sha256(
        "".join(inspect.getsource(f) for f in (optic, fields)).encode()
    ).hexdigest()


@lru_cache(maxsize=1)
def weights():
    r = json.loads((OUT / "owner.json").read_bytes())
    p = OUT / "owner.npz"
    if r["geometry"] != signature() or r["weight"] != core.parent.whole.sha(p):
        raise ValueError("Physical crest weights changed")
    with np.load(p, allow_pickle=False) as w:
        return dict(w)


def evidence(lines, frame):
    data = fields(frame, lines)
    if not data:
        return {}
    slots = list(data)
    q = core.prob(weights(), np.stack([data[i][0] for i in slots]))
    return {
        i: dict(score=float(v), rivals=[(j, x.tolist()) for _, j, x in data[i][1]])
        for i, v in zip(slots, q, strict=True)
    }


def keep(line_evidence, slot, move, original_size, limit):
    if slot not in line_evidence:
        return True
    own = line_evidence[slot]
    score = own["score"]
    # Competing ridges can occupy different levels. Require both a substantial
    # common span and a photometric winner before holding a nearby stroke.
    alt = max(
        (line_evidence[j]["score"] for j, x in own["rivals"] if x[0] > 0.62 and x[1] < 1.35),
        default=0.0,
    )
    relative = score - 0.5 * max(0.0, alt - score)
    expanse = move / max(1.0, original_size)
    if alt <= 0 and expanse < 0.36 and move < 3.2:
        return True
    return relative >= limit


@lru_cache(maxsize=1)
def threshold():
    c = json.loads((OUT / "owner-choice.json").read_bytes())
    if c["weights"] != core.parent.whole.sha(OUT / "owner.json") or c[
        "upstream"
    ] != core.parent.whole.sha(OUT / "hip-junctions.json"):
        raise ValueError("Ownership policy changed")
    return c["threshold"]
