"""Use independently drawn, collinear fragments to locate the finite stop of one roof crest."""

import hashlib
import inspect
import json
from functools import lru_cache

import numpy as np

from . import ridge_stop_choice as core

OUT = core.OUT / "wing"


def observations(frame, lines, slot, z):
    g = frame.g
    tips = []
    other = []
    start = core.parent.geom.base.path(lines[slot]) * g
    for i, ln in enumerate(lines):
        if i == slot or ln["kind"] != "ridge" or len(ln["points"]) != 2:
            continue
        points = core.parent.geom.base.path(ln) * g
        if np.linalg.norm(points[1] - points[0]) > 0.75:
            other.append((points, ln.get("score", 0.5)))
    if not other:
        return tips
    for j in range(1, len(z.points)):
        move = z.advance[j]
        if move < 0.26:
            continue
        dest = z.points[j]
        otherend = start[np.linalg.norm(start - z.points[0], axis=1).argmax()]
        u = core.parent.unit(dest - otherend)
        n = core.parent.geom.normal(u)
        source = (z.points[0] - otherend) @ u
        length = (dest - otherend) @ u
        if length - source < 0.22:
            continue
        witnesses = []
        for seg, conf in other:
            direction = core.parent.unit(seg[1] - seg[0])
            cos = abs(direction @ u)
            if cos < 0.969:
                continue
            off = (seg - otherend) @ n
            onto = (seg - otherend) @ u
            ix = int(np.argmax(onto))
            a, b = onto[1 - ix], onto[ix]
            if a >= length - 0.13 or b < source + 0.18 or min(abs(off)) > 0.68:
                continue
            # Check the transverse separation over the shared observed interval.
            # A line pointing to the same corner from a different height or a
            # neighbouring hip can be parallel over only a small part of its run.
            lo, hi = max(a, 0), min(b, length)
            if hi - lo < 0.68:
                continue
            slope = (off[ix] - off[1 - ix]) / (b - a)
            xoff = max(abs(off[1 - ix] + (lo - a) * slope), abs(off[1 - ix] + (hi - a) * slope))
            if xoff > 0.68:
                continue
            known = max(0.0, min(b, length) - max(source, a))
            if known < 0.22:
                continue
            gap = length - b
            ratio = known / (length - source)
            strength = (
                ratio * np.exp(-1.8 * xoff - 0.46 * max(0.0, gap) - 0.55 * max(0.0, -gap)) * cos**12
            )
            witnesses.append(
                (strength, ratio, xoff, cos, gap, b - a, a, b, known, conf, abs(slope))
            )
        if not witnesses:
            continue
        witnesses.sort(reverse=True)
        best = np.array(witnesses[0])
        second = np.array(witnesses[min(1, len(witnesses) - 1)])
        features = np.r_[
            best,
            second,
            len(witnesses),
            max(v[1] for v in witnesses),
            min(abs(v[4]) for v in witnesses),
            move,
            length,
            z.eave[j],
            z.kinds[j],
            z.family,
        ]
        tips.append((j, features.astype("float32")))
    return tips


def signature():
    return hashlib.sha256(inspect.getsource(observations).encode()).hexdigest()


@lru_cache(maxsize=1)
def weights():
    card = json.loads((OUT / "fragments.json").read_bytes())
    f = OUT / "fragments.npz"
    if card["geometry"] != signature() or core.parent.whole.sha(f) != card["weights"]:
        raise ValueError("Fragment evidence changed")
    with np.load(f, allow_pickle=False) as arr:
        return dict(arr)


def proposals(z, s, observed, wall):
    if not observed:
        return []
    proba = core.prob(weights(), np.stack([o[1] for o in observed]))
    _, value = core.alternatives(z, s)
    result = []
    for (j, x), p in zip(observed, proba, strict=True):
        if x[0] < 0.12 or x[4] < -0.62 or s["risk"][j] > 0.54 or value[j] < value[0] - 0.1:
            continue
        # When several near-parallel marks exist, require the observed join and
        # a single final tip. A distant eave alone cannot supply a missing crest.
        if z.eave[j]:
            if wall is None or wall["visible"] < 0.65 or wall["contrast"] < 0.085:
                continue
            outside = min(1.0, wall["contrast"] / 0.33)
        else:
            outside = s["rank"][j]
        optical = (s["rank"][j] * s["path"][j] * (1 - s["risk"][j])) ** (1 / 3)
        score = float((p**2 * max(0.001, x[0]) * outside * optical) ** 0.2)
        result.append((j, score, float(p), float(x[0])))
    return result


@lru_cache(maxsize=1)
def threshold():
    q = json.loads((OUT / "fragment-selection.json").read_bytes())
    if q["weights"] != core.parent.whole.sha(OUT / "fragments.json") or q[
        "prior"
    ] != core.parent.whole.sha(OUT / "agreement.json"):
        raise ValueError("Fragment selection changed")
    return q["threshold"]
