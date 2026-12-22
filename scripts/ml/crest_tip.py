"""Place one end of an existing visible crest, preserving its axis and its opposite end."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import natural_crest as geom
from . import natural_crest_model as whole
from .training.train_vicmap_long_folds import endpoint_score

OUT = whole.MODEL / "one-end"


def options(frame, lines, slot, end):
    seed = geom.base.path(lines[slot]) * frame.g
    start = seed[end]
    other = seed[1 - end]
    v = start - other
    length = np.linalg.norm(v)
    if length < 0.8:
        return None
    u = v / length
    n = geom.normal(u)
    mid = seed.mean(0)
    span = geom.span_at(frame.roof, mid, u, frame.reach)
    if span is None:
        return None
    others = np.asarray(
        [
            geom.base.path(q) * frame.g
            for j, q in enumerate(lines)
            if j != slot and len(q["points"]) == 2
        ],
        float,
    ).reshape(-1, 2, 2)
    # Retain the exact incoming end and compare physically reachable stops on the original crest.
    _, suggested = frame.stops(mid, u, span, [other, start], others)
    opts = [(length * 0.5, geom.End.SEED)]
    for t, k, _ in suggested:
        if (
            abs(t - length * 0.5) > 0.12
            and t > -length * 0.5 + 0.8
            and not any(abs(s - t) < 0.14 for s, _ in opts)
        ):
            opts.append((t, k))
    p = np.array([mid + t * u for t, _ in opts])
    kind = np.array([k for _, k in opts])
    delta = (p - start) @ u

    def at(field, pts):
        return geom.sample(field, pts / frame.g)

    def constant(v):
        return np.full(len(p), v)

    x = [
        constant(length),
        delta,
        abs(delta),
        length + delta,
        delta / (length + 0.1),
        constant(lines[slot].get("score", 0.5)),
        constant(len(frame.edges)),
        constant(frame.roof.area),
        constant(frame.roof.area / frame.roof.convex_hull.area),
        at(frame.rim_distance, p),
        at(frame.crown_distance, p).clip(0, 12),
        constant(at(frame.rim_distance, start)),
        constant(at(frame.crown_distance, start).clip(0, 12)),
        *[kind == k for k in geom.End],
    ]
    x.extend([constant(abs(frame.axes @ u).max()), constant(at(frame.crown, start))])
    # Sample the incumbent up to the tip, the proposed path and its shoulders.
    # A green object can hide evidence only where a crown actually crosses the perimeter.
    for a, b in ((other, start), (other, p), (start, p)):
        a = np.broadcast_to(a, p.shape)
        b = np.broadcast_to(b, p.shape)
        w = a[:, None] + np.linspace(0.03, 0.97, 27)[None, :, None] * (b - a)[:, None]
        leaf = at(frame.crown, w)
        midgreen = at(frame.crown_distance, w)
        x.extend([leaf.mean(1), midgreen.min(1).clip(0, 12), at(frame.mask, w).mean(1)])
        for width in (0.27, 0.70):
            left, right = w - width * n, w + width * n
            valid = (at(frame.crown, left) < 0.5) & (at(frame.crown, right) < 0.5)
            ct = np.maximum(1, valid.sum(1))
            jump = at(frame.light, left) - at(frame.light, right)
            x.extend([abs((jump * valid).sum(1) / ct), (abs(jump) * valid).sum(1) / ct])
    for side in (-1, 1):
        w = p[:, None] + side * np.array([0.19, 0.35, 0.62, 0.95, 1.35, 1.9])[None, :, None] * u
        left, right = w - 0.42 * n, w + 0.42 * n
        v = (at(frame.crown, left) < 0.5) & (at(frame.crown, right) < 0.5)
        ct = np.maximum(1, v.sum(1))
        jump = at(frame.light, left) - at(frame.light, right)
        x.extend(
            [
                v.mean(1),
                abs((jump * v).sum(1) / ct),
                (abs(jump) * v).sum(1) / ct,
                at(frame.mask, w).mean(1),
            ]
        )
    w = p[:, None] + np.linspace(-2.5, 2.5, 19)[None, :, None] * n
    cross = at(frame.light, w - 0.4 * u) - at(frame.light, w + 0.4 * u)
    x.extend([abs(cross.mean(1)), abs(cross).mean(1)])
    for seg in (others, frame.observed):
        if len(seg):
            sizes, d = geom.base.axes(seg)
            ang = abs(d @ u)
            dist = np.linalg.norm(p[:, None, None] - seg[None], axis=3).min(2)
            x.extend(
                [
                    np.where(ang < 0.93, dist, 25).min(1).clip(0, 12),
                    ((ang < 0.93) & (dist < 0.55)).sum(1),
                    np.where(ang > 0.978, dist, 25).min(1).clip(0, 12),
                ]
            )
        else:
            x.extend([constant(12), constant(0), constant(12)])
    feat = np.stack(x, axis=1).astype("float32")
    feat = np.column_stack((feat, feat - feat[0]))
    return p, kind, feat


@lru_cache(maxsize=1)
def weights():
    meta = json.loads((OUT / "training.json").read_bytes())
    p = OUT / "tip.npz"
    if meta["engine"] != whole.sha(Path(__file__)) or meta["weights"] != whole.sha(p):
        raise ValueError("Changed one-end model")
    with np.load(p, allow_pickle=False) as a:
        return dict(a)


@lru_cache(maxsize=1)
def policy():
    c = json.loads((OUT / "selection.json").read_bytes())
    if c["training"] != whole.sha(OUT / "training.json"):
        raise ValueError("Changed one-end model weights")
    return c["rule"]


def inspect(image, shell, g, lines):
    frame = geom.Frame(image, shell, g)
    data = {}
    full = {}
    for i, line in enumerate(lines):
        if line["kind"] != "ridge" or len(line["points"]) != 2:
            continue
        for end in (0, 1):
            v = options(frame, lines, i, end)
            if v is None:
                continue
            p, k, x = v
            a = endpoint_score(weights(), x)
            prob = 1 / (1 + np.exp(-np.clip(a, -30, 30)))
            data[i, end] = (p, k, prob)
        z = frame.propose(lines, i)
        if z is not None:
            p, c, x = z
            full[i] = whole.prepare(p, c, *whole.score(x))
    return data, full


def render(lines, g, evidence, rule):
    data, full = evidence
    retouched = {}
    ledger = []
    for (slot, end), (p, k, score) in data.items():
        original = lines[slot]
        gain = score - score[0]
        seed = geom.base.path(original) * g
        delta = (p - p[0]) @ (
            (seed[end] - seed[1 - end]) / max(0.0001, np.linalg.norm(seed[end] - seed[1 - end]))
        )
        eligible = (gain >= rule["gain"]) & (score >= rule["prob"]) & (delta > 0.22)
        # Shorten only an earlier inferred tip. The opposite exposed end stays fixed.
        prior = any(
            r.get("end") == end and r.get("basis") != "photographed"
            for r in original.get("inferredEnds", [])
        )
        if prior:
            eligible |= (
                (gain >= max(0.22, rule["gain"]))
                & (score >= max(0.57, rule["prob"]))
                & (delta < -0.25)
            )
        if any(
            r.get("end") == end and r.get("basis") == "photographed"
            for r in original.get("inferredEnds", [])
        ):
            continue
        if not eligible.any():
            continue
        j = int(np.argmax(np.where(eligible, score - 0.003 * np.minimum(abs(delta), 12), -np.inf)))
        path = retouched.setdefault(slot, seed.copy())
        path[end] = p[j]
        ledger.append(
            dict(
                inputSlot=slot,
                action="place-end",
                end=end,
                previousTip=original["points"][end],
                tip=(p[j] / g).round(6).tolist(),
                kind=geom.End(k[j]).name.lower(),
                confidence=float(score[j]),
                signedMoveM=float(delta[j]),
            )
        )
    # A second model can flag two seeds as one crest. Remove the weaker copy only
    # when the survivor spans its longitudinal extent, or undo just a spurious tail.
    _, proposed = whole.choose(lines, full, whole.policy())
    removed = {}
    for loser, winning in proposed.items():
        a = retouched.get(winning, geom.base.path(lines[winning]) * g)
        b = retouched.get(loser, geom.base.path(lines[loser]) * g)
        la, uu = geom.base.axes(a[None])
        u = uu[0]
        t = (b - a[0]) @ u
        extra = max(0.0, -t.min(), t.max() - la[0])
        frac, lateral, angle = whole.overlap(a, b)
        if frac >= 0.67 and angle >= 0.975 and extra <= rule["extra"] and lateral <= rule["width"]:
            removed[loser] = winning
            continue
        hist = [
            r
            for r in lines[loser].get("inferredEnds", [])
            if r.get("basis") != "photographed" and r.get("previousTip") is not None
        ]
        if hist and frac > 0.45 and angle > 0.965 and lateral < 2.1:
            p = retouched.setdefault(loser, b.copy())
            for h in hist:
                e = h["end"]
                p[e] = np.asarray(h["previousTip"]) * g
                ledger = [v for v in ledger if (v["inputSlot"], v["end"]) != (loser, e)]
                ledger.append(
                    dict(
                        inputSlot=loser,
                        action="withdraw-tail",
                        end=e,
                        previousTip=lines[loser]["points"][e],
                        tip=h["previousTip"],
                    )
                )
    out = []
    loc = {}
    ledger = [e for e in ledger if e["inputSlot"] not in removed]
    for i, line in enumerate(lines):
        if i in removed:
            continue
        loc[i] = len(out)
        if i not in retouched:
            out.append(line)
            continue
        v = dict(line, points=(retouched[i] / g).round(6).tolist())
        updates = [q for q in ledger if q["inputSlot"] == i]
        ends = {q["end"] for q in updates}
        prev = v.pop("inferredEnds", [])
        survive = [q for q in prev if q["end"] not in ends]
        if survive:
            v["inferredEnds"] = survive
        v["crestTipReview"] = dict(status="model-estimate", moves=updates, upstreamEndEvidence=prev)
        out.append(v)
    for i, w in removed.items():
        loc[i] = loc[w]
        ledger.append(
            dict(
                inputSlot=i, outputSlot=loc[w], action="duplicate", sourcePoints=lines[i]["points"]
            )
        )
    return out, ledger, loc


def trace(image, shell, g, lines):
    if (
        not np.isfinite(g)
        or g <= 0
        or shell.geom_type != "Polygon"
        or not shell.is_valid
        or shell.is_empty
    ):
        raise ValueError("Expected a valid roof polygon and positive metres per pixel")
    return render(lines, g, inspect(image, shell, g, lines), policy())
