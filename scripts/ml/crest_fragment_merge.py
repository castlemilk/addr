"""Recognise roof fragments that occupy one physical crest and check both ends of their union."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from . import merged_crest as ends
from .training.train_vicmap_long_folds import endpoint_score

OUT = ends.MODEL / "joined"


def axial(p):
    axis = ends.unit(p[1] - p[0])
    return axis if axis[np.argmax(abs(axis))] >= 0 else -axis


def ordered(p, u):
    return p if (p[1] - p[0]) @ u > 0 else p[::-1]


def union(members):
    reference = axial(max(members, key=lambda p: np.linalg.norm(p[1] - p[0])))
    vectors = [ordered(p, reference) for p in members]
    u = ends.unit(sum((p[1] - p[0] for p in vectors), start=np.zeros(2)))
    points = np.concatenate(members)
    return points[[np.argmin(points @ u), np.argmax(points @ u)]]


def observations(frame, p, q):
    """A small offset at a single intersection is insufficient evidence for a shared crest."""
    u = axial(p)
    v = axial(q)
    if u @ v < 0:
        v = -v
    cosine = u @ v
    if cosine < 0.972:
        return None
    axis = ends.unit(u + v)
    n = ends.geom.normal(axis)
    a, b = ordered(p, axis), ordered(q, axis)
    ta = a @ axis
    tb = b @ axis
    la = ta[1] - ta[0]
    lb = tb[1] - tb[0]
    if min(la, lb) < 1.25:
        return None
    lo = max(ta[0], tb[0])
    hi = min(ta[1], tb[1])
    overlap = hi - lo
    if overlap < min(0.5, 0.22 * min(la, lb)):
        return None
    t = np.array([lo, (lo + hi) / 2, hi])
    aa = a[0] + (t - ta[0])[:, None] / la * (a[1] - a[0])
    bb = b[0] + (t - tb[0])[:, None] / lb * (b[1] - b[0])
    lateral = abs((aa - bb) @ n)
    if max(lateral) > 0.85:
        return None
    merged = union([a, b])
    delta = merged[1] - merged[0]
    if not frame.roof.buffer(max(0.16, 1.5 * frame.g)).covers(LineString(merged)):
        return None
    samples = merged[0] + np.linspace(0.03, 0.97, 31)[:, None] * delta

    def support(x):
        vec = []
        for width in (0.32, 0.70):
            left, right = x - width * n, x + width * n
            vis = (frame.at(frame.crown, left) < 0.5) & (frame.at(frame.crown, right) < 0.5)
            diff = frame.at(frame.light, left) - frame.at(frame.light, right)
            signed = (diff * vis).sum() / max(1, vis.sum())
            vec.extend(
                [abs(signed), np.mean(abs(diff)), abs(signed) / (np.mean(abs(diff)) + 0.015)]
            )
        return vec

    wings = np.array(
        [support(x[0] + np.linspace(0.03, 0.97, 15)[:, None] * (x[1] - x[0])) for x in (a, b)]
    )
    rim = frame.at(frame.rim_distance, merged)
    both = frame.transverse(merged, axial(merged))
    return np.r_[
        min(la, lb),
        max(la, lb),
        min(la, lb) / max(la, lb),
        cosine,
        lateral,
        overlap,
        overlap / min(la, lb),
        overlap / max(la, lb),
        np.linalg.norm(delta) - max(la, lb),
        np.sort(rim),
        np.sort(both[:, -1]),
        frame.at(frame.crown, samples).mean(),
        support(samples),
        wings.min(0),
        wings.max(0),
        frame.g,
    ]


@lru_cache(maxsize=1)
def weights():
    meta = json.loads((OUT / "training.json").read_bytes())
    if meta["engine"] != ends.whole.sha(Path(__file__)) or meta["weights"] != ends.whole.sha(
        OUT / "merge.npz"
    ):
        raise ValueError("Fragment weights do not match the inference geometry")
    with np.load(OUT / "merge.npz", allow_pickle=False) as f:
        return dict(f)


@lru_cache(maxsize=1)
def policy():
    meta = json.loads((OUT / "selection.json").read_bytes())
    if meta["training"] != ends.whole.sha(OUT / "training.json"):
        raise ValueError("Fragment threshold changed")
    return meta["rule"]


def pairs(frame, lines):
    ridge = {
        j: ends.geom.base.path(line) * frame.g
        for j, line in enumerate(lines)
        if line["kind"] == "ridge" and len(line["points"]) == 2
    }
    obs = []
    keys = []
    for i, p in ridge.items():
        for j, q in ridge.items():
            if j <= i:
                continue
            x = observations(frame, p, q)
            if x is not None:
                keys.append((i, j))
                obs.append(x)
    if not keys:
        return []
    z = 1 / (1 + np.exp(-np.clip(endpoint_score(weights(), np.stack(obs)), -30, 30)))
    return sorted([(float(v), i, j) for v, (i, j) in zip(z, keys, strict=True)], reverse=True)


def constraints(lines, events, mapping, g):
    """Carry photographed terminals, attached branches and verified internal cuts across joins."""
    out = {}
    for event in events:
        if event.get("action") in ("keep-junction", "withdraw-tail"):
            out.setdefault(int(mapping[int(event["inputSlot"])]), []).append(
                np.asarray(event["tip"]) * g
            )
    for k, line in enumerate(lines):
        if line["kind"] != "ridge" or len(line["points"]) != 2:
            continue
        p = ends.geom.base.path(line) * g
        for q in line.get("inferredEnds", []):
            if q.get("basis") == "photographed":
                out.setdefault(k, []).append(p[q["end"]])
        for q in line.get("crestTerminalReview", {}).get("ends", []):
            side = q["end"]
            moved = (np.array(q["selected"]) - q["previous"]) * g
            if q["fixedByUpstreamEvidence"] or (moved @ ends.unit(p[side] - p[1 - side]) < -0.35):
                out.setdefault(k, []).append(p[side])
    return out


def grouped(frame, lines, scored, rule, protected):
    groups = {i: {i} for i in range(len(lines))}
    owner = list(range(len(lines)))
    for prob, i, j in scored:
        if prob < rule["confidence"]:
            break
        ga, gb = owner[i], owner[j]
        if ga == gb:
            continue
        slots = groups[ga] | groups[gb]
        paths = [ends.geom.base.path(lines[k]) * frame.g for k in sorted(slots)]
        seed = union(paths)
        u = axial(seed)
        n = ends.geom.normal(u)
        if max(abs((p - seed[0]) @ n).max() for p in paths) > rule["width"]:
            continue
        # An already located eave or photographed end inside the union can be the
        # end of a different wing. A through-going union cannot discard that stop.
        anchors = [p for k in slots for p in protected.get(k, [])]
        if any(np.linalg.norm(seed - x, axis=1).min() > 0.30 for x in anchors):
            continue
        concordant = True
        for tip in seed:
            same = [p for p in anchors if np.linalg.norm(p - tip) <= 0.30]
            if any(np.linalg.norm(p - q) > 0.15 for p in same for q in same):
                concordant = False
        if not concordant:
            continue
        if not frame.roof.buffer(max(0.16, 1.5 * frame.g)).covers(LineString(seed)):
            continue
        groups[ga] = slots
        del groups[gb]
        for k in slots:
            owner[k] = ga
    return sorted([sorted(v) for v in groups.values() if len(v) > 1])


def combine(frame, lines, group, protected):
    g = frame.g
    members = [ends.geom.base.path(lines[k]) * g for k in group]
    seed = union(members)
    # Preserve ordering of the representative line for source terminal provenance.
    lead = group[0]
    seed = ordered(seed, ends.unit(members[0][1] - members[0][0]))
    retained = [q for j, q in enumerate(lines) if j not in group]
    line = dict(
        kind="ridge",
        score=max(lines[k].get("score", 0.5) for k in group),
        points=(seed / g).tolist(),
    )
    locked = [False, False]
    evidence = []
    for k, p in zip(group, members, strict=True):
        for record in lines[k].get("inferredEnds", []):
            tip = p[record["end"]]
            ix = int(np.linalg.norm(seed - tip, axis=1).argmin())
            if np.linalg.norm(seed[ix] - tip) > 0.14:
                continue
            if record.get("basis") == "photographed":
                locked[ix] = True
                seed[ix] = tip
            evidence.append(dict(record, end=ix))
        for terminal in lines[k].get("crestTerminalReview", {}).get("ends", []):
            if terminal["fixedByUpstreamEvidence"]:
                ix = int(np.linalg.norm(seed - p[terminal["end"]], axis=1).argmin())
                if np.linalg.norm(seed[ix] - p[terminal["end"]]) < 0.3:
                    locked[ix] = True
    for k in group:
        for tip in protected.get(k, []):
            ix = int(np.linalg.norm(seed - tip, axis=1).argmin())
            locked[ix] = True
            seed[ix] = tip
    line["points"] = (seed / g).tolist()
    if evidence:
        line["inferredEnds"] = evidence
    inspected = ends.inspect(frame, retained + [line], len(retained), members)
    if inspected is None:
        return None
    a, b, seed, pred = inspected
    ia, ib = ends.selection(a, b, seed, pred, ends.policy(), True, locked)
    selected = []
    checks = []
    for side, (z, i) in enumerate(((a, ia), (b, ib))):
        # The original pieces support the union. Extending beyond both of them
        # requires an immediately adjacent stop; internal cuts are considered freely.
        if z.distance[i] > 1.5:
            i = 0
        cur = z.points[i]
        selected.append((cur / g).round(6).tolist())
        checks.append(
            dict(
                end=side,
                previous=(seed[side] / g).tolist(),
                selected=selected[-1],
                candidates=len(z.points),
                source=int(z.kinds[i]),
                fixedByUpstreamEvidence=locked[side],
            )
        )
    info = dict(
        outputSlot=lead,
        mergedFragments=len(group),
        sourceSlots=group,
        ends=checks,
        status="model-estimate",
    )
    revised = [i for i in (0, 1) if np.linalg.norm(np.asarray(selected[i]) * g - seed[i]) > 0.02]
    if evidence:
        line["inferredEnds"] = [r for r in evidence if r["end"] not in revised]
        if not line["inferredEnds"]:
            del line["inferredEnds"]
    return dict(line, points=selected, crestTerminalReview=info), info


def apply(frame, lines, scored, rule, protected, cache=None):
    replacements = {}
    gone = {}
    log = []
    for group in grouped(frame, lines, scored, rule, protected):
        key = tuple(group)
        if cache is not None and key in cache:
            result = cache[key]
        else:
            result = combine(frame, lines, group, protected)
            if cache is not None:
                cache[key] = result
        if result is None:
            continue
        p, a = result
        lead = group[0]
        replacements[lead] = p
        for i in group[1:]:
            gone[i] = lead
        log.append(a)
    out = []
    loc = {}
    for i, line in enumerate(lines):
        if i not in gone:
            loc[i] = len(out)
            out.append(replacements.get(i, line))
    for loser, winner in gone.items():
        loc[loser] = loc[winner]
    for ix, q in enumerate(log):
        updated = dict(q, outputSlot=loc[q["outputSlot"]])
        log[ix] = updated
        out[updated["outputSlot"]] = dict(out[updated["outputSlot"]], crestTerminalReview=updated)
    return out, log, loc


def trace(image, shell, g, upstream):
    base, oldlog, original = ends.trace(image, shell, g, upstream)
    frame = ends.Frame(image, shell, g)
    out, joins, loc = apply(
        frame, base, pairs(frame, base), policy(), constraints(base, oldlog, original, g)
    )
    return (
        out,
        oldlog + [dict(q, action="join-observed-crest") for q in joins],
        {k: loc[v] for k, v in original.items()},
    )
