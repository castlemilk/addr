"""Resolve a first-ranked endpoint and overlapping crest fragments from the original roof photograph."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from . import ridge_gable_stop as prior

core = prior.core
geom = core.parent.geom
OUT = Path("docs/mooroolbark-residential/vicmap-crest-continuation")
unit = core.parent.unit


def paths(lines, g):
    return {
        i: geom.base.path(line) * g
        for i, line in enumerate(lines)
        if line["kind"] == "ridge"
        and len(line["points"]) == 2
        and np.linalg.norm(np.diff(geom.base.path(line), axis=0)) * g > 0.65
    }


def optical(frame, axis):
    """Cross-sections of the two roof faces, including reliable evidence on either side of a small obstruction."""
    a, b = axis
    n = geom.normal(unit(b - a))
    s = np.linspace(0.05, 0.95, 27)
    positions = (
        a
        + s[:, None, None] * (b - a)
        + np.array([-0.90, -0.48, -0.20, 0, 0.20, 0.48, 0.90])[None, :, None] * n
    )
    lum = np.log(0.07 + frame.at(frame.light, positions))
    lab = frame.colour(positions)
    valid = (frame.at(frame.mask, positions) > 0.42) & (frame.at(frame.crown, positions) < 0.58)
    result = []
    for k in (slice(None), slice(0, 9), slice(9, 18), slice(18, None)):
        between = lum[k, :3] - lum[k, -1:-4:-1]
        inside = valid[k, :3] & valid[k, -1:-4:-1]
        face = between[:, 0]
        ok = inside[:, 0]
        chroma = lab[k, 0] - lab[k, -1]
        bright = lum[k, 3] - (lum[k, 2] + lum[k, 4]) * 0.5
        result.extend(
            [
                float(ok.mean()),
                np.median(abs(face[ok])) if ok.any() else 0,
                abs(np.median(face[ok])) if ok.any() else 0,
                np.linalg.norm(np.median(chroma[ok], axis=0)) if ok.any() else 0,
                np.median(bright),
                np.mean(bright > 0.025),
                np.mean(bright < -0.025),
                np.median(abs(between[:, 2])),
                np.quantile(abs(between[:, 1]), 0.75),
            ]
        )
    return np.asarray(result)


def pair_options(frame, lines):
    pp = paths(lines, frame.g)
    optics = {}
    for i, a in pp.items():
        for j, b0 in pp.items():
            if j <= i:
                continue
            share, off, cos = core.parent.whole.overlap(a, b0)
            if share < 0.35 or off > 1.20 or cos < 0.972:
                continue
            u = unit(a[1] - a[0])
            b = b0 if (b0[1] - b0[0]) @ u >= 0 else b0[::-1]
            if i not in optics:
                optics[i] = optical(frame, a)
            if j not in optics:
                optics[j] = optical(frame, b0)
            length_a = np.linalg.norm(np.diff(a, axis=0))
            length_b = np.linalg.norm(np.diff(b, axis=0))
            stations = (b - a[0]) @ u
            outer = np.array(
                [a[0] if stations[0] >= 0 else b[0], a[1] if stations[1] <= length_a else b[1]]
            )
            # Preserve the original dominant bearing unless both fragments add a real visible span.
            for keep, drop, p, q, op, oq in (
                (i, j, a, b, optics[i], optics[j]),
                (j, i, b, a, optics[j], optics[i]),
            ):
                v = unit(p[1] - p[0])
                n = geom.normal(v)
                size = np.linalg.norm(p[1] - p[0])
                dist = np.linalg.norm(q[1] - q[0])
                t = (q - p[0]) @ v
                for joining, target in ((False, p), (True, outer)):
                    shift = np.linalg.norm(target - p, axis=1)
                    if joining and max(shift) < 0.21:
                        continue
                    if joining and (
                        max(shift) > min(6, 0.85 * size)
                        or not frame.roof.buffer(0.10).covers(LineString(target))
                    ):
                        continue
                    x = np.r_[
                        share,
                        off,
                        cos,
                        abs(length_a - length_b),
                        size,
                        dist,
                        size / max(0.1, dist),
                        np.sort(t) / size,
                        np.sort(abs((q - p[0]) @ n)),
                        shift.min(),
                        shift.max(),
                        joining,
                        lines[keep].get("score", 0.5),
                        lines[drop].get("score", 0.5),
                        len(pp),
                        frame.roof.area,
                        op,
                        oq,
                        abs(op[:9] - oq[:9]),
                    ]
                    yield (
                        keep,
                        drop,
                        (
                            target
                            if (pp[keep][1] - pp[keep][0]) @ (target[1] - target[0]) >= 0
                            else target[::-1]
                        ),
                        x,
                    )


def tip_options(frame, lines, upstream, events, mapping):
    all_paths = paths(lines, frame.g)
    mapping = {int(k): v for k, v in mapping.items()}
    for i, end, z in core.options(frame, lines, upstream, events, mapping):
        s = core.scores(z)
        _, values = core.alternatives(z, s)
        j = int(np.argmax(values))
        if not j or z.advance[j] < 0.24:
            continue
        p = all_paths.get(i)
        if p is None:
            continue
        new = z.points[j]
        a = p[1 - end]
        b = p[end]
        v = unit(b - a)
        n = geom.normal(v)
        if abs((new - b) @ n) > 0.65 or not frame.roof.buffer(0.22).covers(LineString([a, new])):
            continue
        near = []
        for k, q in all_paths.items():
            if k == i:
                continue
            share, off, cos = core.parent.whole.overlap(np.array([a, new]), q)
            if share > 0.15 and off < 1.2 and cos > 0.965:
                near.append((np.linalg.norm(q - new, axis=1).min(), off, share))
        rival = min(near, default=(9.0, 2.0, 0.0))
        x = np.r_[
            z.advance[j],
            np.linalg.norm(new - b) / max(1.0, np.linalg.norm(b - a)),
            abs((new - b) @ n),
            float(z.eave[j]),
            z.kinds[j],
            z.family,
            values[j] - values[0],
            sorted(values)[-1] - sorted(values)[-2],
            *[s[k][[0, j]] for k in ("rank", "risk", "axis", "reach", "path", "beyond")],
            rival,
            len(near),
            frame.roof.area,
            len(frame.edges),
            optical(frame, np.array([b, new])),
            optical(frame, np.array([a, b]))[:9],
        ]
        yield i, end, new, x


@lru_cache(maxsize=1)
def weights():
    card = json.loads((OUT / "selection.json").read_bytes())
    models = {}
    for name, sha in card["weights"].items():
        file = OUT / (name + ".npz")
        if core.parent.whole.sha(file) != sha:
            raise ValueError("Continuation weights differ from the calibrated model")
        with np.load(file, allow_pickle=False) as z:
            models[name] = dict(z)
    return models, card["cuts"]


def refine(image, shell, g, upstream, base, previous=None):
    lines, _, mapping = base
    if previous is None:
        previous = prior.refine(image, shell, g, upstream, base)[0]
    frame = core.parent.Frame(image, shell, g)
    heads, cuts = weights()
    # Generate local options on the same source and baseline on which the frozen ranker was trained.
    # A separately accepted stop takes precedence over an alternative on that end.
    tips = list(tip_options(frame, lines, upstream, base[1], mapping))
    from . import ridge_crest_ownership as ownership
    from . import ridge_extension_support as support

    current, actions = support.retract(frame, lines, previous)
    if tips:
        prob = core.prob(heads["tip"], np.stack([q[3] for q in tips]))
        for (i, end, target, _), confidence in sorted(
            zip(tips, prob, strict=True), key=lambda t: -t[1]
        ):
            if confidence < cuts["tip"] or previous[i]["points"][end] != lines[i]["points"][end]:
                continue
            path = geom.base.path(current[i]) * g
            if not frame.roof.buffer(0.22).covers(LineString([path[1 - end], target])):
                continue
            if core.double_trace(current, i, np.stack([path[end], target]), target, g):
                continue
            points = list(current[i]["points"])
            points[end] = (target / g).round(6).tolist()
            current[i] = dict(current[i], points=points)
            actions.append(
                dict(action="select-ranked-stop", slot=i, end=end, probability=float(confidence))
            )
    from . import ridge_joint_crest as joint

    physical = joint.weights()
    still_open = [q for q in tips if current[q[0]]["points"][q[1]] == lines[q[0]]["points"][q[1]]]
    jointly = list(joint.candidates(frame, current, still_open))
    pairs = [(*q, None) for q in pair_options(frame, current)]
    redirect = {i: i for i in range(len(current))}
    used = set()
    for kind, options in (("joint", jointly), ("pair", pairs)):
        if not options:
            continue
        weights_, cut = physical[kind]
        pred = core.prob(weights_, np.stack([q[3] for q in options]))
        for (keep, drop, target, _, end), confidence in sorted(
            zip(options, pred, strict=True), key=lambda t: -t[1]
        ):
            if confidence < cut or keep in used or drop in used:
                continue
            if kind == "joint":
                assigned = geom.base.path(current[drop]) * g
                span, separation, _ = core.parent.whole.overlap(target, assigned)
                gain = np.linalg.norm(target[end] - geom.base.path(current[keep])[end] * g)
                # A short adjustment on one roof plane cannot displace a separate
                # long parallel crest on the next plane.
                if separation > 0.28 and gain < max(
                    0.65, 0.10 * np.linalg.norm(assigned[1] - assigned[0])
                ):
                    continue
            current[keep] = dict(current[keep], points=(target / g).round(6).tolist())
            redirect[drop] = keep
            used.update((keep, drop))
            actions.append(
                dict(
                    action="ranked-stop-and-single-crest"
                    if kind == "joint"
                    else "represent-on-one-crest",
                    owner=keep,
                    fragment=drop,
                    end=end,
                    probability=float(confidence),
                )
            )
    # Recheck nested fragments against the final, possibly lengthened owner.
    # A removed source can never serve as evidence or as a second owner.
    viable = [
        q
        for q in ownership.proposals(frame, current)
        if redirect[q[0]] == q[0] and redirect[q[1]] == q[1] and q[1] not in used
    ]
    if viable:
        ow, cut = ownership.policy()
        conf = core.prob(ow, np.stack([q[3] for q in viable]))
        for (keep, drop, _, x), decision in sorted(
            zip(viable, conf, strict=True), key=lambda t: -t[1]
        ):
            if redirect[keep] != keep or redirect[drop] != drop or drop in used:
                continue
            contained = x[0] > 0.99 and x[1] < 0.18 and x[2] > 0.996 and x[5] > 0.02 and x[6] > 0.02
            if decision < cut and not contained:
                continue
            redirect[drop] = keep
            used.add(keep)
            actions.append(
                dict(
                    action="contained-in-visible-crest",
                    owner=keep,
                    fragment=drop,
                    probability=float(decision),
                )
            )
    keepers = [i for i in range(len(current)) if redirect[i] == i]
    slots = {i: j for j, i in enumerate(keepers)}
    output = {i: slots[redirect[i]] for i in redirect}
    return (
        [current[k] for k in keepers],
        actions,
        {int(k): output[int(v)] for k, v in mapping.items()},
        output,
    )


def trace(image, shell, g, upstream):
    base = core.parent.trace(image, shell, g, upstream)
    earlier, changes, _ = prior.refine(image, shell, g, upstream, base)
    lines, actions, mapping, _ = refine(image, shell, g, upstream, base, earlier)
    return (
        lines,
        base[1] + [dict(action="choose-wing-stop", **a) for a in changes] + actions,
        mapping,
    )
