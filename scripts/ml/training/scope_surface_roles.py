"""A second, target-conditioned decoder. A mapped cover can itself be the requested roof.

The primary-only and full examples share the same chip and annotations.
A cover outside the selected object is trained as a distinct class from a
neighbour. Only changes to the queried plane are eligible to move the outline.
"""

from collections import Counter

import cv2
import numpy as np
from shapely import Polygon
from shapely.affinity import translate
from shapely.ops import unary_union

from ..surface_roles import iou
from . import decode_surface_roles as decode
from . import train_surface_roles as train
from .reserve_surface_roles import LABELS, read


def relation(u, b, p, g):
    f = u["feature"].copy()
    inside = (b & p).area
    f.update(
        inside=inside / b.area,
        contribution=inside / p.area,
        toStart=b.distance(p) * g,
        far=(b - p.buffer(0.55 / g)).area / b.area,
        scale=b.area / p.area,
        outlineShare=b.boundary.intersection(p.boundary.buffer(0.4 / g)).length / b.length,
    )
    return f


def rect(p):
    return Polygon(cv2.boxPoints(cv2.minAreaRect(np.asarray(p.exterior.coords, "f"))))


def clipped(p, seed):
    box = np.asarray(rect(p).exterior.coords)[:4]
    a, b, _, d = np.roll(box, seed % 4, axis=0)
    edge = (d - a) * (0.25 if seed % 2 else 0.42)
    run = (b - a) * (0.42 if seed < 2 else 0.66)
    cut = Polygon(
        [
            a - run - edge,
            a + run - edge,
            a + run,
            a + 0.63 * run + 0.78 * edge,
            a + edge,
            a + edge - run,
        ]
    )
    q = p - cut
    if q.geom_type == "Polygon" and 0.64 < q.area / p.area < 0.97:
        return q
    return None


def repair_features(p, q, g):
    a, b = rect(p), rect(q)
    gain = q.area / b.area - p.area / a.area

    def stats(t):
        s = np.asarray(t.exterior.coords)
        e = np.diff(s, axis=0)
        sizes = np.linalg.norm(e, axis=1)
        phi = np.arctan2(e[:, 1], e[:, 0])
        return abs(np.average(np.exp(4j * phi), weights=sizes))

    return dict(
        fill=q.area / b.area,
        base=p.area / a.area,
        gain=gain,
        ratio=(q - p).area / p.area,
        howMuch=(q - p).area * g * g,
        axis=stats(q),
        edges=stats(p),
        area=q.area * g * g,
        span=q.hausdorff_distance(p) * g,
        match=iou(a, b),
    )


def fit():
    labels = read(LABELS)["rows"]
    data = read(train.DATA)
    features = []
    weights = []
    y = []
    repairs = []
    positive = []
    for k, m, row in train.frames(data, labels, "train"):
        r = labels[k]
        if m in {"intact", "stripped"}:
            query = Polygon(*row["start"])
            for u in row["regions"]:
                b = Polygon(*u["shape"])
                role = train.target(b, r)
                if role == "mixed":
                    continue
                if role == "attached" and m == "stripped":
                    role = "outside cover"
                features.append(relation(u, b, query, row["g"]))
                weights.append(1.0)
                y.append(role)
        if m != "intact":
            continue
        # Positive examples remove part of a continuous plane. Negatives
        # fill a genuine setback or annex a different roof to the main body.
        g = r["g"]
        primary = Polygon(*r["primary"])
        for q in [primary, *[Polygon(*a["shape"]) for a in r["readings"]]]:
            if q.area * g * g < 4:
                continue
            envelope = rect(q)
            if q.area / envelope.area < 0.96:
                repairs.append(repair_features(q, envelope, g))
                positive.append(0)
            if q.area / envelope.area > 0.925:
                for j in range(4):
                    damaged = clipped(q, j)
                    if damaged is not None:
                        repairs.append(repair_features(damaged, q, g))
                        positive.append(1)
        if r["readings"]:
            repairs.append(repair_features(primary, Polygon(*r["full"]), g))
            positive.append(0)
    return (
        dict(
            scope=train.fit(features, y, weights, sorted(features[0]), 7713),
            continuity=train.fit(
                repairs, positive, np.ones(len(positive)), sorted(repairs[0]), 7714
            ),
        ),
        dict(roles=dict(Counter(y)), restorations=dict(Counter(positive))),
    )


def classify(net, frames):
    x = []
    ulist = []
    for row in frames:
        p = translate(Polygon(*row["start"]), *decode.shift(row))
        for u in row["regions"]:
            x.append(relation(u, Polygon(*u["shape"]), p, row["g"]))
            ulist.append(u)
    for u, v in zip(ulist, train.predict(net["scope"], x), strict=True):
        u["scope"] = v


def decisions(frame):
    r = frame["regions"]
    out = []
    for i, u in enumerate(r):
        layer = decode.interpret(u, not i, 0.8)
        f = u["feature"]
        s = u["scope"]
        # Scope evidence and visual attachment do different jobs.
        role = max(s, key=s.get)
        if not i:
            role = "main"
        elif f["inside"] < 0.5:
            if f["inside"] > 0.20:
                role = "uncertain"
            elif s["separate"] > 0.6 or f["gap"] > 0.48:
                role = "separate"
            else:
                role = (
                    "outside cover"
                    if (s["outside cover"] + u["membership"]["attached"]) * 0.5 > 0.4
                    else "uncertain"
                )
        elif role in ("separate", "outside cover"):
            role = "uncertain"
        if (
            i
            and role == "main"
            and f["anchorPart"] < 0.19
            and f["inside"] > 0.7
            and f["scale"] < 0.48
        ):
            role = "attached" if u["membership"]["attached"] > 0.32 else "uncertain"
        if i and role not in ("main", "separate"):
            style = u["appearance"]
            use = max(style, key=style.get)
            layer["use"] = use if style[use] >= 0.38 else None
        else:
            layer["use"] = None
        layer.update(affiliation=role, scope={k: round(v, 4) for k, v in s.items()})
        out.append(layer)
    return out


def complete(p, proposal, frame, layers, net, peers):
    # Use only a same-plane completion already supported by independent
    # registered and direct evidence. A second mask cannot be appended.
    if not layers or not proposal:
        return None, "no match", None
    a = proposal["top"]["registered"]
    b = proposal["top"]["direct"]
    if a["best"] is None or b["best"] != a["best"] or proposal["picks"]["first"] != a["best"]:
        return None, "different endpoints", None
    q = Polygon(*proposal["first"])
    g = frame["g"]
    if (q - p).area * g * g < 0.5 or (p - q).area * g * g > 0.01:
        return None, "not a completion", None
    features = repair_features(p, q, g)
    score = train.predict(net["continuity"], [features])[0][1]
    if features["gain"] < 0.05 or features["fill"] < 0.90 or score < 0.75:
        return None, "genuine setback possible", score
    f = frame["regions"][0]["feature"]
    if f["patio"] < 0.25 or frame["alignment"]["stabilityM"] > 0.18 or f["scale"] > 1.65:
        return None, "weak cover or alignment", score
    delta = decode.shift(frame)
    added = translate(q - p, *delta)
    anchor = Polygon(*layers[0]["shape"])
    rivals = unary_union([Polygon(*u["shape"]) for u in layers[1:] if u["inside"] < 0.50])
    if (added & rivals).area * g * g > 0.1 or (
        added & anchor.buffer(0.35 / g)
    ).area < 0.55 * added.area:
        return None, "conflicting cover", score
    block = decode.safety(p, q, g, peers)
    if block:
        return None, block, score
    return proposal["first"], "same surface", score


def choose(net, frame, proposal=None, peers=()):
    layers = decisions(frame)
    fit, reason, score = complete(Polygon(*frame["start"]), proposal, frame, layers, net, peers)
    return dict(
        layers=layers,
        alignment=frame["alignment"],
        final=fit or frame["start"],
        picks={"final": 0 if fit else None},
        reason=reason,
        score=score,
    )
