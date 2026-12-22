"""Choose a photographed valley by its final placement, including interior junctions."""

import hashlib
import json
from functools import cache

import cv2
import numpy as np

from . import roof_valley_layouts as parent
from .intersecting_pitch_evidence import units

VERSION = "valley-release-v1"
MODEL = parent.MODEL.with_name(VERSION)
base = parent.previous.base


def strip(photo, g, p):
    """Use the native photos. Sample the channel and the slope on either side in metres."""
    photo = np.asarray(photo.convert("RGB"))
    u = units(p[:, 1] - p[:, 0])
    normal = u[:, ::-1] * [-1, 1]
    t = np.linspace(0.06, 0.94, 21)
    along = p[:, :1] + (p[:, 1:] - p[:, :1]) * t[None, :, None]
    off = np.array([-1.0, -0.7, -0.48, -0.32, -0.22, -0.11, 0, 0.11, 0.22, 0.32, 0.48, 0.7, 1.0])
    xy = (along[:, :, None, :] + off[None, None, :, None] * normal[:, None, None, :]) / g
    rgb = (
        cv2.remap(
            photo,
            xy.astype("f4").reshape(len(p), -1, 2),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .reshape(len(p), len(t), len(off), 3)
        .astype("f4")
    )
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype="f4")
    saturation = rgb.max(3) - rgb.min(3)
    # Metal flashing may be lighter or darker than the tiles but often
    # has less colour. Compare a centred strip with off-centre alternatives.
    features = []
    for field in (gray, saturation):
        left = field[:, :, :3].mean(2)
        right = field[:, :, -3:].mean(2)
        lo = np.minimum(left, right)
        hi = np.maximum(left, right)
        mid = field[:, :, 4:9]
        band = mid - (left + right)[:, :, None] * 0.5
        for contrast in (lo[:, :, None] - mid, mid - hi[:, :, None]):
            stable = contrast.mean(1)
            features.extend(
                [
                    stable.max(1),
                    stable[:, 2],
                    (contrast > 4).mean(1).max(1),
                    contrast.max(2).mean(1),
                ]
            )
        features.extend(
            [
                abs(band.mean(1)).max(1),
                abs(band[:, :, 2]).mean(1),
                np.std(band, axis=1).min(1),
                (hi - lo).mean(1),
                np.minimum(left.std(1), right.std(1)),
                np.maximum(left.std(1), right.std(1)),
            ]
        )
    # Test whether the dominant transition remains in the middle of the
    # observed span. A single roof window or cast shadow often fails here.
    for field in (gray, saturation):
        change = np.diff(field, axis=2)
        edge = abs(change.mean(1))
        middle = edge[:, 3:9]
        mag = middle.max(1)
        strong = np.max(abs(change[:, :, 3:9]), axis=2)
        features.extend(
            [
                mag,
                mag / np.maximum(1.0, strong.mean(1)),
                strong.mean(1),
                strong.std(1),
                mag - edge[:, [0, 1, 2, 9, 10, 11]].max(1),
                np.abs(change[:, :, 3:9].sum(2)).mean(1),
            ]
        )
    return np.column_stack(features).astype("f4")


def neighbourhood(p, x):
    """Measure visible partners at a junction even if they have no drawn label."""
    v = units(p[:, 1] - p[:, 0])
    size = x[:, 0]
    tips = p.reshape(-1, 2)
    angles = np.stack([v, -v], axis=1).reshape(-1, 2)
    # One count per physical ray is not available here. Maxima limit the
    # influence of near-identical variants generated from the same pixels.
    delta = np.maximum(0, (tips * tips).sum(1)[:, None] + (tips * tips).sum(1) - 2 * tips @ tips.T)
    dot = angles @ angles.T
    near = np.exp(-delta / 0.36)
    grad = x[:, [39, 40]] + x[:, [53, 54]]
    lighting = units(grad)
    weight = np.clip(np.linalg.norm(grad, axis=1) / 32, 0, 1) * x[:, 4]
    # Compare the direction of light with *other* likely convex edges.
    cols = []
    for key in (x[:, 20], x[:, 18], x[:, 1] * x[:, 20], np.maximum(0, 1 - x[:, 1])):
        vote = lighting * (weight * key)[:, None]
        direction = vote.sum(0) - vote
        cols.extend([(lighting * direction).sum(1), (lighting * units(direction)).sum(1)])
    power = np.repeat(x[:, 4] * np.minimum(1, size / 3), 2)
    for angle in (0, 0.707, -0.707, -1):
        match = (abs(dot - angle) < (0.085 if angle == -1 else 0.16)) * near * power
        for factor in (1, np.repeat(x[:, 1], 2), np.repeat(x[:, 20], 2), np.repeat(1 - x[:, 1], 2)):
            best = (match * factor).max(1).reshape(-1, 2)
            cols.extend([best.min(1), best.max(1)])
    # Relative length/height distinguish a small side pitch from the main hip.
    cols.extend(
        [
            size / np.maximum(0.1, x[:, 7]),
            (x[:, 3] - x[:, 2]) / size,
            x[:, 1] * size,
            x[:, 3] / np.maximum(0.1, x[:, 7].max()),
            (x[:, 2] + x[:, 3]) / size,
        ]
    )
    return np.column_stack(cols).astype("f4")


def features(photo, g, p, x, z):
    return np.column_stack((z, strip(photo, g, p), neighbourhood(p, x)))


def probability(x, w):
    return 1 / (1 + np.exp(-np.clip(base.logits(x, w), -40, 40)))


def eligible(graph, shape, g):
    return not graph.get("valleyRelease") and parent.eligible(graph, shape, g)


def place(graph, shape, g, path, value):
    from shapely.geometry import LineString

    trial = parent.previous.attach(graph, path, shape, g, float(value))
    if trial is None:
        return None
    proposed = trial["lines"][-1]
    span = LineString(proposed["points"])
    if span.length * g < 1.65 or not shape.buffer(0.001 / g).covers(span):
        return None
    for q in graph["lines"]:
        edge = LineString(q["points"])
        hit = span.intersection(edge)
        if hit.is_empty:
            continue
        if hit.geom_type != "Point":
            return None
        if not span.crosses(edge):
            continue
        # The six-decimal face clip can leave a subpixel sliver beyond
        # a T junction. End at first contact. Never allow a through-crossing.
        at = span.project(hit)
        if min(at, span.length - at) * g > 1e-5:
            return None
        end = 0 if at < span.length / 2 else 1
        pts = np.array(span.coords)
        pts[end] = np.array(hit.coords[0]) + units(pts[1 - end] - pts[end]) * 1e-8
        span = LineString(pts)
        proposed = {**proposed, "points": pts.tolist()}
    if any(span.crosses(LineString(q["points"])) for q in graph["lines"]):
        return None
    return {**trial, "lines": [*trial["lines"][:-1], proposed]}


def placements(graph, shape, g, p, x, v, opt):
    """Measure the *actual* run that survives the face clip. No labels here."""
    from shapely.geometry import Point

    potential = (x[:, 0] >= 1.65) & (x[:, 4] > 0.12) & ((v[:, 1] > 0.025) | (opt > 0.03))
    nodes = (
        np.array(
            [
                q["points"]
                for q in graph["lines"]
                if q["kind"] in ("hip", "ridge", "valley") and len(q["points"]) == 2
            ]
        ).reshape(-1, 2)
        * g
    )
    rows = []
    for k in np.flatnonzero(potential):
        trial = place(graph, shape, g, p[k], v[k, 1])
        if trial is None:
            continue
        proposed = trial["lines"][-1]
        line = np.asarray(proposed["points"]) * g
        size = float(np.linalg.norm(line[1] - line[0]))
        a = parent.support(line, p)
        peers = base.pairs.folds.same_branch(line, p, tolerance=0.36)
        peers[k] = False
        combined = np.sqrt(v[:, 1] * opt)
        q = (combined * peers).max()
        # A photographed endpoint can be legitimate even when the current
        # reconstruction has no crest there. Compare all three sources.
        rim = np.array([shape.boundary.distance(Point(t / g)) * g for t in line])
        tip = (
            np.linalg.norm(line[:, None] - nodes[None], axis=2).min(1)
            if len(nodes)
            else np.full(2, 40.0)
        )
        gap = np.minimum(tip, rim)
        reach = np.exp(-gap / 0.45)
        normal = units(line[1] - line[0])
        # An independent crossing crease near a tip provides another stop.
        step = p[:, 1] - p[:, 0]
        cosine = abs(units(step) @ normal)
        separation = np.linalg.norm(p[None] - line[:, None, None], axis=3).min(2)
        off = np.exp(-separation / 0.46) * (cosine < 0.90) * x[:, 4]
        crests = (off * v[:, 2:].max(1)).max(1)
        mates = (off * v[:, 1]).max(1)
        tips = off.max(1)
        stop = np.maximum(reach, np.maximum(tips * 0.70, np.maximum(crests, mates)))
        # Penalise a long arm which is only repeated by tiny fragments.
        inner = peers & (x[:, 0] >= size * 0.68)
        med = (combined * inner).max()
        rows.append(
            dict(
                index=int(k),
                line=line.tolist(),
                photo=float(opt[k]),
                role=float(v[k, 1]),
                competitor=float(v[k, 2:].max()),
                length=size,
                retained=float(size / x[k, 0]),
                contrast=float(x[k, 8]),
                diagonal=float(x[k, 1]),
                support=float(x[k, 4]),
                strength=float(x[k, 5]),
                partners=int(peers.sum()),
                peer=float(q),
                similar=float(med),
                valley=float((a * v[:, 1]).max()),
                hip=float((a * v[:, 2]).max()),
                ridge=float((a * v[:, 3]).max()),
                eave=float(rim.min()),
                inner=float(rim.max()),
                corner=float(x[k, 18]),
                outer=float(x[k, 20]),
                crease=float(tip.min()),
                junction=float(x[k, 14]),
                second=float(x[k, 21]),
                weak=float(stop.min()),
                strong=float(stop.max()),
                crest=float(crests.max()),
                mate=float(mates.max()),
                crossing=float(tips.max()),
                open=bool(proposed.get("openInFace")),
            )
        )
    return rows


def evidence(photo, g, p, x, weights):
    z = parent.previous.context(p, x)
    return parent.predict(z, parent.registered()[1]), probability(
        features(photo, g, p, x, z), weights
    )


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_text())
    file = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or card["parent"] != parent.registered()[0]["sha256"]
        or hashlib.sha256(file.read_bytes()).hexdigest() != card["sha256"]
    ):
        raise ValueError("Invalid placement weights")
    with np.load(file, allow_pickle=False) as a:
        return card, dict(a)


def rank_features(q):
    keys = [
        "photo",
        "role",
        "competitor",
        "retained",
        "diagonal",
        "support",
        "peer",
        "similar",
        "hip",
        "ridge",
        "weak",
        "strong",
        "crest",
        "mate",
        "crossing",
        "corner",
        "outer",
        "contrast",
    ]
    return [q[k] for k in keys] + [
        np.log1p(q["length"]),
        np.log1p(q["inner"]),
        1 / (1 + q["eave"]),
        1 / (1 + q["junction"]),
        1 / (1 + q["second"]),
        1 / (1 + q["crease"]),
        np.log1p(q["partners"]),
        min(q["strength"], 2.5),
        np.sqrt(q["photo"] * q["role"]),
    ]


def grounded(q):
    """Limit new strokes to an outlet or a supported interior junction."""
    length = q["length"]
    # If a conflicting plane cut off a material part of the observed run,
    # the photographic evidence describes a different line.
    if q["retained"] < 0.92:
        return False
    tied = q["junction"] < 0.25 and q["crease"] < 0.25 and q["role"] > 0.8
    if q["eave"] > 0.6 and not tied:
        return False
    # Avoid extending a short fragment with neither end at a meeting point.
    # Long creases can be partly obscured and rely on overall geometry.
    if q["junction"] > 0.8 * length and q["crease"] > 0.4:
        return False
    if length < 5 and q["weak"] < 0.18 and q["crease"] > 1.5:
        return False
    if length >= 5 and max(q["hip"], q["ridge"]) > 0.15:
        return False
    return length >= 5 or q["role"] >= 0.55 or q["similar"] >= 0.7


def clipped_variants(rows):
    """Index lines whose stronger twin was cut at the same face boundary."""
    if len(rows) < 2:
        return set()
    lines = np.asarray([r["line"] for r in rows])
    weights = np.sqrt([r["photo"] * r["role"] for r in rows])
    reject = set()
    for i, q in enumerate(rows):
        if q["retained"] >= 0.92:
            continue
        # Compare the ACTUAL drawn tips in either order. This is intentionally
        # much stricter than parallelism or partial overlap along a common run.
        mismatch = np.minimum(
            np.linalg.norm(lines - lines[i], axis=2).max(1),
            np.linalg.norm(lines - lines[i, ::-1], axis=2).max(1),
        )
        reject.update(
            rows[j]["index"] for j in np.flatnonzero((mismatch < 0.25) & (weights <= weights[i]))
        )
    return reject


def ranked(rows, w, cut):
    # Ties favour a measured stop at the eave over a short free end.
    options = []
    denied = clipped_variants(rows)
    for q in rows:
        if q["index"] in denied:
            continue
        logit = w["rank"] @ rank_features(q) + w["intercept"]
        fit = 1 / (1 + np.exp(-np.clip(logit, -40, 40)))
        score = 0.58 * fit + 0.25 * q["photo"] + 0.17 * q["role"] + 0.04 * np.exp(-q["eave"] / 0.12)
        if not grounded(q) or q["strong"] < 0.45 or q["competitor"] > 0.15 or q["role"] < 0.4:
            continue
        # Allow a long seam with continuous strip support and a definite
        # edge contact even if the other junction is partly obscured.
        long_edge = (
            q["length"] >= 5
            and q["eave"] < 0.08
            and q["weak"] >= 0.18
            and q["strength"] >= 2
            and q["support"] >= 0.8
            and q["photo"] >= 0.4
        )
        if (score >= cut and q["photo"] >= 0.55) or (long_edge and score >= cut - 0.05):
            options.append((float(score), q))
    return sorted(options, key=lambda t: (-t[0], t[1]["index"]))


def uncertain(graph, g, p, x, v, opt):
    """Require competing evidence on this roof. Darkness alone is insufficient."""
    if np.sqrt(opt * v[:, 1]).max() < 0.25:
        return {}
    hold = {}
    for q in base.previous(graph):
        if q.get("source") != "pitched layout for review" or base.wings.protected(q):
            continue
        a = parent.support(np.asarray(q["points"]) * g, p)
        photo = float((a * opt).max())
        role = float((a * v[:, 1]).max())
        if photo < 0.01 and role < 0.005 and (a * x[:, 4]).max() < 0.15:
            hold[q["id"]] = dict(photo=round(photo, 6), role=round(role, 6))
    # A weak valley with a supported adjoining crest is often correct
    # even when its own pixels are obscured. Do not dismantle this junction.
    structural = [
        m for m in graph["lines"] if m["kind"] in ("hip", "ridge") and len(m["points"]) == 2
    ]
    if not structural or len(base.previous(graph)) < 2:
        return {}
    for q in base.previous(graph):
        if q["id"] not in hold:
            continue
        z = np.array(q["points"]) * g
        for m in structural:
            line = np.asarray(m["points"]) * g
            if np.linalg.norm(line[:, None] - z[None], axis=2).min() > 0.25:
                continue
            weight = parent.segment(line, p, x, v)[parent.ROLES.index(m["kind"])]
            if weight > 0.04:
                del hold[q["id"]]
                break
    return hold


def apply(graph, shape, g, p, x, v, opt, weights, cut):
    if not len(p) or not eligible(graph, shape, g):
        return graph
    review = uncertain(graph, g, p, x, v, opt)
    rows = placements(graph, shape, g, p, x, v, opt)
    result = graph
    drawn = {}
    for score, q in ranked(rows, weights, cut):
        k = q["index"]
        # Re-run against every accepted line. An earlier acceptance can
        # make a previously legal proposal duplicate or cross it.
        trial = place(result, shape, g, p[k], v[k, 1])
        if trial is None:
            continue
        line = trial["lines"][-1]
        if np.max(np.abs(np.asarray(line["points"]) * g - q["line"])) > 0.001:
            continue
        result = {
            **trial,
            "lines": [
                *trial["lines"][:-1],
                {**line, "source": "aerial valley placement", "score": round(score, 5)},
            ],
        }
        drawn[line["id"]] = dict(
            score=round(score, 5), photo=round(q["photo"], 5), role=round(q["role"], 5), index=k
        )
        if len(drawn) == 2:
            break
    if not drawn and not review:
        return graph
    if review:
        seams = [
            {
                **q,
                "possibleKind": "valley",
                "kind": "unclassified",
                "reviewOnly": True,
                "reviewReason": "The inferred fold has little support in the aerial. Check its role.",
            }
            for q in result["lines"]
            if q["id"] in review
        ]
        audit = result.get("faceAudit", {})
        result = {
            **result,
            "lines": [q for q in result["lines"] if q["id"] not in review],
            "visibleSeams": [*result.get("visibleSeams", []), *seams],
            "faceAudit": {
                **audit,
                "uncertainBoundaries": audit.get("uncertainBoundaries", 0) + len(seams),
            },
        }
    return {**result, "valleyRelease": dict(version=VERSION, drawn=drawn, review=review)}


def revise(graph, photo, shape, g):
    if not eligible(graph, shape, g):
        return graph
    p, x, n = base.observe(photo, shape, g)
    if not n:
        return graph
    card, w = registered()
    v, opt = evidence(photo, g, p, x, w)
    return apply(graph, shape, g, p, x, v, opt, w, card["cut"])


def drawing(graph, photo, roof, g):
    before = parent.drawing(graph, photo, roof, g)
    return revise(before, photo, base.first.active(roof, before), g)


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    trial = include_wing_spans == "valley-release"
    before = parent.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="valley-layouts" if trial else include_wing_spans,
        **options,
    )
    if not trial or options.get("lock_eave"):
        return before
    return revise(before, photo, base.first.active(roof, before), g)
