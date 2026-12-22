"""Compare competing destinations for the same roof fold using metric aerial strips."""

import hashlib
import json
from pathlib import Path

import numpy as np
from shapely import covers, distance, linestrings, points

from . import pitch_junction_evidence as previous
from . import roof_line_field as field
from .small_roof_elbows import probabilities

VERSION = "paired-valley-endpoints-v1"
CARD = previous.CARD.with_name(VERSION + ".json")
ROLES = ("valley", "ridge")


def strip_samples(raw, xy, metres):
    """Bilinear sampling, including outside both tips, identical to the training grid."""
    xy = np.asarray(xy, np.float32)
    delta = xy[:, 1] - xy[:, 0]
    length = np.maximum(np.linalg.norm(delta, axis=1), 0.001)
    axis = delta / length[:, None]
    normal = axis[:, ::-1] * np.array([-1, 1], np.float32)
    outer = np.broadcast_to(np.array([0.95, 0.42], np.float32) / metres, (len(xy), 2))
    stations = np.column_stack(
        (
            -outer,
            length[:, None] * np.linspace(0, 1, 13, dtype=np.float32),
            length[:, None] + outer[:, ::-1],
        )
    )
    path = xy[:, :1] + stations[:, :, None] * axis[:, None]
    grid = (
        path[:, :, None]
        + (np.array([-0.56, 0, 0.56], np.float32) / metres)[None, None, :, None]
        * normal[:, None, None]
    )
    image = raw.transpose(1, 2, 0)
    grid = np.clip(grid, 0, np.array(image.shape[1::-1], np.float32) - 1)
    low = np.floor(grid).astype(np.int32)
    high = np.minimum(low + 1, np.array(image.shape[1::-1]) - 1)
    x, y = low[..., 0], low[..., 1]
    xx, yy = high[..., 0], high[..., 1]
    wx, wy = (grid - low).astype(np.float32).transpose(3, 0, 1, 2)[..., None]
    sampled = (1 - wy) * ((1 - wx) * image[y, x] + wx * image[y, xx]) + wy * (
        (1 - wx) * image[yy, x] + wx * image[yy, xx]
    )
    return sampled.astype(np.float32), np.column_stack((length * metres / 12, length / 96)).astype(
        np.float32
    )


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def line_features(net, raw, xy, metres):
    blocks = []
    for group in np.array_split(xy, 1 + len(xy) // 180):
        strip, length = strip_samples(raw, group, metres)
        score = net.run(None, {"strip": strip, "length": length})[0]
        signals = logistic(strip[..., :4])
        centre = signals[:, :, 1]
        ends = centre[:, [2, 14], :2]
        inner = centre[:, 3:14, 2:4]
        flank = signals[:, 3:14, [0, 2], 2:4].mean(2)
        beyond = centre[:, [0, 1, 15, 16], 2:4]
        blocks.append(
            np.column_stack(
                (
                    score,
                    ends.min(1),
                    ends.max(1),
                    inner.mean(1),
                    inner.min(1),
                    (inner - flank).mean(1),
                    beyond.mean(1),
                    inner.std(1),
                )
            )
        )
    return np.concatenate(blocks).astype(np.float32)


def rotations(enc, pixels):
    return [
        np.rot90(field.maps(enc, np.rot90(pixels, k)), -k, axes=(-2, -1)).copy() for k in (0, 2)
    ]


def line_key(points_, g):
    ends = np.rint(np.asarray(points_) * g * 30).astype(int)
    return tuple(sorted(map(tuple, ends)))


def roof_nodes(roof, g):
    concave = []
    simple = roof.simplify(0.23 / g, preserve_topology=True)
    for i, ring in enumerate([simple.exterior, *simple.interiors]):
        p = np.asarray(ring.coords)[:-1]
        v = p - np.roll(p, 1, axis=0)
        w = np.roll(p, -1, axis=0) - p
        # When walking the exterior CCW, a right turn starts a re-entrant roof corner.
        turn = (v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]) / (
            np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1)
        ).clip(0.000001)
        orientation = 1 if ring.is_ccw else -1
        if i:
            orientation *= -1
        concave.extend(p[turn * orientation < -0.32])
    return np.asarray(concave).reshape(-1, 2)


def possible(heat, roof, origin, step, g, lines, review, pool):
    """Existing geometry stays available alongside new endpoint-to-endpoint spans."""
    old = {}

    def remember(q, flag):
        if q["kind"] not in ROLES:
            return
        key = line_key(q["points"], g)
        if key[0] == key[1]:
            return
        if key not in old:
            old[key] = [q["points"], np.zeros(8, np.float32)]
        feat = old[key][1]
        k = ROLES.index(q["kind"])
        feat[flag * 2 + k] = max(feat[flag * 2 + k], q.get("score", 0.5))
        feat[6 + k] = max(feat[6 + k], q.get("initialScore", q.get("score", 0.5)))

    for flag, group in enumerate((lines, review, pool)):
        for q in group:
            remember(q, flag)
    guide = sorted(pool, key=lambda q: -q["score"])
    nodes = field._junctions(heat, roof, origin, step, g * step, [*lines, *review, *guide[:8]])
    if len(nodes) > 1:
        pts = np.array([p for p, _ in nodes[:62]])
        i, j = np.triu_indices(len(pts), 1)
        chip = pts[np.stack((i, j), axis=1)]
        xy = chip * step + origin
        lengths = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1) * g
        ok = (lengths > 0.95) & (lengths < 58)
        xy = xy[ok]
        xy = xy[covers(roof.buffer(0.035 / g), linestrings(xy))]
        for seg in xy:
            key = line_key(seg, g)
            if key not in old:
                old[key] = [seg, np.zeros(8, np.float32)]
    if not old:
        return np.empty((0, 2, 2)), np.empty((0, 8))
    return np.asarray([v[0] for v in old.values()]), np.asarray([v[1] for v in old.values()])


def relative(xy, logits, g):
    """Find each tip's best differently terminating competitor on a similar bearing."""
    seg = np.asarray(xy) * g
    starts = np.concatenate((seg[:, 0], seg[:, 1]))
    ends = np.concatenate((seg[:, 1], seg[:, 0]))
    axes = ends - starts
    lengths = np.maximum(0.001, np.linalg.norm(axes, axis=1))
    angles = np.arctan2(axes[:, 1], axes[:, 0]) * 180 / np.pi % 360
    scores = np.tile(logits, (2, 1))
    advantage = np.full_like(scores, 5)
    for offset in (0, 0.5):
        # Overlapping spatial and angular bins keep the comparison stable near a bin edge.
        keys = np.floor(
            np.column_stack((starts / 0.85 + offset, (angles / 30 + offset) % 12))
        ).astype(int)
        groups = {}
        for i, key in enumerate(map(tuple, keys)):
            groups.setdefault(key, []).append(i)
        for bucket in groups.values():
            if len(bucket) < 2:
                continue
            idx = np.asarray(bucket)
            at = ends[idx]
            far = np.linalg.norm(at[:, None] - at[None, :], axis=-1) > np.maximum(
                0.65, 0.1 * lengths[idx, None]
            )
            for role in range(2):
                competitor = np.where(far, scores[idx, role][None, :], -100).max(1)
                advantage[idx, role] = np.minimum(
                    advantage[idx, role], scores[idx, role] - competitor
                )
    left, right = np.split(np.clip(advantage, -10, 5), 2)
    return np.column_stack((np.minimum(left, right), np.maximum(left, right)))


def observation(enc, pairs, im, views, roof, g, lines, review, pool):
    pixels, origin, step = field.chip(im, roof, g)
    primary = rotations(enc, pixels)
    heat = logistic(np.mean([r[:2] for r in primary], axis=0)).max(0)
    xy, prior = possible(heat, roof, origin, step, g, lines, review, pool)
    if not len(xy):
        return xy, np.empty((0, 0), np.float32)
    local = (xy - origin) / step
    metrics = [line_features(pairs, r, local, step * g) for r in primary]
    mean = np.mean(metrics, axis=0)
    second = previous.independent_view(im, views)
    if second is None:
        other = mean
    else:
        other = line_features(
            pairs, field.maps(enc, field.chip(second, roof, g)[0]), local, step * g
        )
    length = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1) * g
    corners = roof_nodes(roof, g)
    bound = distance(points(xy), roof.boundary) * g
    prior_tips = np.array([p for q in lines for p in q["points"]]).reshape(-1, 2)
    gaps = []
    for nodes in (corners, prior_tips):
        d = (
            np.linalg.norm(xy[:, :, None] - nodes, axis=-1).min(2) * g
            if len(nodes)
            else np.full((len(xy), 2), 50.0)
        )
        gaps.extend([d.min(1), d.max(1)])
    area = roof.area * g * g
    shape = np.tile(
        [
            area,
            roof.length * g,
            len(corners),
            roof.area / max(0.001, roof.convex_hull.area),
            float(second is not None),
        ],
        (len(xy), 1),
    )
    design = np.column_stack(
        (
            prior,
            mean,
            other,
            np.abs(other - mean),
            np.abs(metrics[0][:, :2] - metrics[1][:, :2]),
            relative(xy, (mean[:, :2] + other[:, :2]) * 0.5, g),
            length,
            bound.min(1),
            bound.max(1),
            *gaps,
            shape,
        )
    )
    return xy, design.astype(np.float32)


def scores(x, heads):
    return (
        np.column_stack([probabilities(x, heads[k]) for k in ROLES]) if len(x) else np.empty((0, 2))
    )


def settings():
    card = json.loads(CARD.read_bytes())
    if (
        card["version"] != VERSION
        or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != card["engine"]
        or hashlib.sha256(previous.CARD.read_bytes()).hexdigest() != card["parent"]
    ):
        raise ValueError("Endpoint comparison differs from its registered drawing")
    return (
        field._session(CARD.with_suffix(".onnx"), card["encoder"]),
        field._session(CARD.with_suffix(".pairs.onnx"), card["pairs"]),
        field.segment_heads(CARD.with_suffix(".npz"), card["selector"]),
        card,
    )


def rank(xy, ps, roof, g, lines):
    corners = roof_nodes(roof, g)
    tips = np.array([p for q in lines for p in q["points"]]).reshape(-1, 2)
    support = np.full(len(xy), 100.0)
    if len(corners) and len(tips) and len(xy):
        edge = np.linalg.norm(xy[:, :, None] - corners, axis=-1).min(2) * g
        junction = np.linalg.norm(xy[:, :, None] - tips, axis=-1).min(2) * g
        support = np.maximum(edge, junction[:, ::-1]).min(1)
    rows = []
    for pts, (v, r), gap in zip(xy, ps, support, strict=True):
        coordinates = pts.round(7).tolist()
        for kind, score in zip(ROLES, (v, r), strict=True):
            rows.append(
                dict(
                    points=coordinates,
                    kind=kind,
                    score=round(float(score), 6),
                    family=8,
                    supportM=round(float(gap), 4),
                )
            )
    return sorted(rows, key=lambda q: -q["score"])


def extend(lines, ranked, g, threshold):
    """Replace a short valley only when the straight continuation has a supported termination."""
    if threshold > 1:
        return list(lines)
    current = {(q["kind"], line_key(q["points"], g)): q for q in ranked}
    candidates = [
        q
        for q in ranked
        if q["kind"] == "valley" and q["score"] >= threshold and q["supportM"] <= 1.3
    ]
    result = list(lines)
    for i, line in enumerate(lines):
        if line["kind"] != "valley":
            continue
        p = np.asarray(line["points"]) * g
        v = p[1] - p[0]
        length = np.linalg.norm(v)
        incumbent = current.get(("valley", line_key(line["points"], g)), {})
        for q in candidates:
            if q["score"] < incumbent.get("score", 0) + 0.035:
                continue
            other = np.asarray(q["points"]) * g
            u = other[1] - other[0]
            proposed = np.linalg.norm(u)
            if (
                not length + 0.45 < proposed < length + min(4.0, 0.65 * length)
                or abs(v @ u) < length * proposed * 0.96
            ):
                continue
            dist = np.linalg.norm(p - (other if v @ u >= 0 else other[::-1]), axis=1)
            if dist.min() > 0.72 or dist.max() < 0.55:
                continue
            if not field.select([q], {"valley": threshold}, g, prior=result[:i] + result[i + 1 :]):
                continue
            result[i] = {**line, **q, "source": VERSION, "previousPoints": line["points"]}
            break
    return result


def drawing(lines, old_review, ranked, g, policy, *, review=False):
    indexed = {(q["kind"], line_key(q["points"], g)): q["score"] for q in ranked}
    kept = [
        q
        for q in lines
        if q["kind"] != "valley"
        or indexed.get(("valley", line_key(q["points"], g)), 1) >= policy["keep"]
    ]
    new = field.select(
        [
            q
            for q in ranked
            if q["kind"] == "valley"
            and q["score"] >= policy["add"]
            and q["supportM"] <= policy["supportM"]
        ],
        {"valley": policy["add"]},
        g,
        prior=kept,
    )
    automatic = extend(kept + new, ranked, g, policy.get("extension", 1.000001))
    if not review:
        return automatic, []
    return automatic, shortlist(
        automatic,
        old_review,
        ranked,
        g,
        policy["review"],
        policy.get("priorBonus", 0.0),
        policy.get("ridgeFloor", 0.0),
    )


def shortlist(automatic, old_review, ranked, g, floor, bonus, ridge_floor=0.0):
    if floor == "prior":
        accepted = field.select(old_review, {k: 0.0 for k in ROLES}, g, prior=automatic)
        return [{**q, "reviewOnly": True} for q in accepted[:2]]
    old = {(q["kind"], line_key(q["points"], g)) for q in old_review}

    def priority(q):
        return q["score"] + (bonus if (q["kind"], line_key(q["points"], g)) in old else 0)

    # Previous suggestions compete for the same two review slots.
    options = (
        sorted((q for q in ranked if q["score"] >= floor), key=priority, reverse=True)
        if bonus
        else [q for q in ranked if q["score"] >= floor]
    )
    if ridge_floor == "prior":
        keep = [q for q in old_review if q["kind"] == "ridge"]
        accepted = field.select(keep, {"ridge": 0.0}, g, prior=automatic)
        options = [q for q in options if q["kind"] == "valley"]
        selected = accepted + field.select(
            options, {"valley": floor}, g, prior=automatic + accepted
        )
    else:
        selected = field.select(
            options, {"valley": floor, "ridge": max(ridge_floor, floor)}, g, prior=automatic
        )
    return [{**q, "reviewOnly": True} for q in selected[:2]]


def predict(image, views, roof, g, lines, suggestions, pool, *, review=False, audit=None):
    enc, pairs, heads, card = settings()
    xy, x = observation(enc, pairs, image, views, roof, g, lines, suggestions, pool)
    ranked = rank(xy, scores(x, heads), roof, g, lines)
    if audit is not None:
        audit.extend(ranked)
    return drawing(lines, suggestions, ranked, g, card["policy"], review=review)
