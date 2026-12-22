"""Draw distinct valley branches from local aerial detections and earlier skipped proposals."""

import json
from functools import lru_cache

import cv2
import numpy as np
from shapely.geometry import LineString

from . import missing_valley_field as field
from . import valley_edge_coverage as previous
from . import valley_section_verifier as sections
from .direct_valley_inference import sample
from .roof_wing_release import face_graph

edge = previous.first
VERSION = "missing-valleys-v37"
CARD = previous.CARD.with_name(VERSION + ".json")
NETWORK = CARD.with_name("missing-valley-field-v37.onnx")
WEIGHTS = CARD.with_suffix(".npz")
KINDS = ("centre", "seam", "optical", "skeleton", "earlier")


def pairwise(a, b, g):
    """Collinear overlap and the offset on the shared part. Touching endpoints may meet."""
    a, b = [np.asarray(v).reshape(-1, 2, 2) for v in (a, b)]
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), bool)
    d = np.diff(a, axis=1)[:, 0]
    e = np.diff(b, axis=1)[:, 0]
    la = np.linalg.norm(d, axis=1).clip(0.001)
    lb = np.linalg.norm(e, axis=1).clip(0.001)
    u = d / la[:, None]
    v = e / lb[:, None]
    delta = a[:, None, 0] - b[None, :, 0]
    cos = u @ v.T
    x = np.einsum("ijk,jk->ij", delta, v)
    end = x + cos * la[:, None]
    low = np.maximum(0, np.minimum(x, end))
    high = np.minimum(lb[None], np.maximum(x, end))
    share = (high - low).clip(0) / np.minimum(la[:, None], lb[None])
    mid = ((high + low) / 2 - x) / np.where(abs(cos) > 0.1, cos, 1)
    gap = abs(edge.cross(delta + mid[:, :, None] * u[:, None], v[None])) * g
    return (abs(cos) > np.cos(np.deg2rad(16))) & (share > 0.55) & (gap < 0.50)


def native_options(chips, origins, step, heads, roof, g, base, earlier):
    evidence = []
    for chip, start, h in zip(chips, origins, heads, strict=True):
        for ab, p, k in field.proposals(h, chip[:, :, 3]):
            evidence.append((ab * step + start, p, k))
    # Preserve spatial diversity on large roofs before creating endpoint alternatives.
    evidence.sort(key=lambda q: -q[1])
    seen = set()
    distinct = []
    for ab, score, k in evidence:
        key = tuple(np.rint(np.sort(ab, axis=0).flatten() * g / 0.25).astype(int))
        # Use a direction bit as two opposite diagonals can share the same bounding box.
        ident = (key, bool(np.prod(ab[1] - ab[0]) > 0))
        if ident not in seen:
            seen.add(ident)
            distinct.append((ab, score, k))
        if len(distinct) >= 105:
            break
    rim = edge.rim_segments(roof)
    floors = np.array([q["points"] for q in base["lines"]], float).reshape(-1, 2, 2)
    ats = [q["point"] for q in base["apexes"]]
    simple, reflex, _, _ = edge.valley_branches._outline(roof, g)
    skel = edge.valley_review_model.reflex_arms(
        edge.valley_branches._skeleton(simple, np.zeros(2), g), reflex, g
    )
    optical = []
    junction = []
    for img, start in zip(chips, origins, strict=True):
        segments, nodes = edge.optical(img, field.GSD)
        optical.extend(segments * step + start)
        junction.extend(nodes * step + start)
    candidates = distinct + [(p, 0.0, 2) for p in optical] + [(p, 0.0, 3) for p in skel]
    stops = np.array([*ats, *floors.reshape(-1, 2), *reflex, *junction], float).reshape(-1, 2)
    walls = np.concatenate([rim, floors])
    inside = roof.buffer(0.025 / g)
    result = []
    types = []
    snapped = []
    unique = set()

    def store(ab, k, snap):
        if not np.isfinite(ab).all():
            return
        length = np.linalg.norm(ab[1] - ab[0]) * g
        if not 0.82 <= length <= 26:
            return
        key = sorted(map(tuple, np.rint(ab * g / 0.12).astype(int)))
        tag = (key[0], key[1])
        if tag in unique:
            return
        line = LineString(ab)
        if not inside.covers(line):
            cut = roof.intersection(line)
            if (
                cut.geom_type != "LineString"
                or cut.is_empty
                or cut.length < 0.65 * line.length
                or cut.length * g < 0.82
            ):
                return
            ab = np.asarray(cut.coords)[[0, -1]]
        unique.add(tag)
        result.append(ab)
        types.append(k)
        snapped.append(snap)

    for ab, _, kind in candidates:
        store(ab, kind, 0)
        opts = []
        for tip in ab:
            wall, d = edge.nearest(tip, walls)
            end = wall if d * g < 0.60 else tip
            if len(stops):
                ds = np.linalg.norm(stops - tip, axis=1) * g
                j = np.argmin(ds)
                if ds[j] < 0.84 and ds[j] < d * g + 0.40:
                    end = stops[j]
            opts.append(end)
        alt = np.array(opts)
        shift = np.linalg.norm(ab - alt, axis=1) * g
        if max(shift) > 0.09:
            store(alt, kind, 1)
            if min(shift) > 0.20 and kind < 2:
                store(np.array([ab[0], alt[1]]), kind, 1)
                store(np.array([alt[0], ab[1]]), kind, 1)
    for ab in earlier:
        store(np.array(ab, float), 4, 0)
    return (
        np.array(result).reshape(-1, 2, 2),
        np.array(types, int),
        np.array(snapped, bool),
        rim,
        reflex,
    )


def visual_samples(lines, h, grade, chip):
    """Read the proposed centre, line support, direction and slopes on both roof faces."""
    delta = lines[:, 1] - lines[:, 0]
    leng = np.linalg.norm(delta, axis=1).clip(0.01)
    u = delta / leng[:, None]
    v = np.stack([-u[:, 1], u[:, 0]], axis=1)
    bins = np.rint(np.arctan2(u[:, 1], u[:, 0]) / field.ANGLE).astype(int) % field.BINS
    cen = lines.mean(1)
    p = lines[:, :1] + delta[:, None] * np.linspace(0.10, 0.90, 9)[None, :, None]
    uv = (p - 0.5) / 2
    out = []
    for label in (0, 1):
        all_bins = np.stack([sample(b[label], uv) for b in h], 1)
        idx = np.arange(len(lines))
        z = all_bins[idx, bins]
        near = np.maximum(
            all_bins[idx, (bins + 1) % field.BINS], all_bins[idx, (bins - 1) % field.BINS]
        )
        out.extend(
            [
                z[:, 4],
                z.mean(1),
                z.min(1),
                z.max(1),
                near[:, 4],
                near.mean(1),
                all_bins.max(1).mean(1),
            ]
        )
    reg = np.stack([np.stack([sample(b[c], uv[:, 4]) for c in range(6)], 1) for b in h], 1)
    predicted = field.lines_at(reg[np.arange(len(lines)), bins], uv[:, 4], bins)
    dist = (
        np.minimum(*[np.linalg.norm(predicted - q, axis=2).max(1) for q in (lines, lines[:, ::-1])])
        * field.GSD
    )
    out.extend([dist, np.linalg.norm(predicted.mean(1) - cen, axis=1) * field.GSD])
    gray = cv2.cvtColor(chip[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    for band in (0.50, 1.05, 1.75):
        plus = p + v[:, None] * (band / field.GSD)
        minus = p - v[:, None] * (band / field.GSD)
        grad = [
            np.stack([sample(f, (points - 0.5) / 2) for f in grade], axis=2)
            for points in (plus, minus)
        ]
        # The surface rises away from a concave crease. Its uphill components
        # along the crease should agree, even when one face is appreciably steeper.
        a = (grad[0] * v[:, None]).sum(2)
        b = -(grad[1] * v[:, None]).sum(2)
        rise = a + b
        agree = abs(((grad[0] - grad[1]) * u[:, None]).sum(2))
        diff = sample(gray, plus) - sample(gray, minus)
        out.extend(
            [
                rise.mean(1),
                np.quantile(rise, 0.20, axis=1),
                np.minimum(a, b).mean(1),
                agree.mean(1),
                abs(diff.mean(1)),
                abs(diff).mean(1),
            ]
        )
    border = np.minimum(np.min(lines, axis=(1, 2)), field.SIDE - 1 - np.max(lines, axis=(1, 2)))
    out.append(border * field.GSD)
    return np.stack(out, axis=1)


def features(photo, roof, g, base, earlier):
    blocks = list(field.windows(photo, roof, g))
    if not blocks:
        return [], np.empty((0, 0), np.float32)
    chips = np.stack([r[0] for r in blocks])
    origins = np.stack([r[1] for r in blocks])
    step = blocks[0][2]
    heads, slopes = field.infer(chips, NETWORK)
    p, k, snap, rim, corners = native_options(chips, origins, step, heads, roof, g, base, earlier)
    if not len(p):
        return [], np.empty((0, 0), np.float32)
    valleys = np.array([q["points"] for q in base["lines"] if q["kind"] == "valley"]).reshape(
        -1, 2, 2
    )
    folds = np.array([q["points"] for q in base["lines"] if q["kind"] != "valley"]).reshape(
        -1, 2, 2
    )
    fixed = np.concatenate([valleys, folds])
    same = pairwise(p, fixed, g).any(1)
    align, _ = edge.affinity(p, fixed, g)
    eligible = ~same & (align[:, 3] == 0)
    p, k, snap = p[eligible], k[eligible], snap[eligible]
    if not len(p):
        return [], np.empty((0, 0), np.float32)
    center = origins + (field.SIDE - 1) / 2 * step
    chosen = np.linalg.norm(p.mean(1)[:, None] - center[None], axis=2).argmin(1)
    vis = np.empty((len(p), 35), np.float32)
    for j in np.unique(chosen):
        select = chosen == j
        vis[select] = visual_samples((p[select] - origins[j]) / step, heads[j], slopes[j], chips[j])
    whole, orig, sz = edge.roof_chip(photo, roof, g)
    verify = sections.probabilities(whole, (p - orig) / sz, g * sz, edge.VERIFIER)
    lengths = np.linalg.norm(p[:, 1] - p[:, 0], axis=1) * g
    x = [
        lengths,
        np.log1p(roof.area * g * g) * np.ones(len(p)),
        np.full(len(p), len(corners)),
        snap,
        *[(k == i) for i in range(len(KINDS))],
    ]
    for surfaces in (rim, folds, valleys):
        near = np.array([[edge.nearest(v, surfaces)[1] * g for v in q] for q in p]).clip(0, 12)
        x.extend([near.min(1), near.max(1)])
    for nodes in (corners, folds.reshape(-1, 2)):
        tips = (
            np.linalg.norm(p[:, :, None] - nodes[None, None], axis=3).min(2) * g
            if len(nodes)
            else np.full((len(p), 2), 12)
        )
        x.extend([tips.min(1).clip(0, 12), tips.max(1).clip(0, 12)])
    # Companions on a different heading can share a dormer junction. Exclude
    # multiple proposals for the same straight crease from the evidence.
    u = (p[:, 1] - p[:, 0]) / (lengths / g)[:, None]
    valid = abs(u @ u.T) < np.cos(np.deg2rad(32))
    gap = (
        np.minimum.reduce(
            [np.linalg.norm(p[:, None, i] - p[None, :, j], axis=2) for i in (0, 1) for j in (0, 1)]
        )
        * g
    )
    support = vis[:, 1] * 0.5 + vis[:, 8] * 0.5
    x.extend([np.where(valid & (gap < r), support[None, :], 0).max(1) for r in (0.48, 1.05)])
    xx = np.column_stack([*x, vis, verify]).astype(np.float32)
    if not np.isfinite(xx).all():
        raise ValueError("Nonfinite branch evidence")
    opts = [dict(points=ab.tolist(), source=KINDS[key]) for ab, key in zip(p, k, strict=True)]
    return opts, xx


def confidence(x, weights):
    if not len(x):
        return np.empty(0)

    def head(name):
        return edge.probabilities(
            x, {k[len(name) + 1 :]: v for k, v in weights.items() if k.startswith(name + "_")}
        )

    return head("branch") * (0.72 + 0.28 * head("length"))


def select(options, scores, g, threshold, limit=6):
    selected = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < threshold:
            break
        p = np.array([options[i]["points"]])
        if selected:
            others = np.array([options[j]["points"] for j in selected])
            if pairwise(p, others, g).any() or edge.affinity(p, others, g)[0][0, 3]:
                continue
        selected.append(int(i))
        if len(selected) >= limit:
            break
    return selected


@lru_cache(maxsize=1)
def load(raw, model, field_code, network, weights, ancestor):
    cfg = json.loads(raw)
    if (
        cfg["version"],
        cfg["model"],
        cfg["fieldCode"],
        cfg["network"],
        cfg["weights"],
        cfg["parent"],
    ) != (VERSION, model, field_code, network, weights, ancestor):
        raise ValueError("New-branch checkpoint or parent changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return cfg, dict(f)


def registered():
    previous.registered()
    return load(
        CARD.read_bytes(),
        *[edge.digest(p) for p in (__file__, field.__file__, NETWORK, WEIGHTS, previous.CARD)],
    )


def apply(graph, roof, g, options, scores, selected):
    changes = []
    used = {q["id"] for q in graph["lines"]}
    for i in selected:
        q = options[i]
        n = len(changes) + 1
        while "detected-valley-" + str(n) in used:
            n += 1
        ident = "detected-valley-" + str(n)
        used.add(ident)
        changes.append(
            dict(
                id=ident,
                points=q["points"],
                evidence=q["source"],
                score=round(float(scores[i]), 6),
                family="add",
            )
        )
    layer = dict(graph)
    if changes:
        extra = [
            dict(
                id=q["id"],
                points=q["points"],
                kind="valley",
                source=VERSION,
                score=q["score"],
                faces=[],
            )
            for q in changes
        ]
        layer.update(
            face_graph(graph, roof, g, [*graph["lines"], *extra], [q["points"] for q in changes])
        )
    return {
        **layer,
        "version": VERSION,
        "checkpointSha256": edge.digest(CARD),
        "missingValleyChanges": changes,
    }


def compute(photo, roof, g, graph, earlier, *, compare=False):
    cfg, weights = registered()
    opts, x = features(photo, roof, g, graph, earlier)
    scores = confidence(x, weights)
    chosen = select(opts, scores, g, cfg["threshold"], cfg["limit"])
    layer = apply(graph, roof, g, opts, scores, chosen)
    if compare:
        return layer, [{**q, "score": round(float(s), 7)} for q, s in zip(opts, scores, strict=True)]
    return layer


def predict(photo, roof, g):
    base, old = previous.compute(
        photo, roof, g, edge.baseline.predict(photo, roof, g), compare=True
    )
    return compute(photo, roof, g, base, [q["points"] for q in old])
