"""Draw a valley between two observed roof stops using the learned endpoint field."""

import json
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from shapely.geometry import LineString, Point, Polygon

from . import valley_branches, valley_review_model, valley_section_verifier
from . import valley_edge_field as field
from . import valley_full_line_guard as baseline
from .direct_valley_inference import receivers, sample
from .direct_valleys import roof_chip
from .valley_branches import probabilities

VERSION = "valley-edge-junction-v36"
CARD = baseline.CARD.with_name(VERSION + ".json")
VERIFIER = CARD.with_name("valley-edge-sections-v36.onnx")
NETWORK, WEIGHTS = CARD.with_suffix(".onnx"), CARD.with_suffix(".npz")
digest = baseline.parent.earlier.digest


def maxima(layer, count, minimum):
    y, x = np.where((layer == maximum_filter(layer, size=5)) & (layer >= minimum))
    keep = np.argsort(-layer[y, x], kind="stable")[:count]
    centers = []
    for i in keep:
        px, py = x[i], y[i]
        ys = np.arange(max(0, py - 1), min(layer.shape[0], py + 2))
        xs = np.arange(max(0, px - 1), min(layer.shape[1], px + 2))
        w = np.maximum(0, layer[np.ix_(ys, xs)] - 0.45 * layer[py, px]) ** 2
        if w.sum():
            centers.append([xs @ w.sum(axis=0) / w.sum(), ys @ w.sum(axis=1) / w.sum()])
    return np.array(centers).reshape(-1, 2) * 2 + 0.5


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def nearest(p, seg):
    if not len(seg):
        return p, np.inf
    delta = seg[:, 1] - seg[:, 0]
    t = np.clip(((p - seg[:, 0]) * delta).sum(1) / np.maximum(1e-8, (delta**2).sum(1)), 0, 1)
    q = seg[:, 0] + t[:, None] * delta
    ds = np.linalg.norm(p - q, axis=1)
    k = ds.argmin()
    return q[k], ds[k]


def rim_segments(poly):
    rings = [np.array(r.coords) for r in (poly.exterior, *poly.interiors)]
    return np.concatenate([np.stack([r[:-1], r[1:]], axis=1) for r in rings])


def optical(chip, gm):
    gray = cv2.cvtColor(chip[:, :, :3], cv2.COLOR_RGB2GRAY)
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:
        return np.empty((0, 2, 2)), np.empty((0, 2))
    seg = raw.reshape(-1, 2, 2)
    delta = seg[:, 1] - seg[:, 0]
    length = np.linalg.norm(delta, axis=1)
    idx = np.flatnonzero((length * gm >= 0.8) & (sample(chip[:, :, 3], seg.mean(1)) > 160))
    idx = idx[np.argsort(-length[idx])[:38]]
    seg, delta, length = seg[idx], delta[idx], length[idx]
    a, b = np.triu_indices(len(seg), 1)
    den = cross(delta[a], delta[b])
    good = abs(den) > 0.43 * length[a] * length[b]
    a, b, den = a[good], b[good], den[good]
    sep = seg[b, 0] - seg[a, 0]
    u, v = cross(sep, delta[b]) / den, cross(sep, delta[a]) / den
    d = np.maximum(abs(u - 0.5) - 0.5, 0) * length[a] * gm
    e = np.maximum(abs(v - 0.5) - 0.5, 0) * length[b] * gm
    # The end of at least one observed seam must actually touch the other.
    tip = np.minimum(abs(abs(u - 0.5) - 0.5) * length[a], abs(abs(v - 0.5) - 0.5) * length[b])
    ok = (d < 0.40) & (e < 0.40) & (tip * gm < 0.60)
    return seg, seg[a[ok], 0] + u[ok, None] * delta[a[ok]]


def stop_nodes(m, poly, gm, graph, apexes, chip):
    rim = rim_segments(poly)
    crests = np.array([q["points"] for q in graph if q["kind"] in ("ridge", "hip")]).reshape(
        -1, 2, 2
    )
    corners = receivers(poly, gm)
    optic, joints = optical(chip, gm)
    simple, reflex, _, _ = valley_branches._outline(poly, gm)
    skeleton = valley_branches._skeleton(simple, np.zeros(2), gm)
    arms = valley_review_model.reflex_arms(skeleton, reflex, gm)
    nodes, types, axes = [], [], []
    inside = poly.buffer(0.031 / gm)

    def node(p, typ, bisector=(0, 0)):
        p = np.asarray(p)
        if not np.isfinite(p).all() or not inside.covers(Point(p)):
            return
        if nodes and np.min(np.linalg.norm(np.asarray(nodes) - p, axis=1)) * gm < 0.18:
            return
        nodes.append(p)
        types.append(typ)
        axes.append(bisector)

    for p, axis in corners[:32]:
        node(nearest(p, rim)[0], 0, axis)
    for p in [*apexes, *crests.reshape(-1, 2)]:
        q, d = nearest(p, rim)
        node(q if d * gm < 0.20 else p, 1)
    for p in arms.reshape(-1, 2):
        q, d = nearest(p, rim)
        node(q if d * gm < 0.2 else p, 8)
    for q in graph:
        if q["kind"] == "valley":
            for p in q["points"]:
                node(p, 9)
    for p in maxima(m[1], 18, 0.055):
        q, d = nearest(p, rim)
        if d * gm <= 1.55:
            node(q, 2)
    for p in [*maxima(m[2], 18, 0.05), *maxima(m[3], 15, 0.16)]:
        q, d = nearest(p, crests)
        if d * gm < 0.85:
            node(q, 3)
        if nearest(p, rim)[1] * gm > 0.28:
            node(p, 4)
    if len(joints):
        uv = (joints - 0.5) / 2
        rank = sample(m[2], uv) + 0.6 * sample(m[3], uv) + 0.3 * sample(m[1], uv)
        for p in joints[np.argsort(-rank)[:16]]:
            q, d = nearest(p, rim)
            node(q if d * gm < 0.35 else p, 5)

    centers = maxima(m[4], 18, 0.04)
    grid = (centers - 0.5) / 2
    v = np.stack([sample(ch, grid) for ch in m], axis=-1)
    votes = field.endpoints(grid, v)
    # Intersect the direction that the network learned with the physical rim or a structural
    # crease. This admits a point midway along a straight eave as well as an inward corner.
    stop_segments = np.concatenate([rim, crests])
    for ab in votes:
        u = ab[1] - ab[0]
        if np.linalg.norm(u) * gm < 0.65:
            continue
        mid = ab.mean(0)
        ds = stop_segments[:, 1] - stop_segments[:, 0]
        den = cross(u, ds)
        safe = np.where(abs(den) < 1e-8, 1, den)
        t = cross(stop_segments[:, 0] - mid, ds) / safe
        b = cross(stop_segments[:, 0] - mid, u) / safe
        for sign, end in ((-1, ab[0]), (1, ab[1])):
            ds_m = abs(t - sign * 0.5) * np.linalg.norm(u) * gm
            live = (abs(den) > 1e-8) & (b >= 0) & (b <= 1) & (t * sign > 0) & (ds_m < 1.65)
            if live.any():
                k = np.where(live, ds_m, np.inf).argmin()
                node(mid + t[k] * u, 6 if k < len(rim) else 3)
            q, d = nearest(end, rim)
            if d * gm < 0.8:
                node(q, 6)
            elif sample(m[2], (end[None] - 0.5) / 2)[0] > 0.12:
                node(end, 7)
    return (
        np.asarray(nodes).reshape(-1, 2),
        np.asarray(types),
        np.asarray(axes).reshape(-1, 2),
        optic,
        arms,
    )


def affinity(lines, seg, gm):
    """Collinear coverage and interior crossings against other visible strokes."""
    if not len(seg):
        return np.zeros((len(lines), 4)), np.full(len(lines), -1)
    delta = lines[:, 1] - lines[:, 0]
    other = seg[:, 1] - seg[:, 0]
    le = np.maximum(np.linalg.norm(delta, axis=1), 1e-6)
    lo = np.maximum(np.linalg.norm(other, axis=1), 1e-6)
    u, v = delta / le[:, None], other / lo[:, None]
    sep = seg[None, :, 0] - lines[:, None, 0]
    cos = u @ v.T
    a = np.einsum("ijk,ik->ij", sep, u)
    b = a + cos * lo
    overlap = np.maximum(
        0, np.minimum(le[:, None], np.maximum(a, b)) - np.maximum(0, np.minimum(a, b))
    )
    dist = abs(cross(sep + (other[None] - delta[:, None]) / 2, u[:, None])) * gm
    angle = np.arccos(np.clip(abs(cos), 0, 1))
    align = (
        overlap / np.minimum(le[:, None], lo) * np.exp(-((dist / 0.48) ** 2) - (angle / 0.22) ** 2)
    )
    best = align.argmax(axis=1)
    den = cross(u[:, None], v[None])
    safe = np.where(abs(den) < 1e-8, 1, den)
    t, k = cross(sep, v[None]) / safe, cross(sep, u[:, None]) / safe
    crossing = (
        (abs(den) > 0.26)
        & (t * gm > 0.55)
        & ((le[:, None] - t) * gm > 0.55)
        & (k * gm > 0.55)
        & ((lo - k) * gm > 0.55)
    ).sum(1)
    ix = np.arange(len(lines))
    return np.stack(
        [align[ix, best], overlap[ix, best] / le, dist[ix, best], crossing], axis=1
    ), best


def bank(chip, poly, gm, graph, apexes, m):
    pts, kinds, axis, optic, arms = stop_nodes(m, poly, gm, graph, apexes, chip)
    i, j = np.triu_indices(len(pts), 1)
    rows = np.stack([pts[i], pts[j]], axis=1)
    length = np.linalg.norm(rows[:, 1] - rows[:, 0], axis=1) * gm
    eligible = (length >= 0.72) & (length <= 25)
    i, j, rows, length = i[eligible], j[eligible], rows[eligible], length[eligible]
    if not len(rows):
        return [], np.empty((0, 0), np.float32)
    delta = rows[:, 1] - rows[:, 0]
    u = delta / (length / gm)[:, None]
    stations = rows[:, :1] + delta[:, None] * np.linspace(0.07, 0.93, 11)[None, :, None]
    uv = (stations - 0.5) / 2
    support = sample(m[0], uv)
    ends = (rows - 0.5) / 2
    ce, ci, cj = [sample(m[k], ends) for k in (1, 2, 3)]
    tip = np.maximum(ce, ci)
    mid = sample(m[4], uv)
    ii = (uv[:, 2::3]).reshape(-1, 2)
    vv = np.stack([sample(c, ii) for c in m], axis=1)
    decoded = field.endpoints(ii, vv).reshape(len(rows), -1, 2, 2)
    error = (
        np.minimum(
            *[np.linalg.norm(decoded - r[:, None], axis=-1).max(2) for r in (rows, rows[:, ::-1])]
        )
        * gm
    )
    bis = np.maximum((axis[i] * u).sum(1), -(axis[j] * u).sum(1))
    optical_support, _ = affinity(rows, optic, gm)
    skeleton_support, _ = affinity(rows, arms, gm)
    val = [q for q in graph if q["kind"] == "valley"]
    sides = [q for q in graph if q["kind"] in ("ridge", "hip")]
    other, _ = affinity(rows, np.array([q["points"] for q in sides]).reshape(-1, 2, 2), gm)
    existing, best = affinity(rows, np.array([q["points"] for q in val]).reshape(-1, 2, 2), gm)
    same = existing[:, 0] > 0.54
    if val:
        matched = np.array([q["points"] for q in val])[best]
        dist = (
            np.minimum(*[np.linalg.norm(r - matched, axis=2).max(1) for r in (rows, rows[:, ::-1])])
            * gm
        )
        old_length = np.linalg.norm(matched[:, 1] - matched[:, 0], axis=1) * gm
    else:
        dist, old_length = np.full(len(rows), 8.0), np.zeros(len(rows))
    legal = (
        (sample(chip[:, :, 3], stations).min(1) > 75)
        & (other[:, 0] < 0.84)
        & (~same | (dist > 0.23))
        & (other[:, 3] <= 1)
    )
    # Approximate admission only. The final shortlist is checked against the exact
    # polygon including holes. Reserve alternatives at each endpoint for the learned ranker.
    pre = (
        0.86 * support.mean(1)
        + 0.34 * support.min(1)
        + 0.45 * mid.max(1)
        + 0.30 * tip.min(1)
        + 0.32 * np.exp(-error.min(1) / 0.65)
        + 0.18 * np.maximum(0, bis)
        + 0.17 * optical_support[:, 0]
        + 0.22 * skeleton_support[:, 0]
        - 0.30 * other[:, 0]
        - 0.16 * other[:, 3]
    )
    ordered = np.flatnonzero(legal)
    ordered = ordered[np.argsort(-pre[ordered], kind="stable")]
    keep = list(ordered[:130])
    keep.extend(
        ordered[(skeleton_support[ordered, 0] > 0.62) & (skeleton_support[ordered, 1] > 0.65)][:30]
    )
    hits = np.zeros(len(pts), int)
    for k in ordered:
        if min(hits[i[k]], hits[j[k]]) < 2:
            keep.append(k)
        hits[[i[k], j[k]]] += 1
    interior = poly.buffer(0.032 / gm)
    keep = np.array([k for k in dict.fromkeys(keep) if interior.covers(LineString(rows[k]))], int)
    if not len(keep):
        return [], np.empty((0, 0), np.float32)
    take = keep
    grey = cv2.GaussianBlur(
        cv2.cvtColor(chip[:, :, :3], cv2.COLOR_RGB2GRAY).astype(float) / 255, (3, 3), 0.8
    )
    normal = np.column_stack([-u[take, 1], u[take, 0]])[:, None, :]
    center = sample(grey, stations[take])
    features = [
        length[take],
        length[take] / (gm * 96),
        pre[take],
        bis[take],
        support[take].mean(1),
        support[take].min(1),
        support[take].max(1),
        mid[take].mean(1),
        mid[take].max(1),
        error[take].min(1),
        error[take].mean(1),
        error[take].mean(1) / length[take],
    ]
    for arr in (ce, ci, cj, tip):
        features.extend([arr[take].min(1), arr[take].max(1)])
    for kind in range(10):
        features.append((kinds[i[take]] == kind).astype(int) + (kinds[j[take]] == kind))
    for band in (0.23, 0.52):
        left = sample(grey, stations[take] + normal * (band / gm))
        right = sample(grey, stations[take] - normal * (band / gm))
        diff = left - right
        peak = (left + right) / 2 - center
        features.extend(
            [np.mean(abs(diff), 1), abs(diff.mean(1)), peak.mean(1), np.mean(abs(peak), 1)]
        )
    for a in (other, optical_support, existing, skeleton_support):
        features.extend(a[take].T)
    features.extend(
        [
            same[take],
            dist[take],
            old_length[take],
            gm * np.ones(len(take)),
            np.full(len(take), poly.area * gm**2),
            np.full(len(take), len(val)),
            np.full(len(take), len(pts)),
            np.full(len(take), poly.area / max(1, poly.convex_hull.area)),
            np.full(len(take), len(poly.exterior.coords)),
            np.full(
                len(take),
                np.mean(m[0][chip[1::2, 1::2, 3] > 0]) if chip[1::2, 1::2, 3].any() else 0,
            ),
            np.full(len(take), np.quantile(m[0], 0.97)),
        ]
    )
    opts = [
        dict(points=rows[k].tolist(), old=val[best[k]]["id"] if same[k] else None) for k in keep
    ]
    for q, k in zip(opts, keep, strict=True):
        # A geometrically similar line may be a shadow next to an already supported valley.
        # Replacement is eligible only when the original run survives along the same axis.
        if q["old"] is not None:
            old = matched[k]
            distance = np.linalg.norm(rows[k, :, None] - old[None, :], axis=2) * gm
            older = old[1] - old[0]
            older /= max(np.linalg.norm(older), 1.0e-8)
            sep = (rows[k] - old[0]) * gm
            proj = np.sort(sep @ older)
            side = np.max(abs(cross(sep, older)))
            retained = max(0, min(old_length[k], proj[1]) - max(0, proj[0])) / max(
                0.01, old_length[k]
            )
            q["preserves"] = bool(
                retained >= 0.92
                and side <= 0.32
                and distance.min() <= 0.38
                and length[k] >= 0.98 * old_length[k]
                and other[k, 3] == 0
            )
        structural = ((kinds[i[k]] == 0 or kinds[j[k]] == 0) and bis[k] > 0.78) or skeleton_support[
            k, 0
        ] > 0.60
        q["anchored"] = bool(structural and other[k, 3] == 0)
        q["crosses"] = bool(other[k, 3] > 0)
    X = np.stack(features, axis=1).astype(np.float32)
    return opts, X


def native_features(chip_x, options, surface, origin, step):
    """Measure the continuous native seam, its two flanks and motion relative to any old valley."""
    if not options:
        return chip_x
    lines = surface.lines
    proposals = []
    for q in options:
        old = q["old"]
        p = np.asarray(q["points"]) * step + origin
        r = dict(points=p.tolist(), old=old, family="replace" if old else "add")
        if old:
            r["previous"] = (lines[old] / surface.g).tolist()
        proposals.append(r)
    optical = surface.features(proposals)
    return np.column_stack([chip_x, optical]).astype(np.float32)


def same_route(a, b, g):
    evidence, _ = affinity(np.array([a]), np.array([b]), g)
    return evidence[0, 0] > 0.44


def choose(options, scores, rules, gm):
    selected = []
    for i in np.argsort(-scores, kind="stable"):
        q = options[i]
        family = "replace" if q["old"] is not None else "add"
        if q.get("crosses") or (family == "replace" and not q.get("preserves", True)):
            continue
        if family == "add" and rules.get("anchored") and not q.get("anchored", False):
            continue
        cutoff = (
            rules.get("paired", rules[family])
            if family == "add" and q.get("paired")
            else rules[family]
        )
        if scores[i] < cutoff:
            continue
        if any(
            (q["old"] is not None and q["old"] == options[j]["old"])
            or same_route(q["points"], options[j]["points"], gm)
            or affinity(np.array([q["points"]]), np.array([options[j]["points"]]), gm)[0][0, 3]
            for j in selected
        ):
            continue
        selected.append(int(i))
        if len(selected) >= rules["limit"]:
            break
    return selected


def apply(graph, roof, g, options):
    selected = []
    used = {q["id"] for q in graph["lines"]}
    surface = SimpleNamespace(graph=graph, g=g, outline=roof)
    face_base = graph
    changes = []
    for q in options:
        old = q["old"]
        ident = old
        if old is None:
            n = 1
            while f"edge-valley-{n}" in used:
                n += 1
            ident = f"edge-valley-{n}"
        row = dict(
            id=ident,
            kind="valley",
            points=q["points"],
            score=round(q["score"], 6),
            source=VERSION,
            faces=[],
        )
        next_base = baseline.parent.movable_faces(surface, [*selected, (q, row)])
        if next_base is None:
            continue
        face_base = next_base
        used.add(ident)
        selected.append((q, row))
        changes.append(
            dict(
                id=ident,
                family="add" if old is None else "replace",
                points=row["points"],
                score=row["score"],
                previous=next((x["points"] for x in graph["lines"] if x["id"] == old), None),
            )
        )
    region = {}
    if selected:
        replacements = {q["old"]: r for q, r in selected if q["old"] is not None}
        lines = [replacements.get(q["id"], q) for q in graph["lines"]] + [
            r for q, r in selected if q["old"] is None
        ]
        region = baseline.parent.field.parent.trial.face_graph(
            face_base, roof, g, lines, [r["points"] for _, r in selected]
        )
    return {
        **graph,
        **region,
        "valleyEdgeChanges": changes,
        "version": VERSION,
        "checkpointSha256": digest(CARD),
    }


def scores(x, w):
    def head(key):
        return probabilities(
            x, {k[len(key) + 1 :]: v for k, v in w.items() if k.startswith(key + "_")}
        )

    if not len(x):
        return np.array([])
    return head("benefit") * (0.55 + 0.45 * head("full"))


@lru_cache(maxsize=1)
def load(card, code, field_code, net, weights, parent, verifier, verifier_code):
    cfg = json.loads(card)
    if (
        cfg["version"],
        cfg["code"],
        cfg["fieldCode"],
        cfg["network"],
        cfg["weights"],
        cfg["parent"],
        cfg["verifier"],
        cfg["verifierCode"],
    ) != (VERSION, code, field_code, net, weights, parent, verifier, verifier_code):
        raise ValueError("Endpoint model registration changed")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return cfg, dict(f)


def registered():
    return load(
        CARD.read_bytes(),
        digest(__file__),
        digest(field.__file__),
        digest(NETWORK),
        digest(WEIGHTS),
        digest(baseline.CARD),
        digest(VERIFIER),
        digest(valley_section_verifier.__file__),
    )


def reviewed_scores(chip, opts, gm, initial, graph, poly):
    """Assign competing drawings to the same physical gutter before choosing the endpoints."""
    if not opts:
        return [], initial
    opts = [dict(q) for q in opts]
    valleys = [q for q in graph if q["kind"] == "valley"]
    p = np.asarray([q["points"] for q in opts], float)
    old = np.asarray([q["points"] for q in valleys], float).reshape(-1, 2, 2)
    check = valley_section_verifier.probabilities(chip, np.concatenate([p, old]), gm, VERIFIER)
    s = check[: len(p)]
    confidence = np.sqrt(initial * s[:, 0]) * (0.65 + 0.35 * s[:, 1])
    # Once a route is visible, a slightly longer alternative can share its detection
    # evidence. Rank its own two ends on the photo before allowing that transfer.
    if len(opts) > 1:
        d = p[:, 1] - p[:, 0]
        length = np.linalg.norm(d, axis=1).clip(0.001)
        axis = d / length[:, None]
        cosine = axis @ axis.T
        offset = p[None, :, 0] - p[:, None, 0]
        along = np.einsum("ijk,ik->ij", offset, axis)
        end = along + cosine * length[None]
        overlap = (
            np.minimum(length[:, None], np.maximum(along, end))
            - np.maximum(0, np.minimum(along, end))
        ).clip(0)
        lateral = abs(cross(p[None].mean(2) - p[:, None].mean(2), axis[:, None])) * gm
        related = (
            (abs(cosine) > np.cos(np.deg2rad(9)))
            & (lateral < 0.29)
            & (overlap > 0.68 * np.minimum(length[:, None], length[None]))
            & (
                np.minimum(length[:, None], length[None])
                > 0.60 * np.maximum(length[:, None], length[None])
            )
        )
        best = np.where(related, confidence[None, :], 0).max(1)
        tip_quality = s[:, 1]
        adjacent_full = np.where(related, tip_quality[None, :], 0).max(1)
        confidence = (0.5 * confidence + 0.5 * best) * (1 - 0.38 * (adjacent_full - tip_quality))
    # Two nearby strokes frequently represent opposite sides of the same dark gutter.
    # Compare on the part actually shared, so two collinear arms meeting end to end can survive.
    if len(old):
        delta = p[:, 1] - p[:, 0]
        older = old[:, 1] - old[:, 0]
        length = np.linalg.norm(delta, axis=1).clip(0.001)
        old_len = np.linalg.norm(older, axis=1).clip(0.001)
        u = delta / length[:, None]
        v = older / old_len[:, None]
        offset = p[:, None, 0] - old[None, :, 0]
        cosine = u @ v.T
        t0 = np.einsum("ijk,jk->ij", offset, v)
        t1 = t0 + cosine * length[:, None]
        lo = np.maximum(0, np.minimum(t0, t1))
        hi = np.minimum(old_len, np.maximum(t0, t1))
        share = (hi - lo).clip(0) / np.minimum(length[:, None], old_len)
        mid = (hi + lo) / 2
        where = (mid - t0) / np.where(abs(cosine) > 0.25, cosine, 1)
        gap = abs(cross(offset + where[:, :, None] * u[:, None], v)) * gm
        distance = np.linalg.norm(p[:, :, None, None] - old[None, None], axis=4)
        near = distance.min(axis=(1, 3)) * gm
        same = (
            (share > 0.58)
            & (abs(cosine) > np.cos(np.deg2rad(22)))
            & (gap < 0.62)
            & ((near < 1.0) | (share > 0.82))
        )
        agreement = np.where(same, share * np.exp(-gap) * abs(cosine), -1)
        for i in np.flatnonzero(same.any(1)):
            k = agreement[i].argmax()
            if opts[i]["old"] is not None and opts[i]["old"] != valleys[k]["id"]:
                opts[i]["crosses"] = True
                continue
            opts[i]["old"] = valleys[k]["id"]
            retained = (hi[i, k] - lo[i, k]) / old_len[k]
            bend = np.max(abs(cross(p[i] - old[k, 0], v[k]))) * gm
            cert = check[len(opts) + k]
            # Moving a closed face wall sideways requires the original divider to remain explainable.
            closed = bool(valleys[k].get("closed") or valleys[k].get("faces"))
            stable = (
                retained >= 0.88
                and gap[i, k] <= 0.40
                and bend <= (0.065 if closed else 0.55)
                and near[i, k] <= 0.70
                and length[i] / old_len[k] >= 0.97
            )
            better = s[i, 1] >= cert[1] + 0.035 or (
                length[i] > 1.07 * old_len[k] and s[i, 0] >= cert[0] - 0.035
            )
            opts[i]["preserves"] = bool(stable and better)
    folds = np.asarray(
        [r["points"] for r in graph if r["kind"] in ("ridge", "hip")], float
    ).reshape(-1, 2, 2)
    corners = receivers(poly, gm)
    if corners and len(folds):
        eaves = np.array([q[0] for q in corners])
        axes = np.array([q[1] for q in corners])
        dr = p[:, 1] - p[:, 0]
        dr /= np.linalg.norm(dr, axis=1, keepdims=True).clip(0.001)
        close = np.linalg.norm(p[:, :, None] - eaves, axis=3) * gm
        facing = np.stack([dr @ axes.T, -dr @ axes.T], axis=1)
        returning = ((close < 0.44) & (facing > 0.84)).any(2)
        gap = np.linalg.norm(p[:, :, None] - folds.reshape(-1, 2), axis=3).min(2) * gm
        for q, yes in zip(opts, (returning & (gap[:, ::-1] < 0.65)).any(1), strict=True):
            q["paired"] = bool(yes)
    return opts, confidence


def compute(im, roof, g, graph, *, compare=False):
    cfg, w = registered()
    chip, origin, step = roof_chip(im, roof, g)

    def local(p):
        return ((np.asarray(p) - origin) / step).tolist()

    poly = Polygon(local(roof.exterior.coords), [local(r.coords) for r in roof.interiors])
    lines = [{**q, "points": local(q["points"])} for q in graph["lines"]]
    opts, x = bank(
        chip,
        poly,
        g * step,
        lines,
        [local(q["point"]) for q in graph["apexes"]],
        field.fields(chip, NETWORK),
    )
    surface = baseline.parent.Surface(im, roof, g, graph)
    x = native_features(x, opts, surface, origin, step)
    opts, confidence = reviewed_scores(chip, opts, g * step, scores(x, w), lines, poly)
    ids = choose(opts, confidence, cfg["rules"], g * step)
    native = [
        {**q, "points": (np.asarray(q["points"]) * step + origin).tolist(), "score": float(s)}
        for q, s in zip(opts, confidence, strict=True)
    ]
    after = apply(graph, roof, g, [native[k] for k in ids])
    return (after, native) if compare else after


def predict(im, roof, g):
    return compute(im, roof, g, baseline.predict(im, roof, g))
