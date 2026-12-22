"""Locate connected interior parapets on roofs with low photographic relief."""

import hashlib
import json
from functools import cache
from pathlib import Path
from threading import local

import cv2
import numpy as np
from shapely.geometry import LineString

from . import roof_aerial_terraces as parent
from .roof_local_terraces import predict_head

_worker = local()
VERSION = "interior-terrace-rims-v1"
CARD = Path(__file__).parent / "data/fold-model" / (VERSION + ".json")


def family_scores(views):
    from . import roof_terrace_weights as family

    _, weights = family.registered()
    rows = [(r.features(), r.relief_features()) for r in views]
    rows = [(x, y) for x, y in rows if x is not None and y is not None]
    if not rows:
        return np.zeros(4)
    x, y = zip(*rows, strict=True)
    return np.r_[
        family.probabilities("family", np.stack(x), weights).mean(0),
        family.probabilities("relief", np.stack(y), weights)[:, 1].mean(),
    ]


def eligible(graph):
    return (
        graph.get("terraceModel", {}).get("evidence") == "aerial"
        and not any(
            graph.get(k)
            for k in (
                "heightSource",
                "manual_template",
                "geometry_reviewed",
                "roof_line_edits",
                "singlePlaneModel",
                "singlePlaneReview",
                "roofAttachments",
                "notchedSurfaceModel",
                "terraceRimReview",
                "terraceRimModel",
                "apexes",
            )
        )
        and not graph["terraceModel"].get("singleSurface")
        and graph.get("roof_geometry_source") != "reviewer-template"
        and all(v.get("source") == "pitched layout for review" for v in graph.get("lines", []))
        and not graph.get("visibleSeams")
    )


def axis_basis(reader):
    c, s = np.cos(reader.axis), np.sin(reader.axis)
    return np.array([[c, s], [-s, c]])


def eave_shift(r, basis):
    """Estimate displacement in this capture from the outer eave alone."""
    edges = r.edges
    delta = np.diff(edges, axis=1)[:, 0]
    length = np.linalg.norm(delta, axis=1)
    offsets = np.arange(-1.2, 1.21, 0.15)
    shift = []
    for axis in basis:
        tangent = basis[1] if np.all(axis == basis[0]) else basis[0]
        idx = (abs(delta @ tangent) > 0.97 * length) & (length * r.g > 2.0)
        if not idx.any():
            shift.append(0.0)
            continue
        p = edges[idx]
        d = delta[idx] / length[idx, None]
        # The same positive translation has opposite profile sign on opposing eaves.
        sign = (d[:, ::-1] * [-1, 1]) @ axis
        vals = r.sample(r.gray, p, offsets, 25)
        grads = np.abs(vals[:, :, 2:] - vals[:, :, :-2])
        strength = np.quantile(grads, 0.55, axis=1)
        strength = np.where(sign[:, None] > 0, strength, strength[:, ::-1])
        strength = np.minimum(2, strength / (8 + np.quantile(strength, 0.6, axis=1)[:, None]))
        evidence = np.average(strength, axis=0, weights=np.sqrt(length[idx]))
        score = evidence - 0.15 * np.abs(offsets[1:-1])
        shift.append(float(offsets[1:-1][np.argmax(score)]) if np.ptp(evidence) > 0.22 else 0.0)
    return np.asarray(shift) @ basis / r.g


def contour_sides(r):
    """Follow both sides of roof-cap strips and boundaries of larger material patches."""
    pix = r.rgb
    use = r.distance > 0.20
    if use.sum() < 25:
        return []
    gray = cv2.GaussianBlur(r.gray, (0, 0), max(0.6, 0.15 / r.g))
    lab = cv2.cvtColor(cv2.GaussianBlur(pix, (0, 0), max(0.6, 0.20 / r.g)), cv2.COLOR_RGB2LAB)
    light = gray.astype(np.float32)
    high = light - cv2.GaussianBlur(light, (0, 0), max(1, 0.65 / r.g))
    masks = [(high > z, 0) for z in (8, 18)]
    for channel, qs in (
        (gray, (12, 30, 52, 72, 88)),
        (lab[:, :, 1], (28, 70)),
        (lab[:, :, 2], (28, 70)),
    ):
        if np.ptp(np.percentile(channel[use], [5, 95])) < 6:
            continue
        for cut in np.unique(np.percentile(channel[use], qs).astype(int)):
            masks.append((channel > cut, 1))
    basis = axis_basis(r)
    result = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for mask, mode in masks:
        # Contours come from full RGB, including the area just outside the footprint.
        # The supplied eave is used only to constrain the finished sides.
        clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(clean, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = abs(cv2.contourArea(contour)) * r.g**2
            if not 2.4 <= area < r.roof.area * r.g * r.g * 0.97:
                continue
            ring = cv2.approxPolyDP(contour, 0.34 / r.g, True)[:, 0].astype(float)
            if not 3 <= len(ring) <= 42:
                continue
            axes = ring @ basis.T
            nxt = np.roll(axes, -1, axis=0)
            ds = nxt - axes
            dim = np.argmax(abs(ds), axis=1)
            perp = 1 - dim
            i = np.arange(len(ds))
            lengths = np.linalg.norm(ds, axis=1) * r.g
            aligned = (abs(ds[i, perp]) < 0.22 * abs(ds[i, dim])) & (lengths > 0.65)
            axis_share = (aligned * lengths).sum() / max(lengths.sum(), 1e-6)
            if axis_share < 0.45:
                continue
            # Average the two end coordinates of a side. At a right-angle turn, both sides
            # share the same vertex even when the cap is blurred or a few pixels wide.
            pos = (axes[i, perp] + nxt[i, perp]) * 0.5
            corners = axes.copy()
            for j in i:
                k = (j - 1) % len(i)
                if aligned[j]:
                    corners[j, perp[j]] = pos[j]
                if aligned[k] and dim[k] != dim[j]:
                    corners[j, perp[k]] = pos[k]
            corners = corners @ basis
            for j in np.flatnonzero(aligned & (lengths >= 1.6)):
                k = (j + 1) % len(i)
                h = j - 1
                turns = int(aligned[h] and dim[h] != dim[j]) + int(aligned[k] and dim[k] != dim[j])
                result.append(
                    (
                        corners[[j, k]],
                        [
                            1 + mode,
                            turns,
                            axis_share,
                            area / (r.roof.area * r.g**2),
                            min(lengths[h], lengths[k]),
                            len(i),
                        ],
                    )
                )
    return result


def native_sides(r):
    """Connect an image run to nearby orthogonal runs, even well inside an outside eave."""
    basis = axis_basis(r)
    lines = r.segments @ basis.T * r.g
    d = np.diff(lines, axis=1)[:, 0]
    out = []
    for dim in (0, 1):
        other = 1 - dim
        parallel = (abs(d[:, other]) <= 0.18 * abs(d[:, dim])) & (abs(d[:, dim]) >= 1.65)
        perpendicular = (abs(d[:, dim]) <= 0.22 * abs(d[:, other])) & (abs(d[:, other]) >= 1.0)
        p = lines[parallel]
        ortho = lines[perpendicular]
        for line in p:
            lo, hi = sorted(line[:, dim])
            pos = np.mean(line[:, other])
            cross = ortho[
                (ortho[:, :, other].min(1) - 0.60 <= pos)
                & (ortho[:, :, other].max(1) + 0.60 >= pos)
            ]
            terminals = cross[:, :, dim].mean(1)
            for snap in (False, True):
                a, b = lo, hi
                na = terminals[abs(terminals - a) < 0.85]
                nb = terminals[abs(terminals - b) < 0.85]
                if snap:
                    if not len(na) and not len(nb):
                        continue
                    if len(na):
                        a = na[np.argmin(abs(na - a))]
                    if len(nb):
                        b = nb[np.argmin(abs(nb - b))]
                if b - a < 1.6:
                    continue
                pts = np.empty((2, 2))
                pts[:, dim] = [a, b]
                pts[:, other] = pos
                out.append(
                    (pts @ basis / r.g, [0, int(len(na) > 0) + int(len(nb) > 0), 1, 0, 0, 0])
                )
    return out


def propose(views, roof, g):
    grouped = {}

    def add(path, context):
        # Remove orientation ambiguity in the within-line and neighbourhood features.
        if tuple(path[0]) > tuple(path[1]):
            path = path[::-1]
        key = tuple(np.rint(path.ravel() * g / 0.30).astype(int))
        prior = grouped.get(key)
        if prior is None or (context[1], context[2], context[3]) > (
            prior[1][1],
            prior[1][2],
            prior[1][3],
        ):
            grouped[key] = (path, context)

    for v in views:
        shift = eave_shift(v, axis_basis(v))
        for p, info in [*contour_sides(v), *native_sides(v)]:
            add(p / v.scale + v.origin, [*info, 0.0])
            if np.linalg.norm(shift) * v.g > 0.32:
                add((p - shift) / v.scale + v.origin, [*info, float(np.linalg.norm(shift) * v.g)])
    if not grouped:
        return np.empty((0, 2, 2)), np.empty((0, 7))
    p = np.array([s[0] for s in grouped.values()])
    c = np.array([s[1] for s in grouped.values()])
    v = views[0]
    q = (p - v.origin) * v.scale
    distance = v.sample(v.distance, q, [-0.48, 0, 0.48], 13)
    inside = (distance[:, :, 1] > 0.28).mean(1)
    two = (distance.min(2) > 0.15).mean(1)
    bounds = roof.buffer(0.0002 / g)
    candidates = np.flatnonzero((inside >= 0.76) & (two >= 0.64))
    keep = [i for i in candidates if bounds.covers(LineString(p[i]))]
    return p[keep], c[keep]


def neighbourhood(r, p):
    q = (p - r.origin) * r.scale
    seg = r.segments
    if not len(seg):
        return np.zeros((len(p), 12))
    d = q[:, 1] - q[:, 0]
    size = np.linalg.norm(d, axis=1)
    u = d / np.maximum(size[:, None], 1.0e-7)
    n = u[:, ::-1] * [-1, 1]
    sd = seg[:, 1] - seg[:, 0]
    sl = np.linalg.norm(sd, axis=1)
    su = sd / np.maximum(sl[:, None], 1.0e-7)
    parallel = abs(u @ su.T) > 0.966
    perpendicular = abs(u @ su.T) < 0.23
    # Project image runs onto each proposed segment and measure their visible coverage.
    delta = seg[None] - q[:, None, :1]
    along = (delta * u[:, None, None]).sum(3) * r.g
    across = (delta * n[:, None, None]).sum(3) * r.g
    offset = abs(across.mean(2))
    length = size * r.g
    lo = along.min(2)
    hi = along.max(2)
    overlap = (np.minimum(hi, length[:, None]) - np.maximum(lo, 0)).clip(0) / length[:, None]
    features = []
    for width in (0.28, 0.60, 1.15):
        support = parallel & (offset < width)
        features.extend(
            [np.max(overlap * support, axis=1), np.minimum(2, (overlap * support).sum(1))]
        )
    lateral = (across.min(2) <= 0.45) & (across.max(2) >= -0.45) & perpendicular
    position = along.mean(2)
    for dist in (0.55, 1.10):
        corners = np.stack(
            [
                np.max(np.where(lateral & (abs(position - mark) < dist), sl[None] * r.g, 0), axis=1)
                for mark in (0, length[:, None])
            ],
            axis=1,
        )
        features.extend([np.log1p(corners.min(1)), np.log1p(corners.max(1))])
    features.extend(
        [
            np.log1p(np.sum(lateral & (position > 1) & (position < length[:, None] - 1), axis=1)),
            np.max(np.where(parallel & (offset > 0.6) & (offset < 2.2), overlap, 0), axis=1),
        ]
    )
    return np.column_stack(features)


def observations(views, roof, g, form=None):
    form = family_scores(views) if form is None else form
    paths, context = propose(views, roof, g)
    if not len(paths):
        return paths, None, None
    # Chunk image sampling to keep the per-roof cost bounded for large buildings.
    base = []
    extra = []
    for start in range(0, len(paths), 128):
        p = paths[start : start + 128]
        s = np.where(context[start : start + len(p), 1] == 2, 1, 0)
        x = parent.describe(views, p, s)
        surround = np.stack([neighbourhood(v, p) for v in views])
        base.append(x)
        extra.append(
            np.column_stack(
                [
                    x,
                    context[start : start + len(p)],
                    surround.min(0),
                    surround.max(0),
                    np.tile(np.r_[form, len(views), np.log1p(roof.area * g * g)], (len(p), 1)),
                ]
            )
        )
    return paths, np.vstack(base), np.vstack(extra).astype(np.float32)


def combine_weights(changes, parent_weights):
    weights = dict(changes)
    indices = changes["span_leaves"]
    delta = changes["span_delta"]
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or indices.shape != delta.shape
        or (indices < 0).any()
        or (indices >= len(parent_weights["span_value"])).any()
        or len(np.unique(indices)) != len(indices)
        or (parent_weights["span_feature"][indices] >= 0).any()
        or not np.isfinite(delta).all()
        or (abs(delta) > 0.12000001).any()
    ):
        raise ValueError("Invalid terrace span weight edit")
    weights.update({k: v for k, v in parent_weights.items() if k.startswith("span_")})
    weights["span_value"] = parent_weights["span_value"].copy()
    weights["span_value"][indices] += delta
    return weights


def scores(x, width, weights, mode):
    native = predict_head(x, weights, "rim")
    if mode == "native":
        return native
    span = predict_head(x[:, :width], weights, "span")
    return native**0.72 * span**0.28


def overlapping(path, others, band=0.72):
    """Detect the opposite lip of the same wall and nested proposals in the same span."""
    if not len(others):
        return False
    other = np.asarray(others).reshape(-1, 2, 2)
    d = path[1] - path[0]
    size = np.linalg.norm(d)
    if size < 1e-7:
        return True
    u = d / size
    delta = other - path[0]
    along = delta @ u
    cross = delta @ (u[::-1] * [-1, 1])
    v = other[:, 1] - other[:, 0]
    lens = np.linalg.norm(v, axis=1)
    cover = np.minimum(size, along.max(1)) - np.maximum(0, along.min(1))
    return bool(
        np.any(
            (abs(v @ u) > 0.98 * lens)
            & (abs(cross).max(1) < band)
            & (cover > 0.58 * np.minimum(lens, size))
        )
    )


def suppressed_order(paths, scores, existing, occupied, band=0.72, limit=14):
    # Paths here are in metres. Prefer one supported full span for each parapet.
    chosen = []
    seen = list(existing) + list(occupied)
    for i in np.argsort(-scores, kind="stable"):
        if overlapping(paths[i], seen, band):
            continue
        chosen.append(int(i))
        seen.append(paths[i])
        if len(chosen) >= limit:
            break
    return chosen


def evidence_scores(x, width, weights, mode):
    """Compare the field and photographed spans on a common candidate set."""
    optical = scores(x[:, :87], width, weights, "edited")
    if mode == "native":
        return np.where(x[:, -4] == 0, optical, -1.0)
    learned = predict_head(x, weights, "selector")
    if mode == "field":
        return learned
    if mode == "joint-native":
        return np.where(x[:, -4] == 0, optical**0.65 * learned**0.35, -1.0)
    if mode == "joint":
        return optical**0.50 * learned**0.50
    if mode == "corroborated":
        return optical**0.73 * learned**0.27
    raise ValueError("Unknown interior rim score")


def suitable(form):
    return form[0] >= 0.26 and form[3] >= 0.45 and form[2] < 0.55


@cache
def registered():
    card = json.loads(CARD.read_bytes())
    base, original = parent.registered()
    if card["version"] != VERSION or card["parentWeights"] != base["weightsSha256"]:
        raise ValueError("The terrace span parent checkpoint changed")
    path = CARD.with_name(f"{VERSION}.{card['weightsSha256'][:12]}.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["weightsSha256"]:
        raise ValueError("Interior terrace weights changed")
    with np.load(path, allow_pickle=False) as pack:
        weights = combine_weights(dict(pack), original)
    return card, weights


@cache
def field_bytes():
    card, _ = registered()
    data = CARD.with_name(f"{VERSION}.{card['fieldSha256'][:12]}.onnx").read_bytes()
    if hashlib.sha256(data).hexdigest() != card["fieldSha256"]:
        raise ValueError("Interior terrace image checkpoint changed")
    return data


def network():
    # OpenCV mutates a Net during forward(). Use a separate instance per inference thread.
    if not hasattr(_worker, "net"):
        _worker.net = cv2.dnn.readNetFromONNX(np.frombuffer(field_bytes(), dtype=np.uint8))
    return _worker.net


def observations_for_graph(graph, views, roof, g):
    if not eligible(graph):
        return None
    card, _ = registered()
    form = family_scores(views)
    if not suitable(form) or form[0] < card["policy"]["low"]:
        return None
    from . import roof_terrace_field as field

    p, x, width = field.proposals(network(), views, roof, g, form)
    return (p, x, width) if len(p) else None


def apply(graph, family, roof, g, parts, *, edited=True, review_only=False):
    if parts is None:
        return graph
    from .roof_local_terraces import add_boundaries

    card, weights = registered()
    if not edited:
        weights = {**weights, "span_value": parent.registered()[1]["span_value"]}
    p, x, width = parts
    rule = card["policy"]
    p, score = scored_geometry(p, x, width, roof, g, weights, rule)
    proposed = np.flatnonzero(score >= rule["cut"])
    if not len(proposed):
        return graph
    old = np.asarray([q["points"] for q in graph.get("terraceSteps", [])]).reshape(-1, 2, 2) * g
    lines = np.asarray([q["points"] for q in graph.get("lines", [])]).reshape(-1, 2, 2) * g
    indices = suppressed_order(
        p[proposed] * g, score[proposed], old, lines, rule["band"], rule["cap"]
    )
    if not indices:
        return graph
    extra = [
        dict(
            id=f"interior-rim-{j + 1}",
            kind="terrace-step",
            points=p[i].round(6).tolist(),
            score=round(float(score[i]), 4),
            boundaryState="open",
            source="aerial terrace rim",
        )
        for j, i in enumerate(proposed[indices])
    ]
    if review_only or (card.get("requireExistingStep") and not len(old)):
        # A first possible step is useful for review, but it cannot subdivide a one-face roof.
        return {**graph, "terraceRimReview": [{**q, "boundaryState": "review"} for q in extra]}
    result = add_boundaries(graph, family, roof, g, extra)
    result["faceAudit"]["openTerraceSteps"] = sum(
        q.get("boundaryState") == "open" for q in result["terraceSteps"]
    )
    result["terraceRimModel"] = dict(
        version=VERSION,
        weightsSha256=card["weightsSha256"],
        fieldSha256=card["fieldSha256"],
        editedSpanWeights=edited,
        requiresExistingStep=bool(card.get("requireExistingStep")),
        evidence="aerial",
    )
    return result


def scored_geometry(p, x, width, roof, g, weights, rule):
    if rule["mode"] != "aligned":
        return p, evidence_scores(x, width, weights, rule["mode"])
    from . import roof_terrace_alignment as alignment

    adjusted, near = alignment.adjustments(
        p * g, x, np.asarray(roof.exterior.coords)[:-1] * g, weights
    )
    inside = alignment.inside(adjusted, roof, g)
    base = evidence_scores(x, width, weights, "joint")
    share = rule["nearShare"]
    return np.where(inside[:, None, None], adjusted / g, p), near**share * base ** (1.0 - share)


def for_review(photo, roof, g, graph, optics):
    """Show experimental rims in the explicit review layer while retaining the accepted graph."""
    if not eligible(graph):
        return graph
    from .roof_form_router import step_readers
    from .roof_terrace_evidence import RoofImage

    views = step_readers(RoofImage(photo, roof, g), photo, roof, g, optics)
    return apply(
        graph,
        graph.get("roofForm", {}).get("family", "unresolved"),
        roof,
        g,
        observations_for_graph(graph, views, roof, g),
        review_only=True,
    )
