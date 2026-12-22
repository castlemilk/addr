"""Locate valley branches where a smaller pitched roof enters the main roof."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, split

from . import intersecting_pitch_valleys as pitches
from . import wing_valley_field
from .intersecting_pitch_evidence import corners, cross, units
from .roof_segment_model import face_data
from .roof_shape_model import estimates
from .roof_wing_channel_geometry import key_for

VERSION = "wing-valley-spans-v1"
MODEL = Path(__file__).parent / "data/fold-model" / VERSION
EMPTY = np.empty((0, 2, 2))


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    path = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]
    ):
        raise ValueError("The wing-valley weights differ from the release")
    with np.load(path, allow_pickle=False) as archive:
        return card, dict(archive)


@cache
def field_models():
    from .roof_line_field import _session

    card, _ = registered()
    blend = MODEL.with_name(MODEL.name + "-fusion.npz")
    if hashlib.sha256(blend.read_bytes()).hexdigest() != card["fusion"]:
        raise ValueError("Unregistered wing junction selector")
    with np.load(blend, allow_pickle=False) as archive:
        return _session(MODEL.with_suffix(".onnx"), card["field"]), dict(archive)


def unique(paths, resolution):
    keys = np.rint(paths / resolution).astype(int)
    flip = (keys[:, 0, 0] > keys[:, 1, 0]) | (
        (keys[:, 0, 0] == keys[:, 1, 0]) & (keys[:, 0, 1] > keys[:, 1, 1])
    )
    keys[flip] = keys[flip, ::-1]
    return np.sort(np.unique(keys.reshape(-1, 4), axis=0, return_index=True)[1])


def image_edges(view, g):
    # Smoothing at the width of several roof tiles exposes creases broken up by tile texture.
    wide = cv2.GaussianBlur(view.gray, (0, 0), max(0.8, 0.27 / view.g))
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(wide)[0]
    segments = view.segments
    if detected is not None:
        raw = detected.reshape(-1, 2, 2)
        inside = (view.sample(view.distance, raw, [0], 7)[:, :, 0] > 0.15).mean(1)
        segments = np.concatenate([raw[inside > 0.65], segments])
    p = (segments / view.scale + view.origin) * g
    length = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    order = np.argsort(-length, kind="stable")
    p = p[order[length[order] >= 0.78]]
    return p[unique(p, 0.28)[:100]]


def cross_spans(seams, rim):
    """Extend an imaged seam to the actual meeting with an eave or another visible crease."""
    if not len(seams):
        return EMPTY
    ends = np.concatenate([rim, seams])
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    axis = units(ends[:, 1] - ends[:, 0])
    u = units(seams[:, 1] - seams[:, 0])
    size = np.linalg.norm(seams[:, 1] - seams[:, 0], axis=1)
    diff = ends[None, :, 0] - seams[:, None, 0]
    denom = cross(u[:, None], axis)
    stable = abs(denom) > 0.28
    safe = np.where(stable, denom, 1)
    along = cross(diff, axis) / safe
    trans = cross(diff, u[:, None]) / safe
    crossable = stable & (trans >= -0.55) & (trans <= lengths + 0.55)
    # A long straight eave can receive the outlet anywhere along its side.
    is_rim = np.arange(len(ends)) < len(rim)
    crossable &= ~is_rim | ((trans >= -0.012) & (trans <= lengths + 0.012))
    extension = np.minimum(2.1, 0.45 * size + 0.35)
    result = [seams]
    options = []
    for centre in (np.zeros(len(size)), size):
        gap = abs(along - centre[:, None])
        valid = crossable & (gap < extension[:, None])
        priority = np.where(valid, gap / (1 + 1.4 * is_rim + 0.06 * lengths.clip(0, 9)), np.inf)
        best = np.argsort(priority, axis=1, kind="stable")[:, :3]
        d = np.take_along_axis(along, best, axis=1)
        ok = np.take_along_axis(valid, best, axis=1)
        options.append(np.column_stack((centre, np.where(ok, d, np.nan))))
    a, b = options
    i, j, k = np.where((b[:, None] - a[:, :, None]) >= 0.78)
    result.append(seams[i, :1] + np.stack([a[i, j], b[i, k]], axis=1)[:, :, None] * u[i, None])
    return np.concatenate(result)


def opposite_branches(seams):
    """Reflect a visible wing flank about a crest at their common geometric intersection."""
    if len(seams) < 2:
        return EMPTY
    u = units(seams[:, 1] - seams[:, 0])
    size = np.linalg.norm(seams[:, 1] - seams[:, 0], axis=1)
    i, j = np.triu_indices(len(seams), 1)
    dot = (u[i] * u[j]).sum(1)
    keep = (abs(dot) > 0.40) & (abs(dot) < 0.91)
    i, j, dot = i[keep], j[keep], dot[keep]
    delta = seams[j, 0] - seams[i, 0]
    den = cross(u[i], u[j])
    di, dj = cross(delta, u[j]) / den, cross(delta, u[i]) / den
    gap = np.maximum(np.minimum(abs(di), abs(di - size[i])), np.minimum(abs(dj), abs(dj - size[j])))
    use = (gap < 0.85) & (size[i] > 1.25) & (size[j] > 1.25)
    i, j, di, dj, dot, gap = [a[use] for a in (i, j, di, dj, dot, gap)]
    tip = seams[i, 0] + di[:, None] * u[i]
    pairs = []
    for flank, crest, at in ((i, j, di), (j, i, dj)):
        travel = np.where(at < size[flank] / 2, size[flank] - at, -at)
        vector = (2 * dot[:, None] * u[crest] - u[flank]) * travel[:, None]
        # A ridge lies between the two flanks and must extend forward into the smaller pitch.
        far = seams[crest].mean(1) - tip
        facing = (far * (u[flank] * travel[:, None])).sum(1) > 0
        idx = np.flatnonzero(facing & (abs(travel) >= 1.15))
        weight = abs(travel[idx]).clip(0, 8) / (0.30 + gap[idx])
        idx = idx[np.argsort(-weight, kind="stable")[:65]]
        pairs.append(np.stack([tip[idx], tip[idx] + vector[idx]], axis=1))
    return np.concatenate(pairs)


def ray_stops(tips, rays, rim, crossing):
    targets = np.concatenate([rim, crossing])
    lengths = np.linalg.norm(targets[:, 1] - targets[:, 0], axis=1)
    axis = units(targets[:, 1] - targets[:, 0])
    delta = targets[None, :, 0] - tips[:, None]
    den = cross(rays[:, None], axis)
    safe = np.where(abs(den) > 0.30, den, 1)
    out = cross(delta, axis) / safe
    trans = cross(delta, rays[:, None]) / safe
    valid = (abs(den) > 0.30) & (out >= 0.78) & (out <= 19) & (trans >= 0) & (trans <= lengths)
    # Stop on the first outer boundary. Interior creases may intercept the branch before it.
    eave = np.where(valid[:, : len(rim)], out[:, : len(rim)], np.inf).min(1)
    choices = [eave]
    if len(crossing):
        interior = np.where(
            valid[:, len(rim) :] & (out[:, len(rim) :] < eave[:, None] - 0.3),
            out[:, len(rim) :],
            np.inf,
        )
        best = np.argsort(interior, axis=1, kind="stable")[:, :2]
        choices.extend(np.take_along_axis(interior, best, axis=1).T)
    travel = np.stack(choices, axis=1)
    i, j = np.where(np.isfinite(travel))
    return np.stack([tips[i], tips[i] + travel[i, j, None] * rays[i]], axis=1)


def crest_fans(shape, seams, rim, prior):
    """Intersect a gable's oblique flanks with the actual eave or intervening crease."""
    rim_vector = rim[:, 1] - rim[:, 0]
    rim_angle = np.arctan2(rim_vector[:, 1], rim_vector[:, 0])
    axis = np.angle(np.sum(np.linalg.norm(rim_vector, axis=1) * np.exp(4j * rim_angle))) / 4
    d = seams[:, 1] - seams[:, 0]
    rectilinear = abs(np.sin(2 * (np.arctan2(d[:, 1], d[:, 0]) - axis))) < 0.63
    axes = np.concatenate([prior, seams[rectilinear][:32]])
    pts, bi, inward, _ = corners(shape)
    out = []
    angles = np.deg2rad([34, 40, 45, 50, 56, -34, -40, -45, -50, -56])
    if len(axes):
        tips = axes.reshape(-1, 2)
        direction = units((axes[:, ::-1] - axes).reshape(-1, 2))
        perp = direction[:, ::-1] * [-1, 1]
        rays = (
            direction[:, None] * np.cos(angles)[None, :, None]
            + perp[:, None] * np.sin(angles)[None, :, None]
        )
        out.append(
            ray_stops(np.repeat(tips, len(angles), axis=0), rays.reshape(-1, 2), rim, seams[:40])
        )
    if inward.any():
        tip, direction = pts[inward], bi[inward]
        rot = np.deg2rad([-12, -6, 0, 6, 12])
        rays = (
            direction[:, None] * np.cos(rot)[None, :, None]
            + (direction[:, ::-1] * [-1, 1])[:, None] * np.sin(rot)[None, :, None]
        )
        out.append(
            ray_stops(
                np.repeat(tip, len(rot), axis=0),
                rays.reshape(-1, 2),
                rim,
                np.concatenate([prior, seams[:48]]),
            )
        )
    return np.concatenate(out) if out else EMPTY


def scene_geometry(roof, g, views):
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    rim = np.concatenate(
        [
            np.stack([np.asarray(r.coords[:-1]), np.asarray(r.coords[1:])], 1)
            for r in (shape.exterior, *shape.interiors)
        ]
    )
    optical = [image_edges(v, g) for v in views]
    return shape, rim, optical


def returning_eaves(roof, g, prior):
    """Pixel-space pitch junctions start at an outer re-entrant corner.

    Courtyards stop the rays but are not eave anchors. The scene engine also
    proposes free-standing crests, so restrict this interface to the returns.
    """
    shape, rim, _ = scene_geometry(roof, g, ())
    shell = Polygon(shape.exterior)
    points, _, reflex, _ = corners(shell)
    if not reflex.any():
        return EMPTY.copy(), np.empty(0, dtype=int)
    crests = np.asarray(
        [q["points"] for q in prior if q["kind"] == "ridge" and len(q["points"]) == 2],
        dtype=float,
    ).reshape(-1, 2, 2)
    paths = crest_fans(shell, EMPTY, rim, crests * g)
    anchors = np.linalg.norm(paths[:, :1] - points[reflex], axis=2).min(axis=1)
    paths = paths[(anchors < 1e-8) & covers(shape.buffer(0.0005), linestrings(paths))]
    xy = paths[unique(paths, 0.24)] / g
    # Family 5 is the inward ray in pitch_junction_spans.options.
    return xy, np.full(len(xy), 5, dtype=int)


def candidates(scene, crests=EMPTY, prior=None):
    """Accept either a metric scene or the (pixel outline, metres/pixel, prior) call."""
    if prior is not None:
        return returning_eaves(scene, crests, prior)
    shape, rim, captures = scene
    packs = []
    for edges in captures:
        packs.append(cross_spans(edges, rim))
        mirrored = opposite_branches(edges)
        if len(mirrored):
            # The opposite side can fall on a different eave or end at a different distance.
            packs.extend([mirrored, cross_spans(mirrored, np.concatenate([rim, edges]))])
        packs.append(crest_fans(shape, edges, rim, crests))
    paths = np.concatenate(packs) if packs else EMPTY
    length = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    paths = paths[(length >= 0.78) & (length <= 24)]
    paths = paths[unique(paths, 0.24)]
    return paths[covers(shape.buffer(0.0005), linestrings(paths))]


def ray_support(starts, direction, span, edges):
    if not len(edges):
        return np.zeros(len(starts))
    eu = units(edges[:, 1] - edges[:, 0])
    delta = edges[None] - starts[:, None, None]
    along = np.einsum("nepi,ni->nep", delta, direction)
    off = abs(cross(delta, direction[:, None, None]))
    share = (np.minimum(span[:, None], along.max(2)) - np.maximum(0, along.min(2))).clip(0)
    angular = abs(direction @ eu.T)
    return (np.exp(-2.5 * off.mean(2) - 16 * (1 - angular)) * share / span[:, None]).max(1)


def describe(view, paths, edges, g):
    pixel = (paths / g - view.origin) * view.scale
    p = view.sample(view.gray, pixel, [-0.85, -0.43, -0.16, 0, 0.16, 0.43, 0.85], 15)
    cols = []
    for flank in range(3):
        left, right, centre = p[:, :, flank], p[:, :, -1 - flank], p[:, :, 3]
        difference = left - right
        trough = np.minimum(left, right) - centre
        cols.extend(
            [
                abs(difference.mean(1)),
                abs(np.sign(difference).mean(1)),
                abs(difference).mean(1),
                np.quantile(trough, 0.25, axis=1),
                np.median(trough, axis=1),
                trough.mean(1),
                centre.std(1),
            ]
        )
    u = units(paths[:, 1] - paths[:, 0])
    n = u[:, ::-1] * [-1, 1]
    size = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
    span = np.minimum(size, 8.5)
    along = ray_support(paths[:, 0], u, size, edges)
    cols.append(along)
    hypotheses = []
    for end, sign in ((0, 1), (1, -1)):
        tip = paths[:, end]
        for side in (-1, 1):
            ridge = units(sign * u + side * n)
            crest = ray_support(tip, ridge, span * 0.72, edges)
            mate = ray_support(tip, side * n, span, edges)
            hypotheses.append(np.column_stack([crest, mate, np.minimum(crest, mate), crest * mate]))
    h = np.stack(hypotheses)
    cols.extend(h.max(0).T)
    cols.append(np.maximum(h[0, :, 3], h[1, :, 3]) + np.maximum(h[2, :, 3], h[3, :, 3]))
    # Fractional patches see the small triangular face and the main pitch in the same coordinate frame.
    grids = []
    for end, sign in ((0, 1), (1, -1)):
        for side in (-1, 1):
            longitudinal = np.array([-0.18, 0.12, 0.35, 0.63, 0.90, 1.12])
            lateral = np.array([-0.33, -0.12, 0.07, 0.23, 0.43, 0.65, 0.9])
            xy = paths[:, end, None, None] + span[:, None, None, None] * (
                sign * u[:, None, None] * longitudinal[None, :, None, None]
                + side * n[:, None, None] * lateral[None, None, :, None]
            )
            pos = ((xy / g - view.origin) * view.scale).astype("f4").reshape(len(paths), -1, 2)
            values = cv2.remap(
                view.gray, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            ).astype("f4")
            grids.append(values - values.mean(1, keepdims=True))
    ix = h[:, :, 0] + h[:, :, 1] + h[:, :, 2]
    cols.extend(np.asarray(grids)[ix.argmax(0), np.arange(len(paths))].T)
    dist = view.sample(view.distance, pixel, [0], 7)[:, :, 0]
    cols.extend([dist[:, [0, -1]].min(1), dist[:, [0, -1]].max(1), dist[:, 3]])
    return np.column_stack(cols)


def features(scene, views, paths, g):
    shape, rim, edges = scene
    result = []
    for i in range(0, len(paths), 160):
        q = paths[i : i + 160]
        size = np.linalg.norm(q[:, 1] - q[:, 0], axis=1)
        angle = np.arctan2(*(q[:, 1] - q[:, 0])[:, ::-1].T)
        corner_gap = np.linalg.norm(q[:, :, None] - rim[:, 0], axis=3).min(2)
        data = np.stack([describe(v, q, e, g) for v, e in zip(views, edges, strict=True)])
        result.append(
            np.column_stack(
                [
                    size,
                    abs(np.sin(2 * (angle - views[0].axis))),
                    np.full(len(q), shape.area / shape.convex_hull.area),
                    corner_gap.min(1),
                    corner_gap.max(1),
                    data.mean(0),
                    data.min(0),
                ]
            )
        )
    return np.concatenate(result).astype("f4")


def rank(scores):
    return (0.58 * scores[:, 0] + 0.34 * scores[:, 1] + 0.08 * scores[:, 3]) * (1 - scores[:, 2])


def wing_peers(paths, scores):
    """Independently supported arms can share one head, with comparable but unequal lengths."""
    n = len(paths)
    best, mate = np.zeros(n), np.full(n, -1, dtype=int)
    ix = np.argsort(-scores, kind="stable")[:220]
    p = paths[ix]
    # Search among different directions. Multiple choices along one line are not a second arm.
    d = p[:, 1] - p[:, 0]
    size, u = np.linalg.norm(d, axis=1), units(d)
    joint = np.linalg.norm(p[:, None, :, None] - p[None, :, None], axis=4).reshape(
        len(p), len(p), 4
    )
    which = joint.argmin(2)
    b = joint.min(2)
    angle = (u @ u.T) * np.where((which == 1) | (which == 2), -1, 1)
    ratio = np.minimum(size[:, None], size) / np.maximum(size[:, None], size)
    ok = (angle > -0.90) & (angle < 0.50) & (b <= 0.43) & (ratio >= 0.46)
    agreement = np.where(ok, np.exp(-2 * b) * np.sqrt(ratio) * scores[ix][None, :], 0)
    chosen = agreement.argmax(1)
    best[ix] = agreement[np.arange(len(ix)), chosen]
    mate[ix] = np.where(best[ix] > 0, ix[chosen], -1)
    return best, mate


def protected(line):
    return bool(
        line.get("source") in ("human", "reviewer")
        or line.get("heightSource")
        or line.get("inferredFromJunctions")
        or line.get("junctionOnDrawnCrest")
        or line.get("inferredUnderCanopy")
        or line.get("nativeEvidence")
    )


def active_outline(graph, roof, g):
    if (
        not 0.025 <= g <= 0.45
        or not roof.is_valid
        or not 15 <= roof.area * g * g <= 2500
        or graph.get("wingValleySpans")
        or graph.get("heightSource")
        or graph.get("roof_line_edits")
        or graph.get("geometry_reviewed")
        or graph.get("terraceModel", {}).get("heightSource")
        or graph.get("source") not in (None, "aerial")
        or graph.get("singlePlaneModel")
        or graph.get("singlePlaneReview")
        or graph.get("roofAttachments")
        or graph.get("roofForm", {}).get("family") == "low-slope"
        or any(
            q.get("source") in ("reviewer", "human") or q.get("heightSource")
            for q in graph["lines"]
        )
    ):
        return None
    marked = graph.get("eaveKeypoints", {})
    return Polygon(marked["ring"], marked.get("holes", [])) if marked.get("applied") else roof


def observe(graph, roof, g, views, weights, session=None):
    outline = active_outline(graph, roof, g)
    if outline is None or not views:
        return None
    if graph.get("eaveKeypoints", {}).get("applied"):
        views = [v.with_outline(outline) for v in views]
    scene = scene_geometry(outline, g, views)
    crests = (
        np.array(
            [q["points"] for q in graph["lines"] if q["kind"] == "ridge" and len(q["points"]) == 2],
            float,
        ).reshape(-1, 2, 2)
        * g
    )
    paths = candidates(scene, crests)
    readers = []
    if session is not None:
        readers = [wing_valley_field.photograph(session, v, g) for v in views]
        extra = [wing_valley_field.proposals(r, scene[0], scene[1], crests) for r in readers]
        paths = np.concatenate([paths, *extra])
        paths = paths[unique(paths, 0.16)]
    previous = [q for q in graph["lines"] if q["kind"] == "valley" and len(q["points"]) == 2]
    current = np.array([q["points"] for q in previous], float).reshape(-1, 2, 2) * g
    if not len(paths):
        return None
    all_paths = np.concatenate([paths, current])
    data = features(scene, views, all_paths, g)
    scores = estimates(data, weights)
    if readers:
        mapped = np.stack([wing_valley_field.features(r, all_paths) for r in readers])
        regional = np.mean(
            [[np.quantile(f[0], 0.97), np.max(f[0]), np.mean(f[0] > 0.2)] for f, _, _ in readers],
            axis=0,
        )
        scores = np.column_stack(
            [
                scores,
                data[:, :5],
                mapped.mean(0),
                mapped.min(0),
                np.tile(regional, (len(all_paths), 1)),
                wing_valley_field.drainage_geometry(all_paths, scene[0], graph, g),
            ]
        ).astype("f4")
    return outline, paths, [q["id"] for q in previous], scores


def choose(inputs, g, fusion=None):
    outline, paths, previous, scores = inputs
    if fusion is None:
        quality = rank(scores)
    else:
        matched, ends = estimates(scores, fusion).T
        quality = 0.73 * matched + 0.27 * ends
    prior = quality[len(paths) :]
    individual = quality[: len(paths)]
    support, mates = wing_peers(paths, individual)
    total = individual + 0.28 * np.minimum(individual, support)
    order = np.argsort(-total, kind="stable")
    # Keep the best alternative on each physical crease. Preserve its independently scored mate.
    selected = []
    for i in order[:260]:
        if len(selected) >= 24:
            break
        if selected and pitches.same_branch(paths[i], paths[selected], tolerance=0.34).any():
            continue
        selected.append(i)
    entries = []
    for i in selected:
        j = mates[i]
        entries.append(
            dict(
                points=(paths[i] / g).tolist(),
                score=float(total[i]),
                solo=float(individual[i]),
                mate=(paths[j] / g).tolist() if j >= 0 else None,
                pairScore=float(min(individual[i], support[i])),
                junctionEvidence=bool(
                    fusion is not None
                    and scores[i, 17] >= 0.10
                    and (support[i] > 0.08 or scores[i, 44] < 0.85)
                ),
            )
        )
    return (
        outline,
        paths,
        entries,
        dict(zip(previous, prior.tolist(), strict=True)),
    )


def prepare(graph, roof, g, views, weights, session=None, fusion=None):
    inputs = observe(graph, roof, g, views, weights, session)
    return None if inputs is None else choose(inputs, g, fusion)


def offers(image, views, roof, g, prior):
    """Supply the pitch-junction viewer with review-only valley suggestions.

    The current detector has its own registered weights and score scale. Do
    not feed those scores to a legacy automatic addition or replacement head.
    """
    from . import pitch_junction_evidence as junctions
    from .roof_terrace_evidence import RoofImage

    policy = json.loads(junctions.CARD.read_bytes())
    if policy["wingFloor"] <= 1 or policy["swapThreshold"] <= 1:
        raise ValueError("Automatic pitch-junction edits need their original valley detector")
    graph = {"lines": [{**q, "id": q.get("id", f"prior-{i}")} for i, q in enumerate(prior)]}
    if active_outline(graph, roof, g) is None:
        return []
    other = junctions.independent_view(image, views)
    readers = [RoofImage(image, roof, g)]
    if other is not None:
        readers.append(RoofImage(other, roof, g))
    card, weights = registered()
    session, fusion = field_models()
    proposal = prepare(graph, roof, g, readers, weights, session, fusion)
    if proposal is None:
        return []
    threshold = card["policy"]["single" if other is None else "multiple"]["add"]
    allowed = roof.buffer(0.0005 / g)
    return [
        dict(
            kind="valley",
            points=q["points"],
            score=float(q["solo"]),
            source=VERSION,
            reviewOnly=True,
        )
        for q in proposal[2]
        if q["score"] >= threshold
        and 0 <= q["solo"] <= 1
        and allowed.covers(LineString(q["points"]))
    ]


def insert_pair(graph, a, b, roof, g, scores):
    """Cut a two-arm return in one operation when its shared apex lies inside a face."""
    from .roof_form_router import envelope_ok

    i, j = np.unravel_index(np.linalg.norm(a[:, None] - b, axis=2).argmin(), (2, 2))
    centre = (a[i] + b[j]) / 2
    arms = np.stack([np.stack([centre, a[1 - i]]), np.stack([centre, b[1 - j]])])
    if np.linalg.norm(a[i] - b[j]) * g > 0.43 or any(
        pitches.conflicts(p, graph["lines"], g)
        or not roof.buffer(0.0005 / g).covers(LineString(p))
        or pitches.same_branch(
            p * g, [np.array(q["points"])[[0, -1]] * g for q in graph["lines"]]
        ).any()
        for p in arms
    ):
        return None
    rows = [
        dict(
            id="wing-valley-" + key_for(p),
            kind="valley",
            points=p.round(6).tolist(),
            source="aerial wing valley",
            score=round(float(s), 4),
        )
        for p, s in zip(arms, scores, strict=True)
    ]
    if graph.get("faceAudit", {}).get("status") == "needs review":
        result = {**graph, "lines": [*graph["lines"], *rows], "status": "partial_trace"}
        return result if envelope_ok(result, roof, g) else None
    for f in graph.get("roofFaces", []):
        cell = Polygon(f["ring"], f.get("holes", []))
        outlets = [Point(p[1]) for p in arms]
        if (
            not cell.contains(Point(centre))
            or max(cell.boundary.distance(q) for q in outlets) * g > 0.32
        ):
            continue
        outer = np.array([nearest_points(cell.boundary, q)[0].coords[0] for q in outlets])
        axes = units(outer - centre)
        cutter = LineString(
            [outer[0] + 0.003 / g * axes[0], centre, outer[1] + 0.003 / g * axes[1]]
        )
        children = sorted(split(cell, cutter).geoms, key=lambda c: -c.area)
        if len(children) != 2 or children[1].area * g * g < 0.48:
            continue
        names = [f["id"], f["id"] + "/wing-" + key_for(arms)]
        beds = [c.boundary.buffer(0.025 / g) for c in children]

        def remap(span, parent=f["id"], beds=beds, names=names):
            if parent not in span.get("faces", []):
                return span
            side = next(
                (k for k, bed in enumerate(beds) if bed.covers(LineString(span["points"]))), None
            )
            if side is None:
                return None
            return {**span, "faces": [names[side] if x == parent else x for x in span["faces"]]}

        peers = []
        for row in [*graph["lines"], *graph.get("visibleSeams", [])]:
            spans = [remap(s) for s in row.get("faceSpans", [row])]
            if any(s is None for s in spans):
                break
            peers.append({**row, "faceSpans": spans} if "faceSpans" in row else spans[0])
        else:
            faces = [p for p in graph["roofFaces"] if p["id"] != f["id"]]
            faces.extend(
                {**f, **face_data(c, k, g), "id": names[k], "slopeDeg": None}
                for k, c in enumerate(children)
            )
            lines = [
                {**q, "points": np.stack([centre, o]).round(6).tolist(), "faces": names}
                for q, o in zip(rows, outer, strict=True)
            ]
            k = len(graph["lines"])
            result = {
                **graph,
                "lines": [*peers[:k], *lines],
                "visibleSeams": peers[k:],
                "roofFaces": faces,
            }
            if envelope_ok(result, roof, g):
                return result
    return None


def open_face(graph, path, roof, g, score):
    """Keep a photographed valley with one known outlet while its adjoining face is incomplete."""
    edge = LineString(path)
    ends = [Point(p) for p in path]
    existing = [np.array(q["points"])[[0, -1]] * g for q in graph["lines"]]
    if (
        pitches.conflicts(path, graph["lines"], g)
        or pitches.same_branch(path * g, existing).any()
        or not roof.buffer(0.0005 / g).covers(edge)
    ):
        return None
    for face in graph["roofFaces"]:
        cell = Polygon(face["ring"], face.get("holes", []))
        if not cell.buffer(0.06 / g).covers(edge):
            continue
        near, far = sorted(cell.boundary.distance(p) * g for p in ends)
        if (
            near > 0.28
            or far < 0.45
            or cell.boundary.distance(edge.interpolate(0.5, normalized=True)) * g < 0.30
        ):
            continue
        # Keep the surveyed/certified areas intact. This is an aerial proposal in one
        # existing face; no additional face or pitch is certified by this open branch.
        line = dict(
            id="wing-valley-" + key_for(path),
            kind="valley",
            source="aerial wing valley",
            points=path.round(6).tolist(),
            openInFace=face["id"],
            score=round(float(score), 4),
        )
        return {
            **graph,
            "lines": [*graph["lines"], line],
            "status": "partial_trace",
            "roofFaces": [
                {**f, "subdivisionPending": True} if f["id"] == face["id"] else f
                for f in graph["roofFaces"]
            ],
            "faceAudit": {
                **graph.get("faceAudit", {}),
                "status": "needs review",
                "openFolds": graph.get("faceAudit", {}).get("openFolds", 0) + 1,
            },
        }
    return None


def draw(graph, roof, g, entries, prior, policy, weight_hash=None):
    from .roof_form_router import envelope_ok

    result = graph
    changes = []
    # A weak, unconnected valley on a partial drawing can move to review. Keep the observed seam.
    cut = policy.get("withdraw", 0)
    linked = {
        key
        for ridge in graph.get("crestContacts", {}).get("ridges", [])
        for key in ridge.get("attachedValleys", [])
    }
    weak = {
        q["id"]
        for q in graph["lines"]
        if q["id"] in prior
        and prior[q["id"]] < cut
        and q["id"] not in linked
        and not protected(q)
        and not q.get("faces")
        and not q.get("faceSpans")
        and graph.get("faceAudit", {}).get("status") == "needs review"
    }
    if weak:
        retired = [
            {
                **q,
                "kind": "unclassified",
                "possibleKind": "valley",
                "reviewOnly": True,
                "reviewReason": "Confirm the two pitches and the outlet of this crease.",
            }
            for q in graph["lines"]
            if q["id"] in weak
        ]
        audit = graph.get("faceAudit", {})
        result = {
            **graph,
            "lines": [q for q in graph["lines"] if q["id"] not in weak],
            "visibleSeams": [*graph.get("visibleSeams", []), *retired],
            "faceAudit": {
                **audit,
                "uncertainBoundaries": audit.get("uncertainBoundaries", 0) + len(retired),
            },
        }
        changes.extend(dict(action="review", line=q["id"]) for q in retired)
    added = 0
    barriers = [np.asarray(s["points"]) for s in graph.get("terraceSteps", [])]
    # An established connector keeps its local configuration even when many nearby spans look plausible.
    locked = [LineString(q["points"]) for q in graph["lines"] if q.get("inferredFromJunctions")]
    locked.extend(
        LineString(c["observedSide"])
        for c in graph.get("valleyContactCheck", {}).get("checks", [])
        if c.get("decision") == "withheld" and c.get("observedSide")
    )

    def admissible(p):
        return (
            not any(s.distance(LineString(p)) * g < 0.40 for s in locked)
            and not pitches.same_branch(p * g, [b[[0, -1]] * g for b in barriers]).any()
            and not pitches.conflicts(p, [{"points": b} for b in barriers], g)
        )

    for offer in entries:
        if added >= 3:
            break
        a = np.asarray(offer["points"])
        if not admissible(a):
            continue
        if offer["pairScore"] >= policy["pair"] and offer["mate"] is not None and added <= 1:
            b = np.asarray(offer["mate"])
            trial = (
                insert_pair(result, a, b, roof, g, [offer["score"], offer["pairScore"]])
                if admissible(b)
                else None
            )
            if trial is not None:
                changes.extend(dict(action="paired", line=q["id"]) for q in trial["lines"][-2:])
                added += 2
                result = trial
                continue
        if offer["score"] < policy["add"]:
            continue
        trial = pitches.insert(
            result, a, roof, g, float(offer["score"]), graph.get("roofForm", {}).get("family")
        )
        if (
            trial is None
            and offer.get("junctionEvidence")
            and result.get("faceAudit", {}).get("status") != "needs review"
        ):
            trial = open_face(result, a, roof, g, offer["score"])
        if trial is None:
            continue
        line = trial["lines"][-1]
        if np.linalg.norm(np.asarray(line["points"]) - a, axis=1).max() * g > max(g, 0.16):
            continue
        line = {**line, "source": "aerial wing valley"}
        result = {**trial, "lines": [*trial["lines"][:-1], line]}
        changes.append(dict(action="add", line=line["id"]))
        added += 1
        if line.get("openInFace"):
            break
    if not changes or not envelope_ok(result, roof, g):
        return graph
    new_ids = {q["line"] for q in changes if q["action"] != "review"}
    new_paths = [np.asarray(q["points"]) * g for q in result["lines"] if q["id"] in new_ids]
    seams = result.get("visibleSeams", [])
    kept = [
        q
        for q in seams
        if not (
            q.get("reviewOnly")
            and q.get("possibleKind") == "valley"
            and not protected(q)
            and pitches.same_branch(np.asarray(q["points"])[[0, -1]] * g, new_paths).any()
        )
    ]
    if len(kept) != len(seams):
        audit = result.get("faceAudit", {})
        result = {
            **result,
            "visibleSeams": kept,
            "faceAudit": {
                **audit,
                "uncertainBoundaries": max(
                    0, audit.get("uncertainBoundaries", 0) - (len(seams) - len(kept))
                ),
            },
        }
    return {
        **result,
        "wingValleySpans": dict(version=VERSION, weightsSha256=weight_hash, changes=changes),
    }


def revise(graph, roof, g, views):
    card, weights = registered()
    session, fusion = field_models()
    proposal = prepare(graph, roof, g, views, weights, session, fusion)
    if proposal is None:
        return graph
    outline, _, entries, prior = proposal
    policy = card["policy"]["single" if len(views) == 1 else "multiple"]
    return draw(graph, outline, g, entries, prior, policy, card["weights"])
