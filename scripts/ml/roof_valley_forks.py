"""Detect the two diagonal creases of a pitched return as one photographed junction."""

import hashlib
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.affinity import scale
from shapely.geometry import LineString

from . import first_valley_junctions as first
from . import intersecting_pitch_valleys as folds
from . import roof_valley_selection as previous
from .intersecting_pitch_evidence import corners, cross, observed, units
from .roof_shape_model import estimates
from .roof_terrace_evidence import RoofImage
from .wing_valley_spans import insert_pair, unique

VERSION = "photographed-valley-forks-v1"
MODEL = Path(first.MODEL).with_name(VERSION)
EMPTY = np.empty((0, 3, 2))
SHAPE = [0, 1, 2, 4, 5, 8, 34, 35, 38]


def angle_fit(u, axis):
    return np.abs(np.sin(2 * (np.arctan2(u[..., 1], u[..., 0]) - axis)))


def diagonal_edges(view, g):
    # Recover faint diagonals at two contrast scales alongside the first detector's edges.
    gray = view.gray
    contrast = cv2.createCLAHE(clipLimit=3, tileGridSize=(5, 5)).apply(gray)
    raw = [view.segments]
    for image in (contrast, cv2.GaussianBlur(contrast, (3, 3), 0.6)):
        seg = cv2.createLineSegmentDetector().detect(image)[0]
        if seg is not None:
            raw.append(seg.reshape(-1, 2, 2))
    lines = np.concatenate(raw)
    spans = lines[:, 1] - lines[:, 0]
    size = np.linalg.norm(spans, axis=1) * view.g
    take = (size >= 0.95) & (angle_fit(spans, view.axis) >= 0.78)
    run = lines[np.argsort(-size * take, kind="stable")[: min(200, int(take.sum()))]]
    if not len(run):
        return first.EMPTY
    depth = view.sample(view.distance, run, [0], 9).reshape(-1, 9)
    run = run[(depth > 0.24).mean(1) >= 0.78]
    run = (run / view.scale + view.origin) * g
    return run[unique(run, 0.30)[:100]]


def pair_intersections(edges):
    """Intersect near ends only. Both diagonals must actually run away from the junction."""
    u = units(edges[:, 1] - edges[:, 0])
    spans = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    a, b = np.triu_indices(len(edges), 1)
    usable = np.abs(cross(u[a], u[b])) > 0.93
    a, b = a[usable], b[usable]
    along = cross(edges[b, 0] - edges[a, 0], u[b]) / cross(u[a], u[b])
    heads = edges[a, 0] + along[:, None] * u[a]
    pairs = np.column_stack((a, b))
    delta = edges[pairs] - heads[:, None, None, :]
    gaps = np.linalg.norm(delta, axis=3)
    size = gaps.max(2)
    lengths = spans[pairs]
    keep = (
        (gaps.min(2) <= np.minimum(1.5, 0.48 * lengths + 0.35)).all(1)
        & (size > lengths - 0.4).all(1)
        & (lengths.max(1) >= 1.65)
    )
    far = np.where((gaps[:, :, 0] > gaps[:, :, 1])[:, :, None], delta[:, :, 0], delta[:, :, 1])
    return heads[keep], units(far[keep]), size[keep], lengths[keep]


def follow_fragments(heads, rays, span, measured, edges):
    """Follow faint, broken diagonals, counting only the supported length of a continuation."""
    h = np.repeat(heads, 2, axis=0)
    u = rays.reshape(-1, 2)
    size = span.ravel()
    for i in range(0, len(u), 256):
        take = slice(i, i + 256)
        rel = edges[None] - h[take, None, None, :]
        along = (rel * u[take, None, None, :]).sum(3)
        a, b = along.min(2), along.max(2)
        off = np.abs(cross(rel, u[take, None, None, :])).max(2)
        gap = a - size[take, None]
        extra = b - np.maximum(a, size[take, None])
        aligned = abs(units(edges[:, 1] - edges[:, 0]) @ u[take].T).T
        useful = (off < 0.32) & (aligned > 0.975) & (gap < 0.92) & (extra > 0.50)
        gain = np.where(useful, extra - 0.8 * off, 0)
        ix, k = np.nonzero(gain > 0)[0], gain.argmax(1)
        ix = np.unique(ix)
        if len(ix):
            v = ix + i
            end = rel[ix, k[ix], along[ix, k[ix]].argmax(1)]
            u[v] = units(end)
            size[v] = np.linalg.norm(end, axis=1)
            measured.ravel()[v] += extra[ix, k[ix]]


def extend_rays(heads, directions, span, rim, stops, frames, reentrant):
    # Prefer a visible receiving edge. An inside corner on a framed lower roof can be
    # several metres inside the building perimeter. Keep both ends in the same frame.
    h = np.repeat(heads, 2, axis=0)
    u = directions.reshape(-1, 2)
    size = span.ravel()
    edge = rim[:, 1] - rim[:, 0]
    d = rim[None, :, 0] - h[:, None]
    den = cross(u[:, None], edge)
    stable = np.abs(den) > 1e-7
    t = cross(d, edge) / np.where(stable, den, 1)
    s = cross(d, u[:, None]) / np.where(stable, den, 1)
    good = stable & (t > 0) & (s >= -1e-6) & (s <= 1.000001)
    distance = np.min(np.where(good, t, np.inf), axis=1)
    reach = np.minimum(size, distance)
    to_rim = distance <= size + np.minimum(1.9, 0.42 * size + 0.45)
    reach[to_rim] = distance[to_rim]
    tips = h + u * reach[:, None]
    # The short step in a fascia is a better drain than a hit halfway along its side.
    if len(reentrant):
        gap = np.linalg.norm(tips[:, None] - reentrant, axis=2)
        close = (gap.min(1) < 0.45) & to_rim
        tips[close] = reentrant[gap.argmin(1)[close]]
    if len(stops):
        z = stops[None] - h[:, None]
        along = (z * u[:, None]).sum(2)
        lateral = abs(cross(z, u[:, None]))
        supported = (
            (lateral < 0.52)
            & (along >= size[:, None] - 0.45)
            & (along <= np.minimum(size + 2.8, distance + 0.15)[:, None])
            & (along <= (2.6 * size)[:, None])
        )
        cost = np.where(supported, lateral + 0.14 * abs(along - size[:, None]), np.inf)
        best = np.argmin(cost, axis=1)
        # A narrow flash just inside an extended fascia can be visible at the measured stop.
        valid = np.isfinite(cost.min(1)) & (
            ~to_rim | ((distance - size > 0.52) & (cost.min(1) < 0.15))
        )
        tips[valid] = stops[best[valid]]
    # Follow to the near lip of a long transverse frame. Do not cut across that roof.
    frame = frames[:, 1] - frames[:, 0]
    long = np.linalg.norm(frame, axis=1) > 2.5
    if long.any():
        delta = frames[None, long, 0] - h[:, None]
        den = cross(u[:, None], frame[long])
        valid = np.abs(den) > 0.45 * np.linalg.norm(frame[long], axis=1)
        t = cross(delta, frame[long]) / np.where(valid, den, 1)
        s = cross(delta, u[:, None]) / np.where(valid, den, 1)
        overshoot = abs(s - s.clip(0, 1)) * np.linalg.norm(frame[long], axis=1)
        valid &= (overshoot <= 0.23) & (t >= size[:, None] - 0.12) & (t <= size[:, None] + 1.65)
        k = np.argmin(np.where(valid, t, np.inf), axis=1)
        row = np.arange(len(k))
        hit = t[row, k]
        attach = (~to_rim) & valid[row, k] & (hit < distance) & (hit < 1.65 * size)
        lip = frames[long][k, 0] + s[row, k, None].clip(0, 1) * frame[long][k]
        tips[attach] = lip[attach]
    return tips.reshape(-1, 2, 2)


def hypotheses(view, roof, g):
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    rim = np.stack((shape.exterior.coords[:-1], shape.exterior.coords[1:]), axis=1)
    edges = diagonal_edges(view, g)
    if len(edges) < 2:
        return EMPTY, np.empty((0, 2))
    heads, rays, span, measured = pair_intersections(edges)
    if not len(heads):
        return EMPTY, np.empty((0, 2))
    frames, nodes = observed(view, g)
    points, _, inside, _ = corners(shape)
    follow_fragments(heads, rays, span, measured, edges)
    tips = extend_rays(heads, rays, span, rim, nodes, frames, points[inside])
    delta = tips - heads[:, None]
    length = np.linalg.norm(delta, axis=2)
    middle = units(rays.sum(1))
    keep = (
        (length.min(1) >= 1.4)
        & (length.max(1) < 17)
        & (length.min(1) > 0.42 * length.max(1))
        & (angle_fit(middle, view.axis) < 0.47)
        & (first.nearest_rim(heads, rim)[1] > 0.85)
    )
    heads, tips, measured = heads[keep], tips[keep], measured[keep]
    paths = np.stack((np.repeat(heads, 2, axis=0), tips.reshape(-1, 2)), axis=1)
    if not len(paths):
        return EMPTY, np.empty((0, 2))
    valid = covers(shape.buffer(0.0004), linestrings(paths)).reshape(-1, 2).all(1)
    forks = np.concatenate((heads[:, None], tips), axis=1)[valid]
    measured = measured[valid]
    if not len(forks):
        return EMPTY, np.empty((0, 2))
    # Limit near duplicates before image sampling, including opposite source order.
    flip = cross(forks[:, 1] - forks[:, 0], forks[:, 2] - forks[:, 0]) < 0
    forks[flip] = forks[flip][:, [0, 2, 1]]
    measured[flip] = measured[flip][:, ::-1]
    k = np.unique(np.rint(forks.reshape(-1, 6) / 0.38), axis=0, return_index=True)[1]
    k = k[np.argsort(-measured[k].sum(1), kind="stable")[:96]]
    return forks[k], measured[k]


def arms(forks):
    return np.stack((np.repeat(forks[:, 0], 2, axis=0), forks[:, 1:].reshape(-1, 2)), axis=1)


def features(view, roof, g, forks, support):
    # Canonical directions are junction to outlet. The two branches are interchangeable.
    native = arms(forks)
    paths = (native / g - view.origin) * view.scale
    vec = native[:, 1] - native[:, 0]
    size = np.linalg.norm(vec, axis=1)
    u = units(vec)
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    rim = np.stack((shape.exterior.coords[:-1], shape.exterior.coords[1:]), axis=1)
    pts, axes, concave, _ = corners(shape)
    tips = native[:, 1]
    depth = first.nearest_rim(tips, rim)[1]
    inside = first.nearest_rim(native[:, 0], rim)[1]
    per_arm = [size, angle_fit(u, view.axis), support.ravel() / size, depth, inside, inside / size]
    for subset in (concave, ~concave):
        if subset.any():
            gap = np.linalg.norm(tips[:, None] - pts[subset], axis=2)
            normal = -u @ axes[subset].T
            per_arm.extend([gap.min(1), (np.exp(-gap) * normal.clip(0, 1)).max(1)])
        else:
            per_arm.extend([np.full(len(size), 30.0), np.zeros(len(size))])
    offsets = [-1.1, -0.53, -0.24, 0, 0.24, 0.53, 1.1]
    samples = view.sample(view.gray, paths, offsets, 19)
    sense = np.tile([1, -1], len(forks))
    for i in range(3):
        a, b = samples[:, :, i], samples[:, :, -1 - i]
        diff = (b - a) * sense[:, None]
        middle = np.minimum(a, b) - samples[:, :, 3]
        per_arm.extend(
            [
                np.median(diff, 1),
                np.abs(diff).mean(1),
                diff.std(1),
                np.median(middle, 1),
                (middle > 3).mean(1),
                (middle < -3).mean(1),
            ]
        )
    profile = view.sample(view.distance, paths, [-0.85, 0, 0.85], 17)
    trough = np.minimum(profile[:, :, 0], profile[:, :, 2]) - profile[:, :, 1]
    per_arm.extend([trough.mean(1), np.quantile(trough, 0.75, axis=1)])
    per_arm = np.column_stack(per_arm).reshape(len(forks), 2, -1)
    dirs = u.reshape(-1, 2, 2)
    mid = units(dirs.sum(1))
    axis = np.arctan2(mid[:, 1], mid[:, 0])
    base = np.column_stack(
        [
            np.abs((dirs[:, 0] * dirs[:, 1]).sum(1)),
            abs(np.sin(2 * (axis - view.axis))),
            size.reshape(-1, 2).min(1) / size.reshape(-1, 2).max(1),
        ]
    )
    return np.column_stack((base, per_arm.min(1), per_arm.max(1))).astype("f4")


def observe(photo, roof, g):
    view = RoofImage(photo, roof, g)
    forks, length = hypotheses(view, roof, g)
    if not len(forks):
        return EMPTY, np.empty((0, 0))
    return forks, features(view, roof, g, forks, length)


def returns(photo, roof, g):
    """Propose an equal-pitch join only where two distinct inside corners point inward."""
    shape = scale(roof, xfact=g, yfact=g, origin=(0, 0))
    pts, axes, inside, _ = corners(shape)
    pts, axes = pts[inside], axes[inside]
    a, b = np.triu_indices(len(pts), 1)
    den = cross(axes[a], axes[b])
    keep = abs(den) > 0.95
    a, b, den = a[keep], b[keep], den[keep]
    d = pts[b] - pts[a]
    t = cross(d, axes[b]) / den
    s = cross(d, axes[a]) / den
    keep = (
        (np.minimum(t, s) > 1.3)
        & (np.maximum(t, s) < 17)
        & (np.minimum(t, s) > 0.55 * np.maximum(t, s))
    )
    candidates = np.stack((pts[a] + t[:, None] * axes[a], pts[a], pts[b]), axis=1)[keep]
    if not len(candidates):
        return EMPTY, np.empty((0, 0))
    valid = covers(shape.buffer(0.0004), linestrings(arms(candidates))).reshape(-1, 2).all(1)
    candidates = candidates[valid]
    if not len(candidates):
        return EMPTY, np.empty((0, 0))
    flip = den[keep][valid] < 0
    candidates[flip] = candidates[flip][:, [0, 2, 1]]
    view = RoofImage(photo, roof, g)
    edges = diagonal_edges(view, g)
    paths = arms(candidates)
    support = np.zeros(len(paths))
    if len(edges):
        u = units(paths[:, 1] - paths[:, 0])
        size = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1)
        delta = edges[None] - paths[:, None, :1, :]
        along = (delta * u[:, None, None, :]).sum(3)
        visible = abs(cross(delta, u[:, None, None, :])).max(2) < 0.42
        length = np.minimum(size[:, None], along.max(2)) - np.maximum(0, along.min(2))
        support = np.where(visible, length, 0).max(1).clip(0)
    return candidates, features(view, roof, g, candidates, support.reshape(-1, 2))


@cache
def registered():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    if card["version"] != VERSION:
        raise ValueError("Unexpected valley junction model")
    heads = {}
    for name, sha in card["weights"].items():
        path = MODEL.with_name(f"{VERSION}-{name}.npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Valley junction weights changed")
        with np.load(path, allow_pickle=False) as w:
            heads[name] = dict(w)
    return card["policy"], heads


def opposing_hips(fork, hips):
    """The ridge should point along the bisector to two hips opening the same way."""
    rays = units(fork[1:] - fork[0])
    axis = units(rays.sum(0))
    for i, one in enumerate(hips):
        for two in hips[:i]:
            dist = np.linalg.norm(one[:, None] - two, axis=2)
            if dist.min() > 0.24:
                continue
            a, b = divmod(int(dist.argmin()), 2)
            joint = (one[a] + two[b]) / 2
            span = joint - fork[0]
            if span @ axis < 1.5 or abs(cross(span, axis)) > min(0.6, 0.12 * np.linalg.norm(span)):
                continue
            pair = np.array([one[1 - a], two[1 - b]]) - joint
            if np.linalg.norm(pair, axis=1).min() < 1.3:
                continue
            alignment = rays @ units(pair).T
            if max(np.diag(alignment).min(), np.diag(alignment[:, ::-1]).min()) > 0.975:
                return True
    return False


def anchor(fork, graph, g):
    """Only refit an isolated model line. Never detach a line from another fold."""
    old = graph["lines"]
    paths = arms(fork[None])
    near = []
    removable = {q["id"] for q in graph.get("valleySelection", {}).get("added", [])}
    for q in old:
        if q["kind"] != "valley" or len(q["points"]) != 2:
            continue
        line = np.asarray(q["points"]) * g
        for p in paths:
            if not folds.same_branch(line, [p], 1.2)[0]:
                continue
            if q["id"] not in removable or previous.offset(line, p) > 1.55:
                return None
            if abs(units(line[1] - line[0]) @ units(p[1] - p[0])) < 0.99:
                return None
            if any(
                np.linalg.norm(line[:, None] - np.asarray(t["points"]) * g, axis=2).min() < 0.4
                for t in old
                if t["id"] != q["id"]
            ):
                return None
            near.append(q["id"])
    if len(near) > 1:
        return None
    return near


def suggestions(graph, g, forks, x, policy, heads):
    shape = estimates(x[:, SHAPE], heads["shape"])[:, 0]
    photo = estimates(x, heads["appearance"])[:, 0]
    hips = [
        np.asarray(q["points"]) * g
        for q in graph["lines"]
        if q["kind"] == "hip" and len(q["points"]) == 2
    ]
    result = []
    for k, fork in enumerate(forks):
        refit = anchor(fork, graph, g)
        if refit is None:
            continue
        score = photo[k]
        if refit:
            # A lone, offset outlet is weak evidence unless both arms are well exposed.
            if min(x[k, 5], x[k, 35]) < 0.75 or min(x[k, 4], x[k, 34]) < 0.96:
                continue
            score = max(shape[k], score)
            if score < policy["seed"] or photo[k] < policy["anchored"]:
                continue
            reason = "isolated valley and two visible arms"
        elif (
            x[k, 0] < 0.18
            and x[k, 1] < 0.18
            and x[k, 2] > 0.65
            and x[k, 5] >= 0.5
            and x[k, 35] >= 0.75
            and x[k, 9] < 0.5
            and opposing_hips(fork, hips)
        ):
            if score < policy["anchored"]:
                continue
            reason = "opposing hips and a returning eave"
        elif score >= policy["independent"]:
            reason = "two photographed valleys"
        else:
            continue
        result.append((float(score), k, reason, refit))
    return sorted(result, key=lambda q: -q[0])


def add_pair(graph, fork, roof, g, score, refit):
    base = {**graph, "lines": [q for q in graph["lines"] if q["id"] not in refit]}
    if graph.get("canopyEave"):
        # Proposals were made on the old outline. A stale review hint outside the
        # corrected eave must not veto an interior pair. Keep all actual folds.
        cover = roof.buffer(0.0005 / g)
        base["visibleSeams"] = [
            q
            for q in graph.get("visibleSeams", [])
            if not q.get("reviewOnly")
            or q.get("source") in ("human", "reviewer")
            or cover.covers(LineString(q["points"]))
        ]
    a, b = arms(fork[None]) / g
    result = insert_pair(base, a, b, roof, g, [score, score])
    if result is not None:
        for line in result["lines"][-2:]:
            line["source"] = "paired valley on the aerial"
    return result


def outlet_review(changes, graph, roof, g):
    """Offer the first perimeter hit beyond a short interior stop, without overruling the photo."""
    if graph.get("roofFaces"):
        return []
    review = []
    for line in changes:
        start, tip = np.asarray(line["points"])
        direction = units(tip - start)
        limit = min(1.1, 0.30 * np.linalg.norm(tip - start) * g)
        ray = LineString([tip, tip + direction * limit / g])
        end = ray.intersection(roof.exterior)
        if end.is_empty or end.geom_type != "Point" or ray.project(end) * g < 0.2:
            continue
        segment = LineString([tip, end.coords[0]])
        if not roof.buffer(0.0005 / g).covers(segment) or any(
            q["id"] != line["id"] and segment.distance(LineString(q["points"])) * g < 0.1
            for q in graph["lines"]
        ):
            continue
        review.append(
            dict(
                id=line["id"],
                points=np.asarray(segment.coords).round(6).tolist(),
                extraM=round(segment.length * g, 4),
            )
        )
    return review


def drawing(graph, photo, roof, g, *, diagnostics=None):
    roof = first.active(roof, graph)
    if (
        not folds.allowed(graph, roof, g)
        or graph.get("roofAttachments")
        or graph.get("valleyForks")
        or (graph.get("roofFaces") and graph.get("faceAudit", {}).get("status") == "needs review")
        or graph.get("roofForm", {}).get("family") not in ("unresolved", "pitched", "mixed")
        or any(
            q.get("heightSource") or q.get("source") in ("human", "reviewer")
            for q in graph["lines"]
        )
    ):
        return graph
    policy, heads = registered()
    options = []
    if graph.get("faceAudit", {}).get("status") == "needs review":
        forks, x = observe(photo, roof, g)
        if diagnostics is not None:
            diagnostics["photographed"] = forks.tolist()
        if len(forks):
            for score, k, reason, refit in suggestions(graph, g, forks, x, policy, heads):
                options.append((score, forks[k], reason, refit))
    paired, y = returns(photo, roof, g)
    if diagnostics is not None:
        diagnostics["corners"] = paired.tolist()
    if len(paired):
        conf = estimates(y, heads["returns"])[:, 0]
        for k in np.flatnonzero(conf >= policy["returns"]):
            if anchor(paired[k], graph, g) == []:
                options.append((float(conf[k]), paired[k], "two inside corners", []))
    result = graph
    if diagnostics is not None:
        diagnostics["accepted"] = [p.tolist() for _, p, _, _ in options]
    changes = []
    used = set()
    for score, fork, reason, refit in sorted(options, key=lambda x: -x[0]):
        if used.intersection(refit):
            continue
        proposal = add_pair(result, fork, roof, g, score, refit)
        if proposal is None:
            continue
        for line in proposal["lines"][-2:]:
            changes.append(
                dict(id=line["id"], points=line["points"], kind=reason, score=round(score, 5))
            )
        used.update(refit)
        result = proposal
    if not changes:
        return graph
    if used:
        selection = graph["valleySelection"]
        result["valleySelection"] = {
            **selection,
            "added": [q for q in selection["added"] if q["id"] not in used],
        }
    trial = dict(
        version=VERSION,
        added=changes,
        replaced=sorted(used),
        outletReview=outlet_review(changes, result, roof, g),
    )
    if diagnostics is not None:
        diagnostics["outletReview"] = trial["outletReview"]
    return {**result, "valleyForks": trial}


def for_scene(root, scene, photo, roof, g, graph, *, include_wing_spans=False, **options):
    active = include_wing_spans == "valley-forks"
    parent = previous.for_scene(
        root,
        scene,
        photo,
        roof,
        g,
        graph,
        include_wing_spans="selected-valleys" if active else include_wing_spans,
        **options,
    )
    return drawing(parent, photo, roof, g) if active and not options.get("lock_eave") else parent
