"""Trace single straight sides of terraces from eave corners and photographed surface breaks."""

import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from .roof_end_surfaces import projections
from .roof_local_terraces import predict_head
from .roof_terrace_steps import distinct

VERSION = "aerial-terrace-sides-v3"
CARD = Path(__file__).parent / "data/fold-model" / (VERSION + ".json")


@cache
def registered():
    meta = json.loads(CARD.read_bytes())
    path = CARD.with_name(f"{VERSION}.{meta['weightsSha256'][:12]}.npz")
    if (
        meta["version"] != VERSION
        or hashlib.sha256(path.read_bytes()).hexdigest() != meta["weightsSha256"]
    ):
        raise ValueError("Unregistered aerial terrace weights")
    with np.load(path, allow_pickle=False) as rows:
        return meta, dict(rows)


def runs(r, roof, g):
    """Intersect straight image runs with actual eaves or perpendicular photographed ends."""
    axes = np.array([[np.cos(r.axis), np.sin(r.axis)], [-np.sin(r.axis), np.cos(r.axis)]])
    edges = r.edges @ axes.T * r.g
    pixels = r.segments @ axes.T * r.g
    ring = edges[:, 0]
    result = []
    for dim in (0, 1):
        across = 1 - dim
        delta = np.diff(edges, axis=1)[:, 0]
        use = (abs(delta[:, across]) < 0.24 * abs(delta[:, dim])) & (abs(delta[:, dim]) > 0.65)
        delta = np.diff(pixels, axis=1)[:, 0]
        use_pix = (abs(delta[:, across]) < 0.23 * abs(delta[:, dim])) & (abs(delta[:, dim]) > 1.05)
        perp = (abs(delta[:, dim]) < 0.25 * abs(delta[:, across])) & (abs(delta[:, across]) > 1.1)
        segments = pixels[use_pix]
        orthogonal = pixels[perp]
        if not len(segments):
            continue
        # Only pixels can start an interior run. Nearby eave arms offer more stable positions.
        centers = segments[:, :, across].mean(axis=1)
        intervals = np.sort(segments[:, :, dim], axis=1)
        structural = edges[use, :, across].mean(axis=1)
        cross_pos = orthogonal[:, :, dim].mean(axis=1)
        cross_span = np.sort(orthogonal[:, :, across], axis=1)
        unique = {}
        for i in np.argsort(intervals[:, 0] - intervals[:, 1], kind="stable"):
            pos = centers[i]
            near = structural[abs(structural - pos) < 0.42]
            for z in (pos, *near[:2]):
                key = round(z / 0.20)
                unique.setdefault(key, z)
        for pos in list(unique.values())[:44]:
            hits = intervals[abs(centers - pos) < 0.45]
            if not len(hits):
                continue
            order = hits[np.argsort(hits[:, 0])]
            blocks = []
            for lo, hi in order:
                if blocks and lo <= blocks[-1][1] + 0.85:
                    blocks[-1][1] = max(blocks[-1][1], hi)
                else:
                    blocks.append([lo, hi])
            # Exact intersections with eaves, including courtyard boundaries.
            cross = []
            exterior_rings = [
                ring,
                *[np.asarray(h.coords[:-1]) @ axes.T * r.g for h in r.roof.interiors],
            ]
            for outline in exterior_rings:
                nxt = np.roll(outline, -1, axis=0)
                mask = (outline[:, across] > pos) != (nxt[:, across] > pos)
                base = outline[mask]
                d = (nxt - outline)[mask]
                cross.extend(base[:, dim] + (pos - base[:, across]) * d[:, dim] / d[:, across])
            cross = np.sort(cross)
            if len(cross) < 2:
                continue
            turns = cross_pos[(cross_span[:, 0] - 0.48 <= pos) & (cross_span[:, 1] + 0.48 >= pos)]

            spans = []
            for lo, hi in blocks:
                for start, end in zip(cross[::2], cross[1::2], strict=True):
                    a, b = max(lo, start), min(hi, end)
                    if b - a < 1.10:
                        continue
                    breaks = np.sort(
                        np.r_[start, turns[(turns > start + 0.4) & (turns < end - 0.4)], end]
                    )
                    end_a, end_b = (
                        breaks[np.argmin(abs(breaks - a))],
                        breaks[np.argmin(abs(breaks - b))],
                    )
                    # Extending an observed side is bounded by a corner or the eave.
                    reach = max(1.0, min(2.6, 0.32 * (b - a)))
                    left = end_a if abs(a - end_a) <= reach else a
                    right = end_b if abs(b - end_b) <= reach else b
                    spans.append((left, right, 1))
                    if b - a >= 0.38 * (end - start):
                        spans.append((start, end, 2))
                    mid = breaks[(breaks >= a - 0.65) & (breaks <= b + 0.65)]
                    spans.extend((c, d_, 1) for c, d_ in zip(mid[:-1], mid[1:], strict=True))
            for lo, hi, support in spans:
                if hi - lo >= 1.68:
                    xy = np.zeros((2, 2))
                    xy[:, dim], xy[:, across] = [lo, hi], pos
                    result.append((xy @ axes / g + r.origin, support))
    return result


def candidates(readers, roof, g):
    from .roof_local_terraces import proposal_set

    grouped = {}
    allowed = roof.buffer(0.0003 / g)

    def add(p, kind):
        key = tuple(sorted(map(tuple, np.rint(p * g / 0.23).astype(int))))
        if key not in grouped:
            grouped[key] = (p, kind)

    for q in projections(roof, g):
        add(q[[0, 3]], 3)
    for r in readers:
        for p, kind in runs(r, roof, g):
            add(p, kind)
    prior, _ = proposal_set(readers, roof, g)
    if len(prior):
        r = readers[0]
        for p in prior[r.alignment((prior - r.origin) * r.scale) < 0.43]:
            add(p, 0)
    p = np.array([p for p, _ in grouped.values()]).reshape(-1, 2, 2)
    if not len(p):
        return p, np.empty(0, int)
    src = np.fromiter((k for _, k in grouped.values()), int)
    r = readers[0]
    mask = r.sample(r.distance, (p - r.origin) * r.scale, [-0.43, 0.43], 11)
    both = (mask.min(axis=2) > 0.12).mean(axis=1)
    keep = [i for i in np.flatnonzero(both >= 0.73) if allowed.covers(LineString(p[i]))]
    return p[keep], src[keep]


def appearance(r, p):
    """Use only roof pixels. Compare successive bands across the seam in several stations."""
    q = (p - r.origin) * r.scale
    offsets = [-1.18, -0.90, -0.67, -0.46, -0.29, -0.14, 0.0, 0.14, 0.29, 0.46, 0.67, 0.90, 1.18]
    x = r.sample(r.rgb, q, offsets, 13)
    dist = r.sample(r.distance, q, offsets, 13)
    sides = []
    for idx in (slice(0, 4), slice(-4, None)):
        a = x[:, :, idx].copy()
        inside = dist[:, :, idx] >= 0.17
        # Replace outside pixels with the closest in-roof sample to avoid importing a tree or lawn.
        count = np.maximum(inside.sum(axis=2), 1)[..., None]
        mean = (a * inside[..., None]).sum(axis=2) / count
        sides.append(np.where(inside[..., None], a, mean[:, :, None, :]).mean(axis=2))
    a, b = sides
    diff = a - b
    direction = np.median(diff, axis=1)
    mag = np.linalg.norm(direction, axis=1)
    along = np.sum(diff * direction[:, None], axis=2) / np.maximum(mag[:, None], 1e-4)
    chroma = diff - diff.mean(axis=2, keepdims=True)
    luma = x.mean(axis=3)
    edge = luma[:, :, 4:9]
    side_luma = np.stack([a.mean(axis=2), b.mean(axis=2)], axis=2)
    bright = edge.max(axis=2) - side_luma.max(axis=2)
    dark = side_luma.min(axis=2) - edge.min(axis=2)
    values = [
        mag,
        np.linalg.norm(np.median(chroma, axis=1), axis=1),
        np.quantile(along, 0.25, axis=1),
        (along > 12).mean(axis=1),
        np.quantile(np.linalg.norm(chroma, axis=2), 0.25, axis=1),
    ]
    for profile in (
        bright,
        dark,
        np.ptp(edge, axis=2),
        np.max(abs(np.diff(luma[:, :, 3:10], axis=2)), axis=2),
    ):
        values.extend(
            [
                np.quantile(profile, 0.25, axis=1),
                np.median(profile, axis=1),
                (profile > 13).mean(axis=1),
            ]
        )
    cov = np.stack(
        [np.linalg.norm(v - np.median(v, axis=1)[:, None], axis=2).mean(axis=1) for v in (a, b)],
        axis=1,
    )
    values.extend([cov.min(axis=1), cov.max(axis=1), mag / (6 + cov.mean(axis=1))])
    return np.column_stack(values).astype(np.float32)


def describe(readers, p, src):
    if not len(p):
        return np.empty((0, 0), np.float32)
    views = np.stack([appearance(r, p) for r in readers])
    r = readers[0]
    q = (p - r.origin) * r.scale
    near = np.linalg.norm(q[:, :, None, :] - r.ring, axis=3).min(axis=2) * r.g
    profile = r.sample(r.distance, q, [-0.55, 0, 0.55], 13)
    geom = [
        np.log1p(np.linalg.norm(q[:, 0] - q[:, 1], axis=1) * r.g),
        np.log1p(near.min(axis=1)),
        np.log1p(near.max(axis=1)),
        r.alignment(q),
        np.quantile(profile[:, :, 1], 0.25, axis=1),
        (profile.min(axis=2) > 0.16).mean(axis=1),
    ]
    from .roof_terrace_steps import features as step_features
    from .roof_terrace_weights import probabilities
    from .roof_terrace_weights import registered as family_weights

    weights = family_weights()[1]
    family = [r.features() for r in readers]
    family = [f for f in family if f is not None]
    prior = (
        probabilities("family", np.stack(family), weights).mean(axis=0) if family else np.zeros(3)
    )
    votes = np.stack(
        [
            probabilities("step", step_features(v, (p - v.origin) * v.scale), weights)[:, 1]
            for v in readers
        ]
    )
    return np.column_stack(
        [
            views.min(axis=0),
            views.max(axis=0),
            *geom,
            np.tile(prior[:2], (len(p), 1)),
            votes.min(axis=0),
            votes.max(axis=0),
        ]
    ).astype(np.float32)


def signals(x, src, weights, *, test_closure_head=True):
    wall = predict_head(x[:, :40], weights, "wall")
    span = predict_head(x, weights, "span")
    photo = np.sqrt(x[:, -2] * x[:, -1])
    # A side between existing eaves has fixed ends. Independent interior sides must
    # also explain their extent in the photograph.
    anchored = (src >= 2) | ((x[:, 42] < np.log1p(0.75)) & (x[:, 43] < 0.40))
    strength = np.maximum.reduce([x[:, 0], x[:, 6] * 2, x[:, 9] * 2, x[:, 12]])
    local = (strength >= 15) & (
        (x[:, 3] >= 0.54) | (x[:, 7] >= 0.46) | (x[:, 10] >= 0.46) | (x[:, 13] >= 0.62)
    )
    opts = np.column_stack(
        [np.sqrt(wall * span), span, np.cbrt(wall * span * photo), np.sqrt(wall * photo)]
    )
    if test_closure_head and "closure_roots" in weights:
        opts = np.column_stack([opts, predict_head(x, weights, "closure")])
    return np.where(local[:, None], opts, 0.0), anchored


def select(p, src, score, eligible, existing, g):
    keep = []
    accepted = list(existing)
    # An outline fixes both ends of the fourth side of an attached platform.
    order = np.argsort(-(score + 0.025 * (src == 3)), kind="stable")
    for i in order:
        if eligible[i] and distinct(p[i], accepted, g):
            keep.append(int(i))
            accepted.append(p[i])
    return keep


def approved(p, s, x, weights, policy, existing, g, has_step=False, family=None):
    if not len(p):
        return [], np.empty(0)
    corroborated = "corroboratedFirst"
    if has_step:
        corroborated = "levelTerrace" if family == "low-slope" else "corroboratedExisting"
    entries = [
        policy["interior"],
        policy["established"] if has_step else policy["anchored"],
        policy[corroborated],
    ]
    opts, anchor = signals(
        x, s, weights, test_closure_head=any(rule["mode"] == 4 for rule in entries)
    )
    group = anchor.astype(int) + supported_closures(p, s, x, anchor, g).astype(int)
    score = opts[np.arange(len(p)), np.take([z["mode"] for z in entries], group)]
    threshold = np.take([z["cut"] for z in entries], group)
    return select(p, s, score, score >= threshold, existing, g), score


def square_features(readers, roof, g):
    """A rectangular outline alone carries no evidence about the number of planes."""
    if roof.interiors or len(roof.simplify(0.3 / g).exterior.coords) > 9:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        rect = roof.minimum_rotated_rectangle
    if rect.area <= 0 or roof.area / rect.area < 0.94:
        return None
    rows = []
    for reader in readers:
        features = reader.features()
        if features is not None:
            rows.append(np.r_[features, reader.relief_features()])
    if not rows:
        return None
    x = np.stack(rows)
    return np.r_[x.mean(axis=0), x.max(axis=0) - x.min(axis=0)][None, :]


def single_score(readers, roof, g, weights):
    features = square_features(readers, roof, g)
    return float(predict_head(features, weights, "single")[0]) if features is not None else 0.0


def revise(graph, family, readers, roof, g, *, observations=None, bays_observed=None):
    from .roof_local_terraces import add_boundaries
    from .roof_segment_model import face_data

    if graph.get("heightSource") or graph.get("terraceModel", {}).get("evidence") != "aerial":
        return graph
    card, weights = registered()
    policy = card["policy"]
    evidence = dict(
        version=VERSION,
        weightsSha256=card["weightsSha256"],
        evidence="aerial",
        base=graph["terraceModel"]["version"],
    )
    result = {**graph, "terraceModel": evidence}
    if policy["singleSurface"]["cut"] <= 1:
        single = single_score(readers, roof, g, weights)
        if single >= policy["singleSurface"]["cut"]:
            evidence.update(singleSurface=True, singleSurfaceScore=round(single, 4))
            result.update(
                lines=[],
                apexes=[],
                visibleSeams=[],
                terraceSteps=[],
                terraceReview=[],
                roofFaces=[dict(face_data(roof, 0, g), form="single roof surface")],
                layout="Single roof surface",
                status="Inferred from aerial",
                faceAudit=dict(
                    status="single surface", openFolds=0, uncertainBoundaries=0, openTerraceSteps=0
                ),
            )
            return result
    if observations is None:
        p, s = candidates(readers, roof, g)
        x = describe(readers, p, s)
    else:
        p, s, x = observations
    old = graph.get("terraceSteps", [])
    existing = [q["points"] for q in old] + [
        [q["points"][0], q["points"][-1]] for q in graph["lines"]
    ]
    bays, bx = bay_observations(readers, roof, g) if bays_observed is None else bays_observed
    keep_bay, bay_scores = approved_bays(bays, bx, weights, policy, existing, g)
    fourth = [
        dict(
            id=f"platform-side-{j + 1}",
            kind="terrace-step",
            points=bays[i].round(6).tolist(),
            score=round(float(bay_scores[i]), 4),
            boundaryState="open",
        )
        for j, i in enumerate(keep_bay)
    ]
    keep, scores = approved(
        p, s, x, weights, policy, existing + [q["points"] for q in fourth], g, bool(old), family
    )
    extra = [
        dict(
            id=f"aerial-side-{j + 1}",
            kind="terrace-step",
            points=p[i].round(6).tolist(),
            score=round(float(scores[i]), 4),
            boundaryState="open",
        )
        for j, i in enumerate(keep)
    ]
    extra = unique_sides(fourth + extra, existing, g, policy["parapetBandM"])
    result = add_boundaries(result, family, roof, g, extra)
    if extra:
        result["faceAudit"]["openTerraceSteps"] = sum(
            q.get("boundaryState") == "open" for q in result["terraceSteps"]
        )
    return result


def rectangular_bays(roof, g):
    """Three consecutive eaves, with an inside corner fixing the fourth side."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient

    ring = np.asarray(orient(roof.simplify(0.04 / g), sign=1).exterior.coords[:-1])
    if not 5 <= len(ring) <= 128:
        return
    delta = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(lengths[:, None], 1e-8)
    prev = np.roll(u, 1, axis=0)
    turn = prev[:, 0] * u[:, 1] - prev[:, 1] * u[:, 0]
    limit = roof.buffer(0.0003 / g)
    for a in range(len(ring)):
        b, c, d = (a + np.arange(1, 4)) % len(ring)
        if min(turn[b], turn[c]) < 0.92 or u[a] @ u[c] > -0.94 or min(turn[a], turn[d]) > -0.84:
            continue
        ab, dc = lengths[a], lengths[c]
        corners = ring[[a, b, c, d]].copy()
        if (
            turn[a] < -0.84
            and turn[d] < -0.84
            and abs(ab - dc) * g <= max(0.4, 0.28 * min(ab, dc) * g)
        ):
            pass
        elif ab <= dc and turn[a] < -0.84:
            corners[3] = ring[c] + ab * u[c]
        elif dc <= ab and turn[d] < -0.84:
            corners[0] = ring[b] - dc * u[a]
        else:
            continue
        size = np.linalg.norm(corners[3] - corners[0]) * g
        poly = Polygon(corners)
        if (
            1.65 <= size <= 32
            and min(ab, dc) * g >= 0.65
            and poly.is_valid
            and poly.area < 0.64 * roof.area
            and limit.covers(poly)
        ):
            yield corners


def bay_observations(readers, roof, g):
    from .roof_terrace_annex import features as panel_features
    from .roof_terrace_steps import features as step_features
    from .roof_terrace_weights import probabilities
    from .roof_terrace_weights import registered as prior_weights

    shapes = []
    seen = set()
    for group in (projections(roof, g), rectangular_bays(roof, g)):
        for q in group:
            key = tuple(sorted(tuple(t) for t in np.rint(q[[0, 3]] * g / 0.12).astype(int)))
            if key not in seen:
                shapes.append(q)
                seen.add(key)
    paths = []
    values = []
    for corners in shapes:
        p = corners[[0, 3]]
        observations = []
        for r in readers:
            f = panel_features(r, corners)
            if f is None:
                break
            q = (p - r.origin)[None] * r.scale
            gray = r.sample(r.gray, q, [-1.35, -0.9, -0.5, -0.25, 0, 0.25, 0.5, 0.9, 1.35], 15)[0]
            # The same signed material break should be stronger than variation inside either patch.
            near = abs(gray[:, 2] - gray[:, 6])
            far = np.maximum(abs(gray[:, 0] - gray[:, 2]), abs(gray[:, 6] - gray[:, -1]))
            relative = np.array(
                [np.median(near - far), (near > far + 8).mean(), np.quantile(near - far, 0.25)]
            )
            prior = probabilities("step", step_features(r, q), prior_weights()[1])[0, 1]
            observations.append(np.r_[f, relative, prior])
        if len(observations) == len(readers):
            v = np.stack(observations)
            values.append(np.r_[v.mean(axis=0), v.min(axis=0)[24:], np.ptp(v, axis=0)[24:]])
            paths.append(p)
    return np.asarray(paths).reshape(-1, 2, 2), np.asarray(values)


def bay_signals(x, weights):
    n = (x.shape[1] + 48) // 3
    belief = predict_head(x, weights, "bay")
    photo = np.sqrt(np.maximum(0, x[:, n - 1] * x[:, n + (n - 1 - 24)]))
    contrast = x[:, n + 1]  # weaker photograph's median panel-to-host RGB distance
    support = (contrast >= 21) | (x[:, n + (27 + 5 - 24)] >= 22)
    options = np.column_stack(
        [belief, np.sqrt(belief * photo), photo, np.cbrt(belief * photo * photo)]
    )
    return np.where(support[:, None], options, 0)


def approved_bays(paths, x, weights, policy, existing, g):
    if not len(paths):
        return [], np.empty(0)
    rule = policy["fourthSide"]
    scores = bay_signals(x, weights)[:, rule["mode"]]
    return select(paths, np.full(len(paths), 3), scores, scores >= rule["cut"], existing, g), scores


def supported_closures(paths, sources, features, anchored, g):
    """A finite optical trace can independently corroborate the side fixed by an eave."""
    from shapely.geometry import LineString

    result = np.zeros(len(paths), bool)
    if not len(paths):
        return result
    lengths = np.linalg.norm(paths[:, 1] - paths[:, 0], axis=1) * g
    units = (paths[:, 1] - paths[:, 0]) * g / np.maximum(lengths[:, None], 1e-6)
    mid = paths.mean(axis=1) * g
    # A repeated chromatic difference or a thin bright/dark parapet can survive a shadow.
    surface = (features[:, 1] >= 7) | (features[:, 7] >= 0.60) | (features[:, 10] >= 0.60)
    observed = np.flatnonzero((sources == 1) | (sources == 0))
    for i in np.flatnonzero(anchored & surface):
        sizes = lengths[observed] / lengths[i]
        nn = observed[
            (sizes >= 0.61)
            & (sizes <= 1.30)
            & (abs(units[observed] @ units[i]) >= 0.978)
            & (np.linalg.norm(mid[observed] - mid[i], axis=1) < 0.28 * lengths[i] + 0.38)
        ]
        line = LineString(paths[i] * g)
        for j in nn:
            if i == j or (sources[i] == 0 and sources[j] == 0):
                continue
            traced = LineString(paths[j] * g)
            if (
                traced.intersection(line.buffer(0.4, cap_style="flat")).length
                >= 0.76 * traced.length
                and line.intersection(traced.buffer(0.4, cap_style="flat")).length
                >= 0.66 * line.length
            ):
                result[i] = True
                break
    return result


def same_parapet(p, other, g, band):
    """Two long, overlapping sides can trace opposite rims of one photographed parapet."""
    a, b = np.asarray(p) * g, np.asarray(other) * g
    lens = np.linalg.norm([a[1] - a[0], b[1] - b[0]], axis=1)
    if min(lens) < 1.5 or min(lens) < 0.55 * max(lens):
        return False
    u = (a[1] - a[0]) / lens[0]
    v = (b[1] - b[0]) / lens[1]
    if abs(u @ v) < 0.988:
        return False
    along = (b - a[0]) @ u
    lo, hi = max(0, min(along)), min(lens[0], max(along))
    if hi - lo < 0.72 * min(lens):
        return False
    y = (b - a[0]) @ np.array([-u[1], u[0]])
    ends = np.interp([lo, hi], np.sort(along), y[np.argsort(along)])
    return max(abs(ends)) <= min(band, 0.13 * min(lens))


def unique_sides(marks, existing, g, band):
    known = list(existing)
    retained = []
    for m in marks:
        if any(same_parapet(m["points"], q, g, band) for q in known):
            continue
        retained.append(m)
        known.append(m["points"])
    return retained
