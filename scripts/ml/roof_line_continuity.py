"""Trace a measured fold along its native pixel profile and reconcile competing fold lines."""

import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.ndimage import uniform_filter1d
from shapely.geometry import LineString, Point, Polygon, box

from . import roof_ridge_spans as v11

REGISTRATION = v11.REGISTRATION.with_name("direct-roof-continuity-v12.json")
KINDS = ("ridge", "hip", "valley")
OFFSETS = np.array([-1.08, -0.76, -0.48, -0.24, 0, 0.24, 0.48, 0.76, 1.08])
FEATURES = (
    "plane_step",
    "inner_step",
    "cap",
    "narrow_cap",
    "step_agreement",
    "cap_agreement",
    "center_vs_side",
    "tangent_texture",
    "side_texture",
    "shape_similarity",
    "step_similarity",
    "cap_similarity",
    "material_change",
    "relative_step",
    "relative_cap",
    "lateral_dominance",
    "optical_support",
    "reference_contrast",
    "distance_from_seed",
    "ridge",
    "hip",
    "valley",
)

PAIR_FEATURES = (
    "winner_quality",
    "rival_quality",
    "quality_margin",
    "winner_probability",
    "rival_probability",
    "winner_span",
    "rival_span",
    "winner_overlap",
    "rival_overlap",
    "lateral_gap",
    "gap_variation",
    "angle_agreement",
    "winner_step",
    "rival_step",
    "winner_cap",
    "rival_cap",
    "step_margin",
    "cap_margin",
    "similar_step",
    "similar_cap",
    "winner_eave_depth",
    "rival_eave_depth",
    "ridge",
    "hip",
    "valley",
)


def unit(points):
    v = points[1] - points[0]
    length = float(np.linalg.norm(v))
    return v / max(length, 1e-8), length


def perpendicular(u):
    return np.array([-u[1], u[0]])


class Aerial:
    def __init__(self, photo, roof, g):
        self.g = g
        self.usable = roof.is_valid and not roof.is_empty and roof.geom_type == "Polygon"
        boundary = box(0, 0, photo.width - 1, photo.height - 1)
        valid = roof if self.usable else roof.buffer(0)
        self.roof = valid if boundary.covers(valid) else valid.intersection(boundary)
        self.gray, self.origin = v11.tone(photo, roof, g)
        self.step = max(0.27, 1.2 * g)
        self.safe = self.roof.buffer(1e-6 / g)
        self.pair_cache = {}
        self.diagonal = np.linalg.norm(np.asarray(roof.bounds[2:]) - roof.bounds[:2]) + 2

    def pixels(self, positions, normal, offsets):
        xy = positions[:, None, :] - self.origin + offsets[None, :, None] * normal / self.g
        return v11.parent.valley.sample(self.gray, xy)

    def trace(self, points):
        u, pixel_length = unit(points)
        if not self.usable or pixel_length * self.g < 1.2:
            return None
        middle = points.mean(0)
        cross = LineString([middle - u * self.diagonal, middle + u * self.diagonal]).intersection(
            self.roof
        )
        # Follow only the contiguous roof surface containing both ends of the seed.
        for geom in getattr(cross, "geoms", (cross,)):
            if geom.is_empty or geom.geom_type != "LineString":
                continue
            a, b = np.sort((np.array([geom.coords[0], geom.coords[-1]]) - points[0]) @ u * self.g)
            if a > 0.06 or b < pixel_length * self.g - 0.06:
                continue
            length = pixel_length * self.g
            reach = min(24.0, 2 * length + 2)
            lo, hi = max(a, -reach), min(b, length + reach)
            n = max(3, int(np.ceil((hi - lo) / self.step)) + 1)
            t = np.linspace(lo, hi, n)
            values = self.pixels(points[0] + t[:, None] * u / self.g, perpendicular(u), OFFSETS)
            return t, values, u, length
        return None


def measurements(t, values, lo, hi, kind):
    """The center and both roof faces must keep a compatible cross-section along the extension."""
    if hi <= lo:
        raise ValueError("Empty optical seed")
    ref = (t >= lo + 0.08 * (hi - lo)) & (t <= hi - 0.08 * (hi - lo))
    if not ref.any():
        ref[np.argmin(abs(t - (lo + hi) / 2))] = True

    def avg(v):
        return uniform_filter1d(v, 5, axis=0, mode="nearest")

    smooth = avg(values)
    left, right = values[:, :3].mean(1), values[:, -3:].mean(1)
    step = left - right
    cap = values[:, 4] - (values[:, 2] + values[:, 6]) / 2
    near = values[:, 3] - values[:, 5]
    narrow = values[:, 4] - (values[:, 3] + values[:, 5]) / 2
    mu_step, mu_cap = avg(step), avg(cap)
    abs_step, abs_cap = avg(abs(step)), avg(abs(cap))
    template = np.median(smooth[ref], axis=0)
    contrast = template - template.mean()
    profiles = smooth - smooth.mean(1, keepdims=True)
    cosine = (profiles @ contrast) / np.sqrt(
        (np.sum(profiles * profiles, axis=1) + 0.0005) * (contrast @ contrast + 0.0005)
    )
    step_ref = float(np.median(mu_step[ref]))
    cap_ref = float(np.median(mu_cap[ref]))
    flank = avg(abs(values[:, 0] - values[:, 2]) + abs(values[:, 8] - values[:, 6])) / 2
    changes = avg(abs(np.gradient(values, axis=0)))
    away = np.maximum.reduce([lo - t, t - hi, np.zeros(len(t))])
    return np.column_stack(
        [
            abs_step,
            avg(abs(near)),
            abs_cap,
            avg(abs(narrow)),
            abs(mu_step),
            abs(mu_cap),
            abs_cap + avg(abs(near)) - flank,
            changes[:, 4],
            changes[:, [1, 7]].max(1),
            cosine,
            mu_step * np.sign(step_ref),
            mu_cap * np.sign(cap_ref),
            np.minimum(abs(smooth[:, 1] - template[1]), abs(smooth[:, 7] - template[7])),
            np.minimum(3, abs(mu_step) / (abs(step_ref) + 0.025)),
            np.minimum(3, abs(mu_cap) / (abs(cap_ref) + 0.014)),
            abs(mu_step) + abs(mu_cap) - flank,
            np.minimum(abs_step + 0.6 * abs_cap, abs(mu_step) + abs(mu_cap) + 0.02),
            np.full(len(t), contrast.max() - contrast.min()),
            np.log1p(away),
            *(np.full(len(t), kind == k) for k in KINDS),
        ]
    ).astype(np.float32)


def score(x, weights, index):
    return v11.parent.sigmoid(x @ weights["kernel"][index] + weights["bias"][index])


def overlap(a, b, g, *, max_gap=1.55):
    """Measure lateral separation on the shared span, independent of the unshared endpoints."""
    u, la = unit(a)
    v, lb = unit(b)
    dot = float(u @ v)
    if min(la, lb) * g < 0.9 or abs(dot) < np.cos(np.deg2rad(9)):
        return None
    if dot < 0:
        b = b[::-1]
        v = -v
    axis = u + v
    axis /= np.linalg.norm(axis)
    n = perpendicular(axis)
    ax = (a - a[0]) @ axis
    bx = (b - a[0]) @ axis
    lo, hi = max(ax.min(), bx.min()), min(ax.max(), bx.max())
    if (hi - lo) * g < max(0.85, 0.38 * min(la, lb) * g):
        return None
    ts = lo + (hi - lo) * np.array([0.12, 0.32, 0.5, 0.68, 0.88])
    qa = a[0] + ((ts - ax[0]) / (ax[1] - ax[0]))[:, None] * (a[1] - a[0])
    qb = b[0] + ((ts - bx[0]) / (bx[1] - bx[0]))[:, None] * (b[1] - b[0])
    distance = abs((qa - qb) @ n) * g
    if distance.max() > max_gap or distance.mean() > max_gap * 0.9:
        return None
    return qa, qb, n


def separated(aerial, band, network, kind):
    a, b, n = band
    gap = abs(float((b[2] - a[2]) @ n)) * aerial.g
    # A narrow courtyard or slit still separates surfaces when the roof mask
    # resolves it. Test connectivity before applying the optical resolution limit.
    if not aerial.safe.covers(Polygon([a[0], a[-1], b[-1], b[0]]).convex_hull):
        return True
    if gap < max(0.22, 1.4 * aerial.g):
        return False
    # A third parallel fold or a roof step between the two rays indicates different faces.
    u = perpendicular(n)
    span = np.sort((a - a[2]) @ u)
    for line in network:
        if line["kind"] == kind:
            continue
        p = np.asarray(line["points"])
        v, length = unit(p)
        if length < 1e-7 or abs(v @ u) < 0.96:
            continue
        t = (p - a[2]) @ u
        lo, hi = max(t.min(), span[0]), min(t.max(), span[-1])
        if hi - lo < 0.45 * (span[-1] - span[0]):
            continue
        k = np.argmin(abs((a - a[2]) @ u - (hi + lo) / 2))
        near = p[0] + v * ((a[k] - p[0]) @ u / (v @ u))
        d = (b[k] - a[k]) @ n
        if abs(d) * aerial.g > 0.1 and 0.18 < ((near - a[k]) @ n) / d < 0.82:
            return True
    if gap < max(0.48, 3 * aerial.g):
        return False
    # Resolve a separate peak at each axis and a trough between them on the original pixels.
    # A single wide cap has just one peak in transverse curvature.
    first, second = a, b
    if (b[2] - a[2]) @ n < 0:
        first, second = b, a
    width = (second - first) @ n * aerial.g
    fractions = np.linspace(-0.45, 1.45, 23)
    xy = first[:, None] + width[:, None, None] * fractions[None, :, None] * n / aerial.g
    values = v11.parent.valley.sample(aerial.gray, xy - aerial.origin)
    k = max(2, min(5, int(round(0.25 / (gap * (fractions[1] - fractions[0]))))))
    if np.ptp(values, axis=1).mean() < 0.034:
        return True
    curvature = values[:, k:-k] - (values[:, : -2 * k] + values[:, 2 * k :]) / 2
    x = fractions[k:-k]
    bands = [(abs(x - c) < 0.22) for c in (0, 0.5, 1)]
    if not all(mask.any() for mask in bands):
        return False
    for sign in (1, -1):
        peaks = [np.max(sign * curvature[:, mask], axis=1) for mask in bands]
        if (
            np.count_nonzero(np.minimum(peaks[0], peaks[2]) > np.maximum(0.030, peaks[1] + 0.020))
            >= 4
        ):
            return True
    return False


def pair_inputs(aerial, winner, rival, band, winner_score, rival_score):
    a = np.array(winner["points"])
    b = np.array(rival["points"])
    pa, pb, n = band
    g = aerial.g
    ua, la = unit(a)
    ub, lb = unit(b)
    shared = np.linalg.norm(pa[-1] - pa[0]) / 0.76
    dist = abs((pa - pb) @ n) * g
    stats = []
    for station in (pa, pb):
        pixels = aerial.pixels(station, n, OFFSETS)
        step = np.median(pixels[:, :3].mean(1) - pixels[:, -3:].mean(1))
        cap = np.median(pixels[:, 4] - (pixels[:, 2] + pixels[:, 6]) / 2)
        stats.append((step, cap))
    (s1, c1), (s2, c2) = stats
    depths = [min(Point(p).distance(aerial.roof.boundary) for p in span) * g for span in (a, b)]
    return np.array(
        [
            winner_score,
            rival_score,
            winner_score - rival_score,
            winner.get("score", 0),
            rival.get("score", 0),
            np.log1p(la * g),
            np.log1p(lb * g),
            shared / la,
            shared / lb,
            dist.mean(),
            np.ptp(dist),
            abs(ua @ ub),
            abs(s1),
            abs(s2),
            abs(c1),
            abs(c2),
            abs(s1) - abs(s2),
            abs(c1) - abs(c2),
            s1 * np.sign(s2),
            c1 * np.sign(c2),
            *np.log1p(depths),
            *(winner["kind"] == k for k in KINDS),
        ],
        dtype="f",
    )


def may_displace(aerial, winner, rival, band, network, weights, threshold, sw, sr):
    def span(row):
        return (row["kind"], tuple(map(tuple, row["points"])))

    key = (
        span(winner),
        span(rival),
        sw,
        sr,
        winner.get("score"),
        rival.get("score"),
        tuple(span(row) for row in network if row["kind"] != rival["kind"]),
    )
    if key not in aerial.pair_cache:
        probability = -1.0
        if not separated(aerial, band, network, rival["kind"]):
            x = pair_inputs(aerial, winner, rival, band, sw, sr)
            probability = float(v11.parent.sigmoid(x @ weights["pair"] + weights["pairBias"]))
        aerial.pair_cache[key] = probability
    return aerial.pair_cache[key] >= threshold


def known_junction(endpoint, seed_id, direction, network, points, g):
    for row in network:
        p = np.asarray(row["points"])
        if row["id"] == seed_id or abs(unit(p)[0] @ direction) > 0.94:
            continue
        if LineString(p).distance(Point(endpoint)) * g <= 0.55:
            return True
    return any(np.linalg.norm(endpoint - point) * g <= 0.55 for point in points)


def next_stop(endpoint, direction, limit, network, seed_id, g):
    """Nearest transverse fold ahead; intersections never jump over a neighbouring roof face."""
    stop = limit
    found = False
    n = perpendicular(direction)
    for row in network:
        if row["id"] == seed_id:
            continue
        p = (np.asarray(row["points"]) - endpoint) * g
        axis, _ = unit(p)
        if abs(axis @ direction) > 0.93:
            continue
        cross = p @ n
        if cross.min() <= 0 <= cross.max() and abs(cross[1] - cross[0]) > 1e-8:
            t = (p[0] + (p[1] - p[0]) * (-cross[0] / (cross[1] - cross[0]))) @ direction
        else:
            j = int(np.argmin(abs(cross)))
            if abs(cross[j]) > 0.48:
                continue
            t = p[j] @ direction
        if 0.65 < t <= stop + 0.001:
            stop = float(t)
            found = True
    return min(stop, limit), found


def witness(endpoint, axis, reach, network, seed, g):
    """Independent same-type support *beyond* the old endpoint, measured in metres."""
    extent = 0.0
    for row in network:
        if row["id"] == seed["id"] or row["kind"] != seed["kind"]:
            continue
        pts = (np.asarray(row["points"]) - endpoint) * g
        v, _ = unit(pts)
        if abs(v @ axis) < 0.976:
            continue
        at = pts @ axis
        lo, hi = max(0.0, at.min()), min(reach, at.max())
        if hi - lo < 1.1:
            continue
        cross = pts @ perpendicular(axis)
        gaps = np.interp([lo, hi], at[np.argsort(at)], cross[np.argsort(at)])
        if max(abs(gaps)) <= 1.45:
            extent = max(extent, hi - lo)
    return extent


def sustained_length(at, prob, limit, threshold, step):
    take = (at >= 0.15) & (at <= limit + 0.04)
    ds = at[take]
    ps = prob[take]
    if not len(ds):
        return 0.0
    good = ps >= threshold
    last = 0.0
    bad = 0
    mass = 0.0
    for i, (t, passage) in enumerate(zip(ds, good, strict=True)):
        bad = 0 if passage else bad + 1
        mass += passage
        if bad * step > 0.86 or (i >= 4 and mass / (i + 1) < 0.56):
            break
        if passage:
            last = float(t)
    return min(limit, last + 0.35 * step) if last else 0.0


def prepare_layer(aerial, layer, weights):
    aerial.pair_cache.clear()
    rows = layer["lines"]
    nodes = [r["point"] for r in layer.get("apexes", [])]
    trace = {}
    ranked = []
    for i, row in enumerate(rows):
        if row["kind"] not in KINDS or len(row["points"]) != 2:
            continue
        line = np.asarray(row["points"], float)
        obs = aerial.trace(line)
        if obs is None:
            continue
        t, values, u, length = obs
        x = measurements(t, values, 0, length, row["kind"])
        inside = (t >= 0) & (t <= length)
        if not inside.any():
            continue
        opts = score(x, weights, 0)
        along = score(x, weights, 1)
        ends = sum(known_junction(q, row["id"], u, rows, nodes, aerial.g) for q in line)
        ranking = np.r_[x[inside].mean(0), row.get("score", 0), ends]
        priority = float(ranking @ weights["rank"] + weights["rankBias"])
        continuity = np.sqrt(along * opts) * (x[:, FEATURES.index("optical_support")] >= 0.013)
        trace[i] = (t, u, length, continuity, priority)
        ranked.append((priority, i))
    order = sorted(ranked, key=lambda p: (-p[0], rows[p[1]]["id"]))
    return trace, order


def reconstruct(aerial, layer, weights, policy, prepared=None):
    rows = layer["lines"]
    nodes = [r["point"] for r in layer.get("apexes", [])]
    if not aerial.usable or all(
        not p["deduplicate"] and not p.get("reconcile") and min(p["extend"], p["bridge"]) >= 1
        for p in policy.values()
    ):
        return layer
    trace, order = prepare_layer(aerial, layer, weights) if prepared is None else prepared
    # Lock an independently witnessed through-ridge only when it resolves an existing
    # pair. Ordinary supported end extensions can still proceed on the other roofs.
    composite = {k for k in KINDS if policy[k].get("reconcile")}
    if composite:
        core = {k: {**p, "reconcile": False} for k, p in policy.items()}
        extent = reconstruct(aerial, layer, weights, core, (trace, order))
        chain = {
            k: {
                **p,
                "reconcile": False,
                "extend": 1,
                "bridge": p["reconcile"],
                "chainOnly": True,
                "nodeOnly": True,
                "deduplicate": True,
                "guard": "simpler",
                "minSafe": 0.78,
                "maxGap": 1.55,
            }
            if k in composite
            else {**core[k], "extend": 1, "bridge": 1, "deduplicate": False}
            for k, p in policy.items()
        }
        joined = reconstruct(aerial, layer, weights, chain, (trace, order))
        replaced = {
            k
            for k in composite
            if any(r.get("source") == "throughRidge" and r["kind"] == k for r in joined["lines"])
        }
        return {
            **extent,
            "lines": [r for r in extent["lines"] if r["kind"] not in replaced]
            + [r for r in joined["lines"] if r["kind"] in replaced],
        }
    kept = []
    removed = {}
    for _, i in order:
        row = rows[i]
        for j in kept:
            other = rows[j]
            if (
                row["kind"] != other["kind"]
                or not policy[row["kind"]]["deduplicate"]
                or policy[row["kind"]]["chainOnly"]
            ):
                continue
            band = overlap(
                np.array(row["points"]),
                np.array(other["points"]),
                aerial.g,
                max_gap=policy[row["kind"]].get("maxGap", 1.55),
            )
            nearby = [r for k, r in enumerate(rows) if k not in (i, j)]
            if band is not None and may_displace(
                aerial,
                other,
                row,
                (band[1], band[0], band[2]),
                nearby,
                weights,
                policy[row["kind"]]["minSafe"],
                trace[j][-1],
                trace[i][-1],
            ):
                removed[i] = j
                break
        if i not in removed:
            kept.append(i)
    accepted = [r for i, r in enumerate(rows) if i not in removed]
    proposed = []
    additions = []
    for i, old in enumerate(rows):
        if i in removed:
            continue
        if i not in trace:
            proposed.append(old)
            continue
        t, u, length, along, priority = trace[i]
        kind = old["kind"]
        rule = policy[kind]
        cut = rule["extend"]
        points = np.array(old["points"], float)
        edited = points.copy()
        if min(cut, rule["bridge"]) < 1:
            for end, direction in ((0, -u), (1, u)):
                distances = -t[::-1] if end == 0 else t - length
                prob = along[::-1] if end == 0 else along
                limit, transverse = next_stop(
                    points[end], direction, max(0.0, distances[-1]), accepted, old["id"], aerial.g
                )
                if limit < 0.55:
                    continue
                start_node = known_junction(
                    points[end], old["id"], direction, accepted, nodes, aerial.g
                )
                shared = witness(points[end], direction, limit, rows, old, aerial.g)
                if start_node and (kind != "ridge" or shared < 1.35 or not transverse):
                    continue
                threshold = rule["bridge"] if start_node else cut
                if threshold >= 1:
                    continue
                support = sustained_length(distances, prob, limit, threshold, aerial.step)
                if support < 0.48:
                    continue
                at_boundary = (
                    Point(points[end] + limit * direction / aerial.g).distance(aerial.roof.boundary)
                    * aerial.g
                    <= 0.06
                )
                near_node = (transverse or at_boundary) and limit - support <= max(
                    0.66, 1.9 * aerial.step
                )
                if rule["nodeOnly"] and not near_node:
                    continue
                extent = limit if near_node else support
                # A through-ridge is a new graph edge sharing the existing junction. It must
                # reach another independently located node with evidence from both directions.
                if start_node and (not near_node or extent < 1.8 or shared < 0.25 * extent):
                    continue
                target = points[end] + direction * extent / aerial.g
                if rule["chainOnly"]:
                    if (
                        not start_node
                        or (rule.get("strongChain") and min(length, extent) < 4.0)
                        or priority < 0.7
                        or shared < 0.4 * extent
                        or extent > 1.6 * length
                        or not any(
                            r["id"] != old["id"]
                            and (not rule.get("strongChain") or r["kind"] == "ridge")
                            and abs(unit(np.asarray(r["points"]))[0] @ direction) < 0.93
                            and LineString(r["points"]).distance(Point(target)) * aerial.g <= 0.13
                            for r in accepted
                        )
                    ):
                        continue
                if not aerial.safe.covers(LineString([points[end], target])):
                    continue
                if start_node:
                    additions.append(
                        (
                            priority,
                            dict(
                                **{
                                    k: v
                                    for k, v in old.items()
                                    if k not in ("id", "points", "source")
                                },
                                id=f"continuity-{old['id']}-{end}",
                                source="throughRidge",
                                points=[points[end].round(4).tolist(), target.round(4).tolist()],
                            ),
                        )
                    )
                else:
                    edited[end] = target
        if not np.array_equal(edited, points) and aerial.safe.covers(LineString(edited)):
            proposed.append(
                {**old, "points": edited.round(4).tolist(), "positionSource": "pixelContinuation"}
            )
        else:
            proposed.append(old)
    # A lower-ranked trace may also cover unique roof beyond the shared rail. Remove the
    # shared interval, keeping an independently long remainder unless the winning line grew over it.
    priorities = {rows[i]["id"]: priority for priority, i in order}
    fallback = [rows[i] for i in removed]
    choices = [(priorities.get(r["id"], 0), r) for r in proposed + fallback] + additions
    chain_ids = {r["id"] for _, r in additions}
    chain_ids.update(r["id"].removeprefix("continuity-").rsplit("-", 1)[0] for _, r in additions)
    chosen = []
    chosen_scores = {}
    by_id = {}
    for strength, row in sorted(choices, key=lambda v: (-v[0], v[1]["id"])):
        parts = [row]
        if row["kind"] in KINDS and policy[row["kind"]]["deduplicate"]:
            for other in chosen:
                if row["kind"] != other["kind"] or (
                    policy[row["kind"]]["chainOnly"] and other["id"] not in chain_ids
                ):
                    continue
                parts = [
                    tail
                    for piece in parts
                    for tail in unique_parts(
                        aerial,
                        piece,
                        other,
                        rows,
                        weights,
                        policy[row["kind"]]["minSafe"],
                        strength,
                        chosen_scores[other["id"]],
                        policy[row["kind"]].get("maxGap", 1.55),
                    )
                ]
        if len(parts) > 1:
            parts = [
                {**r, "id": row["id"] if i == 0 else f"{row['id']}-remainder-{i + 1}"}
                for i, r in enumerate(parts)
            ]
        chosen_scores.update({r["id"]: strength for r in parts})
        chosen.extend(parts)
        by_id[row["id"]] = parts
    lines = [part for _, r in choices for part in by_id[r["id"]]]
    for k, rule in policy.items():
        if not rule.get("guard"):
            continue
        previous = [r for r in rows if r["kind"] == k]
        current = [r for r in lines if r["kind"] == k]
        if previous == current:
            continue
        delta = possible_doubles(current, aerial.g) - possible_doubles(previous, aerial.g)
        if delta > 0 or (
            rule["guard"] == "simpler"
            and (
                delta >= 0
                or len(current) > len(previous) - int(bool(rule.get("strongChain")))
                or not any(r.get("source") == "throughRidge" for r in current)
            )
        ):
            lines = [r for r in lines if r["kind"] != k] + previous
    return {**layer, "lines": lines}


def possible_doubles(rows, g):
    from itertools import combinations

    axes = [np.asarray(row["points"]) for row in rows]
    return sum(overlap(a, b, g) is not None for a, b in combinations(axes, 2))


def unique_parts(aerial, row, other, network, weights, threshold, sr, sw, max_gap=1.55):
    a = np.asarray(row["points"])
    b = np.asarray(other["points"])
    band = overlap(a, b, aerial.g, max_gap=max_gap)
    competitors = [r for r in network if r["id"] not in (row["id"], other["id"])]
    if band is None or not may_displace(
        aerial, other, row, (band[1], band[0], band[2]), competitors, weights, threshold, sw, sr
    ):
        return [row]
    return remainders(aerial, row, other)


def remainders(aerial, row, other):
    a, b = np.asarray(row["points"]), np.asarray(other["points"])
    axis, length = unit(a)
    lo, hi = np.sort((b - a[0]) @ axis)
    result = []
    for start, end in ((0, max(0.0, lo)), (min(length, hi), length)):
        if (end - start) * aerial.g < max(1.65, 0.20 * length * aerial.g):
            continue
        p = (a[0] + np.array([start, end])[:, None] * axis).round(4)
        if aerial.safe.covers(LineString(p)):
            ident = row["id"] if not result else row["id"] + "-remainder"
            result.append(
                {**row, "id": ident, "points": p.tolist(), "positionSource": "uniqueRemainder"}
            )
    return result


@lru_cache(maxsize=2)
def registered(raw):
    card = json.loads(raw)
    if (
        hashlib.sha256(v11.REGISTRATION.read_bytes()).hexdigest()
        != card["parentRegistrationSha256"]
    ):
        raise ValueError("The parent roof detector differs from the locked model")
    p = REGISTRATION.with_name(card["weightsFile"])
    if (
        hashlib.sha256(p.read_bytes()).hexdigest() != card["checkpointSha256"]
        or card["features"] != list(FEATURES)
        or card["pairFeatures"] != list(PAIR_FEATURES)
    ):
        raise ValueError("The continuity weights differ from the registration")
    with np.load(p, allow_pickle=False) as z:
        weights = {k: z[k] for k in ("kernel", "bias", "rank", "rankBias", "pair", "pairBias")}
    if (
        weights["kernel"].shape != (2, len(FEATURES))
        or weights["bias"].shape != (2,)
        or weights["rank"].shape != (len(FEATURES) + 2,)
        or weights["rankBias"].shape != ()
        or weights["pair"].shape != (len(PAIR_FEATURES),)
        or weights["pairBias"].shape != ()
        or not all(np.isfinite(v).all() for v in weights.values())
    ):
        raise ValueError("Invalid native continuity weights")
    return card, weights


def drawing(photo, roof, g, base, weights, card):
    if not roof.is_valid or roof.is_empty or roof.geom_type != "Polygon":
        return {**base, "version": card["version"], "checkpointSha256": card["checkpointSha256"]}
    frame = Aerial(photo, roof, g)
    auto = reconstruct(frame, base, weights, card["automatic"])
    review = reconstruct(frame, base["reviewCrests"], weights, card["review"])
    return {
        **auto,
        "version": card["version"],
        "checkpointSha256": card["checkpointSha256"],
        "reviewCrests": review,
        "status": "predicted" if auto["lines"] or auto["apexes"] else "no_supported_lines",
    }


def predict(photo, roof, g):
    card, weights = registered(REGISTRATION.read_bytes())
    return drawing(photo, roof, g, v11.predict(photo, roof, g), weights, card)
