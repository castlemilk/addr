"""Complete machine-drawn creases at an observed junction using the earlier aerial and laser survey."""

import hashlib
import json
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.special import expit
from shapely.geometry import LineString, Point

from . import roof_gable_abutments as parent
from . import roof_point_folds as planes

geometry = parent.earlier.geometry
VERSION = "surveyed-endpoint-completion-v25"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
FEATURES = (
    "crest",
    "trough",
    "absolute_grade",
    "residual",
    "gain",
    "offset",
    "slope_balance",
    "relief_to_noise",
)
MACHINE = (
    parent.earlier.spans.MACHINE
    | parent.weighted.VALLEY_SOURCES
    | {"weightedValley", "steppedWingRidge"}
)
unit = geometry.unit
intersection = parent.earlier.intersect


def features(xyz, p):
    fit = planes.fit(xyz, p, width=1.36, search=0.64)
    if fit is None:
        return None
    return np.array(
        [
            min(fit.left, -fit.right),
            min(-fit.left, fit.right),
            abs(fit.grade),
            fit.residual,
            fit.gain,
            abs(fit.offset),
            abs(fit.left + fit.right),
            fit.gain / (0.05 + fit.residual),
        ]
    )


def probability(x, weights):
    if x is None:
        return 0.0
    return float(
        expit(((x - weights["mean"]) / weights["scale"]) @ weights["coef"] + weights["bias"])
    )


class Evidence:
    def __init__(self, photo, roof, g, xyz, original, weights):
        self.image = parent.Aerial(photo, roof, g, original)
        self.g, self.roof, self.xyz, self.weights = g, roof, xyz, weights
        self.cache = {}
        secondary = parent.earlier.fold_retrace.extract(photo, roof, g)[0] * g
        self.optical = np.concatenate([self.image.lines, secondary])
        self.axes = np.asarray([unit(p)[0] for p in self.optical]).reshape(-1, 2)

    def score(self, p, kind):
        a = np.round(p, 3)
        key = min(a.tobytes(), a[::-1].tobytes())
        if key not in self.cache:
            self.cache[key] = features(self.xyz, p)
        return probability(self.cache[key], self.weights[kind])

    def guides(self, p):
        # Follow the measured bearing unless a longer photographed fold agrees with its axis.
        u, ln = unit(p)
        n = geometry.perpendicular(u)
        options = []
        for q in self.optical[abs(self.axes @ u) >= 0.979]:
            t = np.sort((q - p[0]) @ u)
            length = t[1] - t[0]
            if length < 2.3 or min(t[1], ln) - max(0, t[0]) < 0.45 * min(ln, length):
                continue
            off = np.max(abs((q - p[0]) @ n))
            if off <= 0.62:
                options.append((length / (1 + 1.8 * off), q))
        return [p, *(q for _, q in sorted(options, key=lambda v: -v[0])[:3])]


def project(point, line):
    u, _ = unit(line)
    return line[0] + ((point - line[0]) @ u) * u


def contrast(frame, p):
    u, length = unit(p)
    n = geometry.perpendicular(u)
    at = np.linspace(0.10, 0.90, max(9, int(length / 0.23)))
    xy = p[0] + at[:, None] * (p[1] - p[0])
    # A crease can be a light/dark change between faces or a narrow ridge cap.
    left, mid, right = [frame.image.sample(xy + d * n) for d in (-0.24, 0, 0.24)]
    strength = np.maximum(abs(left - right), abs(mid - 0.5 * (left + right)))
    return float(np.nanmedian(strength))


def transverse_cuts(frame, a, b, i, j, u, v, valleys):
    optical = list(frame.optical[abs(frame.axes @ u) < 0.38])
    axis, _ = unit(np.array([np.zeros(2), u + v]))
    normal = geometry.perpendicular(axis)
    width = abs((b[j] - a[i]) @ normal)
    cuts = []
    for row in valleys:
        line = np.asarray(row["points"]) * frame.g
        direction, _ = unit(line)
        if abs(direction @ normal) < 0.70:
            continue
        rel = (line.mean(0) - 0.5 * (a[i] + b[j])) @ normal
        if abs(rel) > width / 2 + 0.85:
            continue
        centre = (line.mean(0) - a[i]) @ axis
        for at in np.arange(centre - 1.15, centre + 1.16, 0.15):
            if not -1.1 <= at <= (b[j] - a[i]) @ axis + 1.1:
                continue
            origin = a[i] + at * axis
            cut = np.array([origin - (width + 1) * normal, origin + (width + 1) * normal])
            points = np.array([intersection(a, cut), intersection(b, cut)])
            strength = contrast(frame, points)
            if strength >= 7:
                cuts.append((strength, cut))
    optical.extend(q for _, q in sorted(cuts, key=lambda x: -x[0])[:10])
    return optical


def surface_step(xyz, edge):
    across, width = unit(edge)
    axis = geometry.perpendicular(across)
    rel = xyz[:, :2] - edge.mean(0)
    along, side = rel @ across, rel @ axis
    keep = (abs(along) < 0.54 * width) & (abs(side) < 2.65)
    along, side, z = along[keep], side[keep], xyz[keep, 2]
    if len(z) < 28:
        return None
    z = z - np.median(z)
    design = np.column_stack((np.ones(len(z)), along, side))
    best = None
    for offset in (0.0, -0.20, 0.20, -0.40, 0.40):
        coefs = []
        errors = []
        for sign in (-1, 1):
            d = sign * (side - offset)
            k = (d >= 0.32) & (d <= 2.25)
            if k.sum() < 11 or min((k & (along < 0)).sum(), (k & (along > 0)).sum()) < 4:
                break
            c, _, rank, _ = np.linalg.lstsq(design[k], z[k], rcond=None)
            residual = abs(z - design @ c)
            k &= residual <= max(0.095, 2.6 * np.median(residual[k]))
            if k.sum() < 9 or rank != 3:
                break
            c, _, rank, _ = np.linalg.lstsq(design[k], z[k], rcond=None)
            err = float(np.quantile(abs(z[k] - design[k] @ c), 0.85))
            if rank != 3 or err > 0.12 or abs(c[2]) > 0.22:
                break
            coefs.append(c)
            errors.append(err)
        if len(coefs) != 2 or coefs[0][1] * coefs[1][1] >= -0.025:
            continue
        # Points close to the cut must agree with the plane on their own side.
        # This distinguishes a vertical step from two slopes meeting at one elevation.
        jumps = []
        for t in (-0.36, -0.19, 0.0, 0.19, 0.36):
            central = abs(along - width * t) <= min(0.40, 0.15 * width)
            c0, c1 = coefs
            jump = (c1 - c0) @ np.array([1.0, width * t, offset])
            if abs(jump) < 0.19:
                continue
            if all(
                np.count_nonzero(
                    k := central & (sign * (side - offset) > 0.09) & (sign * (side - offset) < 0.83)
                )
                >= 2
                and np.median(abs(z[k] - design[k] @ c)) < 0.14
                for sign, c in ((-1, c0), (1, c1))
            ):
                jumps.append(round(float(jump), 3))
        if len(jumps) >= 2:
            cost = sum(errors) + 0.07 * abs(offset) - 0.015 * len(jumps)
            if best is None or cost < best[0]:
                best = (cost, dict(jumpsM=jumps, registrationM=offset))
    return best


def contact_guides(frame, p, i, cut):
    near, far = p[[i, 1 - i]]
    outward, _ = unit(np.array([far, near]))
    options = []
    # At the joint one continuous photographed guide, or two overlapping fragments,
    # must support the projected ridge. Laser evidence is checked separately.
    guides = frame.guides(p)
    projected = intersection(p, cut)
    if projected is None:
        return []
    normal = geometry.perpendicular(outward)
    guides.extend(
        np.array([far, projected + shift * normal]) for shift in (-0.6, -0.3, 0.0, 0.3, 0.6)
    )
    for guide in guides:
        tip = intersection(guide, cut)
        if tip is None:
            continue
        move = tip - near
        reach = move @ outward
        if not -0.90 <= reach <= 14.0 or abs(move @ geometry.perpendicular(outward)) > 1.20:
            continue
        u, _ = unit(np.array([far, tip]))
        n = geometry.perpendicular(u)
        segments = []
        for line in frame.optical[abs(frame.axes @ u) >= 0.974]:
            if np.max(abs((line - tip) @ n)) <= 0.54:
                a, b = np.sort((line - tip) @ u)
                if b >= -max(3.0, reach + 1.2) and a < 0.65:
                    segments.append((a, b))
        last = min((max(a, 0.0, -b) for a, b in segments), default=10.0)
        shaft = np.array([tip - u * min(max(reach + 1.0, 2.8), np.linalg.norm(tip - far)), tip])
        light = contrast(frame, shaft)
        if last > 1.30 and light < 8:
            continue
        if reach > 2.0:
            at = np.linspace(-reach, 0.0, max(4, int(2 * reach)))
            photographic = np.mean(
                [any(a - 0.55 <= t <= b + 0.55 for a, b in segments) for t in at]
            )
            if photographic < 0.70 and light < 8:
                continue
        else:
            photographic = 1.0
        deviation = abs((tip - project(tip, p)) @ n)
        cost = (
            0.16 * min(last, 2.0)
            + 0.20 * deviation
            + 0.2 * (1 - photographic)
            - 0.030 * min(light, 45.0)
        )
        options.append((cost, tip))
    return sorted(options, key=lambda v: v[0])[:2]


def shadows_at(frame, edge, valleys):
    u, width = unit(edge)
    line = LineString(edge)
    near = line.buffer(1.05, cap_style="round")
    found = []
    for row in valleys:
        p = np.asarray(row["points"]) * frame.g
        v, length = unit(p)
        if abs(u @ v) < 0.73 or near.intersection(LineString(p)).length < max(
            0.62, 0.52 * length, 0.24 * min(length, width)
        ):
            continue
        # Preserve a trough where returns on the same physical roof face support it.
        n = geometry.perpendicular(u)
        d = (p.mean(0) - edge[0]) @ n
        side = np.sign(d) * ((frame.xyz[:, :2] - edge[0]) @ n) > 0.24
        if (
            abs(d) > 0.28
            and side.sum() > 30
            and probability(features(frame.xyz[side], p), frame.weights["valley"])
            >= frame.weights["valley"]["threshold"]
        ):
            continue
        found.append(row["id"])
    return found


def terminal_fragment(frame, rows, start, end, tip):
    # When the detector has split one long crest, extend its last fragment.
    # Extending the evidence-bearing fragment through its neighbour would duplicate the ridge.
    p = np.asarray(start["points"]) * frame.g
    u, _ = unit(np.array([p[1 - end], tip]))
    n = geometry.perpendicular(u)
    last, key, index = 0.0, start["id"], end
    reach = (tip - p[end]) @ u
    for row in rows:
        if row["id"] == start["id"]:
            continue
        q = np.asarray(row["points"]) * frame.g
        v, _ = unit(q)
        t = (q - p[end]) @ u
        at = int(np.argmax(t))
        if (
            abs(v @ u) > 0.974
            and max(abs((q - p[end]) @ n)) < 0.62
            and min(t) < 0.55
            and last + 0.3 < t[at] <= reach + 0.30
        ):
            last, key, index = t[at], row["id"], at
    return key, index, tip


def gable_candidates(frame, lines, protected):
    ridges = [
        r
        for r in lines
        if r["kind"] == "ridge" and r["id"] not in protected and r.get("source") in MACHINE
    ]
    valleys = [
        r
        for r in lines
        if r["kind"] == "valley" and r["id"] not in protected and r.get("source") in MACHINE
    ]
    if not valleys:
        return []
    best = {}
    for ra, rb in combinations(ridges, 2):
        a, b = (np.asarray(r["points"]) * frame.g for r in (ra, rb))
        i, j = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=2)), (2, 2))
        u, la = unit(a[[1 - i, i]])
        v, lb = unit(b[[j, 1 - j]])
        n = geometry.perpendicular(u)
        delta = b[j] - a[i]
        if (
            min(la, lb) < 2.5
            or u @ v < 0.93
            or not 0.78 <= abs(n @ delta) <= 8.2
            or not -1.45 <= delta @ u <= 15.0
        ):
            continue
        for cut in transverse_cuts(frame, a, b, i, j, u, v, valleys):
            cu, cl = unit(cut)
            if cl < 1.25 or cl < 0.52 * abs(n @ delta):
                continue
            # Cheap spatial rejection before consulting the photo guides and the surveys.
            pa, pb = intersection(a, cut), intersection(b, cut)
            if (
                pa is None
                or pb is None
                or not -1.15 <= (pa - a[i]) @ u <= 14.3
                or not -1.15 <= (b[j] - pb) @ v <= 14.3
            ):
                continue
            t = np.sort((np.array([pa, pb]) - cut[0]) @ cu)
            if min(t[1], cl) - max(0, t[0]) < 0.58 * (t[1] - t[0]):
                continue
            left, right = contact_guides(frame, a, i, cut), contact_guides(frame, b, j, cut)
            for cost_a, end_a in left:
                for cost_b, end_b in right:
                    edge = np.array([end_a, end_b])
                    false = shadows_at(frame, edge, valleys)
                    if not false:
                        continue
                    # Verify the full ridges and each newly drawn part using the trained weights.
                    evidence = []
                    for p, k, e in ((a, i, end_a), (b, j, end_b)):
                        full = np.array([p[1 - k], e])
                        direction, length = unit(full)
                        reach = np.linalg.norm(e - p[k])
                        # Laser returns right at a height step belong to two roofs.
                        # Establish continuation on this face up to the photographed cut.
                        section = np.array(
                            [
                                e - direction * min(length, max(3.6, reach + 1.35)),
                                e - 0.5 * direction,
                            ]
                        )
                        confidence = min(frame.score(full, "ridge"), frame.score(section, "ridge"))
                        if confidence < frame.weights["ridge"]["threshold"]:
                            break
                        evidence.append(round(confidence, 4))
                    if len(evidence) != 2:
                        continue
                    step = surface_step(frame.xyz, edge)
                    if step is None:
                        continue
                    cost = (
                        cost_a
                        + cost_b
                        + 2.7 * (abs(cu @ u) + abs(cu @ v))
                        + 2 * step[0]
                        - 0.045 * min(contrast(frame, edge), 45)
                    )
                    ends = [
                        terminal_fragment(frame, ridges, r, k, t)
                        for r, k, t in ((ra, i, end_a), (rb, j, end_b))
                    ]
                    key = tuple(k for k, _, _ in ends)
                    if key not in best or cost < best[key][0]:
                        best[key] = (
                            cost,
                            dict(
                                ends=ends,
                                edge=edge,
                                removed=false,
                                evidence=dict(**step[1], ridgeScores=evidence),
                            ),
                        )
    return sorted(best.values(), key=lambda v: v[0])


def valley_candidates(frame, lines, protected):
    rows = [
        r
        for r in lines
        if r["kind"] == "valley" and r["id"] not in protected and r.get("source") in MACHINE
    ]
    choices = []
    for first, second in combinations(rows, 2):
        a, b = (np.asarray(r["points"]) * frame.g for r in (first, second))
        i, j = np.unravel_index(np.argmin(np.linalg.norm(a[:, None] - b, axis=2)), (2, 2))
        gap = float(np.linalg.norm(a[i] - b[j]))
        if not 0.22 <= gap <= 2.65:
            continue
        u, la = unit(a[[1 - i, i]])
        v, lb = unit(b[[1 - j, j]])
        if abs(u @ v) > 0.88 or min(la, lb) < 1.8:
            continue
        best = None
        for ga in frame.guides(a):
            for gb in frame.guides(b):
                tip = intersection(ga, gb)
                if tip is None:
                    continue
                # Keep a junction that already carries a third branch within its
                # image resolution. Bring the free arm into that existing node.
                anchors = [
                    xy
                    for xy in (a[i], b[j])
                    if np.linalg.norm(tip - xy) <= max(0.16, 1.25 * frame.g)
                    and any(
                        np.min(np.linalg.norm(np.asarray(r["points"]) * frame.g - xy, axis=1))
                        <= 0.12
                        for r in lines
                        if r["id"] not in (first["id"], second["id"])
                    )
                ]
                if len(anchors) == 1:
                    tip = anchors[0]
                shifts = [tip - a[i], tip - b[j]]
                if any(
                    not -0.22 <= (d @ w) <= 2.5 or abs(d @ geometry.perpendicular(w)) > 0.38
                    for d, w in zip(shifts, (u, v), strict=True)
                ):
                    continue
                conf = []
                uncovered = 0.0
                for p, k in ((a, i), (b, j)):
                    full = np.array([p[1 - k], tip])
                    x, length = unit(full)
                    nearby = np.array([tip - x * min(3.4, length), tip])
                    score = min(frame.score(full, "valley"), frame.score(nearby, "valley"))
                    if score < frame.weights["valley"]["threshold"]:
                        break
                    # Require a visible seam on both arms leading into the common corner.
                    end_dist = []
                    for line in frame.optical[abs(frame.axes @ x) > 0.97]:
                        if max(abs((line - tip) @ geometry.perpendicular(x))) > 0.44:
                            continue
                        ts = np.sort((line - tip) @ x)
                        if ts[0] < -0.75:
                            end_dist.append(max(-ts[1], ts[0], 0.0))
                    if not end_dist or min(end_dist) > 0.95:
                        break
                    uncovered += min(end_dist)
                    conf.append(score)
                if len(conf) != 2:
                    continue
                cost = uncovered + 0.25 * sum(np.linalg.norm(d) for d in shifts) - 0.35 * min(conf)
                if best is None or cost < best[0]:
                    best = (
                        cost,
                        dict(
                            ends=[(first["id"], int(i), tip), (second["id"], int(j), tip)],
                            removed=[],
                            evidence=dict(
                                gapBeforeM=round(gap, 4), valleyScores=np.round(conf, 4).tolist()
                            ),
                        ),
                    )
        if best:
            choices.append(best)
    return sorted(choices, key=lambda v: v[0])


def publish(frame, lines, apexes, proposal):
    moves = {key: (index, tip) for key, index, tip in proposal["ends"]}
    removed = set(proposal["removed"])
    if any(k not in lines for k in (*moves, *removed)):
        return None
    dropped = removed | moves.keys()
    updates = {}
    apex_updates = {}
    for key, (end, tip) in moves.items():
        row = lines[key]
        p = np.asarray(row["points"]) * frame.g
        q = p.copy()
        q[end] = tip
        if np.linalg.norm(q[end] - q[1 - end]) < 1.25 or not frame.roof.buffer(
            0.025 / frame.g
        ).covers(LineString(q / frame.g)):
            return None
        if np.linalg.norm(tip - p[end]) < 0.02:
            continue
        added = LineString([p[end], tip])
        for other, neighbour in lines.items():
            if other in dropped:
                continue
            n = np.asarray(neighbour["points"]) * frame.g
            if np.min(np.linalg.norm(n - p[end], axis=1)) <= 0.12:
                return None
            if row["kind"] == neighbour["kind"]:
                u, _ = unit(p)
                v, _ = unit(n)
                if (
                    abs(u @ v) > 0.97
                    and added.intersection(LineString(n).buffer(0.42, cap_style="flat")).length
                    > 0.6
                ):
                    return None
            crossing = added.intersection(LineString(n))
            if (
                not crossing.is_empty
                and crossing.distance(Point(tip)) > 0.12
                and crossing.distance(Point(p[end])) > 0.12
            ):
                return None
        for a in apexes:
            if np.linalg.norm(np.asarray(a["point"]) * frame.g - p[end]) > 0.12:
                continue
            if a.get("source") not in (None, *MACHINE) or a.get("humanEdited"):
                return None
            old = apex_updates.get(a["id"])
            if old is not None and np.linalg.norm(old - tip) > 0.02:
                return None
            apex_updates[a["id"]] = tip
        updates[key] = {
            **row,
            "points": (q / frame.g).round(4).tolist(),
            "endSource": "surveyedEndpointCompletion",
        }
    if not updates and not removed:
        return None
    for key, row in updates.items():
        lines[key] = row
    for key in removed:
        del lines[key]
    return [
        {**a, "point": (apex_updates[a["id"]] / frame.g).round(4).tolist()}
        if a["id"] in apex_updates
        else a
        for a in apexes
    ]


def correct(frame, layer):
    lines = {r["id"]: r for r in layer["lines"]}
    if len(lines) != len(layer["lines"]):
        raise ValueError("Duplicate line IDs in endpoint input")
    apexes = layer["apexes"]
    protected = parent.weighted.pending(layer) | {
        r["id"] for r in lines.values() if r.get("humanEdited") or r.get("checked")
    }
    pair_fields = ("parallelChecks", "disputedPairs")
    pending_pairs = [(field, pair) for field in pair_fields for pair in layer.get(field, [])]
    resolvable = set()
    for field, pair in pending_pairs:
        ids = pair["lines"]
        if (
            field == "parallelChecks"
            and len(ids) == 2
            and all(
                k in lines
                and lines[k]["kind"] == "valley"
                and lines[k].get("source") in MACHINE
                and not lines[k].get("checked")
                and not lines[k].get("humanEdited")
                for k in ids
            )
        ):
            resolvable.update(ids)
    joins = list(layer.get("gableAbutments", []))
    for j in joins:
        protected.update(j["ridges"])
    edits = []
    moved = set()
    for method, fn in (("gable_step", gable_candidates), ("valley_junction", valley_candidates)):
        for _, p in fn(
            frame,
            list(lines.values()),
            protected - resolvable if method == "gable_step" else protected,
        ):
            ends = {(k, i) for k, i, _ in p["ends"]}
            if ends & moved or any(k not in lines for k in p["removed"]):
                continue
            resolved = [
                (field, pair)
                for field, pair in pending_pairs
                if set(pair["lines"]) & set(p["removed"])
            ]
            if any(
                field != "parallelChecks" or not set(pair["lines"]) <= set(p["removed"])
                for field, pair in resolved
            ):
                continue
            before = {k: lines[k] for k, _, _ in p["ends"]}
            removed = [lines[k] for k in p["removed"]]
            updated = publish(frame, lines, apexes, p)
            if updated is None:
                continue
            moved.update(ends)
            apexes = updated
            change = dict(
                method=method,
                lines=[dict(before=r, after=lines[k]) for k, r in before.items()],
                removed=removed,
                evidence=p["evidence"],
            )
            if method == "gable_step":
                edge = (p["edge"] / frame.g).round(4).tolist()
                joins.append(
                    dict(
                        kind="gable_abutment",
                        ridges=[k for k, _, _ in p["ends"]],
                        visibleJoinPoints=edge,
                        evidence="surveyed_endpoint_completion",
                        removedValleys=[dict(line=r) for r in removed],
                    )
                )
                change["edge"] = edge
                change["resolvedParallelChecks"] = [pair for _, pair in resolved]
            edits.append(change)
    resolved_ids = {r["id"] for e in edits for r in e["removed"]}
    active_checks = [
        pair for pair in layer.get("parallelChecks", []) if not set(pair["lines"]) <= resolved_ids
    ]
    return {
        **layer,
        "lines": list(lines.values()),
        "apexes": apexes,
        "parallelChecks": active_checks,
        "gableAbutments": joins,
        "endpointCompletionEdits": edits,
    }


@lru_cache(maxsize=2)
def load_weights(model_card, raw):
    w = json.loads(raw)
    card = json.loads(model_card)
    if (
        card["code"] != parent.weighted.file_hash(__file__)
        or card["weights"] != hashlib.sha256(raw).hexdigest()
        or card["parent"] != parent.weighted.file_hash(parent.REGISTRATION)
        or tuple(w["features"]) != FEATURES
    ):
        raise ValueError("Endpoint code, parent or weights differ from the registered model")
    return w["weights"]


def apply(photo, roof, g, graph, xyz=None, original=None):
    if graph["version"] != parent.VERSIONS[parent.weighted.VERSION] or graph[
        "checkpointSha256"
    ] != parent.weighted.file_hash(parent.REGISTRATION):
        raise ValueError("Endpoint completion requires the gable-checked v24.1 drawing")
    weights = load_weights(
        REGISTRATION.read_bytes(),
        REGISTRATION.with_name("surveyed-endpoint-weights-v25.json").read_bytes(),
    )
    if xyz is None or not len(xyz) or original is None:
        out = {
            **graph,
            "endpointCompletionEdits": [],
            "reviewCrests": {**graph["reviewCrests"], "endpointCompletionEdits": []},
        }
    else:
        frame = Evidence(photo, roof, g, xyz, original, weights)
        out = {**correct(frame, graph), "reviewCrests": correct(frame, graph["reviewCrests"])}
    return {
        **out,
        "version": VERSION,
        "checkpointSha256": parent.weighted.file_hash(REGISTRATION),
    }
