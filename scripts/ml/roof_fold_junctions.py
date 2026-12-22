"""Complete surveyed ridge ends and locate connected creases in the original aerial frame."""

import hashlib
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import LineString

from . import fold_retrace
from . import roof_crest_spans as parent

spans = parent.solver
planes = spans.parent
geometry = spans.geometry
VERSION = "registered-fold-junctions-v23"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
JOIN = 0.12


def cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def intersect(p, q):
    a, b = p[1] - p[0], q[1] - q[0]
    den = cross(a, b)
    if abs(den) < 0.17 * np.linalg.norm(a) * np.linalg.norm(b):
        return None
    return p[0] + a * (cross(q[0] - p[0], b) / den)


def oriented(p, reference):
    return p if (p[1] - p[0]) @ (reference[1] - reference[0]) >= 0 else p[::-1]


class Evidence(spans.Roof):
    def __init__(self, photo, roof, g, points, original):
        super().__init__(photo, roof, g, points)
        self.shifts = {}
        self.sections = {}
        self.spans = {}
        self.primary = self.native
        if original is not None and original.size != photo.size:
            s = original.width / photo.width
            if s < 1 or abs(original.height / photo.height - s) > 1e-7:
                raise ValueError("Original aerial must cover the identical pixel grid")
            # Preserve pixel centres through averaging and keep all public geometry in the original model frame.
            outline = affine_transform(roof, [s, 0, 0, s, (s - 1) / 2, (s - 1) / 2])
            pixels = fold_retrace.extract(original, outline, g / s)[0]
            self.primary = ((pixels + 0.5) / s - 0.5) * g
        self.optical = (
            np.concatenate([self.primary, self.native])
            if self.primary is not self.native
            else self.native
        )

    def shift(self, q):
        key = q.tobytes()
        if key not in self.shifts:
            # The tested crease and its near copies are excluded. A zero normal makes
            # the estimate depend only on the other roof creases, before checking this one.
            self.shifts[key] = spans.optics_offset(self.anchors_for_shift(), q, np.zeros(2), 0.0)
        return self.shifts[key]

    def span(self, q):
        key = q.tobytes()
        if key not in self.spans:
            self.spans[key] = spans.measured_span(self.points, q)
        return self.spans[key]

    def section(self, q, kind):
        key = (q.tobytes(), kind)
        if key not in self.sections:
            shift = self.shift(q)
            centre = q if shift is None else q + shift
            f = planes.fit(self.points, centre, width=1.16, search=0.56)
            credible = (
                f
                and f.residual <= 0.095
                and f.gain >= 0.035
                and abs(f.offset) <= (0.26 if shift is None else 0.42)
            )
            if credible:
                if kind == "valley":
                    credible = f.left < -0.14 and f.right > 0.14 and 0.05 <= abs(f.grade) <= 0.85
                elif kind == "ridge":
                    credible = f.left > 0.16 and f.right < -0.16 and abs(f.grade) <= 0.085
                else:
                    credible = f.left > 0.14 and f.right < -0.14 and 0.14 <= abs(f.grade) <= 0.85
            self.sections[key] = f if credible else None
        return self.sections[key]

    def guides(self, p, kind):
        u, length = geometry.unit(p)
        n = geometry.perpendicular(u)
        options = []
        for i, q in enumerate(self.optical):
            v, ln = geometry.unit(q)
            if abs(v @ u) < 0.953 or not 0.50 * length <= ln <= 1.65 * length:
                continue
            aligned = oriented(q, p)
            delta = aligned - p
            dist = np.linalg.norm(delta, axis=1)
            if max(abs(delta @ n)) > 1.10 or dist.max() > 1.85:
                continue
            f = self.section(q, kind)
            if f is not None:
                cost = float(dist.mean() + 1.4 * f.residual + 0.25 * abs(f.offset))
                options.append((cost + (0.10 if i >= len(self.primary) else 0), aligned, f))
        return sorted(options, key=lambda v: v[0])[:5]


class Drawing:
    def __init__(self, tier, frame):
        self.lines = {r["id"]: r for r in tier["lines"]}
        if len(self.lines) != len(tier["lines"]):
            raise ValueError("Expected unique line identifiers")
        self.frame = frame
        self.pending = {
            ident
            for group in ("parallelChecks", "disputedPairs")
            for pair in tier.get(group, [])
            for ident in pair["lines"]
        }
        self.apexes = tier["apexes"]
        self.edits = []

    def points(self, ident):
        return np.asarray(self.lines[ident]["points"]) * self.frame.g

    def neighbours(self, point, ignored):
        return [
            (key, k)
            for key in self.lines
            if key not in ignored
            for k, p in enumerate(self.points(key))
            if np.linalg.norm(p - point) <= JOIN
        ]

    def anchored(self, point, ignored):
        return self.neighbours(point, ignored) or any(
            np.linalg.norm(np.asarray(a["point"]) * self.frame.g - point) <= JOIN
            for a in self.apexes
        )

    def publish(self, changes, method, evidence):
        g = self.frame.g
        old = {k: self.points(k) for k in changes}
        movements = []
        for key, new in changes.items():
            if key in self.pending or self.lines[key].get("source") not in spans.MACHINE:
                return False
            if (
                not self.frame.roof.buffer(0.02 / g).covers(LineString(new / g))
                or geometry.unit(new)[1] < 1.2
            ):
                return False
            for a, b in zip(old[key], new, strict=True):
                if np.linalg.norm(a - b) < 0.012:
                    continue
                # A shared corner can move only as one transaction.
                for neighbour, end in self.neighbours(a, {key}):
                    if (
                        neighbour not in changes
                        or np.linalg.norm(changes[neighbour][end] - b) > JOIN
                    ):
                        return False
                movements.append((a, b))
        updated_apexes = []
        for ap in self.apexes:
            point = np.asarray(ap["point"]) * g
            targets = [b for a, b in movements if np.linalg.norm(point - a) <= JOIN]
            if not targets:
                updated_apexes.append(ap)
                continue
            if ap.get("source") not in (None, *spans.MACHINE) or any(
                np.linalg.norm(p - targets[0]) > 0.04 for p in targets
            ):
                return False
            updated_apexes.append({**ap, "point": np.round(targets[0] / g, 4).tolist()})
        for key, p in changes.items():
            newseg = LineString(p)
            for other in self.lines:
                if key == other:
                    continue
                q = changes[other] if other in changes else self.points(other)
                if self.lines[other]["kind"] == self.lines[key]["kind"]:
                    close = geometry.overlap(p, q, 1)
                    if (
                        close is not None
                        and geometry.overlap(old[key], self.points(other), 1) is None
                    ):
                        return False
                at = newseg.intersection(LineString(q))
                if at.is_empty or LineString(old[key]).intersects(LineString(self.points(other))):
                    continue
                if at.geom_type != "Point" or any(
                    np.linalg.norm(line - np.array(at.coords[0]), axis=1).min() > JOIN
                    for line in (p, q)
                ):
                    return False
        rows = []
        for key, new in changes.items():
            before = self.lines[key]
            after = {**before, "points": np.round(new / g, 4).tolist()}
            rows.append(dict(before=before, after=after))
            self.lines[key] = after
        self.edits.append(dict(method=method, lines=rows, evidence=evidence))
        self.apexes = updated_apexes
        return True


def complete_ridge(drawing, ident):
    p = drawing.points(ident)
    frame = drawing.frame
    u, length = geometry.unit(p)
    n = geometry.perpendicular(u)
    locked = [bool(drawing.anchored(pt, {ident})) for pt in p]
    if all(locked):
        return
    lo, hi = 0.0, length
    reasons = {}
    for q in frame.optical:
        v, qlen = geometry.unit(q)
        if abs(v @ u) < 0.997 or qlen < 2.8:
            continue
        s = np.sort((q - p[0]) @ u)
        if min(length, s[1]) - max(0, s[0]) < 0.58 * min(length, qlen):
            continue
        if max(abs((q - p[0]) @ n)) > 0.36 or (s[0] >= -0.36 and s[1] <= length + 0.36):
            continue
        span = frame.span(q)
        if span is None:
            continue
        shift = frame.shift(q)
        if shift is None and abs(span.facets.offset) > 0.26:
            continue
        shift = np.zeros(2) if shift is None else shift
        if abs(span.facets.offset - shift @ span.normal) > 0.37:
            continue
        actual = (
            q[0]
            + np.asarray(span.bounds)[:, None] * span.unit
            + span.facets.offset * span.normal
            - shift
        )
        measured = np.sort((actual - p[0]) @ u)
        if min(length, measured[1]) - max(0.0, measured[0]) < 0.68 * length:
            continue
        # Prefer a photographed end within one laser station of the surface break.
        # Limit each move and require evidence on the whole extension.
        start = max(s[0], measured[0] - 0.20)
        end = min(s[1], measured[1] + 0.20)
        limit = min(3.0, 0.50 * length)
        for side, reach in ((0, -start), (1, end - length)):
            if locked[side] or not 0.36 <= reach <= limit:
                continue
            if side == 0 and start < lo:
                lo = start
            elif side == 1 and end > hi:
                hi = end
            else:
                continue
            reasons[str(side)] = dict(
                observedM=np.round(s, 3).tolist(),
                surveyedM=np.round(measured, 3).tolist(),
                imageToLaserM=np.round(shift, 3).tolist(),
                reachM=round(float(reach), 3),
            )
    if reasons:
        drawing.publish({ident: p[0] + np.array([lo, hi])[:, None] * u}, "complete_ridge", reasons)


def trough_fit(xyz, p, shift):
    f = planes.fit(xyz, p + shift, width=1.16, search=0.64)
    if not f or f.left > -0.12 or f.right < 0.12 or f.gain < 0.03:
        return None
    return f


def better_trough(before, after, previously_moved):
    if after is None or abs(after.offset) > 0.40:
        return False
    if before is None:
        return True
    stronger = (
        after.residual + 0.008 < before.residual
        and after.gain > before.gain + 0.010
        and min(-after.left, after.right) > min(-before.left, before.right)
    )
    closer = (
        abs(after.offset) + 0.13 < abs(before.offset)
        and after.residual <= before.residual + 0.008
        and after.gain >= before.gain - 0.008
    )
    return (stronger or closer) and (
        previously_moved or abs(before.offset) > 0.35 or before.residual > 0.075
    )


def valley_junction(drawing, ident, tip, ridge, other_tip, previously_moved):
    frame = drawing.frame
    a, b = drawing.points(ident), drawing.points(ridge)
    choices = []
    for cost, v, vf in frame.guides(a, "valley"):
        for rcost, r, rf in frame.guides(b, "ridge"):
            joint = intersect(v, r)
            if joint is None or np.linalg.norm(joint - a[tip]) > 1.05:
                continue
            if max(np.linalg.norm(v[tip] - joint), np.linalg.norm(r[other_tip] - joint)) > 0.72:
                continue
            # The far end is independent of the ridge. It moves to a measured photo
            # endpoint only when free; an existing far junction must already fit that line.
            valley = v.copy()
            valley[tip] = joint
            far = 1 - tip
            if drawing.anchored(a[far], {ident}):
                if np.linalg.norm(v[far] - a[far]) > 0.32:
                    continue
                valley[far] = a[far]
            if np.linalg.norm(valley[far] - a[far]) > 1.05:
                continue
            crown = b.copy()
            crown[other_tip] = joint
            displacement = np.linalg.norm(valley - a, axis=1)
            if (
                displacement.max() < 0.24
                or abs(geometry.unit(valley)[0] @ geometry.unit(a)[0]) < 0.958
            ):
                continue
            shift = frame.shift(v)
            shift = np.zeros(2) if shift is None else shift
            before = trough_fit(frame.points, a, shift)
            after = trough_fit(frame.points, valley, shift)
            if not better_trough(before, after, previously_moved):
                continue
            score = (
                cost
                + rcost
                + 0.45 * (np.linalg.norm(v[tip] - joint) + np.linalg.norm(r[other_tip] - joint))
            )
            choices.append((score, valley, crown, vf, rf))
    for _, valley, crown, vf, rf in sorted(choices, key=lambda x: x[0]):
        if drawing.publish(
            {ident: valley, ridge: crown},
            "locate_valley_junction",
            dict(valley=vf.record(), ridge=rf.record()),
        ):
            return


def hip_guides(frame, line, tip):
    """Evaluate the approaching half of the hip. The far tip can lie behind an eave."""
    point = line[tip]
    axis, length = geometry.unit(line[[1 - tip, tip]])
    options = []
    for q in frame.primary:
        candidate = oriented(q, line[[1 - tip, tip]])
        v, ln = geometry.unit(candidate)
        if v @ axis < 0.976 or ln < 0.44 * length or np.linalg.norm(candidate[1] - point) > 0.95:
            continue
        shift = frame.shift(q)
        if shift is None:
            continue
        core = candidate[1] - np.array([min(3.7, max(2.15, 0.62 * ln)), 0.13])[:, None] * v
        f = planes.fit(frame.points, core + shift, width=1.08, search=0.48)
        if (
            f
            and f.left > 0.17
            and f.right < -0.17
            and 0.13 < f.grade < 0.85
            and f.residual <= 0.115
            and f.gain > 0.045
            and abs(f.offset) <= 0.40
        ):
            options.append((np.linalg.norm(candidate[1] - point) + f.residual, candidate, f))
    return sorted(options, key=lambda opt: opt[0])[:3]


def hip_node(drawing, ident, tip, first, second):
    p = drawing.points(ident)
    axis, length = geometry.unit(p[[1 - tip, tip]])
    centre = p[tip]
    frame = drawing.frame
    (k1, t1), (k2, t2) = first, second
    a, b = drawing.points(k1), drawing.points(k2)
    directions = [geometry.unit(s[[t, 1 - t]])[0] for s, t in ((a, t1), (b, t2))]
    if (
        min(v @ axis for v in directions) < 0.25
        or cross(axis, directions[0]) * cross(axis, directions[1]) > -0.10
    ):
        return
    verified = []
    for q in frame.native:
        v, ln = geometry.unit(q)
        if (
            ln < 2.8
            or abs(v @ axis) < 0.994
            or max(abs((q - centre) @ geometry.perpendicular(axis))) > 0.55
        ):
            continue
        s = (q - centre) @ axis
        if min(0.0, max(s)) - max(-length, min(s)) < 0.65 * min(ln, length):
            continue
        sp = frame.span(q)
        shift = frame.shift(q)
        if not sp or shift is None or abs(shift @ sp.normal - sp.facets.offset) > 0.4:
            continue
        idx = int(v @ axis > 0)
        if not sp.stopped[idx]:
            continue
        stop = q[0] + sp.unit * sp.bounds[idx] + sp.normal * sp.facets.offset - shift
        verified.append(stop)
    if not verified:
        return
    options = []
    for ac, qa, fa in hip_guides(frame, a, t1):
        for bc, qb, fb in hip_guides(frame, b, t2):
            joint = intersect(qa, qb)
            if joint is None or max(np.linalg.norm(q[1] - joint) for q in (qa, qb)) > 0.55:
                continue
            if np.linalg.norm(joint - centre) > 1.40 or np.linalg.norm(joint - a[t1]) > 0.92:
                continue
            if min(np.linalg.norm(joint - stop) for stop in verified) > 0.96:
                continue
            options.append((ac + bc, joint, fa, fb))
    for _, joint, fa, fb in sorted(options, key=lambda x: x[0]):
        changes = {}
        for key, idx, arr in ((ident, tip, p), (k1, t1, a), (k2, t2, b)):
            value = arr.copy()
            value[idx] = joint
            if geometry.unit(value)[0] @ geometry.unit(arr)[0] < 0.982:
                break
            changes[key] = value
        if len(changes) == 3 and drawing.publish(
            changes, "join_two_hips", dict(hips=[fa.record(), fb.record()])
        ):
            return


def join_nearby_hips(drawing, ident):
    for tip, point in enumerate(drawing.points(ident)):
        if drawing.anchored(point, {ident}):
            continue
        near = [
            (k, j)
            for k, r in drawing.lines.items()
            if r["kind"] == "hip" and k not in drawing.pending and r.get("source") in spans.MACHINE
            for j, v in enumerate(drawing.points(k))
            if 0.18 < np.linalg.norm(point - v) < 1.35
        ]
        for first, second in combinations(near, 2):
            a, i = first
            b, j = second
            if a != b and np.linalg.norm(drawing.points(a)[i] - drawing.points(b)[j]) < JOIN:
                hip_node(drawing, ident, tip, first, second)
                break


def stations_for_trough(xyz, p, fit):
    """Require measured rising faces on both sides, including near the head and outlet."""
    u, length = geometry.unit(p)
    rel = xyz[:, :2] - p[0]
    s = rel @ u
    d = rel @ geometry.perpendicular(u) - fit.offset
    local = (abs(d) < 1.1) & (s > -0.2) & (s < length + 0.2)
    s, d, z = s[local], d[local], xyz[local, 2] - fit.grade * s[local]
    confirmed = []
    for fraction in (0.17, 0.39, 0.61, 0.83):
        station = abs(s - fraction * length) < min(0.52, 0.14 * length)
        samples = [
            z[station & (d > lo) & (d < hi)]
            for lo, hi in ((-0.96, -0.38), (-0.17, 0.17), (0.38, 0.96))
        ]
        if min(map(len, samples)) < 3:
            continue
        left, centre, right = map(np.median, samples)
        if min(left - centre, right - centre) > 0.072:
            confirmed.append(fraction)
    return confirmed


def outlet(frame, p, index):
    g = frame.g
    u, _ = geometry.unit(p[[1 - index, index]])
    ray = LineString([p[index] / g, (p[index] + 1.25 * u) / g])
    crossing = ray.intersection(frame.roof.boundary)
    hits = [
        v
        for v in getattr(crossing, "geoms", (crossing,))
        if not v.is_empty and v.geom_type == "Point"
    ]
    if not hits:
        return None
    return min(
        (np.array(v.coords[0]) * g for v in hits), key=lambda v: np.linalg.norm(v - p[index])
    )


def original_seam(frame, p):
    u, length = geometry.unit(p)
    n = geometry.perpendicular(u)
    for q in frame.primary:
        v, ln = geometry.unit(q)
        if abs(v @ u) < 0.989 or max(abs((q - p[0]) @ n)) > 0.36:
            continue
        lo, hi = np.sort((q - p[0]) @ u)
        if min(hi, length) - max(lo, 0.0) >= 0.63 * length and ln >= 0.63 * length:
            return True
    return False


def verified_trough(frame, p):
    raw = trough_fit(frame.points, p, np.zeros(2))
    if (
        raw is None
        or abs(raw.offset) > 0.36
        or raw.gain < 0.050
        or raw.residual > 0.095
        or not 0.075 <= abs(raw.grade) <= 0.85
    ):
        return None
    shift = frame.shift(p)
    shift = np.zeros(2) if shift is None else shift
    fit = trough_fit(frame.points, p, shift)
    if fit is None or abs(fit.offset) > 0.36 or fit.gain < 0.050 or fit.residual > 0.095:
        return None
    stations = stations_for_trough(frame.points, p + shift, fit)
    # An occluded quarter can lack returns. Require independent evidence in
    # both halves, spanning at least two station intervals.
    if len(stations) < 3 or stations[-1] - stations[0] < 0.43:
        return None
    return fit, dict(
        stations=stations, faces=fit.record(), imageToLaserM=np.round(shift, 3).tolist()
    )


def is_visible_head(frame, p, head):
    u, _ = geometry.unit(p)
    arms = [
        v
        for v in frame.primary
        if abs(geometry.unit(v)[0] @ u) < 0.91 and np.linalg.norm(v - head, axis=1).min() < 0.60
    ]
    return any(
        abs(geometry.unit(a)[0] @ geometry.unit(b)[0]) < 0.90 for a, b in combinations(arms, 2)
    )


def finish_valley_at_eave(drawing, ident):
    frame = drawing.frame
    if frame.primary is frame.native:
        return
    p = drawing.points(ident)
    u, length = geometry.unit(p)
    if length < 3.1 or not original_seam(frame, p):
        return
    fit = frame.section(p, "valley")
    if fit is None:
        return
    low = int(fit.grade < 0)
    if drawing.anchored(p[low], {ident}):
        return
    edge = outlet(frame, p, low)
    if edge is None or not 0.28 <= np.linalg.norm(edge - p[low]) <= 1.20:
        return
    # Only bridge the gap if the native photograph already carries this
    # crease to the eave and the survey measures a trough near that end.
    for seam in frame.primary:
        direction, _ = geometry.unit(seam)
        if abs(direction @ u) < 0.993:
            continue
        q = oriented(seam, p)
        if (
            np.linalg.norm(q[low] - edge) > 0.42
            or max(abs((q - p[0]) @ geometry.perpendicular(u))) > 0.30
        ):
            continue
        s = (q - p[0]) @ u
        if min(length, s[1]) - max(0.0, s[0]) < 0.60 * length:
            continue
        extended = p.copy()
        extended[low] = edge
        confirmed = verified_trough(frame, extended)
        if confirmed is None:
            return
        surface, proof = confirmed
        if low == int(surface.grade < 0) and (0.17, 0.83)[low] in proof["stations"]:
            drawing.publish({ident: extended}, "finish_valley_at_eave", proof)
        return


def add_valleys(drawing):
    frame = drawing.frame
    if frame.primary is frame.native:
        return
    for p in sorted(frame.native, key=lambda q: -geometry.unit(q)[1]):
        u, length = geometry.unit(p)
        if length < 3.1 or not original_seam(frame, p):
            continue
        if any(
            geometry.overlap(p, drawing.points(k), 1, max_gap=1.15) is not None
            for k in drawing.lines
        ):
            continue
        # A new review line must show a trough in both the optical corridor and
        # the independently registered earlier survey. This is one laser flight.
        confirmation = verified_trough(frame, p)
        if confirmation is None:
            continue
        fit, proof = confirmation
        low = int(fit.grade < 0)
        end = outlet(frame, p, low)
        outlet_kind = "eave"
        if end is None:
            outlet_kind = "downstream valley"
            for key, line in drawing.lines.items():
                if line["kind"] != "valley":
                    continue
                other = drawing.points(key)
                ix = int(np.linalg.norm(other - p[low], axis=1).argmin())
                if np.linalg.norm(other[ix] - p[low]) > 0.35:
                    continue
                downstream = frame.section(other[[ix, 1 - ix]], "valley")
                if downstream is not None and downstream.grade < -0.09:
                    end = other[ix]
                    break
            if end is None:
                continue
        head = p[1 - low]
        neighbours = [
            v
            for key in drawing.lines
            for v in drawing.points(key)
            if np.linalg.norm(v - head) < 0.67
        ]
        if not neighbours and not is_visible_head(frame, p, head):
            continue
        q = p.copy()
        q[low] = end
        closest = min(neighbours, key=lambda v: np.linalg.norm(v - head)) if neighbours else head
        if np.linalg.norm(closest - head) <= 0.30:
            q[1 - low] = closest
        elif not any(
            abs(geometry.unit(line)[0] @ u) < 0.91
            and np.linalg.norm(line - head, axis=1).min() < 0.5
            for line in frame.primary
        ):
            continue
        seg = LineString(q)
        if not frame.roof.buffer(0.012 / frame.g).covers(LineString(q / frame.g)):
            continue
        if any(
            geometry.overlap(q, drawing.points(k), 1, max_gap=1.15) is not None
            for k in drawing.lines
        ):
            continue
        interior = LineString(
            [q[0] + 0.16 * geometry.unit(q)[0], q[1] - 0.16 * geometry.unit(q)[0]]
        )
        if any(interior.intersects(LineString(drawing.points(k))) for k in drawing.lines):
            continue
        name = (
            "survey-valley-"
            + hashlib.sha256(np.round(q, 3).astype("<f8").tobytes()).hexdigest()[:12]
        )
        if name in drawing.lines or seg.length < 3.1:
            continue
        row = dict(
            id=name,
            kind="valley",
            source="surveyedValley",
            points=np.round(q / frame.g, 4).tolist(),
        )
        drawing.lines[name] = row
        drawing.edits.append(
            dict(
                method="add_surveyed_valley",
                lines=[dict(before=None, after=row)],
                evidence=dict(
                    **proof,
                    outlet=outlet_kind,
                    outletExtensionM=round(float(np.linalg.norm(end - p[low])), 3),
                ),
            )
        )


def reclassify_valleys(drawing):
    frame = drawing.frame
    if frame.primary is frame.native:
        return
    for key, row in drawing.lines.items():
        if (
            row["kind"] not in ("hip", "ridge")
            or key in drawing.pending
            or row.get("source") not in spans.MACHINE
        ):
            continue
        p = drawing.points(key)
        if geometry.unit(p)[1] < 3.1 or not original_seam(frame, p):
            continue
        if any(
            geometry.overlap(p, drawing.points(other), 1, max_gap=1.15) is not None
            for other in drawing.lines
            if key != other
        ):
            continue
        confirmed = verified_trough(frame, p)
        if not confirmed:
            continue
        _, proof = confirmed
        new = {**row, "kind": "valley", "typeSource": "surveyedValley"}
        drawing.lines[key] = new
        drawing.edits.append(
            dict(method="reclassify_valley", lines=[dict(before=row, after=new)], evidence=proof)
        )


def refine_layer(frame, tier, *, review=False):
    drawing = Drawing(tier, frame)
    # Recheck valleys affected by a previous ridge merge. An unconnected machine
    # ridge is eligible for completion regardless of which parent stage produced it.
    affected = {
        r["after"]["id"]
        for e in tier.get("crestSpanEdits", [])
        for r in e.get("joined", [])
        if r["after"]["kind"] == "valley"
    }
    for ident, row in drawing.lines.items():
        if (
            ident in drawing.pending
            or row["kind"] != "valley"
            or row.get("source") not in spans.MACHINE
        ):
            continue
        for tip, point in enumerate(drawing.points(ident)):
            adjacent = drawing.neighbours(point, {ident})
            if len(adjacent) == 1:
                ridge, end = adjacent[0]
                if (
                    ridge not in drawing.pending
                    and drawing.lines[ridge]["kind"] == "ridge"
                    and drawing.lines[ridge].get("source") in spans.MACHINE
                ):
                    valley_junction(drawing, ident, tip, ridge, end, ident in affected)
    for ident, row in drawing.lines.items():
        if (
            ident not in drawing.pending
            and row["kind"] == "ridge"
            and row.get("source") in spans.MACHINE
        ):
            complete_ridge(drawing, ident)
            if review:
                join_nearby_hips(drawing, ident)
    if review:
        reclassify_valleys(drawing)
        for ident, row in drawing.lines.items():
            if (
                row["kind"] == "valley"
                and ident not in drawing.pending
                and row.get("source") in spans.MACHINE
            ):
                finish_valley_at_eave(drawing, ident)
        add_valleys(drawing)
    return {
        **tier,
        "lines": list(drawing.lines.values()),
        "apexes": drawing.apexes,
        "junctionEdits": drawing.edits,
    }


def refine(photo, roof, g, graph, points, original=None):
    if points is None or not len(points):
        return {
            **graph,
            "junctionEdits": [],
            "reviewCrests": {**graph["reviewCrests"], "junctionEdits": []},
        }
    xyz = np.asarray(points, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite, registered XYZ roof returns")
    frame = Evidence(photo, roof, g, xyz, original)
    return {
        **refine_layer(frame, graph),
        "reviewCrests": refine_layer(frame, graph["reviewCrests"], review=True),
    }


@lru_cache(maxsize=2)
def release(raw, base):
    card = json.loads(raw)

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    if (
        card["version"] != VERSION
        or card["parent"] != sha(base)
        or card["code"] != sha(Path(__file__).read_bytes())
        or card["parentInputProtection"] != sha(Path(parent.__file__).read_bytes())
    ):
        raise ValueError("Fold junction model differs from its registration")
    return card, sha(raw)


def apply(photo, roof, g, graph, points=None, original=None):
    card, sha = release(REGISTRATION.read_bytes(), parent.REGISTRATION.read_bytes())
    if graph["checkpointSha256"] != card["parent"]:
        raise ValueError("Fold junctions require the registered v22 drawing")
    return {
        **refine(photo, roof, g, graph, points, original),
        "version": VERSION,
        "checkpointSha256": sha,
    }
