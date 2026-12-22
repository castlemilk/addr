"""Choose a single photographed crest on one continuous pair of measured roof faces."""

import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString

from . import fold_retrace
from . import roof_point_folds as parent

geometry = parent.geometry
VERSION = "surveyed-crest-spans-v22"
REGISTRATION = parent.REGISTRATION.with_name(VERSION + ".json")
MACHINE = parent.SOURCES | {"pointVerifiedCrest"}
BIN = 0.22


@dataclass
class Span:
    line: np.ndarray
    unit: np.ndarray
    length: float
    normal: np.ndarray
    facets: parent.Section
    peak: float
    stations: np.ndarray
    states: np.ndarray
    bounds: tuple
    stopped: tuple

    def describe(self):
        return dict(
            faces=self.facets.record(),
            crestHeightM=round(self.peak, 3),
            measuredBoundsM=np.round(self.bounds, 3).tolist(),
            observedStop=list(self.stopped),
        )


def core(points, line):
    unit, length = geometry.unit(line)
    if length < 2.75:
        return None
    half = max(0.85, 0.30 * length)
    centre = line.mean(axis=0)
    return parent.fit(
        points, np.array([centre - half * unit, centre + half * unit]), width=1.94, search=1.28
    )


def optics_offset(anchors, target, direction, target_offset):
    """Estimate the photo-to-cloud translation from other physical creases on this particular roof."""
    separate = []
    for p, normal, offset in sorted(anchors, key=lambda a: -geometry.unit(a[0])[1]):
        if geometry.overlap(p, target, 1, max_gap=0.9) is not None or any(
            geometry.overlap(p, q[0], 1, max_gap=0.36) is not None for q in separate
        ):
            continue
        separate.append((p, normal, offset))
    if len(separate) < 3:
        return None
    normals = np.array([a[1] for a in separate])
    offsets = np.array([a[2] for a in separate])
    lengths = np.minimum([geometry.unit(a[0])[1] for a in separate], 8.0)
    best = None
    for i, j in combinations(range(len(separate)), 2):
        matrix = normals[[i, j]]
        if abs(np.linalg.det(matrix)) < 0.45:
            continue
        shift = np.linalg.solve(matrix, offsets[[i, j]])
        if np.linalg.norm(shift) > 1.4:
            continue
        errors = abs(normals @ shift - offsets)
        mask = errors <= 0.24
        if mask.sum() < 3 or lengths[mask].sum() < lengths.sum() * 0.56:
            continue
        rank = (lengths[mask].sum(), -np.average(errors[mask], weights=lengths[mask]))
        if best is None or rank > best[0]:
            fitted = np.linalg.lstsq(
                normals[mask] * np.sqrt(lengths[mask, None]),
                offsets[mask] * np.sqrt(lengths[mask]),
                rcond=None,
            )[0]
            best = rank, fitted
    if best is not None and abs(best[1] @ direction - target_offset) <= 0.31:
        return best[1]
    return None


def measured_span(points, p, facets=None, *, search=5):
    """Follow the same two facets past either endpoint. A missing slice is distinct from a contrary height."""
    u, length = geometry.unit(p)
    f = core(points, p) if facets is None else facets
    if (
        not f
        or not parent.crest(f, 0.105 * np.hypot(1, min(f.left, -f.right)))
        or abs(f.grade) > 0.10
    ):
        return None
    n = np.array([-u[1], u[0]])
    delta = points[:, :2] - p[0]
    s = delta @ u
    d = delta @ n - f.offset
    near = (abs(d) <= 1.0) & (s >= -search - 0.5) & (s < length + search + 0.5)
    s, d, z = s[near], d[near], points[near, 2]
    h = z - f.grade * (s - length / 2) - f.left * np.minimum(d, 0) - f.right * np.maximum(d, 0)
    middle = (abs(s - length / 2) < max(0.79, 0.28 * length)) & (abs(d) < 0.88)
    if middle.sum() < 18:
        return None
    peak = float(np.median(h[middle]))
    error = abs(h - peak)
    tol = np.clip(2.35 * f.residual, 0.11, 0.17)
    stations = np.arange(-search, length + search + BIN / 2, BIN)
    states = np.full(len(stations), -1, int)
    for j, t in enumerate(stations):
        strip = abs(s - t) < 0.43
        left = strip & (d < -0.055) & (d > -0.85)
        right = strip & (d > 0.055) & (d < 0.85)
        if min(left.sum(), right.sum()) < 3:
            strip = abs(s - t) < 0.65
            left = strip & (d < -0.055) & (d > -0.85)
            right = strip & (d > 0.055) & (d < 0.85)
            if min(left.sum(), right.sum()) < 3:
                continue
        states[j] = int(
            all(
                np.median(error[side]) <= tol and (error[side] <= tol * 1.5).mean() >= 0.64
                for side in (left, right)
            )
        )
    # Bridge only isolated undersampling. A measured contradiction breaks the span.
    bridged = states.copy()
    for lo, hi in runs(states == -1):
        if hi - lo <= 2 and lo > 0 and hi < len(states) and states[lo - 1] == states[hi] == 1:
            bridged[lo:hi] = 1
    spans = runs(bridged == 1)
    if not spans:
        return None
    lo, hi = max(
        spans,
        key=lambda v: np.sum((stations[v[0] : v[1]] >= 0) & (stations[v[0] : v[1]] <= length)),
    )
    limits = (float(stations[lo] - BIN / 2), float(stations[hi - 1] + BIN / 2))
    if limits[1] - limits[0] < 1.85 or not limits[0] < length / 2 < limits[1]:
        return None
    stopped = (
        bool(np.any(states[max(0, lo - 3) : lo] == 0)),
        bool(np.any(states[hi : hi + 3] == 0)),
    )
    return Span(p, u, length, n, f, peak, stations, states, limits, stopped)


def runs(mask):
    ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(ends[::2], ends[1::2], strict=True))


def extent(line, origin, u):
    return np.sort((line - origin) @ u)


def shared_span(a, b):
    band = geometry.overlap(a, b, 1)
    if band is None:
        return None
    one, two, n = band
    return one, two, float(np.mean(abs((two - one) @ n)))


class Roof:
    def __init__(self, photo, roof, g, xyz):
        self.roof = roof
        self.g = g
        self.points = xyz[contains_xy(roof.buffer(0.08 / g), xyz[:, 0] / g, xyz[:, 1] / g)]
        self.native = fold_retrace.extract(photo, roof, g)[0] * g
        self.fits = {}
        self.profiles = {}
        self.anchors = None

    def fit(self, i):
        if i not in self.fits:
            self.fits[i] = core(self.points, self.native[i])
        return self.fits[i]

    def anchors_for_shift(self):
        if self.anchors is None:
            self.anchors = []
            for i, p in enumerate(self.native):
                f = self.fit(i)
                if not f or f.residual > 0.105 or f.gain < 0.065:
                    continue
                if f.left * f.right < 0 and min(abs(f.left), abs(f.right)) >= 0.18:
                    u, _ = geometry.unit(p)
                    self.anchors.append((p, np.array([-u[1], u[0]]), f.offset))
        return self.anchors

    def profile(self, i):
        if i not in self.profiles:
            f = self.fit(i)
            self.profiles[i] = measured_span(self.points, self.native[i], f) if f else None
        return self.profiles[i]


def single_crown(points, span, one, two):
    """Require a continuous cross-section through both marks and the intervening strip."""
    dref = span.normal
    mid = span.line[0]
    positions = np.r_[(one - mid) @ dref, (two - mid) @ dref]
    low = min(np.min(positions), span.facets.offset) - 0.45
    high = max(np.max(positions), span.facets.offset) + 0.45
    s0, s1 = extent(one, mid, span.unit)[[0, -1]]
    # Measure on the shared run only, where the two published marks claim one crest.
    tmin = max(span.bounds[0], s0 - 0.16)
    tmax = min(span.bounds[1], s1 + 0.16)
    if tmax - tmin < max(0.82, 0.60 * (s1 - s0)):
        return False
    delta = points[:, :2] - mid
    s, d = delta @ span.unit, delta @ dref
    cut = (s >= tmin) & (s <= tmax) & (d >= low) & (d <= high)
    s, d, z = s[cut], d[cut], points[cut, 2]
    f = span.facets
    err = z - (
        span.peak
        + f.grade * (s - span.length / 2)
        + f.left * np.minimum(d - f.offset, 0)
        + f.right * np.maximum(d - f.offset, 0)
    )
    scale = np.hypot(1, np.where(d < f.offset, f.left, f.right))
    err = err / scale
    if len(err) < 24 or np.quantile(abs(err), 0.80) > 0.11:
        return False
    bins = np.linspace(low, high, max(5, int(np.ceil((high - low) / 0.36)) + 1))
    for a, b in zip(bins[:-1], bins[1:]):
        h = err[(d >= a) & (d <= b)]
        if len(h) < 3 or abs(np.median(h)) > 0.09:
            return False
    return True


def choose(frame, a, b):
    shared = shared_span(a, b)
    if shared is None:
        return None
    one, two, _ = shared
    mid = (one + two) / 2
    direction, _ = geometry.unit(mid)
    candidates = []
    for i, native in enumerate(frame.native):
        u, length = geometry.unit(native)
        if length < 2.75 or abs(u @ direction) < np.cos(np.deg2rad(9)):
            continue
        t = (mid - native[0]) @ u
        if max(0, min(length, t.max()) - max(0, t.min())) < 0.54 * (t.max() - t.min()):
            continue
        normal = np.array([-u[1], u[0]])
        if np.max(abs((mid - native[0]) @ normal)) > 0.98:
            continue
        span = frame.profile(i)
        if span is None or not single_crown(frame.points, span, one, two):
            continue
        shift = None
        if abs(span.facets.offset) > 0.44:
            shift = optics_offset(frame.anchors_for_shift(), native, normal, span.facets.offset)
            if shift is None:
                continue
        along_shift = float(shift @ u) if shift is not None else 0.0
        lo, hi = np.asarray(span.bounds) - along_shift
        # Use native image ends if the independently measured surface reaches them.
        # Crop a visibly long mark at a measured break; a gap in sampling is insufficient.
        start = max(0.0, lo) if lo > 0.90 and span.stopped[0] else 0.0
        end = min(length, hi) if hi < length - 0.90 and span.stopped[1] else length
        if end - start < 2.3 or min(hi, end) - max(lo, start) < 0.72 * (end - start):
            continue
        # Extend only within a photographed ridge or an existing stroke which tracks
        # this very same axis; physical continuity supplies the outer limit.
        for p in (a, b):
            v, _ = geometry.unit(p)
            if abs(v @ u) < np.cos(np.deg2rad(5)):
                continue
            dd = (p - native[0]) @ normal
            if max(abs(dd)) > 0.32:
                continue
            l, r = extent(p, native[0], u)
            start = min(start, max(l, lo + 0.10))
            end = max(end, min(r, hi - 0.10))
        q = native[0] + np.array([start, end])[:, None] * u
        rank = (min(hi, end) - max(lo, start), -span.facets.residual)
        candidates.append((rank, q, span, along_shift))
    if not candidates:
        return None
    _, q, span, along_shift = max(candidates, key=lambda v: v[0])
    return q, span, along_shift


def valid_tail(frame, p, q, others):
    """An independently supported parallel wing outside the shared length must survive."""
    u, length = geometry.unit(q)
    v, _ = geometry.unit(p)
    t = (p - q[0]) @ u
    denominator = float(v @ u)
    for lo, hi in ((min(t), min(0.0, max(t))), (max(length, min(t)), max(t))):
        if hi - lo < 2.5:
            continue
        tail = p[0] + np.array([(lo - t[0]) / denominator, (hi - t[0]) / denominator])[:, None] * v
        # A neighbouring drawing may already represent the distinct lower wing.
        if any(
            geometry.overlap(tail, x, 1, max_gap=0.44) is not None
            and np.ptp(np.clip((x - tail[0]) @ v, 0, geometry.unit(tail)[1])) > 0.75 * (hi - lo)
            for x in others
        ):
            continue
        f = parent.fit(frame.points, tail, width=1.32, search=0.48)
        if parent.crest(f, 0.09) and abs(f.grade) < 0.095 and abs(f.offset) <= 0.36:
            return True
    return False


def nearest(q, point):
    u, length = geometry.unit(q)
    return q[0] + np.clip((point - q[0]) @ u, 0.0, length) * u


def separate_wing(frame, neighbour, tip, span, near, other_lines):
    """At a real roof step, keep a neighbouring ridge on its own measured pair of faces."""
    pt = neighbour[tip]
    u, length = geometry.unit(neighbour)
    if abs(span.unit @ u) < 0.985 or np.linalg.norm(pt - near) < 0.38:
        return None
    # Splitting a junction shared with another branch needs an independent topology review.
    if any(
        np.min(np.linalg.norm(np.asarray(r["points"]) * frame.g - pt, axis=1)) < 0.10
        for r in other_lines
    ):
        return None
    candidates = []
    for i, native in enumerate(frame.native):
        v, ln = geometry.unit(native)
        if abs(v @ u) < 0.99 or ln < 0.68 * length or ln > 1.35 * length:
            continue
        ends = native if v @ u > 0 else native[::-1]
        distances = np.linalg.norm(neighbour - ends, axis=1)
        if (
            distances.max() > 1.15
            or distances[1 - tip] > 0.58
            or np.linalg.norm(near - ends[tip]) < 0.68
        ):
            continue
        other = frame.profile(i)
        if other is None or abs(other.facets.offset) > 0.45:
            continue
        s = (ends[tip] - other.line[0]) @ other.unit
        if not other.bounds[0] - 0.55 <= s <= other.bounds[1] + 0.55:
            continue
        surveyed_end = ends[tip] + other.normal * other.facets.offset
        apart = abs((surveyed_end - span.line[0]) @ span.normal - span.facets.offset)
        if apart >= 0.65 or abs(other.peak - span.peak) > 0.42:
            candidates.append((distances.sum(), ends[tip]))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def join(lines, apexes, old, q, frame, span, along_shift):
    """Plan connected endpoint moves together. Keep protected lines and shared junctions intact."""
    g, roof = frame.g, frame.roof
    ids = {r["id"] for r in old}
    ends = np.concatenate([np.asarray(r["points"]) * g for r in old])
    others = [r for r in lines.values() if r["id"] not in ids]
    joints = []
    for r in others:
        for pt in np.asarray(r["points"]) * g:
            if np.min(np.linalg.norm(ends - pt, axis=1)) <= 0.10:
                joints.append(pt)
    for ap in apexes:
        if np.min(np.linalg.norm(ends - np.asarray(ap["point"]) * g, axis=1)) <= 0.10:
            joints.append(np.asarray(ap["point"]) * g)
    # Carry a photographed crest to a nearby existing junction when the same
    # measured facets continue there. This avoids pulling the attached hip or valley back.
    q = q.copy()
    axis, ln = geometry.unit(q)
    bounds = np.asarray(span.bounds) - along_shift
    for pt in joints:
        along = (pt - q[0]) @ axis
        perpendicular = np.linalg.norm(pt - (q[0] + along * axis))
        if (
            perpendicular > 0.84
            or not bounds[0] - 0.25 <= (pt - span.line[0]) @ span.unit <= bounds[1] + 0.25
        ):
            continue
        if -1.65 <= along < 0:
            q[0] = q[0] + along * axis
            ln -= along
        elif ln < along <= ln + 1.65:
            q[1] = q[0] + along * axis
            ln = along
    for k in (0, 1):
        if joints:
            near = min(joints, key=lambda p: np.linalg.norm(p - q[k]))
            if np.linalg.norm(near - q[k]) <= 0.36:
                q[k] = near
    if not roof.covers(LineString(q / g)):
        return None
    changes = {}
    for r in others:
        p = np.asarray(r["points"]) * g
        moved = p.copy()
        for k, pt in enumerate(p):
            if np.min(np.linalg.norm(ends - pt, axis=1)) > 0.10:
                continue
            target = nearest(q, pt)
            if r["kind"] == "ridge" and r.get("source") in MACHINE:
                own = separate_wing(
                    frame, p, k, span, target, [v for v in others if v["id"] != r["id"]]
                )
                if own is not None:
                    target = own
            dist = np.linalg.norm(target - pt)
            if dist < 0.025:
                continue
            if r.get("source") not in MACHINE or dist > 0.98:
                return None
            moved[k] = target
        if np.array_equal(p, moved):
            continue
        # An untouched far endpoint can already lie just outside a generalised footprint.
        # Only reject newly exterior linework, including crossings over holes.
        safe = roof.buffer(0.06 / g)
        new_exterior = LineString(moved / g).difference(safe)
        previous_exterior = LineString(p / g).difference(safe)
        if (
            new_exterior.difference(previous_exterior.buffer(0.07 / g)).length * g > 0.065
            or geometry.unit(moved)[1] < 0.8
            or geometry.unit(p)[0] @ geometry.unit(moved)[0] < np.cos(np.deg2rad(11))
        ):
            return None
        changes[r["id"]] = {**r, "points": np.round(moved / g, 4).tolist()}
    moved_apex = []
    for a in apexes:
        pt = np.asarray(a["point"]) * g
        if np.min(np.linalg.norm(ends - pt, axis=1)) > 0.10:
            moved_apex.append(a)
            continue
        next_pt = nearest(q, pt)
        displacement = np.linalg.norm(next_pt - pt)
        if displacement > 0.98 or (
            displacement > 0.025 and a.get("source") not in (None, *MACHINE)
        ):
            return None
        moved_apex.append(
            {**a, "point": np.round(next_pt / g, 4).tolist()} if displacement > 0.025 else a
        )
    return q, changes, moved_apex


def tier_result(frame, tier):
    g = frame.g
    lines = {r["id"]: r for r in tier["lines"]}
    if len(lines) != len(tier["lines"]):
        raise ValueError("Duplicate identifiers on a roof")
    apexes = tier["apexes"]
    ridges = [r for r in lines.values() if r["kind"] == "ridge" and r.get("source") in MACHINE]
    jobs = [(a["id"], b["id"], None) for a, b in combinations(ridges, 2)]
    # A preceding one-crest decision can still have kept the wrong longitudinal span.
    jobs += [
        (e["kept"], e["before"]["id"], e["before"])
        for e in tier.get("pointPlaneEdits", [])
        if e["method"] == "remove_parallel"
    ]
    edits = []
    for aid, bid, archived in jobs:
        if aid not in lines or (archived is None and bid not in lines):
            continue
        rows = [lines[aid], lines.get(bid, archived)]
        p = [np.asarray(r["points"]) * g for r in rows]
        candidate = choose(frame, *p)
        if candidate is None:
            continue
        q, span, shift = candidate
        u, ln = geometry.unit(q)
        if archived is not None:
            t = extent(p[0], q[0], u)
            if max(-t[0], t[1] - ln) < max(1.55, 0.20 * geometry.unit(p[0])[1]) or not all(
                span.stopped
            ):
                continue
        unrelated = [
            np.asarray(r["points"]) * g
            for r in lines.values()
            if r["kind"] == "ridge" and r["id"] not in (aid, bid)
        ]
        if any(valid_tail(frame, s, q, unrelated) for s in p):
            continue

        def rank(i):
            r = p[i]
            dist = np.linalg.norm(r.mean(axis=0) - nearest(q, r.mean(axis=0)))
            overlap = min(ln, max((r - q[0]) @ u)) - max(0.0, min((r - q[0]) @ u))
            return (overlap / ln - dist, rows[i]["id"])

        keep = 0 if archived is not None or rank(0) >= rank(1) else 1
        kept, gone = rows[keep], rows[1 - keep]
        linked = join(lines, apexes, rows, q, frame, span, shift)
        if linked is None and archived is None:
            # A well-placed existing carrier can retain its junctions while a parallel mark is removed.
            survivor = p[keep]
            along = extent(survivor, q[0], u)
            lateral = (survivor - q[0]) @ np.array([-u[1], u[0]])
            if (
                max(abs(lateral)) <= 0.68
                and min(ln, along[1]) - max(0.0, along[0]) >= 0.74 * ln
                and min(along[0], ln - along[1]) >= -0.8
            ):
                linked = join(lines, apexes, rows, survivor, frame, span, shift)
        if linked is None:
            continue
        q, changes, updated_aps = linked
        # No moved line may acquire a new parallel neighbour in the output.
        if geometry.unit(p[keep])[0] @ geometry.unit(q)[0] < 0:
            q = q[::-1]
        changes[kept["id"]] = {**kept, "points": np.round(q / g, 4).tolist()}
        final = {**lines, **changes}
        final.pop(gone["id"], None)
        conflict = False
        for ident, r in changes.items():
            for oid, o in final.items():
                if oid == ident or o["kind"] != r["kind"]:
                    continue
                if (
                    geometry.overlap(np.asarray(r["points"]) * g, np.asarray(o["points"]) * g, 1)
                    is None
                ):
                    continue
                other = np.asarray(lines[oid]["points"]) * g
                if geometry.overlap(np.asarray(lines[ident]["points"]) * g, other, 1) is None:
                    conflict = True
                    break
        if conflict:
            continue
        edits.append(
            dict(
                method="check_endpoints" if archived else "combine_pair",
                kept=kept["id"],
                other=gone["id"],
                before=kept,
                otherBefore=gone,
                after=changes[kept["id"]],
                joined=[
                    dict(before=lines[k], after=v) for k, v in changes.items() if k != kept["id"]
                ],
                movedApexes=[
                    dict(before=a, after=b)
                    for a, b in zip(apexes, updated_aps, strict=True)
                    if a != b
                ],
                survey=span.describe(),
                photoLineM=span.line.tolist(),
                alongRegistrationM=round(shift, 3),
                surveyedEndpointsM=(
                    span.line[0]
                    + np.array(span.bounds)[:, None] * span.unit
                    + span.facets.offset * span.normal
                )
                .round(4)
                .tolist(),
            )
        )
        lines = final
        apexes = updated_aps
    result = {**tier, "lines": list(lines.values()), "apexes": apexes, "crestSpanEdits": edits}
    if edits:
        touched = {
            ident
            for e in edits
            for ident in (e["kept"], e["other"], *(j["after"]["id"] for j in e["joined"]))
        }
        for k in ("parallelChecks", "disputedPairs"):
            if k in result:
                result[k] = [r for r in result[k] if not touched.intersection(r["lines"])]
        if "parallelResolutions" in result:
            result["parallelResolutions"] = [
                r
                for r in result["parallelResolutions"]
                if r["kept"] in lines and r["withdrawn"] not in lines
            ]
    return result


def refine(photo, roof, g, graph, points=None):
    if points is None or not len(points):
        return {
            **graph,
            "crestSpanEdits": [],
            "reviewCrests": {**graph["reviewCrests"], "crestSpanEdits": []},
        }
    xyz = np.asarray(points, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite XYZ building returns in registered metres")
    frame = Roof(photo, roof, g, xyz)
    return {**tier_result(frame, graph), "reviewCrests": tier_result(frame, graph["reviewCrests"])}


@lru_cache(maxsize=2)
def release(raw, prior):
    card = json.loads(raw)
    sha = parent.parent.v20.parent.model.pair_model.sha
    if (
        card["version"] != VERSION
        or card["parent"] != sha(prior)
        or card["code"] != sha(Path(__file__).read_bytes())
    ):
        raise ValueError("Crest span release is inconsistent")
    return card, sha(raw)


def apply(photo, roof, g, graph, points=None):
    card, sig = release(REGISTRATION.read_bytes(), parent.REGISTRATION.read_bytes())
    if card["parent"] != graph["checkpointSha256"]:
        raise ValueError("Crest spans require the registered v21 drawing")
    return {**refine(photo, roof, g, graph, points), "version": VERSION, "checkpointSha256": sig}
