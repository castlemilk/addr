"""Fit a measured valley to the first supported eave or roof-face junction along its direction."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import LineString


@dataclass
class RoofEdges:
    gray: np.ndarray
    origin: np.ndarray
    gsd: float
    factor: float
    offset: np.ndarray
    boundaries: np.ndarray
    optical: np.ndarray
    corners: np.ndarray


def context(photo, roof, gsd, detail=None):
    view, corner, factor = detail[:3] if detail else (photo, np.zeros(2), 1.0)
    offset = (0.5 - corner) * factor - 0.5
    res = gsd / factor
    low = np.maximum(
        0, np.floor(np.array(roof.bounds[:2]) * factor + offset - 2.0 / res).astype(int)
    )
    high = np.minimum(
        view.size, np.ceil(np.array(roof.bounds[2:]) * factor + offset + 2.0 / res).astype(int)
    )
    gray = np.asarray(view.crop((*low, *high)).convert("L"))
    if min(gray.shape) < 6:
        return None
    eq = cv2.createCLAHE(clipLimit=2, tileGridSize=(4, 4)).apply(gray)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    found = []
    for channel in (gray, eq):
        detect = lsd.detect(channel)[0]
        if detect is not None:
            found.extend((detect.reshape(-1, 2, 2) + low - offset) / factor)
    optical = np.asarray(found, dtype=float).reshape(-1, 2, 2)
    if len(optical):
        size = np.linalg.norm(optical[:, 1] - optical[:, 0], axis=1) * gsd
        optical = optical[np.flatnonzero(size >= 0.68)]
    boundaries = np.concatenate(
        [
            np.stack((np.array(r.coords[:-1]), np.array(r.coords[1:])), axis=1)
            for r in (roof.exterior, *roof.interiors)
        ]
    )
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(0.5, 0.10 / res))
    corners = cv2.goodFeaturesToTrack(blurred, maxCorners=1024, qualityLevel=0.008, minDistance=1.5)
    native = (
        (corners.reshape(-1, 2) + low - offset) / factor
        if corners is not None
        else np.empty((0, 2))
    )
    return RoofEdges(blurred, low, gsd, float(factor), offset, boundaries, optical, native)


def crossings(start, direction, lines, gsd, tolerance, min_sine=0.32):
    """Signed distance to each segment crossed by a forward ray, expressed in metres."""
    axis = lines[:, 1] - lines[:, 0]
    size = np.linalg.norm(axis, axis=1)
    axis = axis / np.maximum(size[:, None], 1e-7)

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    delta = (lines[:, 0] - start) * gsd
    den = cross(direction, axis)
    t = cross(delta, axis) / np.where(abs(den) > 1e-8, den, 1)
    q = cross(delta, direction) / np.where(abs(den) > 1e-8, den, 1)
    gap = np.maximum(0, np.maximum(-q, q - size * gsd))
    ok = (abs(den) > min_sine) & (gap <= tolerance)
    return t, gap, size * gsd, abs(den), ok


def profile(edges, pt, u, stations):
    normal = np.array([-u[1], u[0]])
    widths = np.array([-0.62, -0.30, -0.13, 0, 0.13, 0.30, 0.62])
    rays = pt + (stations[:, None, None] * u + widths[None, :, None] * normal) / edges.gsd
    at = (rays * edges.factor + edges.offset - edges.origin).astype(np.float32)
    return cv2.remap(
        edges.gray, at[:, :, 0], at[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def signal(p):
    side = p[:, :3] - p[:, -1:-4:-1]
    cap = 2 * p[:, 3:4] - p[:, :3] - p[:, -1:-4:-1]
    return np.maximum(abs(side), abs(cap)).max(axis=1)


def landings(edges, line, end, graph=(), *, registered=False):
    u = line[end] - line[1 - end]
    length = np.linalg.norm(u) * edges.gsd
    if length < 0.8:
        return []
    u = u / np.linalg.norm(u)
    start = line[end]
    # The eave candidate is the first boundary on this ray, including courtyards.
    t, _, _, sine, ok = crossings(start, u, edges.boundaries, edges.gsd, 1e-6, min_sine=1e-7)
    inside = t[ok & (t >= -0.0005)]
    eave = inside.min() if len(inside) else np.inf
    limit = min(3.4, max(1.05, 0.88 * length), eave)
    if limit < 0.025:
        return []
    lo = 0.035
    raw = []
    if eave < np.inf and eave <= limit + 1e-7:
        raw.append((eave, "eave", 0.0, 1.0))
    for kind, lines, tol in (
        ("face edge", edges.optical, 0.26),
        ("fold junction", np.asarray(graph).reshape(-1, 2, 2), 0.16),
    ):
        if not len(lines):
            continue
        t, gap, span, sine, ok = crossings(start, u, lines, edges.gsd, tol)
        keep = ok & (t >= lo) & (t <= limit + 0.0001) & (span > 1.20)
        # A near-parallel line is another measurement of the valley, not an edge it lands on.
        for k in np.flatnonzero(keep):
            join = np.exp(-gap[k] / 0.24) * sine[k] ** 0.65 * min(1, span[k] / 2.8)
            raw.append((t[k], kind, span[k], join))
    # A fragmented transverse roof step can end a few pixels short of the valley.
    # In the registered finer image require a measured two-dimensional corner at the crossing.
    if registered and len(edges.corners) and len(edges.optical):
        t, gap, span, sine, ok = crossings(start, u, edges.optical, edges.gsd, 0.44)
        for k in np.flatnonzero(ok & (t >= lo) & (t <= limit) & (sine > 0.74) & (span >= 0.68)):
            pt = start + u * t[k] / edges.gsd
            d = np.linalg.norm(edges.corners - pt, axis=1) * edges.gsd
            closest = int(d.argmin())
            if d[closest] > 0.21:
                continue
            dist = (edges.corners[closest] - start) @ u * edges.gsd
            if lo <= dist <= limit:
                raw.append(
                    (dist, "step corner", span[k], float(sine[k] * np.exp(-d[closest] / 0.45)))
                )
    if not raw:
        return []
    stations = np.arange(-min(length * 0.80, 1.60), max(t for t, *_ in raw) + 0.98, 0.105)
    samples = profile(edges, start, u, stations)
    intensity = signal(samples)
    original = (stations < -0.05) & (stations > -min(1.6, length * 0.8))
    template = np.median(samples[original], axis=0)
    rel = template - template.mean()
    texture = samples - samples.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(texture, axis=1) * np.linalg.norm(rel)
    corr = np.clip((texture @ rel) / np.maximum(1, norm), 0, 1)
    native = np.median(intensity[original])
    shape = np.clip(intensity / np.clip(native, 6, 35), 0, 1)
    continuity = shape * (0.4 + 0.6 * corr)
    out = []
    for distance, kind, span, junction in raw:
        if distance < lo:
            continue
        interval = (stations >= -0.04) & (stations <= max(0.12, distance - 0.09))
        if not interval.any():
            continue
        support = 0.6 * continuity[interval].mean() + 0.4 * np.quantile(continuity[interval], 0.20)
        far = (stations >= distance + 0.14) & (stations <= distance + 0.86)
        beyond = continuity[far].mean() if far.any() else 0
        out.append(
            dict(
                distance=float(distance),
                kind=kind,
                junction=float(junction),
                support=float(support),
                beyond=float(beyond),
                native=float(native),
                span=float(span),
                drop=float(
                    np.median(
                        intensity[(stations >= distance - 0.43) & (stations <= distance + 0.02)]
                    )
                    / max(
                        5,
                        np.median(
                            intensity[(stations >= distance + 0.10) & (stations <= distance + 0.42)]
                        ),
                    )
                ),
                points=(start + u * distance / edges.gsd),
            )
        )
    return out


def choose(land, measured):
    """Stop at an intervening face edge before considering the outer building eave."""
    if not land:
        return None
    options = sorted(land, key=lambda r: r["distance"])
    perimeter = next((r for r in options if r["kind"] == "eave"), None)
    for row in options:
        if row["native"] < 7:
            continue
        if (
            row["kind"] == "step corner"
            and measured
            and row["junction"] >= 0.58
            and row["drop"] >= 1.45
            and row["support"] >= 0.44
        ):
            return row
        if row["kind"] in ("face edge", "fold junction") and measured:
            if (
                row["junction"] >= 0.47
                and row["support"] >= 0.53
                and row["support"] - row["beyond"] >= 0.18
            ):
                if perimeter and perimeter["distance"] - row["distance"] < 0.27:
                    return perimeter
                return row
        if row["kind"] == "eave":
            near = any(
                r["kind"] == "face edge"
                and abs(row["distance"] - r["distance"]) < 0.34
                and r["junction"] >= 0.5
                and r["support"] >= 0.45
                for r in options
            )
            if measured and (row["support"] >= 0.48 or (near and row["support"] >= 0.36)):
                return row
            if near and row["support"] >= 0.70 and row["distance"] <= 1.0:
                return row
    return None


def cap_end(edges, node, arms):
    """Locate the front of a ridge cap; oblique valleys can meet opposite sides of a wide cap."""
    direction = -arms.sum(axis=0)
    direction /= max(1e-6, np.linalg.norm(direction))
    segments = edges.optical
    if not len(segments):
        return None
    gaps = np.linalg.norm(segments - node, axis=2) * edges.gsd
    near = gaps.argmin(axis=1)
    ix = np.arange(len(segments))
    tip = segments[ix, near]
    delta = segments[ix, 1 - near] - tip
    size = np.linalg.norm(delta, axis=1)
    along = (delta @ direction) / np.maximum(size, 1e-6)
    dist = gaps[ix, near]
    keep = (along > 0.92) & (size * edges.gsd > 2.35) & (dist < 0.83)
    if not keep.any():
        return None
    merit = along**8 * np.minimum(1.5, size * edges.gsd / 3) * np.exp(-dist / 0.60)
    k = int(np.argmax(np.where(keep, merit, -1)))
    return tip[k], delta[k] / size[k]


def junctions(segments, candidates, edges):
    """Both arms of a reflected ridge termination use the same observed junction."""
    from .valley_branch_model import same_arm

    gsd = edges.gsd
    related = [i for i, p in enumerate(segments) if any(same_arm(p, c, gsd) for c in candidates)]
    nodes = {}
    for a, i in enumerate(related):
        for j in related[a + 1 :]:
            p, q = segments[i], segments[j]
            gaps = np.linalg.norm(p[:, None] - q, axis=2) * gsd
            e, f = np.unravel_index(gaps.argmin(), gaps.shape)
            if gaps[e, f] > 1.85:
                continue
            axes = np.array([p[e] - p[1 - e], q[f] - q[1 - f]])
            axes /= np.linalg.norm(axes, axis=1)[:, None]
            if abs(axes[0] @ axes[1]) > 0.68:
                continue
            t, s = np.linalg.solve(np.column_stack((axes[0], -axes[1])), (q[f] - p[e]) * gsd)
            if not (-0.35 <= t <= 1.45 and -0.35 <= s <= 1.45):
                continue
            node = p[e] + axes[0] * t / gsd
            cap = cap_end(edges, node, axes)
            for arm, (key, dist) in enumerate((((i, e), t), ((j, f), s))):
                tip = node
                kind = "shared ridge junction"
                if cap is not None:
                    edge, axis = cap
                    root = segments[key[0], key[1]]
                    x = (edge - root) @ axis * gsd / (axes[arm] @ axis)
                    if -0.50 <= x <= dist + 0.10:
                        dist, tip, kind = x, root + axes[arm] * x / gsd, "ridge cap end"
                if key not in nodes or abs(dist) < abs(nodes[key][0]):
                    nodes[key] = dist, tip, kind
    return nodes, set(related)


def refine(trace, photo, roof, gsd, detail=None):
    """Only image-measured suggestions may move; shared vertices of the typed graph are fixed."""
    if not trace.get("branchCandidateCount"):
        return trace
    rows = trace["visibleSeams"]
    valleys = [r for r in rows if r.get("possibleKind") == "valley"]
    trace = {**trace, "endpointReview": True}
    if not valleys:
        return trace
    edges = context(photo, roof, gsd, detail)
    if edges is None:
        return trace
    segments = np.asarray([r["points"] for r in valleys], float)
    recurring = [
        r["points"] for r in trace.get("junctionChecks", []) if r["source"] == "ridgeEndReturn"
    ]
    joint, related = junctions(segments, recurring, edges)
    graph = [r["points"] for r in trace["lines"]]
    covered = roof.buffer(0.002)
    replacements = {}
    for i, (r, line) in enumerate(zip(valleys, segments, strict=True)):
        corrected = line.copy()
        evidence = []
        registered = r.get("refinedBy") == "registeredReturn" and detail is not None
        measured = i in related or registered
        for end in (0, 1):
            if (i, end) in joint:
                distance, point, kind = joint[i, end]
                if abs(distance) < 0.06 or (distance < 0 and kind != "ridge cap end"):
                    continue
                candidate = dict(distance=distance, kind=kind, points=point)
            else:
                candidate = choose(
                    landings(edges, line, end, graph, registered=registered), measured
                )
            if candidate is None:
                continue
            proposed = corrected.copy()
            proposed[end] = candidate["points"]
            if not covered.covers(LineString(proposed)):
                continue
            corrected = proposed
            evidence.append(
                dict(
                    end=end,
                    receivingLine=candidate["kind"],
                    extensionM=round(float(candidate["distance"]), 3),
                )
            )
        if evidence:
            replacements[r["id"]] = {
                **r,
                "points": corrected.round(3).tolist(),
                "endpointFit": {"measuredPoints": r["points"], "ends": evidence},
            }
    return {**trace, "visibleSeams": [replacements.get(r["id"], r) for r in rows]}


def measured_trace(trace):
    return {
        **trace,
        "visibleSeams": [
            {**r, "points": r["endpointFit"]["measuredPoints"]} if r.get("endpointFit") else r
            for r in trace["visibleSeams"]
        ],
    }


def apply_to_checks(checks, trace, gsd):
    """An arm shown in both overlays must land at the same receiving line."""
    fitted = [r for r in trace["visibleSeams"] if "endpointFit" in r]
    result = []
    for row in checks:
        line = np.asarray(row["points"])
        for r in fitted:
            measured = np.asarray(r["endpointFit"]["measuredPoints"])
            direct = max(np.linalg.norm(measured - line, axis=1)) * gsd
            reverse = max(np.linalg.norm(measured[::-1] - line, axis=1)) * gsd
            if min(direct, reverse) <= 0.28:
                result.append(
                    {
                        **row,
                        "points": r["points"] if direct <= reverse else r["points"][::-1],
                        "endpointFit": r["endpointFit"]
                        if direct <= reverse
                        else dict(
                            measuredPoints=r["endpointFit"]["measuredPoints"][::-1],
                            ends=[{**e, "end": 1 - e["end"]} for e in r["endpointFit"]["ends"]],
                        ),
                    }
                )
                break
        else:
            result.append(row)
    return result


def fit_review_checks(checks, trace, photo, roof, gsd):
    """Reuse measured tips, then extend a new native strip only to a supported receiving edge."""
    checks = apply_to_checks(checks, trace, gsd)
    native = [r for r in checks if r.get("source") == "nativeCrease" and not r.get("endpointFit")]
    if not native:
        return checks
    edges = context(photo, roof, gsd)
    if edges is None:
        return checks
    graph = [r["points"] for r in trace["lines"]]
    interior = roof.buffer(0.002)
    replacements = {}
    for row in native:
        measured = np.asarray(row["points"])
        fitted = measured.copy()
        ends = []
        for i in (0, 1):
            target = choose(landings(edges, measured, i, graph), measured=True)
            if target is None or target["native"] < 10 or target["support"] < 0.65:
                continue
            test = fitted.copy()
            test[i] = target["points"]
            if not interior.covers(LineString(test)):
                continue
            fitted = test
            ends.append(
                dict(end=i, receivingLine=target["kind"], extensionM=round(target["distance"], 3))
            )
        if ends:
            replacements[row["id"]] = {
                **row,
                "points": fitted.round(3).tolist(),
                "endpointFit": dict(measuredPoints=row["points"], ends=ends),
            }
    return [replacements.get(r["id"], r) for r in checks]
