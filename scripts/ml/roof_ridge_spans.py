"""Find continuous ridges between paired eaves and intersecting roof wings in the source aerial."""

import hashlib
import json
from functools import lru_cache

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient

from . import roof_crest_detail as parent

REGISTRATION = parent.REGISTRATION.with_name("direct-roof-ridges-v11.json")
STATIONS = np.linspace(0.06, 0.94, 15)
SPAN_TYPES = ("full", "hip_end", "two_hip_ends", "junction", "paired_eaves")
PROFILE_FEATURES = (
    "plane_contrast",
    "plane_agreement",
    "weakest_plane_contrast",
    "narrow_contrast",
    "cap_contrast",
    "cap_agreement",
    "weakest_cap_contrast",
    "along_variation",
)
SHAPE_FEATURES = (
    "length",
    "width",
    "paired_length",
    "supported_fraction",
    "aspect",
    "eave_parallelism",
    "fit_shift",
    "shallow_end",
    "deep_end",
    "mid_depth",
    "relative_depth",
    "asymmetry",
)
ANCHOR_FEATURES = (
    "anchor_count",
    "registration_shift",
    "prior_ridge_overlap",
    "prior_hip_overlap",
    "prior_valley_overlap",
)
NATIVE = SHAPE_FEATURES + SPAN_TYPES + PROFILE_FEATURES + ANCHOR_FEATURES


def directions(lines):
    delta = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(delta, axis=1)
    axis = delta / np.maximum(length[:, None], 1e-8)
    return length, axis, axis[:, ::-1] * [-1, 1]


def eave_pairs(roof, g):
    """Keep the best-supported pairs of long, facing eaves, including staggered wing ends."""
    outline = orient(roof.simplify(0.30 / g, preserve_topology=True), sign=1)
    ring = np.asarray(outline.exterior.coords)
    edges = np.stack((ring[:-1], ring[1:]), axis=1)
    length, unit, normal = directions(edges)
    take = np.flatnonzero(length * g >= 2.0)
    take = take[np.argsort(-length[take], kind="stable")[:32]]
    pairs = []
    for n, i in enumerate(take):
        for j in take[n + 1 :]:
            parallel = -float(unit[i] @ unit[j])
            if parallel < 0.97:
                continue
            # Fit both opposing directions about a common origin even if their ends are staggered.
            u = unit[i] - unit[j]
            u /= np.linalg.norm(u)
            w = np.array([-u[1], u[0]])
            offset = edges[i].mean(0)
            left, right = (edges[i] - offset) @ u, (edges[j] - offset) @ u
            lo, hi = max(left.min(), right.min()), min(left.max(), right.max())
            separation = (edges[j].mean(0) - offset) @ normal[i]
            if (hi - lo) * g < 1.8 or not 2.2 <= separation * g <= 22:
                continue
            along = (lo + hi) / 2
            # Interpolate the actual two eaves at the same along-wing station.
            coords = []
            for k in (i, j):
                edge = edges[k] - offset
                dist = (along - edge[0] @ u) / (unit[k] @ u)
                coords.append(float((edge[0] + dist * unit[k]) @ w))
            width = coords[1] - coords[0]
            center = offset + along * u + np.mean(coords) * w
            if width <= 0 or not roof.contains(Point(center)):
                continue
            pairs.append((hi - lo, center, u, width, parallel))
    pairs.sort(key=lambda row: -row[0])
    chosen = []
    for pair in pairs:
        span, center, u, width, _ = pair
        # Nearby collinear supports on different wings must remain distinct past a courtyard.
        if any(
            abs(u @ v) > 0.998
            and abs((center - p) @ np.array([-v[1], v[0]])) * g < 0.22
            and abs((center - p) @ v) < (span + span2) * 0.35
            for span2, p, v, _, _ in chosen
        ):
            continue
        chosen.append(pair)
        if len(chosen) == 14:
            break
    return chosen


def tone(photo, roof, g):
    x0, y0 = np.floor(np.asarray(roof.bounds[:2]) - 2 / g).astype(int)
    x1, y1 = np.ceil(np.asarray(roof.bounds[2:]) + 2 / g).astype(int)
    rgb = np.asarray(photo.crop((x0, y0, x1, y1)).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f") / 255
    return cv2.GaussianBlur(gray, (0, 0), max(0.55, 0.10 / g)), np.array([x0, y0])


def profiles(gray, origin, lines, g):
    _, _, normal = directions(lines)
    stations = lines[:, :1] + (lines[:, 1:] - lines[:, :1]) * STATIONS[None, :, None] - origin
    samples = [
        parent.valley.sample(gray, stations + off / g * normal[:, None])
        for off in (-0.85, -0.28, 0, 0.28, 0.85)
    ]
    a, b, c, d, e = samples
    step, cap = a - e, c - (b + d) / 2

    def consistent(values):
        thirds = values.reshape(-1, 3, 5).mean(-1)
        return np.min(thirds * np.sign(values.mean(-1, keepdims=True)), axis=1)

    return np.column_stack(
        (
            np.abs(step).mean(1),
            np.abs(step.mean(1)),
            consistent(step),
            np.abs(b - d).mean(1),
            np.abs(cap).mean(1),
            np.abs(cap.mean(1)),
            consistent(cap),
            np.abs(np.diff(c, axis=1)).mean(1),
        )
    )


def axes(photo, roof, g):
    gray, origin = tone(photo, roof, g)
    pairs = eave_pairs(roof, g)
    if not pairs:
        return [], gray, origin
    # Find the parallel cap or the face-to-face brightness step near the paired eaves' midpoint.
    centers = np.array([p[1] for p in pairs])
    unit = np.array([p[2] for p in pairs])
    normal = unit[:, ::-1] * [-1, 1]
    half = np.array([max(p[0] / 2, 1.45 / g) for p in pairs])
    offsets = (
        np.linspace(-1, 1, 9)[None, :]
        * np.array([min(1.35, p[3] * g * 0.23) for p in pairs])[:, None]
    )
    moving = centers[:, None] + normal[:, None] * offsets[:, :, None] / g
    straight = np.stack(
        (moving - (unit * half[:, None])[:, None], moving + (unit * half[:, None])[:, None]), axis=2
    )
    pr = profiles(gray, origin, straight.reshape(-1, 2, 2), g).reshape(
        len(pairs), -1, len(PROFILE_FEATURES)
    )
    quality = pr[:, :, 2] + 0.65 * pr[:, :, 6] + 0.35 * pr[:, :, 3] - 0.012 * np.abs(offsets)
    best = quality.argmax(1)
    diag = np.linalg.norm(np.array(roof.bounds[2:]) - roof.bounds[:2]) + 1
    out = []
    for i, (span, _, u, width, parallel) in enumerate(pairs):
        for j in dict.fromkeys((4, int(best[i]))):
            anchor = moving[i, j]
            baseline = LineString([anchor - diag * u, anchor + diag * u])
            section = baseline.intersection(roof)
            for piece in getattr(section, "geoms", (section,)):
                if piece.geom_type != "LineString" or piece.distance(Point(anchor)) * g > 0.01:
                    continue
                segment = np.array([piece.coords[0], piece.coords[-1]])
                lo, hi = np.sort((segment - anchor) @ u)
                if (hi - lo) * g >= 3:
                    out.append((i, anchor, u, width, span, parallel, offsets[i, j], lo, hi))
    return out, gray, origin


def proposals(photo, roof, g):
    bank, gray, origin = axes(photo, roof, g)
    fresh, attrs = [], []
    for i, anchor, u, width, span, parallel, shift, lo, hi in bank:
        intervals = [
            (lo, hi, 0),
            (lo + width / 2, hi, 1),
            (lo, hi - width / 2, 1),
            (lo + width / 2, hi - width / 2, 2),
            (max(lo, -span / 2), min(hi, span / 2), 4),
        ]
        crossings = []
        for j, other, v, _, _, _, other_shift, other_lo, other_hi in bank:
            if i == j or not np.isclose(other_shift, 0) or abs(u @ v) > 0.55:
                continue
            w = np.array([-v[1], v[0]])
            t = float((other - anchor) @ w / (u @ w))
            s = (anchor + t * u - other) @ v
            if lo + 1.3 / g < t < hi - 1.3 / g and other_lo < s < other_hi:
                if all(abs(t - old) * g > 0.8 for old in crossings):
                    crossings.append(t)
        cuts = [lo, *sorted(crossings), hi]
        for a, b in zip(cuts, cuts[1:], strict=False):
            if a != lo or b != hi:
                intervals.append((a, b, 3))
        for a, b, kind in intervals:
            if (b - a) * g < 2.5:
                continue
            p = anchor + np.array([a, b])[:, None] * u
            fresh.append(p)
            supported = max(0, min(b, span / 2) - max(a, -span / 2)) / (b - a)
            attrs.append(
                [
                    np.log1p((b - a) * g),
                    np.log1p(width * g),
                    np.log1p(span * g),
                    supported,
                    np.log1p((b - a) / width),
                    parallel,
                    abs(shift),
                    kind,
                ]
            )
    if not fresh:
        return None
    lines, idx = parent.geometry._unique(np.asarray(fresh), np.arange(len(fresh)), g)
    columns = np.asarray(attrs)[idx]
    # Round-off at the exact eave intersections is subpixel. Exclude spans crossing a hole.
    inside = shapely.covers(roof.buffer(1e-5 / g), shapely.linestrings(lines))
    lines, columns = lines[inside], columns[inside]
    if not len(lines):
        return None
    ends = shapely.distance(shapely.points(lines.reshape(-1, 2)), roof.boundary).reshape(-1, 2) * g
    mid = shapely.distance(shapely.points(lines.mean(1)), roof.boundary) * g
    width_m = np.expm1(columns[:, 1])
    features = np.column_stack(
        [
            columns[:, :7],
            np.log1p(ends.min(1)),
            np.log1p(ends.max(1)),
            np.log1p(mid),
            mid / width_m,
            abs(ends[:, 0] - ends[:, 1]) / width_m,
            np.eye(len(SPAN_TYPES))[columns[:, -1].astype(int)],
            profiles(gray, origin, lines, g),
        ]
    )
    return lines, features


def interior_anchors(base, roof, g):
    pts = [r["point"] for r in base["apexes"]]
    for row in base["lines"]:
        if row["kind"] in ("hip", "valley", "ridge"):
            pts.extend(row["points"])
    if not pts:
        return np.empty((0, 2))
    pts = np.unique(np.round(pts, 4), axis=0)
    return pts[shapely.distance(shapely.points(pts), roof.boundary) * g >= 0.8]


def registered_spans(lines, native, roof, g, base):
    """Locate span ends using the separate detector's interior junctions in the same aerial."""
    nodes = interior_anchors(base, roof, g)
    if not len(nodes):
        return None
    lens, axis, normal = directions(lines)
    rel = nodes[None, :, :] - lines[:, 0:1, :]
    along = np.einsum("ijk,ik->ij", rel, axis)
    across = np.einsum("ijk,ik->ij", rel, normal)
    eligible = (
        (abs(across) * g <= 1.20) & (along * g >= -1.25) & ((along - lens[:, None]) * g <= 1.25)
    )
    # A second detector must locate a junction on or near the wing. Its endpoint can also
    # split a long side-to-side axis that would otherwise cross two intersecting roof wings.
    out, original, n_anchor, shift = [], [], [], []
    for i in np.flatnonzero(eligible.any(1)):
        hits = np.flatnonzero(eligible[i])
        hits = sorted(hits, key=lambda j: abs(across[i, j]))
        distinct = []
        for j in hits:
            if all(abs(along[i, j] - along[i, k]) * g > 1.15 for k in distinct):
                distinct.append(j)
            if len(distinct) == 5:
                break
        points = sorted(distinct, key=lambda j: along[i, j])
        stops = [None, *points, None]
        for a, b in zip(stops, stops[1:], strict=False):
            start = lines[i, 0] if a is None else nodes[a]
            end = lines[i, 1] if b is None else nodes[b]
            delta = 0
            # One junction locates the lateral position of the full wing.
            # Transfer that offset to a free end along the paired eaves' direction.
            if a is None:
                delta = across[i, b]
                start = start + delta * normal[i]
            elif b is None:
                delta = across[i, a]
                end = end + delta * normal[i]
            v = end - start
            length = float(v @ axis[i])
            if length * g < 2.5 or abs(v @ normal[i]) > 0.18 * length:
                continue
            seg = LineString([start, end])
            if not roof.covers(seg):
                pieces = seg.intersection(roof)
                parts = [
                    p for p in getattr(pieces, "geoms", (pieces,)) if p.geom_type == "LineString"
                ]
                # Never bridge a gap or an inner courtyard.
                if len(parts) != 1 or (seg.length - parts[0].length) * g > 1.4:
                    continue
                start, end = np.asarray(parts[0].coords)[[0, -1]]
            if np.linalg.norm(end - start) * g < 2.5:
                continue
            out.append([start, end])
            original.append(i)
            n_anchor.append(int(a is not None) + int(b is not None))
            shift.append(max(abs(across[i, k]) for k in (a, b) if k is not None) * g)
    if not out:
        return None
    spans, take = parent.geometry._unique(np.array(out), np.arange(len(out)), g)
    origin = native[np.array(original)[take]].copy()
    return spans, origin, np.array(n_anchor)[take], np.array(shift)[take]


def prior_support(lines, rows, g):
    if not rows:
        return np.zeros(len(lines))
    trusted = np.array([r["points"] for r in rows])
    width, dirs, norms = directions(lines)
    _, u, _ = directions(trusted)
    offset = trusted[None, :, :, :] - lines[:, None, :1, :]
    x = np.einsum("ijpk,ik->ijp", offset, dirs)
    d = np.abs(np.einsum("ijpk,ik->ijp", offset, norms)).mean(2) * g
    overlap = (
        np.maximum(0, np.minimum(x.max(2), width[:, None]) - np.maximum(x.min(2), 0))
        / width[:, None]
    )
    return np.max(
        np.abs(dirs @ u.T) ** 20
        * overlap
        * np.exp(-d)
        * np.array([r.get("score", 1.0) for r in rows]),
        axis=1,
    )


def evidence(photo, roof, g, engine, base):
    if (
        roof.is_empty
        or not roof.is_valid
        or roof.geom_type != "Polygon"
        or not np.isfinite(g)
        or g <= 0
    ):
        return None
    bank = proposals(photo, roof, g)
    if bank is None:
        return None
    anchored = registered_spans(*bank, roof, g, base)
    if anchored is None:
        return None
    lines, native, node_count, shift = anchored
    length, _, _ = directions(lines)
    width_m = np.expm1(native[:, 1])
    dist = shapely.distance(shapely.points(lines.reshape(-1, 2)), roof.boundary).reshape(-1, 2) * g
    mid = shapely.distance(shapely.points(lines.mean(1)), roof.boundary) * g
    native[:, 0] = np.log1p(length * g)
    native[:, 4] = np.log1p(length * g / width_m)
    native[:, 7:12] = np.column_stack(
        [
            np.log1p(dist.min(1)),
            np.log1p(dist.max(1)),
            np.log1p(mid),
            mid / width_m,
            np.abs(dist[:, 1] - dist[:, 0]) / width_m,
        ]
    )
    gray, off = tone(photo, roof, g)
    native[:, -len(PROFILE_FEATURES) :] = profiles(gray, off, lines, g)
    visible = native[:, -len(PROFILE_FEATURES) :].max(1) > 1 / 255
    if not visible.any():
        return None
    rows = base["reviewCrests"]["lines"]
    supported = [
        prior_support(lines, [r for r in rows if r["kind"] == k], g)
        for k in ("ridge", "hip", "valley")
    ]
    native = np.column_stack([native, node_count, shift, *supported])[visible]
    lines = lines[visible]
    chip, origin, step = parent.roof_chip(photo, roof, g)
    fmap = parent.hidden(chip, engine)
    stations = lines[:, :1] + (lines[:, 1:] - lines[:, :1]) * STATIONS[None, :, None]
    representation = parent.sampled(fmap, stations, origin, step).mean(1)
    return lines, np.column_stack([representation, native]).astype("f")


def scored(data, weights):
    if data is None:
        return []
    lines, x = data
    prob = parent.sigmoid(x @ weights["weight"] + weights["bias"])
    return [(float(prob[i]), lines[i]) for i in np.argsort(-prob, kind="stable")]


def extend(lines, ranked, g, threshold, limit):
    result = list(lines)
    occupied = [np.asarray(row["points"]) for row in lines if len(row["points"]) == 2]
    added = 0
    existing = sum(r.get("source") == "learnedWingRidge" for r in lines)
    for score, span in ranked:
        if score < threshold or added >= limit:
            break
        if any(parent.valley.duplicate(span, old, g) for old in occupied):
            continue
        result.append(
            dict(
                id=f"wing-ridge-{existing + added + 1}",
                kind="ridge",
                score=round(score, 6),
                source="learnedWingRidge",
                points=span.round(4).tolist(),
            )
        )
        occupied.append(span)
        added += 1
    return result


@lru_cache(maxsize=2)
def registered(raw):
    card = json.loads(raw)
    if (
        hashlib.sha256(parent.REGISTRATION.read_bytes()).hexdigest()
        != card["parentRegistrationSha256"]
    ):
        raise ValueError("The ridge model's parent checkpoint registration has changed")
    path = REGISTRATION.with_name(card["weightsFile"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["checkpointSha256"] or card[
        "nativeFeatures"
    ] != list(NATIVE):
        raise ValueError("The wing ridge coefficients do not match their registration")
    with np.load(path, allow_pickle=False) as archive:
        w = {k: archive[k] for k in ("weight", "bias")}
        if "positionEdit" in card:
            w["position"] = archive["position"]
            if w["position"].shape != (6,) or not np.isfinite(w["position"]).all():
                raise ValueError("Invalid ridge position weights")
    if (
        w["weight"].shape != (28 + len(NATIVE),)
        or w["bias"].shape != ()
        or not all(np.isfinite(a).all() for a in w.values())
    ):
        raise ValueError("Invalid wing ridge weights")
    return card, w


def drawing(base, ranked, g, card):
    lines = extend(base["lines"], ranked, g, card["threshold"], card["limit"])
    accepted = lines[len(base["lines"]) :]
    review = base["reviewCrests"]
    # In review mode a junction-supported retrace can replace an overlapping earlier suggestion.
    extra = extend(
        lines, ranked, g, card["reviewThreshold"], max(0, card["reviewLimit"] - len(accepted))
    )
    additions = extra[len(base["lines"]) :]
    protected = [np.asarray(r["points"]) for r in review["lines"] if r["kind"] != "ridge"]
    additions = [
        r
        for r in additions
        if not any(parent.valley.duplicate(np.array(r["points"]), p, g) for p in protected)
    ]
    occupied = [np.array(r["points"]) for r in additions]
    extra = [
        r
        for r in review["lines"]
        if r["kind"] != "ridge"
        or not any(parent.valley.duplicate(np.array(r["points"]), p, g) for p in occupied)
    ] + additions
    return {
        **base,
        "version": "direct-roof-ridges-v11",
        "checkpointSha256": card["checkpointSha256"],
        "status": "predicted" if lines or base["apexes"] else "no_supported_lines",
        "lines": lines,
        "reviewCrests": {**review, "lines": extra},
    }


def projected(photo, roof, g, base, ranked, card, weights):
    if "positionEdit" in card:
        from . import ridge_position

        base = ridge_position.apply(
            photo, roof, g, base, weights["position"], card["positionEdit"]["fraction"]
        )
    return drawing(base, ranked, g, card)


def predict(photo, roof, g):
    base = parent.predict(photo, roof, g)
    card, weights = registered(REGISTRATION.read_bytes())
    engine = parent.deployed(parent.REGISTRATION.read_bytes())[0]
    ranked = scored(evidence(photo, roof, g, engine, base), weights)
    return projected(photo, roof, g, base, ranked, card, weights)
