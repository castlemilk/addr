"""Recover short eave returns from the aerial before reconstructing a roof's pitches."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely import contains_xy
from shapely.geometry import Polygon


def _axes(points):
    edge = np.roll(points, -1, axis=0) - points
    length = np.linalg.norm(edge, axis=1)
    angle = np.arctan2(edge[:, 1], edge[:, 0])
    # A long diagonal end wall must not rotate the whole building. Vote with edges
    # from both perpendicular directions, then refine within the winning cluster.
    angles = np.arange(90) * np.pi / 180
    distance = np.abs((angle[:, None] - angles + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    winner = np.argmax(length @ np.exp(-0.5 * (distance / 0.11) ** 2))
    weight = length * np.exp(-0.5 * (distance[:, winner] / 0.15) ** 2)
    angle = np.angle(np.sum(weight * np.exp(4j * angle))) / 4
    return np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    ), weight.sum() / length.sum()


def _trace(mask, scale):
    # First remove individual pixel teeth in the building's own coordinate frame.
    size = max(2, min(7, round(0.36 / scale)))
    kernel = np.ones((2 * (size // 2) + 1,) * 2, np.uint8)
    smooth = cv2.morphologyEx(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel
    )
    contours, _ = cv2.findContours(smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    path = cv2.approxPolyDP(contour, max(1.05, 0.26 / scale), True).reshape(-1, 2).astype(float)
    if len(path) < 4:
        return None
    # Near-horizontal or vertical runs share one offset. Intersecting the fitted
    # runs returns the small elbow at its real turn instead of cutting its corner.
    edges = np.roll(path, -1, axis=0) - path
    lengths = np.linalg.norm(edges, axis=1)
    unit = edges / lengths[:, None]
    main = np.argmax(abs(unit), axis=1)
    aligned = np.max(abs(unit), axis=1) >= np.cos(np.deg2rad(18))
    unit[aligned] = np.eye(2)[main[aligned]] * np.sign(unit[aligned, main[aligned]])[:, None]
    normal = unit[:, ::-1] * [-1, 1]
    offset = np.sum(normal * (path + edges / 2), axis=1)
    corners = []
    for i, point in enumerate(path):
        pair = normal[[i - 1, i]]
        if abs(np.linalg.det(pair)) < 0.12:
            corners.append(point)
            continue
        corner = np.linalg.solve(pair, offset[[i - 1, i]])
        corners.append(corner if np.linalg.norm(corner - point) * scale <= 0.58 else point)
    return np.asarray(corners)


def _support(lab, points, scale):
    a = points
    delta = np.roll(a, -1, axis=0) - a
    lengths = np.linalg.norm(delta, axis=1).clip(0.001)
    n = delta[:, ::-1] * [-1, 1] / lengths[:, None]
    t = np.linspace(0.12, 0.88, 15)
    centre = a[:, None] + t[None, :, None] * delta[:, None] - 0.5
    arm = max(1, 0.26 / scale)
    sides = [
        cv2.remap(
            lab,
            (centre + s * arm * n[:, None]).astype(np.float32),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        for s in (-1, 1)
    ]
    diff = sides[1] - sides[0]
    # Signed consistency rejects grass texture, roof tiles, and crossing shadows.
    edge = np.linalg.norm(np.median(diff, axis=1), axis=1)
    return float(np.average(np.minimum(edge, 70), weights=lengths))


def _edge_evidence(lab, starts, ends, g):
    delta = ends - starts
    lengths = np.maximum(np.linalg.norm(delta, axis=1), 0.001)
    normals = delta[:, ::-1] * [-1, 1] / lengths[:, None]
    centres = starts[:, None] + np.linspace(0.16, 0.84, 13)[None, :, None] * delta[:, None] - 0.5
    dist = max(0.85, 0.24 / g)

    def sample(s):
        return cv2.remap(
            lab,
            (centres + s * dist * normals[:, None]).astype(np.float32),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    differences = sample(1) - sample(-1)
    direction = np.median(differences, axis=1)
    direction /= np.maximum(1.0, np.linalg.norm(direction, axis=1))[:, None]
    strength = np.quantile(np.sum(differences * direction[:, None], axis=2), 0.30, axis=1)
    return np.maximum(0.0, strength)


def routed_edges(f, roof):
    """Enumerate two- and three-arm returns where a diagonal chord joins offset eaves."""
    points, g, lab = f["ring"], f["scale"], f["lab"]
    old_edges = np.roll(points, -1, axis=0) - points
    proposals = []
    for i, delta in enumerate(old_edges):
        left, right = points[i], points[(i + 1) % len(points)]
        lengths = abs(delta) * g
        if min(lengths) < 0.43 or min(lengths) > 3.8 or max(lengths) > 8.0:
            continue
        if min(lengths) < 0.11 * max(lengths):
            continue
        options = []
        for axis in (0, 1):
            # A single chamfer can conceal either one turn or two opposite turns.
            elbow = left.copy()
            elbow[axis] = right[axis]
            options.append(np.array([left, elbow, right]))
            if lengths[axis] < 1.3:
                continue
            count = min(17, max(3, round(lengths[axis] / 0.30)))
            for t in np.linspace(0.44 / lengths[axis], 1 - 0.44 / lengths[axis], count):
                first, last = left.copy(), right.copy()
                first[axis] = last[axis] = left[axis] + t * delta[axis]
                options.append(np.array([left, first, last, right]))
        all_paths = [np.array([left, right]), *options]
        starts = np.concatenate([p[:-1] for p in all_paths])
        ends = np.concatenate([p[1:] for p in all_paths])
        scores = _edge_evidence(lab, starts, ends, g)
        base = scores[0]
        pos = 1
        before = old_edges[(i - 1) % len(points)]
        after = old_edges[(i + 1) % len(points)]
        for path in options:
            dirs = np.diff(path, axis=0)
            lens = np.linalg.norm(dirs, axis=1)
            values = scores[pos : pos + len(lens)]
            pos += len(lens)
            # Reject switches that backtrack into a neighbour, or manufacture a
            # tiny parallel sliver. Subpixel fluctuations cannot justify a turn.
            continuation = np.array(
                [
                    before @ dirs[0] / max(1e-6, np.linalg.norm(before) * lens[0]),
                    after @ dirs[-1] / max(1e-6, np.linalg.norm(after) * lens[-1]),
                ]
            )
            if min(continuation) < -0.55:
                continue
            mean = np.average(values, weights=lens)
            strength = 0.55 * min(values) + 0.45 * mean
            gain = strength - base - (len(path) - 3) * 2.0
            if min(values) >= 6.5 and gain >= 3.0:
                proposals.append((i, path[1:-1], float(gain), float(min(values))))
    return proposals


def apply_routes(f, roof, *, margin=9.0, minimum=10.0, agreement=0.0):
    points = f["ring"]
    replacements = {}
    probability = None
    for i, middle, gain, weak in sorted(routed_edges(f, roof), key=lambda o: -o[2]):
        if i in replacements or gain < margin or weak < minimum:
            continue
        replacements[i] = middle
        ring = [v for j, p in enumerate(points) for v in (p, *replacements.get(j, []))]
        candidate = Polygon(
            (np.asarray(ring) + f["low"]) @ f["axes"].T + f["origin"], roof.interiors
        )
        if not candidate.is_valid or candidate.symmetric_difference(roof).area > 0.09 * roof.area:
            del replacements[i]
            continue
        if agreement > 0:
            patch = Polygon([points[i], *middle, points[(i + 1) % len(points)]])
            x, y, X, Y = patch.bounds
            y0, y1 = max(0, int(np.floor(y))), min(f["seed"].shape[0], int(np.ceil(Y)))
            x0, x1 = max(0, int(np.floor(x))), min(f["seed"].shape[1], int(np.ceil(X)))
            ry, rx = np.mgrid[y0:y1, x0:x1]
            inside = contains_xy(Polygon(ring), rx + 0.5, ry + 0.5)
            affected = inside != f["seed"][ry, rx]
            if not affected.any():
                del replacements[i]
                continue
            if probability is None:
                mask, design = features(f)
                probability = f["seed"].astype(np.float32)
                probability[mask] = probabilities(design, forest())
            # Only the difference between the two paths contributes to this vote.
            # A three-arm path can both add and remove pixels along one chord.
            prob = probability[ry[affected], rx[affected]]
            if np.mean(np.where(inside[affected], prob, 1 - prob)) < agreement:
                del replacements[i]
    if not replacements:
        return roof, 0
    ring = [v for j, p in enumerate(points) for v in (p, *replacements.get(j, []))]
    return Polygon((np.asarray(ring) + f["low"]) @ f["axes"].T + f["origin"], roof.interiors), len(
        replacements
    )


VERSION = "small-eave-returns-v1"
WEIGHTS = Path(__file__).with_name("data") / "fold-model" / (VERSION + ".npz")


def frame(image, roof, scale):
    """Rotate the observation into its dominant eave axes, retaining its inverse transform."""
    if not isinstance(roof, Polygon) or not roof.is_valid or roof.is_empty or scale <= 0:
        return None
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    ring = np.asarray(roof.exterior.coords[:-1], dtype=float)
    if len(ring) < 4 or roof.area * scale**2 < 15:
        return None
    axes, coherence = _axes(ring)
    if coherence < 0.40:
        return None
    origin = ring.mean(axis=0)
    aligned = (ring - origin) @ axes
    pad = int(np.ceil(3.6 / scale))
    low = np.floor(aligned.min(axis=0)).astype(int) - pad
    width, height = np.ceil(aligned.max(axis=0)).astype(int) + pad - low
    if max(width, height) > 1800 or min(width, height) < 12:
        return None
    yy, xx = np.mgrid[:height, :width]
    map_xy = (np.stack((xx, yy), -1) + low + 0.5) @ axes.T + origin
    if (ring.min(axis=0) < 2.4 / scale).any() or (
        ring.max(axis=0) > np.asarray(image.size) - 2.4 / scale
    ).any():
        return None
    # Crop before converting to an array. A Swiss orthophoto spans thousands of pixels.
    start = np.maximum(np.floor(map_xy.min(axis=(0, 1))).astype(int) - 2, 0)
    end = np.minimum(np.ceil(map_xy.max(axis=(0, 1))).astype(int) + 2, image.size)
    rgb = np.asarray(image.crop((*start, *end)).convert("RGB"))
    rgb = cv2.remap(
        rgb,
        (map_xy - start - 0.5).astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    aligned -= low
    shell = Polygon(aligned)
    seed = contains_xy(shell, xx + 0.5, yy + 0.5).astype(np.uint8)
    inside = cv2.distanceTransform(seed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - seed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return dict(
        axes=axes,
        origin=origin,
        low=low,
        xy=map_xy,
        ring=aligned,
        seed=seed,
        inside=inside,
        outside=outside,
        lab=lab,
        scale=scale,
    )


def features(f):
    """Local colour, texture and comparisons across the eave normal in ground metres."""
    g, lab = f["scale"], f["lab"]
    dist = (f["inside"] - f["outside"]) * g
    mask = np.abs(dist) <= 2.35
    # Smooth the distance at elbows, where a single normal is poorly determined.
    smooth = cv2.GaussianBlur(dist, (0, 0), max(1, 0.42 / g))
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    length = np.maximum(1e-5, np.hypot(dx, dy))
    ys, xs = np.where(mask)
    normal = np.column_stack((dx[mask], dy[mask])) / length[mask, None]
    xy = np.column_stack((xs, ys)).astype(np.float32)
    near = cv2.GaussianBlur(lab, (0, 0), max(0.65, 0.20 / g))
    wide = cv2.GaussianBlur(lab, (0, 0), max(1.0, 0.65 / g))
    centre = near[mask]
    columns = [dist[mask, None], centre, centre - wide[mask], np.abs(centre - lab[mask])]
    # OpenCV remap's map dimensions are 16-bit; sample the small native grid and
    # gather the band afterward, even on a long commercial building.
    grid = np.stack(np.meshgrid(np.arange(dist.shape[1]), np.arange(dist.shape[0])), -1).astype(
        np.float32
    )
    for offset in (-1.6, -0.65, 0.65, 1.6):
        grid[mask] = xy + normal * (offset / g)
        samples = cv2.remap(near, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[
            mask
        ]
        columns.append(centre - samples)
    core = lab[f["inside"] * g > 1.0]
    for quantile in (0.2, 0.5, 0.8):
        reference = np.quantile(core if len(core) else centre, quantile, axis=0)
        columns.append(centre - reference)
    return mask, np.column_stack(columns).astype(np.float32)


@lru_cache(maxsize=1)
def forest():
    raw = WEIGHTS.read_bytes()
    card = json.loads(WEIGHTS.with_suffix(".json").read_text())
    if card["version"] != VERSION or hashlib.sha256(raw).hexdigest() != card["weightsSha256"]:
        raise ValueError("Small eave weights differ from the registered model")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def probabilities(design, trees):
    logits = np.full(len(design), float(trees["bias"].item()))
    rows = np.arange(len(design))
    for feature, threshold, left, right, value in zip(
        *(trees[k] for k in ("feature", "threshold", "left", "right", "value")), strict=True
    ):
        node = np.zeros(len(rows), dtype=int)
        for _ in range(int(trees["depth"].item())):
            node = np.where(design[rows, feature[node]] <= threshold[node], left[node], right[node])
        logits += value[node]
    return 1 / (1 + np.exp(-logits))


def alternatives(image, roof, scale, *, levels=(0.45, 0.55, 0.65)):
    """Predict the roof/background transition and preserve small supported turns in its contour."""
    f = frame(image, roof, scale)
    if f is None:
        return []
    axes, origin, low, aligned = (f[k] for k in ("axes", "origin", "low", "ring"))
    lab = f["lab"]
    mask, design = features(f)
    if not len(design):
        return []
    posterior = probabilities(design, forest())
    base = _support(lab, aligned, scale)
    results = []
    for level in levels:
        membership = f["seed"].astype(np.float32)
        membership[mask] = posterior
        membership = cv2.GaussianBlur(membership, (0, 0), max(0.65, 0.16 / scale))
        points = _trace((membership >= level).astype(np.uint8), scale)
        if points is None:
            continue
        points += 0.5
        shape = Polygon((points + low) @ axes.T + origin, roof.interiors)
        if not shape.is_valid or shape.is_empty:
            continue
        difference = shape.symmetric_difference(roof).area / roof.area
        shift = shape.boundary.hausdorff_distance(roof.boundary) * scale
        if shift > 2.95 or difference > 0.30 or not 0.70 < shape.area / roof.area < 1.35:
            continue
        support = _support(lab, points, scale)
        results.append(
            (
                shape,
                dict(
                    level=level,
                    beforeContrast=base,
                    afterContrast=support,
                    contrastGain=support - base,
                    changeShare=difference,
                    maxShiftM=shift,
                ),
            )
        )
    return results


def small_corners(roof, g):
    """Resolvable re-entrant eave turns, in native coordinates."""
    p = roof.simplify(0.17 / g, preserve_topology=True)
    xy = np.asarray(p.exterior.coords[:-1])
    incoming = xy - np.roll(xy, 1, axis=0)
    outgoing = np.roll(xy, -1, axis=0) - xy
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    turns = np.arctan2(cross, np.sum(incoming * outgoing, axis=1)) * (
        1 if p.exterior.is_ccw else -1
    )
    short = np.minimum(np.linalg.norm(incoming, axis=1), np.linalg.norm(outgoing, axis=1)) * g
    return xy[
        (turns < -np.deg2rad(50)) & (turns > -np.deg2rad(135)) & (short >= 0.42) & (short <= 3.5)
    ]


def refine(image, roof, g):
    """Replace a diagonal chord locally; admit a larger refit only with independent edge support."""
    from scipy.optimize import linear_sum_assignment

    f = frame(image, roof, g)
    if f is None:
        return roof, {"method": "seed", "returns": 0}
    options = routed_edges(f, roof)
    if not options:
        return roof, {"method": "seed", "returns": 0}
    if len({i for i, _, _, _ in options}) >= 2:
        for candidate, log in alternatives(image, roof, g, levels=(0.65,)):
            if (
                log["contrastGain"] < max(8, 0.30 * log["beforeContrast"])
                or log["changeShare"] > 0.23
            ):
                continue
            old = small_corners(roof, g)
            new = small_corners(candidate, g)
            dist = np.linalg.norm(old[:, None] - new[None], axis=2) * g
            ix, jx = linear_sum_assignment(np.where(dist <= 0.75, dist, 10000))
            if len(ix) != len(old) or np.any(dist[ix, jx] > 0.75):
                continue
            proposed_frame = frame(image, candidate, g)
            if proposed_frame is None:
                continue
            final, changes = apply_routes(proposed_frame, candidate)
            return final, {**log, "method": "learned eave", "returns": changes}
    result, changes = apply_routes(f, roof, agreement=0.50)
    return result, {"method": "local returns" if changes else "seed", "returns": changes}


def review_bent_valleys(graph, scale):
    """Keep the geometry visible when a supposed pair of planar faces meets on a bent path."""
    junctions = {}
    # A compound straight fold can have different adjacent faces along its spans.
    # Limit the physical test to lines for which both incidences are unambiguous.
    for line in graph["lines"]:
        for span in line.get("faceSpans") or [line]:
            if len(span["points"]) != 2:
                continue
            for point, other in (span["points"], span["points"][::-1]):
                xy = np.asarray(point)
                key = tuple(np.round(xy * scale, 4))
                direction = (np.asarray(other) - xy) * scale
                faces = frozenset(span.get("faces", []))
                junctions.setdefault(key, []).append((line, faces, direction))
    flagged = set()
    for group in junctions.values():
        if len(group) != 2:
            continue
        (a, faces, u), (b, neighbours, v) = group
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if (
            a["id"] == b["id"]
            or a["kind"] != "valley"
            or b["kind"] != "valley"
            or len(faces) != 2
            or faces != neighbours
            or min(lu, lv) < 0.65
            or a.get("faceSpans")
            or b.get("faceSpans")
        ):
            continue
        if abs(float(u @ v) / (lu * lv)) < np.cos(np.deg2rad(25)):
            flagged.update((a["id"], b["id"]))
    if not flagged:
        return graph
    review = [
        {
            **line,
            "kind": "unclassified",
            "possibleKind": "valley",
            "reviewReason": "Two arms bend between the same two faces. Check for a height step or a third face.",
        }
        for line in graph["lines"]
        if line["id"] in flagged
    ]
    audit = dict(graph.get("faceAudit", {}))
    audit.update(
        status="needs review", uncertainBoundaries=audit.get("uncertainBoundaries", 0) + len(review)
    )
    return {
        **graph,
        "lines": [q for q in graph["lines"] if q["id"] not in flagged],
        "visibleSeams": [*graph.get("visibleSeams", []), *review],
        "faceAudit": audit,
    }
